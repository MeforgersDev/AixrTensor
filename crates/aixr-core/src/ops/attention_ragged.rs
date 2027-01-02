//! Token-major packed attention with per-segment positions and streaming scores.
use super::*;
use std::ops::Range;

/// Position of the first packed query/key in each independent segment.
#[derive(Debug, Clone, Copy, Default)]
pub struct RaggedPositions {
    pub query_start: u64,
    pub key_start: u64,
}

/// Optional CSR block mask shared by all query heads. There is one row per
/// packed query token. A block index is local to that token's key segment.
/// Every row must be strictly sorted, unique, and in bounds. The last block
/// may be partial. Empty CSR rows mask all real keys.
#[derive(Debug, Clone, Copy)]
pub struct RaggedBlockMask<'a> {
    pub block_size: usize,
    pub row_offsets: &'a [usize],
    pub key_blocks: &'a [usize],
}

/// Score transforms: dot * scale + per-key bias - ALiBi slope * absolute
/// positional distance, followed by optional tanh softcapping. Sink logits
/// are inserted after these transforms as virtual zero-value keys, one per
/// query head. They do not consume real key positions or obey the block mask.
#[derive(Debug, Clone, Copy, Default)]
pub struct RaggedScorePolicy<'a> {
    /// Packed key-token bias, shared across all heads. Finite or -Inf.
    pub key_bias: Option<&'a [f64]>,
    /// One finite nonnegative slope per query head.
    pub alibi_slopes: Option<&'a [f64]>,
    /// Finite positive softcap. A -Inf score stays excluded.
    pub softcap: Option<f64>,
    /// One finite virtual zero-value sink logit per query head.
    pub sinks: Option<&'a [f64]>,
}

/// Hard admission bounds. Work is the number of permitted real query/key
/// pairs times query heads times (dot depth + value depth). Input/output
/// elements count logical tensor elements, not allocator overhead.
#[derive(Debug, Clone, Copy)]
pub struct RaggedAttentionLimits {
    pub max_input_elements: usize,
    pub max_output_elements: usize,
    pub max_metadata_elements: usize,
    pub max_work: usize,
}
impl Default for RaggedAttentionLimits {
    fn default() -> Self {
        Self {
            max_input_elements: 64 * 1024 * 1024,
            max_output_elements: 16 * 1024 * 1024,
            max_metadata_elements: 16 * 1024 * 1024,
            max_work: 2_000_000_000,
        }
    }
}

/// query_offsets and key_offsets contain nondecreasing prefix sums (including
/// zero and total length). Equal adjacent offsets represent empty segments.
/// Positions default to zero; with causal=true only key_pos <= query_pos is
/// admitted. Windows are inclusive and intersect with causal and CSR masks.
#[derive(Debug, Clone, Copy, Default)]
pub struct RaggedAttentionOptions<'a> {
    pub positions: Option<&'a [RaggedPositions]>,
    pub causal: bool,
    /// (left,right) window relative to query position.
    pub window: Option<(u64, u64)>,
    pub scale: Option<f64>,
    pub blocks: Option<RaggedBlockMask<'a>>,
    pub scores: RaggedScorePolicy<'a>,
    pub limits: RaggedAttentionLimits,
}

#[derive(Debug)]
pub struct RaggedAttentionResult {
    pub output: Tensor,
    /// Geometrically admitted real score pairs, including all heads, before
    /// per-key -Inf bias exclusion. NaN propagation may terminate a row.
    pub admitted_score_pairs: usize,
    /// Actual evaluated dot products, excluding masked keys and sink logits.
    pub evaluated_score_pairs: usize,
    /// Conservative preflight arithmetic work bound.
    pub work_bound: usize,
}

fn fail(msg: &str) -> Error {
    Error::InvalidArgument(msg.into())
}
fn add_checked(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn offsets(offsets: &[usize], total: usize) -> Result<()> {
    if offsets.is_empty()
        || offsets[0] != 0
        || offsets.last() != Some(&total)
        || offsets.windows(2).any(|w| w[0] > w[1])
    {
        return Err(fail(
            "packed offsets must be nondecreasing from zero to token count",
        ));
    }
    Ok(())
}
fn position_limit(start: u64, n: usize) -> Result<()> {
    if n > 0 {
        start
            .checked_add(u64::try_from(n - 1).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)?;
    }
    Ok(())
}
fn positions(o: RaggedAttentionOptions<'_>, seg: usize) -> RaggedPositions {
    o.positions.map_or(RaggedPositions::default(), |p| p[seg])
}
fn local_range(
    o: RaggedAttentionOptions<'_>,
    p: RaggedPositions,
    i: usize,
    n: usize,
) -> Range<usize> {
    let q = p.query_start as u128 + i as u128;
    let k = p.key_start as u128;
    let clip = |x: u128| x.saturating_sub(k).min(n as u128) as usize;
    let lo = o
        .window
        .map_or(0, |(l, _)| clip(q.saturating_sub(l as u128)));
    let upper = o.window.map_or(n, |(_, r)| clip(q + r as u128 + 1));
    let hi = if o.causal {
        upper.min(clip(q + 1))
    } else {
        upper
    };
    lo.min(hi)..hi
}

/// Visits only admitted local ranges; CSR block metadata is never expanded.
fn visit_ranges(
    o: RaggedAttentionOptions<'_>,
    row: usize,
    local: Range<usize>,
    n: usize,
    mut f: impl FnMut(Range<usize>),
) {
    if local.is_empty() {
        return;
    }
    match o.blocks {
        None => f(local),
        Some(b) => {
            for &id in &b.key_blocks[b.row_offsets[row]..b.row_offsets[row + 1]] {
                // Validation ensures id < ceil(n / block_size). Avoid overflow
                // in the final block's exclusive end.
                let start = id * b.block_size;
                let end = start.saturating_add(b.block_size).min(n);
                let a = start.max(local.start);
                let z = end.min(local.end);
                if a < z {
                    f(a..z);
                }
            }
        }
    }
}

struct Layout {
    tq: usize,
    hq: usize,
    hk: usize,
    d: usize,
    dv: usize,
    pairs: usize,
    work: usize,
}
fn validate(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    qo: &[usize],
    ko: &[usize],
    o: RaggedAttentionOptions<'_>,
) -> Result<Layout> {
    let [tq, hq, d] = q
        .shape()
        .try_into()
        .map_err(|_| fail("Q must be [Tq,Hq,D]"))?;
    let [tk, hk, kd] = k
        .shape()
        .try_into()
        .map_err(|_| fail("K must be [Tk,Hkv,D]"))?;
    let [tv, hv, dv] = v
        .shape()
        .try_into()
        .map_err(|_| fail("V must be [Tk,Hkv,Dv]"))?;
    if d == 0
        || dv == 0
        || hq == 0
        || hk == 0
        || !hq.is_multiple_of(hk)
        || kd != d
        || tk != tv
        || hk != hv
    {
        return Err(fail("incompatible packed attention geometry"));
    }
    if add_checked(add_checked(q.numel(), k.numel())?, v.numel())? > o.limits.max_input_elements {
        return Err(fail("packed attention input limit"));
    }
    if checked_numel(&[tq, hq, dv])? > o.limits.max_output_elements {
        return Err(fail("packed attention output limit"));
    }
    let mut metadata = add_checked(qo.len(), ko.len())?;
    for x in [
        o.positions.map_or(0, |p| p.len()),
        o.blocks.map_or(0, |b| b.row_offsets.len()),
        o.blocks.map_or(0, |b| b.key_blocks.len()),
        o.scores.key_bias.map_or(0, |b| b.len()),
        o.scores.alibi_slopes.map_or(0, |b| b.len()),
        o.scores.sinks.map_or(0, |b| b.len()),
    ] {
        metadata = add_checked(metadata, x)?;
    }
    if metadata > o.limits.max_metadata_elements {
        return Err(fail("packed attention metadata limit"));
    }
    offsets(qo, tq)?;
    offsets(ko, tk)?;
    if qo.len() != ko.len() || o.positions.is_some_and(|p| p.len() != qo.len() - 1) {
        return Err(fail("segment count mismatch"));
    }
    if o.scale.is_some_and(|x| !x.is_finite() || x < 0.)
        || o.scores.softcap.is_some_and(|x| !x.is_finite() || x <= 0.)
        || o.scores
            .alibi_slopes
            .is_some_and(|s| s.len() != hq || s.iter().any(|x| !x.is_finite() || *x < 0.))
        || o.scores
            .sinks
            .is_some_and(|s| s.len() != hq || s.iter().any(|x| !x.is_finite()))
        || o.scores
            .key_bias
            .is_some_and(|s| s.len() != tk || s.iter().any(|x| x.is_nan() || *x == f64::INFINITY))
    {
        return Err(fail("invalid packed attention score policy"));
    }
    if let Some(b) = o.blocks {
        if b.block_size == 0 || b.row_offsets.len() != add_checked(tq, 1)? {
            return Err(fail("invalid CSR mask geometry"));
        }
        offsets(b.row_offsets, b.key_blocks.len())?;
    }
    let mut pairs = 0usize;
    for seg in 0..qo.len() - 1 {
        let p = positions(o, seg);
        let m = qo[seg + 1] - qo[seg];
        let n = ko[seg + 1] - ko[seg];
        position_limit(p.query_start, m)?;
        position_limit(p.key_start, n)?;
        for i in 0..m {
            let row = qo[seg] + i;
            if let Some(b) = o.blocks {
                let ids = &b.key_blocks[b.row_offsets[row]..b.row_offsets[row + 1]];
                if ids.iter().any(|id| *id >= n.div_ceil(b.block_size))
                    || ids.windows(2).any(|w| w[0] >= w[1])
                {
                    return Err(fail(
                        "CSR key blocks must be sorted unique segment-local indices",
                    ));
                }
            }
            // This sum cannot exceed the local segment length.
            let mut count = 0;
            visit_ranges(o, row, local_range(o, p, i, n), n, |r| count += r.len());
            pairs = add_checked(pairs, count)?;
        }
    }
    pairs = checked_product(pairs, hq)?;
    let work = checked_product(pairs, add_checked(d, dv)?)?;
    if work > o.limits.max_work {
        return Err(fail("packed attention work limit"));
    }
    Ok(Layout {
        tq,
        hq,
        hk,
        d,
        dv,
        pairs,
        work,
    })
}

fn native_scalar<T: Float>(x: f64) -> Result<T> {
    let y = T::from_f64(x);
    if x.is_finite() && (y == T::INF || y == T::NEG_INF || (x != 0. && y == T::ZERO)) {
        return Err(fail("score parameter outside promoted dtype range"));
    }
    Ok(y)
}
/// Validated promoted score parameters shared by forward and backward.
struct ScoreParams<T> {
    scale: T,
    cap: Option<T>,
}
impl<T: Float> ScoreParams<T> {
    fn new(o: RaggedAttentionOptions<'_>, d: usize) -> Result<Self> {
        let scale = native_scalar::<T>(o.scale.unwrap_or_else(|| 1. / (d as f64).sqrt()))?;
        let cap = o.scores.softcap.map(native_scalar::<T>).transpose()?;
        for s in [o.scores.key_bias, o.scores.alibi_slopes, o.scores.sinks]
            .into_iter()
            .flatten()
        {
            for &x in s {
                native_scalar::<T>(x)?;
            }
        }
        Ok(Self { scale, cap })
    }
    #[allow(clippy::too_many_arguments)]
    fn raw(
        &self,
        dot: T,
        o: RaggedAttentionOptions<'_>,
        p: RaggedPositions,
        i: usize,
        j: usize,
        h: usize,
        kr: usize,
    ) -> T {
        let bias = o.scores.key_bias.map_or(T::ZERO, |s| T::from_f64(s[kr]));
        let mut score = dot * self.scale + bias;
        if let Some(slopes) = o.scores.alibi_slopes {
            let distance =
                (p.query_start as u128 + i as u128).abs_diff(p.key_start as u128 + j as u128);
            score = score - T::from_f64(slopes[h]) * T::from_f64(distance as f64);
        }
        score
    }
    fn transform(&self, score: T) -> (T, T) {
        match self.cap {
            Some(c) if score != T::NEG_INF => {
                let t = (score / c).tanh();
                (c * t, T::ONE - t * t)
            }
            _ => (score, T::ONE),
        }
    }
}
fn dot<T: Float>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::ZERO, |s, (&x, &y)| s + x * y)
}
fn finite<T: Float>(x: T) -> bool {
    !x.is_nan() && x != T::INF && x != T::NEG_INF
}
fn bias_excluded(o: RaggedAttentionOptions<'_>, kr: usize) -> bool {
    o.scores
        .key_bias
        .is_some_and(|b| b[kr] == f64::NEG_INFINITY)
}

fn blend<T: Float>(out: &mut [T], val: &[T], a: T, b: T) {
    if a == T::ZERO {
        out.copy_from_slice(val);
    } else if b != T::ZERO {
        for (x, y) in out.iter_mut().zip(val) {
            *x = a * *x + b * *y;
        }
    }
}
fn run<T: Float>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    qo: &[usize],
    ko: &[usize],
    o: RaggedAttentionOptions<'_>,
    l: Layout,
) -> Result<RaggedAttentionResult> {
    let params = ScoreParams::<T>::new(o, l.d)?;
    let q = T::matmul_read(q)?;
    let k = T::matmul_read(k)?;
    let v = T::matmul_read(v)?;
    let shape = [l.tq, l.hq, l.dv];
    let mut out = initialized(checked_numel(&shape)?, T::ZERO)?;
    let mut evaluated = 0;
    for seg in 0..qo.len() - 1 {
        let p = positions(o, seg);
        let n = ko[seg + 1] - ko[seg];
        for i in 0..qo[seg + 1] - qo[seg] {
            let row = qo[seg] + i;
            let range = local_range(o, p, i, n);
            for h in 0..l.hq {
                let kh = h / (l.hq / l.hk);
                let dest = &mut out[(row * l.hq + h) * l.dv..(row * l.hq + h + 1) * l.dv];
                let mut max = o.scores.sinks.map_or(T::NEG_INF, |s| T::from_f64(s[h]));
                let mut mass = if o.scores.sinks.is_some() {
                    T::ONE
                } else {
                    T::ZERO
                };
                let mut infs = 0usize;
                let mut computed = 0usize;
                let mut nan = false;
                visit_ranges(o, row, range.clone(), n, |r| {
                    for j in r {
                        if nan {
                            return;
                        }
                        let kr = ko[seg] + j;
                        let qi = (row * l.hq + h) * l.d;
                        let ki = (kr * l.hk + kh) * l.d;
                        if bias_excluded(o, kr) {
                            continue;
                        }
                        let product = dot(&q[qi..qi + l.d], &k[ki..ki + l.d]);
                        evaluated += 1;
                        computed += 1;
                        let (score, _) = params.transform(params.raw(product, o, p, i, j, h, kr));
                        if score.is_nan() {
                            nan = true;
                            return;
                        }
                        if score == T::NEG_INF {
                            continue;
                        }
                        let vi = (kr * l.hk + kh) * l.dv;
                        let val = &v[vi..vi + l.dv];
                        if score == T::INF {
                            infs += 1;
                            let b = T::ONE / T::from_usize(infs);
                            blend(dest, val, T::ONE - b, b);
                            continue;
                        }
                        if infs > 0 {
                            continue;
                        }
                        if mass == T::ZERO {
                            dest.copy_from_slice(val);
                            max = score;
                            mass = T::ONE;
                            continue;
                        }
                        let nm = max_value(max, score);
                        let a = mass * (max - nm).exp();
                        let b = (score - nm).exp();
                        let m = a + b;
                        blend(dest, val, a / m, b / m);
                        max = nm;
                        mass = m;
                    }
                });
                if nan || (computed > 0 && mass == T::ZERO && infs == 0) {
                    dest.fill(T::NAN);
                }
            }
        }
    }
    Ok(RaggedAttentionResult {
        output: T::tensor(out, &shape)?,
        admitted_score_pairs: l.pairs,
        evaluated_score_pairs: evaluated,
        work_bound: l.work,
    })
}

/// Real streaming packed attention. Q/K/V token-major rank-three tensors,
/// offsets isolate each segment; GQA maps contiguous query-head groups to
/// shared KV heads. No dense score or mask materialization. Masked values do
/// not participate. All-masked rows return zero; NaN scores propagate.
pub fn ragged_scaled_dot_product_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    query_offsets: &[usize],
    key_offsets: &[usize],
    options: RaggedAttentionOptions<'_>,
) -> Result<RaggedAttentionResult> {
    let l = validate(q, k, v, query_offsets, key_offsets, options)?;
    match promoted(q, k).promote(v.dtype()) {
        DType::F32 => run::<f32>(q, k, v, query_offsets, key_offsets, options, l),
        DType::F64 => run::<f64>(q, k, v, query_offsets, key_offsets, options, l),
    }
}

/// First-order gradients for packed Q/K/V, in the forward's promoted dtype.
/// Shapes match the original logical input shapes. K/V gradients accumulate
/// contributions across all query heads sharing the KV head. Score-policy
/// parameters (including sink logits and key bias) are constants.
#[derive(Debug)]
pub struct RaggedAttentionGradients {
    pub query: Tensor,
    pub key: Tensor,
    pub value: Tensor,
    pub admitted_score_pairs: usize,
    /// Actual recomputed dot products, twice per active real score pair.
    pub evaluated_score_pairs: usize,
    pub work_bound: usize,
}
/// Recompute streaming attention in two passes per query head: online stable
/// normalization and output, then recompute each score and accumulate
/// gradients. No dense probabilities, scores or mask allocation. A single
/// Dv-sized reusable row scratch buffer plus input-shaped gradients.
/// Upstream dtype must match forward promoted dtype. Active nonfinite input,
/// score, upstream or gradient arithmetic rejects; excluded lanes are not
/// consumed, including -Inf bias exclusions. On rows with no real keys
/// gradients are zero. Uses the same mask, positions, softcap, bias and sink
/// semantics as forward. No score-policy parameter gradients.
pub fn ragged_scaled_dot_product_attention_backward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    upstream: &Tensor,
    query_offsets: &[usize],
    key_offsets: &[usize],
    options: RaggedAttentionOptions<'_>,
) -> Result<RaggedAttentionGradients> {
    let l = validate(q, k, v, query_offsets, key_offsets, options)?;
    let dtype = promoted(q, k).promote(v.dtype());
    if upstream.shape() != [l.tq, l.hq, l.dv] || upstream.dtype() != dtype {
        return Err(fail(
            "packed attention upstream shape/dtype differs from forward output",
        ));
    }
    let grad_count = add_checked(add_checked(q.numel(), k.numel())?, v.numel())?;
    if add_checked(grad_count, upstream.numel())? > options.limits.max_input_elements
        || add_checked(grad_count, l.dv)? > options.limits.max_output_elements
    {
        return Err(fail(
            "packed attention backward input or gradient/scratch limit",
        ));
    }
    // Covers two score recomputations and forward output, dV, dQ, dK and
    // upstream-output reduction. Extra row work counted independently.
    let work = add_checked(checked_product(l.work, 5)?, upstream.numel())?;
    if work > options.limits.max_work {
        return Err(fail("packed attention backward work limit"));
    }
    match dtype {
        DType::F32 => backward::<f32>(
            q,
            k,
            v,
            upstream,
            query_offsets,
            key_offsets,
            options,
            l,
            work,
        ),
        DType::F64 => backward::<f64>(
            q,
            k,
            v,
            upstream,
            query_offsets,
            key_offsets,
            options,
            l,
            work,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn backward<T: Float>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    up: &Tensor,
    qo: &[usize],
    ko: &[usize],
    o: RaggedAttentionOptions<'_>,
    l: Layout,
    work: usize,
) -> Result<RaggedAttentionGradients> {
    let params = ScoreParams::<T>::new(o, l.d)?;
    let qs = q.shape();
    let ks = k.shape();
    let vs = v.shape();
    let q = T::matmul_read(q)?;
    let k = T::matmul_read(k)?;
    let v = T::matmul_read(v)?;
    let up = T::matmul_read(up)?;
    if up.iter().any(|x| !finite(*x)) {
        return Err(fail("nonfinite packed attention upstream"));
    }
    let mut gq = initialized(q.len(), T::ZERO)?;
    let mut gk = initialized(k.len(), T::ZERO)?;
    let mut gv = initialized(v.len(), T::ZERO)?;
    let mut output = initialized(l.dv, T::ZERO)?;
    let mut evaluated = 0usize;
    for seg in 0..qo.len() - 1 {
        let p = positions(o, seg);
        let n = ko[seg + 1] - ko[seg];
        for i in 0..qo[seg + 1] - qo[seg] {
            let row = qo[seg] + i;
            let range = local_range(o, p, i, n);
            for h in 0..l.hq {
                output.fill(T::ZERO);
                let kh = h / (l.hq / l.hk);
                let qi = (row * l.hq + h) * l.d;
                let ui = (row * l.hq + h) * l.dv;
                let u = &up[ui..ui + l.dv];
                let mut max = o.scores.sinks.map_or(T::NEG_INF, |s| T::from_f64(s[h]));
                let mut mass = if o.scores.sinks.is_some() {
                    T::ONE
                } else {
                    T::ZERO
                };
                let mut invalid = false;
                let mut active = 0usize;
                visit_ranges(o, row, range.clone(), n, |r| {
                    for j in r {
                        if invalid {
                            return;
                        }
                        let kr = ko[seg] + j;
                        if bias_excluded(o, kr) {
                            continue;
                        }
                        let ki = (kr * l.hk + kh) * l.d;
                        let vi = (kr * l.hk + kh) * l.dv;
                        let val = &v[vi..vi + l.dv];
                        let raw =
                            params.raw(dot(&q[qi..qi + l.d], &k[ki..ki + l.d]), o, p, i, j, h, kr);
                        let (score, _) = params.transform(raw);
                        if !finite(raw) || !finite(score) || val.iter().any(|x| !finite(*x)) {
                            invalid = true;
                            return;
                        }
                        active += 1;
                        evaluated += 1;
                        if mass == T::ZERO {
                            output.copy_from_slice(val);
                            max = score;
                            mass = T::ONE;
                            continue;
                        }
                        let nm = max_value(max, score);
                        let a = mass * (max - nm).exp();
                        let b = (score - nm).exp();
                        let m = a + b;
                        blend(&mut output, val, a / m, b / m);
                        max = nm;
                        mass = m;
                    }
                });
                if invalid || output.iter().any(|x| !finite(*x)) || !finite(mass) {
                    return Err(fail(
                        "nonfinite packed attention backward forward recomputation",
                    ));
                }
                if active == 0 {
                    continue;
                }
                let upstream_output = dot(u, &output);
                if !finite(upstream_output) {
                    return Err(fail("nonfinite packed attention backward row reduction"));
                }
                visit_ranges(o, row, range.clone(), n, |r| {
                    for j in r {
                        if invalid {
                            return;
                        }
                        let kr = ko[seg] + j;
                        if bias_excluded(o, kr) {
                            continue;
                        }
                        let ki = (kr * l.hk + kh) * l.d;
                        let vi = (kr * l.hk + kh) * l.dv;
                        let raw =
                            params.raw(dot(&q[qi..qi + l.d], &k[ki..ki + l.d]), o, p, i, j, h, kr);
                        let (score, deriv) = params.transform(raw);
                        evaluated += 1;
                        let prob = (score - max).exp() / mass;
                        if prob == T::ZERO {
                            continue;
                        }
                        let dlogit = prob
                            * (dot(u, &v[vi..vi + l.dv]) - upstream_output)
                            * deriv
                            * params.scale;
                        if !finite(dlogit) {
                            invalid = true;
                            return;
                        }
                        for d in 0..l.d {
                            gq[qi + d] = gq[qi + d] + dlogit * k[ki + d];
                            gk[ki + d] = gk[ki + d] + dlogit * q[qi + d];
                        }
                        for d in 0..l.dv {
                            gv[vi + d] = gv[vi + d] + prob * u[d];
                        }
                    }
                });
                if invalid {
                    return Err(fail("nonfinite packed attention backward score gradient"));
                }
            }
        }
    }
    if gq.iter().chain(&gk).chain(&gv).any(|x| !finite(*x)) {
        return Err(fail("nonfinite packed attention accumulated gradients"));
    }
    Ok(RaggedAttentionGradients {
        query: T::tensor(gq, qs)?,
        key: T::tensor(gk, ks)?,
        value: T::tensor(gv, vs)?,
        admitted_score_pairs: l.pairs,
        evaluated_score_pairs: evaluated,
        work_bound: work,
    })
}
