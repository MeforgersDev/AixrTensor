//! Streaming scaled-dot-product attention with recomputed row probabilities.
//! The differentiable contract admits finite arithmetic only; excluded keys
//! and fully masked rows are not evaluated and contribute exact zero.
use super::*;

#[derive(Clone, Copy, Debug)]
pub struct StreamingAttentionLimits {
    /// Upper limit on the number of scalar arithmetic terms (conservative).
    pub max_work: u128,
    /// Upper bound on logical copied inputs, outputs and gradients, in bytes.
    pub max_payload_bytes: usize,
}
impl Default for StreamingAttentionLimits {
    fn default() -> Self {
        Self {
            max_work: 1_000_000_000,
            max_payload_bytes: 512 * 1024 * 1024,
        }
    }
}

/// Dropout on softmax probabilities (not on the normalized denominator).
/// A counter keyed by logical batch, query, key and seed reproduces the
/// same mask in forward and backward regardless of masked-key iteration.
#[derive(Clone, Copy, Debug)]
pub struct StreamingAttentionDropout {
    pub probability: f64,
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StreamingAttentionOptions<'a> {
    pub causal: bool,
    /// Query position zero corresponds to this absolute key position.
    pub causal_offset: usize,
    pub mask: Option<AttentionMask<'a>>,
    pub scale: Option<f64>,
    /// With rank-4 [batch,heads,seq,width], share each KV head across a
    /// contiguous group of Q heads; otherwise broadcast leading dimensions.
    pub grouped_query_heads: bool,
    pub dropout: Option<StreamingAttentionDropout>,
    pub limits: StreamingAttentionLimits,
}
#[derive(Debug)]
pub struct StreamingAttentionGradients {
    pub query: Tensor,
    pub key: Tensor,
    pub value: Tensor,
}

struct Geometry {
    batch: Vec<usize>,
    output: Vec<usize>,
    q: usize,
    k: usize,
    d: usize,
    v: usize,
    qs: Vec<usize>,
    ks: Vec<usize>,
    vs: Vec<usize>,
    ms: Option<Vec<usize>>,
    heads: Option<(usize, usize)>,
}

fn bad(s: &str) -> Error {
    Error::InvalidArgument(s.into())
}

impl Geometry {
    fn new(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        options: StreamingAttentionOptions<'_>,
    ) -> Result<Self> {
        let (a, b, c) = (q.shape(), k.shape(), v.shape());
        if a.len() < 2 || b.len() < 2 || c.len() < 2 {
            return Err(bad("streaming attention requires rank >= 2"));
        }
        let (nq, nk, depth, width) = (
            a[a.len() - 2],
            b[b.len() - 2],
            a[a.len() - 1],
            c[c.len() - 1],
        );
        if depth == 0 || width == 0 || b[b.len() - 1] != depth || c[c.len() - 2] != nk {
            return Err(bad("streaming attention geometry mismatch"));
        }
        let (batch, heads) = if options.grouped_query_heads {
            if a.len() != 4
                || b.len() != 4
                || c.len() != 4
                || a[0] != b[0]
                || a[0] != c[0]
                || b[1] == 0
                || b[1] != c[1]
                || a[1] == 0
                || a[1] % b[1] != 0
            {
                return Err(bad("invalid grouped attention geometry"));
            }
            (vec![a[0], a[1]], Some((a[1], b[1])))
        } else {
            (
                broadcast_shape(
                    &broadcast_shape(&a[..a.len() - 2], &b[..b.len() - 2])?,
                    &c[..c.len() - 2],
                )?,
                None,
            )
        };
        let qstr = broadcast_strides(&a[..a.len() - 2], &batch)?;
        let (kstr, vstr) = if heads.is_some() {
            (vec![], vec![])
        } else {
            (
                broadcast_strides(&b[..b.len() - 2], &batch)?,
                broadcast_strides(&c[..c.len() - 2], &batch)?,
            )
        };
        let mut output = batch.clone();
        output.extend([nq, width]);
        let ms = if let Some(mask) = options.mask {
            let mut score = batch.clone();
            score.extend([nq, nk]);
            if checked_numel(mask.shape)? != mask.values.len()
                || broadcast_shape(mask.shape, &score)? != score
            {
                return Err(bad("invalid streaming attention mask"));
            }
            Some(broadcast_strides(mask.shape, &score)?)
        } else {
            None
        };
        if options.causal && nq > 0 {
            options
                .causal_offset
                .checked_add(nq - 1)
                .ok_or_else(|| bad("causal position overflow"))?;
        }
        Ok(Self {
            batch,
            output,
            q: nq,
            k: nk,
            d: depth,
            v: width,
            qs: qstr,
            ks: kstr,
            vs: vstr,
            ms,
            heads,
        })
    }
    fn offsets(&self, b: usize) -> (usize, usize, usize) {
        let q = strided_offset(b, &self.batch, &self.qs);
        if let Some((qh, kh)) = self.heads {
            let kv = (b / qh) * kh + (b % qh) / (qh / kh);
            (q, kv, kv)
        } else {
            (
                q,
                strided_offset(b, &self.batch, &self.ks),
                strided_offset(b, &self.batch, &self.vs),
            )
        }
    }
    fn allowed(&self, b: usize, i: usize, j: usize, o: StreamingAttentionOptions<'_>) -> bool {
        if o.causal && j > o.causal_offset + i {
            return false;
        }
        if let (Some(mask), Some(ms)) = (o.mask, self.ms.as_ref()) {
            let r = self.batch.len();
            let base = strided_offset(b, &self.batch, &ms[..r]);
            return mask.values[base + i * ms[r] + j * ms[r + 1]];
        }
        true
    }
}

fn finite<T: Float>(x: T) -> Result<T> {
    if x.is_nan() || x == T::INF || x == T::NEG_INF {
        Err(bad("nonfinite streaming attention arithmetic"))
    } else {
        Ok(x)
    }
}

fn random01(seed: u64, b: usize, i: usize, j: usize) -> f64 {
    fn mix(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    let x = mix(mix(mix(seed ^ (b as u64)) ^ (i as u64)) ^ (j as u64));
    ((x >> 11) as f64) * (1.0 / 9007199254740992.0)
}
fn dropout<T: Float>(o: StreamingAttentionOptions<'_>, b: usize, i: usize, j: usize) -> T {
    if let Some(d) = o.dropout {
        if random01(d.seed, b, i, j) < d.probability {
            return T::ZERO;
        }
        return T::from_f64(1.0 / (1.0 - d.probability));
    }
    T::ONE
}
fn dot<T: Float>(q: &[T], k: &[T], scale: T) -> Result<T> {
    let mut s = T::ZERO;
    for (&a, &b) in q.iter().zip(k) {
        s = s + finite(a)? * finite(b)?;
    }
    finite(s * scale)
}

struct RunResult {
    output: Tensor,
    gradient: Option<StreamingAttentionGradients>,
}

fn run<T: Float>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    upstream: Option<&Tensor>,
    o: StreamingAttentionOptions<'_>,
    g: &Geometry,
) -> Result<RunResult> {
    let scale_f64 = o.scale.unwrap_or_else(|| 1.0 / (g.d as f64).sqrt());
    let scale = finite(T::from_f64(scale_f64))?;
    if !scale_f64.is_finite() || scale_f64 < 0.0 || (scale_f64 > 0.0 && scale == T::ZERO) {
        return Err(bad("invalid attention scale"));
    }
    if let Some(d) = o.dropout {
        if !d.probability.is_finite() || !(0.0..1.0).contains(&d.probability) {
            return Err(bad("invalid dropout probability"));
        }
        finite(T::from_f64(1.0 / (1.0 - d.probability)))?;
    }
    let batches = checked_numel(&g.batch)?;
    let output_count = checked_numel(&g.output)?;
    if upstream.is_some_and(|u| u.shape() != g.output) {
        return Err(bad("attention upstream shape mismatch"));
    }
    let counts = [q.numel(), k.numel(), v.numel(), output_count];
    let payload = counts
        .into_iter()
        .try_fold(0usize, |a, b| a.checked_add(b))
        .and_then(|n| n.checked_mul(if upstream.is_some() { 2 } else { 1 }))
        .and_then(|n| n.checked_mul(std::mem::size_of::<T>()))
        .ok_or_else(|| bad("attention payload overflow"))?;
    if payload > o.limits.max_payload_bytes {
        return Err(bad("attention payload budget exceeded"));
    }
    let work = (batches as u128)
        .checked_mul(g.q as u128)
        .and_then(|n| n.checked_mul(g.k as u128))
        .and_then(|n| n.checked_mul(16 * (g.d as u128 + g.v as u128 + 1)))
        .ok_or_else(|| bad("attention work overflow"))?;
    if work > o.limits.max_work {
        return Err(bad("attention work budget exceeded"));
    }
    let (qv, kv, vv) = (T::read(q)?, T::read(k)?, T::read(v)?);
    let uv = upstream.map(T::read).transpose()?;
    let mut out = initialized(output_count, T::ZERO)?;
    let mut gradients = if upstream.is_some() {
        Some((
            initialized(q.numel(), T::ZERO)?,
            initialized(k.numel(), T::ZERO)?,
            initialized(v.numel(), T::ZERO)?,
        ))
    } else {
        None
    };
    for b in 0..batches {
        let (qb, kb, vb) = g.offsets(b);
        for i in 0..g.q {
            let qi = (qb * g.q + i) * g.d;
            let oi = (b * g.q + i) * g.v;
            let qr = &qv[qi..qi + g.d];
            let mut max = T::NEG_INF;
            let mut mass = T::ZERO;
            for j in 0..g.k {
                if !g.allowed(b, i, j, o) {
                    continue;
                }
                let ki = (kb * g.k + j) * g.d;
                let s = dot(qr, &kv[ki..ki + g.d], scale)?;
                if mass == T::ZERO {
                    max = s;
                    mass = T::ONE;
                } else {
                    let nm = max_value(max, s);
                    mass = finite(mass * (max - nm).exp() + (s - nm).exp())?;
                    max = nm;
                }
            }
            if mass == T::ZERO {
                continue;
            }
            let mut mean = T::ZERO;
            for j in 0..g.k {
                if !g.allowed(b, i, j, o) {
                    continue;
                }
                let ki = (kb * g.k + j) * g.d;
                let vi = (vb * g.k + j) * g.v;
                let p = (dot(qr, &kv[ki..ki + g.d], scale)? - max).exp() / mass;
                let w = finite(p * dropout::<T>(o, b, i, j))?;
                if w == T::ZERO {
                    continue;
                }
                for d in 0..g.v {
                    out[oi + d] = finite(out[oi + d] + w * finite(vv[vi + d])?)?;
                    if let (Some(u), Some((_, _, dv))) = (&uv, &mut gradients) {
                        dv[vi + d] = finite(dv[vi + d] + w * finite(u[oi + d])?)?;
                        mean = finite(mean + w * finite(u[oi + d])? * vv[vi + d])?;
                    }
                }
            }
            if let (Some(u), Some((dq, dk, _))) = (&uv, &mut gradients) {
                for j in 0..g.k {
                    if !g.allowed(b, i, j, o) {
                        continue;
                    }
                    let ki = (kb * g.k + j) * g.d;
                    let vi = (vb * g.k + j) * g.v;
                    let p = (dot(qr, &kv[ki..ki + g.d], scale)? - max).exp() / mass;
                    if p == T::ZERO {
                        continue;
                    }
                    let keep = dropout::<T>(o, b, i, j);
                    let mut dp = T::ZERO;
                    if keep != T::ZERO {
                        for d in 0..g.v {
                            dp = finite(dp + finite(u[oi + d])? * finite(vv[vi + d])?)?;
                        }
                        dp = finite(dp * keep)?;
                    }
                    let ds = finite(scale * p * (dp - mean))?;
                    for d in 0..g.d {
                        dq[qi + d] = finite(dq[qi + d] + ds * kv[ki + d])?;
                        dk[ki + d] = finite(dk[ki + d] + ds * qr[d])?;
                    }
                }
            }
        }
    }
    let gradient = gradients
        .map(|(dq, dk, dv)| -> Result<_> {
            Ok(StreamingAttentionGradients {
                query: T::tensor(dq, q.shape())?,
                key: T::tensor(dk, k.shape())?,
                value: T::tensor(dv, v.shape())?,
            })
        })
        .transpose()?;
    Ok(RunResult {
        output: T::tensor(out, &g.output)?,
        gradient,
    })
}

fn dispatch(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    u: Option<&Tensor>,
    o: StreamingAttentionOptions<'_>,
) -> Result<RunResult> {
    let g = Geometry::new(q, k, v, o)?;
    let dtype = promoted(q, k).promote(v.dtype());
    if u.is_some_and(|u| u.dtype() != dtype) {
        return Err(bad(
            "attention upstream dtype must equal promoted forward dtype",
        ));
    }
    match dtype {
        DType::F32 => run::<f32>(q, k, v, u, o, &g),
        DType::F64 => run::<f64>(q, k, v, u, o, &g),
    }
}

/// Differentiable finite-profile streaming attention. Row-normalization is
/// recomputed and no Q×K scores/probabilities are allocated. Mixed floating
/// inputs promote to F64. Fully masked rows produce exact zero.
pub fn streaming_attention_forward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    o: StreamingAttentionOptions<'_>,
) -> Result<Tensor> {
    Ok(dispatch(q, k, v, None, o)?.output)
}

/// Recomputes the row softmax and its vector-Jacobian product. Gradients
/// have the respective original input shapes, with shared-head/broadcast
/// contributions summed. All gradients use the promoted forward dtype.
pub fn streaming_attention_backward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    upstream: &Tensor,
    o: StreamingAttentionOptions<'_>,
) -> Result<StreamingAttentionGradients> {
    dispatch(q, k, v, Some(upstream), o)?
        .gradient
        .ok_or_else(|| bad("gradient not produced"))
}

/// Direction vectors have the original logical input shapes and promoted
/// forward dtype. Shared/broadcast heads are represented exactly once.
#[derive(Clone, Copy, Debug)]
pub struct StreamingAttentionTangents<'a> {
    pub query: &'a Tensor,
    pub key: &'a Tensor,
    pub value: &'a Tensor,
}

enum HigherOutput {
    Tangent(Tensor),
    GradientTangent(StreamingAttentionGradients),
}

fn directional_score<T: Float>(q: &[T], k: &[T], tq: &[T], tk: &[T], scale: T) -> Result<T> {
    finite(dot(tq, k, scale)? + dot(q, tk, scale)?)
}

#[allow(clippy::too_many_arguments)]
fn higher<T: Float>(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    t: StreamingAttentionTangents<'_>,
    upstream: Option<&Tensor>,
    upstream_tangent: Option<&Tensor>,
    o: StreamingAttentionOptions<'_>,
    g: &Geometry,
) -> Result<HigherOutput> {
    let scale_f64 = o.scale.unwrap_or_else(|| 1.0 / (g.d as f64).sqrt());
    let scale = finite(T::from_f64(scale_f64))?;
    if !scale_f64.is_finite() || scale_f64 < 0.0 || (scale_f64 > 0.0 && scale == T::ZERO) {
        return Err(bad("invalid attention scale"));
    }
    if let Some(d) = o.dropout {
        if !d.probability.is_finite() || !(0.0..1.0).contains(&d.probability) {
            return Err(bad("invalid dropout probability"));
        }
        finite(T::from_f64(1.0 / (1.0 - d.probability)))?;
    }
    let batches = checked_numel(&g.batch)?;
    let output_count = checked_numel(&g.output)?;
    let input_count = [q.numel(), k.numel(), v.numel()]
        .into_iter()
        .try_fold(0usize, |a, b| a.checked_add(b))
        .ok_or_else(|| bad("attention payload overflow"))?;
    let payload = if upstream.is_some() {
        input_count.checked_mul(3).and_then(|n| {
            output_count
                .checked_mul(if upstream_tangent.is_some() { 2 } else { 1 })
                .and_then(|m| n.checked_add(m))
        })
    } else {
        input_count
            .checked_mul(2)
            .and_then(|n| n.checked_add(output_count))
    }
    .and_then(|n| n.checked_mul(std::mem::size_of::<T>()))
    .ok_or_else(|| bad("attention payload overflow"))?;
    if payload > o.limits.max_payload_bytes {
        return Err(bad("attention payload budget exceeded"));
    }
    let work = (batches as u128)
        .checked_mul(g.q as u128)
        .and_then(|n| n.checked_mul(g.k as u128))
        .and_then(|n| n.checked_mul(64 * (g.d as u128 + g.v as u128 + 1)))
        .ok_or_else(|| bad("attention work overflow"))?;
    if work > o.limits.max_work {
        return Err(bad("attention work budget exceeded"));
    }
    let (qv, kv, vv) = (T::read(q)?, T::read(k)?, T::read(v)?);
    let (tq, tk, tv) = (T::read(t.query)?, T::read(t.key)?, T::read(t.value)?);
    let uv = upstream.map(T::read).transpose()?;
    let tu = upstream_tangent.map(T::read).transpose()?;
    let mut out = if uv.is_none() {
        initialized(output_count, T::ZERO)?
    } else {
        Vec::new()
    };
    let mut grads = if uv.is_some() {
        Some((
            initialized(q.numel(), T::ZERO)?,
            initialized(k.numel(), T::ZERO)?,
            initialized(v.numel(), T::ZERO)?,
        ))
    } else {
        None
    };
    for b in 0..batches {
        let (qb, kb, vb) = g.offsets(b);
        for i in 0..g.q {
            let qi = (qb * g.q + i) * g.d;
            let oi = (b * g.q + i) * g.v;
            let qr = &qv[qi..qi + g.d];
            let tqr = &tq[qi..qi + g.d];
            // Row max and normalizer, exactly as ordinary streaming forward.
            let mut max = T::NEG_INF;
            let mut mass = T::ZERO;
            for j in 0..g.k {
                if !g.allowed(b, i, j, o) {
                    continue;
                }
                let ki = (kb * g.k + j) * g.d;
                let s = dot(qr, &kv[ki..ki + g.d], scale)?;
                if mass == T::ZERO {
                    max = s;
                    mass = T::ONE;
                } else {
                    let nm = max_value(max, s);
                    mass = finite(mass * (max - nm).exp() + (s - nm).exp())?;
                    max = nm;
                }
            }
            if mass == T::ZERO {
                continue;
            }
            let mut mean_s = T::ZERO;
            let mut mean_a = T::ZERO;
            let mut mean_sa = T::ZERO;
            let mut mean_da = T::ZERO;
            // E[dot(s)] and, for VJP directional derivative, E[a],
            // E[dot(s) a], E[dot(a)], where a = dropout * upstream·V.
            for j in 0..g.k {
                if !g.allowed(b, i, j, o) {
                    continue;
                }
                let ki = (kb * g.k + j) * g.d;
                let vi = (vb * g.k + j) * g.v;
                let kr = &kv[ki..ki + g.d];
                let tkr = &tk[ki..ki + g.d];
                let p = (dot(qr, kr, scale)? - max).exp() / mass;
                if p == T::ZERO {
                    continue;
                }
                let ds = directional_score(qr, kr, tqr, tkr, scale)?;
                mean_s = finite(mean_s + p * ds)?;
                if let Some(u) = &uv {
                    let keep = dropout::<T>(o, b, i, j);
                    if keep == T::ZERO {
                        continue;
                    }
                    let ur = &u[oi..oi + g.v];
                    let vr = &vv[vi..vi + g.v];
                    let tvr = &tv[vi..vi + g.v];
                    let a = dot(ur, vr, keep)?;
                    let mut da = dot(ur, tvr, keep)?;
                    if let Some(tu) = &tu {
                        da = finite(da + dot(&tu[oi..oi + g.v], vr, keep)?)?;
                    }
                    mean_a = finite(mean_a + p * a)?;
                    mean_sa = finite(mean_sa + p * ds * a)?;
                    mean_da = finite(mean_da + p * da)?;
                }
            }
            let mean_a_dot = finite(mean_da + (mean_sa - mean_s * mean_a))?;
            // Recompute each probability and tangent; no per-token score
            // or attention matrix is retained between these passes.
            for j in 0..g.k {
                if !g.allowed(b, i, j, o) {
                    continue;
                }
                let ki = (kb * g.k + j) * g.d;
                let vi = (vb * g.k + j) * g.v;
                let kr = &kv[ki..ki + g.d];
                let tkr = &tk[ki..ki + g.d];
                let p = (dot(qr, kr, scale)? - max).exp() / mass;
                if p == T::ZERO {
                    continue;
                }
                let ds = directional_score(qr, kr, tqr, tkr, scale)?;
                let pd = finite(p * (ds - mean_s))?;
                let keep = dropout::<T>(o, b, i, j);
                if let (Some(u), Some((dq, dk, dv))) = (&uv, &mut grads) {
                    let ur = &u[oi..oi + g.v];
                    let mut a = T::ZERO;
                    let mut da = T::ZERO;
                    if keep != T::ZERO {
                        let vr = &vv[vi..vi + g.v];
                        a = dot(ur, vr, keep)?;
                        da = dot(ur, &tv[vi..vi + g.v], keep)?;
                        if let Some(tu) = &tu {
                            da = finite(da + dot(&tu[oi..oi + g.v], vr, keep)?)?;
                        }
                        for d in 0..g.v {
                            let ug = finite(ur[d])?;
                            let tug = if let Some(tu) = &tu {
                                finite(tu[oi + d])?
                            } else {
                                T::ZERO
                            };
                            dv[vi + d] = finite(dv[vi + d] + keep * (pd * ug + p * tug))?;
                        }
                    }
                    let score_grad = finite(scale * p * (a - mean_a))?;
                    let score_grad_dot =
                        finite(scale * (pd * (a - mean_a) + p * (da - mean_a_dot)))?;
                    for d in 0..g.d {
                        dq[qi + d] =
                            finite(dq[qi + d] + score_grad_dot * kr[d] + score_grad * tkr[d])?;
                        dk[ki + d] =
                            finite(dk[ki + d] + score_grad_dot * qr[d] + score_grad * tqr[d])?;
                    }
                } else if keep != T::ZERO {
                    for d in 0..g.v {
                        out[oi + d] = finite(
                            out[oi + d]
                                + keep * (pd * finite(vv[vi + d])? + p * finite(tv[vi + d])?),
                        )?;
                    }
                }
            }
        }
    }
    if let Some((dq, dk, dv)) = grads {
        Ok(HigherOutput::GradientTangent(StreamingAttentionGradients {
            query: T::tensor(dq, q.shape())?,
            key: T::tensor(dk, k.shape())?,
            value: T::tensor(dv, v.shape())?,
        }))
    } else {
        Ok(HigherOutput::Tangent(T::tensor(out, &g.output)?))
    }
}

fn directional_dispatch(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    t: StreamingAttentionTangents<'_>,
    upstream: Option<&Tensor>,
    upstream_tangent: Option<&Tensor>,
    o: StreamingAttentionOptions<'_>,
) -> Result<HigherOutput> {
    let g = Geometry::new(q, k, v, o)?;
    let dtype = promoted(q, k).promote(v.dtype());
    for (a, b) in [(t.query, q), (t.key, k), (t.value, v)] {
        if a.shape() != b.shape() || a.dtype() != dtype {
            return Err(bad("attention direction shape or promoted dtype mismatch"));
        }
    }
    for u in [upstream, upstream_tangent].into_iter().flatten() {
        if u.shape() != g.output || u.dtype() != dtype {
            return Err(bad(
                "attention upstream direction shape or promoted dtype mismatch",
            ));
        }
    }
    match dtype {
        DType::F32 => higher::<f32>(q, k, v, t, upstream, upstream_tangent, o, &g),
        DType::F64 => higher::<f64>(q, k, v, t, upstream, upstream_tangent, o, &g),
    }
}

/// Exact analytical JVP of the finite-profile streaming softmax operation.
/// Dropout is replayed with the same deterministic seed treated as fixed.
/// Returned dtype matches forward; causal/mask geometry is nondifferentiable.
pub fn streaming_attention_jvp(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    tangents: StreamingAttentionTangents<'_>,
    o: StreamingAttentionOptions<'_>,
) -> Result<Tensor> {
    match directional_dispatch(q, k, v, tangents, None, None, o)? {
        HigherOutput::Tangent(x) => Ok(x),
        HigherOutput::GradientTangent(_) => Err(bad("attention JVP not produced")),
    }
}

/// Analytic directional derivative of the streaming vector-Jacobian product.
/// If upstream_tangent is omitted, evaluates the Hessian-vector product of
/// the linear objective <upstream,attention(q,k,v)>; otherwise includes the
/// VJP of the upstream tangent. No finite differences or dense score state.
pub fn streaming_attention_vjp_jvp(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    upstream: &Tensor,
    tangents: StreamingAttentionTangents<'_>,
    upstream_tangent: Option<&Tensor>,
    o: StreamingAttentionOptions<'_>,
) -> Result<StreamingAttentionGradients> {
    match directional_dispatch(q, k, v, tangents, Some(upstream), upstream_tangent, o)? {
        HigherOutput::GradientTangent(x) => Ok(x),
        HigherOutput::Tangent(_) => Err(bad("attention VJP JVP not produced")),
    }
}
