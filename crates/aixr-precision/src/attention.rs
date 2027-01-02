// SPDX-License-Identifier: AGPL-3.0-only
//! Streaming compact attention. All compact words stay in their original
//! backing storage and are decoded only when an admitted lane is consumed.
use crate::{
    error::{add, mul, reserve},
    CompactTensor, MatmulOperand, PrecisionError, Result,
};
use aixr_core::{
    ops::{StreamingAttentionGradients, StreamingAttentionOptions},
    DType, Layout, Tensor,
};

fn bad(message: &str) -> PrecisionError {
    PrecisionError::InvalidArgument(message.into())
}
fn finite(x: f32) -> Result<f32> {
    if !x.is_finite() {
        Err(bad("nonfinite compact attention arithmetic"))
    } else {
        Ok(x)
    }
}
fn zeros(n: usize) -> Result<Vec<f32>> {
    let mut x = reserve(n)?;
    x.resize(n, 0.);
    Ok(x)
}
/// Borrow contiguous F32 storage, compact words, or logical strided F32
/// tensor. No materialization even for an input view.
enum Read<'a> {
    Compact(&'a CompactTensor),
    Dense(&'a [f32]),
    View(&'a Tensor),
}
impl<'a> Read<'a> {
    fn new(op: MatmulOperand<'a>) -> Result<Self> {
        Ok(match op {
            MatmulOperand::Compact(t) => Self::Compact(t),
            MatmulOperand::DenseF32(t) => {
                if t.dtype() != DType::F32 {
                    return Err(bad("compact attention dense operands must be F32"));
                }
                match t.as_f32_slice()? {
                    Some(s) => Self::Dense(s),
                    None => Self::View(t),
                }
            }
        })
    }
    #[inline]
    fn lane(&self, i: usize) -> Result<f32> {
        Ok(match self {
            Self::Compact(t) => t.format().decode_f32(t.bits()[i]),
            Self::Dense(s) => s[i],
            Self::View(t) => t.get_linear_f64(i)? as f32,
        })
    }
}
fn shape(op: MatmulOperand<'_>) -> Result<[usize; 4]> {
    let s = match op {
        MatmulOperand::Compact(t) => t.shape(),
        MatmulOperand::DenseF32(t) => t.shape(),
    };
    s.try_into()
        .map_err(|_| bad("compact attention requires rank-4 BHSD tensors"))
}
fn bytes(op: MatmulOperand<'_>) -> Result<usize> {
    match op {
        MatmulOperand::Compact(t) => Ok(t.payload_bytes()),
        MatmulOperand::DenseF32(t) => Ok(t.logical_bytes()?),
    }
}
fn broadcast(a: usize, b: usize) -> Result<usize> {
    if a == b || b == 1 {
        Ok(a)
    } else if a == 1 {
        Ok(b)
    } else {
        Err(bad("incompatible attention batch/head broadcast"))
    }
}
fn broadcast_index(i: usize, n: usize) -> usize {
    if n == 1 {
        0
    } else {
        i
    }
}
struct Geometry {
    qs: [usize; 4],
    ks: [usize; 4],
    vs: [usize; 4],
    out: [usize; 4],
    mask_strides: Option<[usize; 4]>,
    group: bool,
}
impl Geometry {
    fn new(
        q: MatmulOperand<'_>,
        k: MatmulOperand<'_>,
        v: MatmulOperand<'_>,
        o: StreamingAttentionOptions<'_>,
    ) -> Result<Self> {
        let qs = shape(q)?;
        let ks = shape(k)?;
        let vs = shape(v)?;
        if qs[3] == 0 || vs[3] == 0 || qs[3] != ks[3] || ks[2] != vs[2] {
            return Err(bad(
                "compact attention incompatible feature or sequence widths",
            ));
        }
        let (b, h) = if o.grouped_query_heads {
            if qs[0] != ks[0]
                || qs[0] != vs[0]
                || qs[1] == 0
                || ks[1] == 0
                || ks[1] != vs[1]
                || !qs[1].is_multiple_of(ks[1])
            {
                return Err(bad("invalid compact attention GQA geometry"));
            }
            (qs[0], qs[1])
        } else {
            (
                broadcast(broadcast(qs[0], ks[0])?, vs[0])?,
                broadcast(broadcast(qs[1], ks[1])?, vs[1])?,
            )
        };
        let out = [b, h, qs[2], vs[3]];
        Layout::checked_numel(&out)?;
        if o.causal && qs[2] > 0 {
            o.causal_offset
                .checked_add(qs[2] - 1)
                .ok_or(PrecisionError::Overflow("causal position"))?;
        }
        let mask_strides = if let Some(m) = o.mask {
            let target = [b, h, qs[2], ks[2]];
            if m.shape.len() > 4 || Layout::checked_numel(m.shape)? != m.values.len() {
                return Err(bad("invalid compact attention mask rank or length"));
            }
            let mut src = [1; 4];
            src[4 - m.shape.len()..].copy_from_slice(m.shape);
            let mut strides = [0; 4];
            let mut stride = 1;
            for i in (0..4).rev() {
                if src[i] != 1 && src[i] != target[i] {
                    return Err(bad("compact attention mask cannot broadcast"));
                }
                if src[i] != 1 {
                    strides[i] = stride;
                }
                stride = mul(stride, src[i], "mask stride")?;
            }
            Some(strides)
        } else {
            None
        };
        Ok(Self {
            qs,
            ks,
            vs,
            out,
            mask_strides,
            group: o.grouped_query_heads,
        })
    }
    fn allowed(
        &self,
        b: usize,
        h: usize,
        i: usize,
        j: usize,
        o: StreamingAttentionOptions<'_>,
    ) -> bool {
        if o.causal && j > o.causal_offset + i {
            return false;
        }
        if let (Some(m), Some(s)) = (o.mask, self.mask_strides) {
            return m.values[b * s[0] + h * s[1] + i * s[2] + j * s[3]];
        }
        true
    }
    fn heads(&self, b: usize, h: usize) -> (usize, usize, usize) {
        let qb = broadcast_index(b, self.qs[0]) * self.qs[1] + broadcast_index(h, self.qs[1]);
        if self.group {
            let kv = b * self.ks[1] + h / (self.qs[1] / self.ks[1]);
            return (qb, kv, kv);
        }
        let kb = broadcast_index(b, self.ks[0]) * self.ks[1] + broadcast_index(h, self.ks[1]);
        let vb = broadcast_index(b, self.vs[0]) * self.vs[1] + broadcast_index(h, self.vs[1]);
        (qb, kb, vb)
    }
    /// Conservative work intentionally independent of mask cardinality.
    fn limits(
        &self,
        q: MatmulOperand<'_>,
        k: MatmulOperand<'_>,
        v: MatmulOperand<'_>,
        up: Option<&Tensor>,
        o: StreamingAttentionOptions<'_>,
    ) -> Result<()> {
        let out_n = Layout::checked_numel(&self.out)?;
        let mut payload = add(
            add(bytes(q)?, bytes(k)?, "input bytes")?,
            bytes(v)?,
            "input bytes",
        )?;
        if let Some(m) = o.mask {
            payload = add(payload, m.values.len(), "mask bytes")?;
        }
        if let Some(u) = up {
            if u.dtype() != DType::F32 || u.shape() != self.out {
                return Err(bad(
                    "compact attention upstream must have forward output shape and F32 dtype",
                ));
            }
            payload = add(payload, u.logical_bytes()?, "upstream bytes")?;
            for s in [&self.qs, &self.ks, &self.vs] {
                payload = add(
                    payload,
                    mul(Layout::checked_numel(s)?, 4, "gradient bytes")?,
                    "gradient payload",
                )?;
            }
        } else {
            payload = add(payload, mul(out_n, 4, "output bytes")?, "output payload")?;
        }
        if payload > o.limits.max_payload_bytes {
            return Err(bad("compact attention payload budget exceeded"));
        }
        let work = if out_n == 0 || self.ks[2] == 0 {
            0
        } else {
            [self.out[0], self.out[1], self.qs[2], self.ks[2]]
                .into_iter()
                .try_fold(1u128, |a, n| a.checked_mul(n as u128))
                .and_then(|n| n.checked_mul(16 * (self.qs[3] as u128 + self.vs[3] as u128 + 1)))
                .ok_or(PrecisionError::Overflow("attention work bound"))?
        };
        if work > o.limits.max_work {
            return Err(bad("compact attention work limit exceeded"));
        }
        Ok(())
    }
}
// Same counter and inverted probability dropout as the public core API.
fn keep(o: StreamingAttentionOptions<'_>, b: usize, i: usize, j: usize) -> f32 {
    fn mix(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    if let Some(d) = o.dropout {
        let x = mix(mix(mix(d.seed ^ (b as u64)) ^ (i as u64)) ^ (j as u64));
        let u = ((x >> 11) as f64) * (1.0 / 9007199254740992.0);
        if u < d.probability {
            0.
        } else {
            (1. / (1. - d.probability)) as f32
        }
    } else {
        1.
    }
}
fn score(q: &Read<'_>, k: &Read<'_>, qi: usize, ki: usize, d: usize, scale: f32) -> Result<f32> {
    let mut dot = 0.;
    for x in 0..d {
        dot += finite(q.lane(qi + x)?)? * finite(k.lane(ki + x)?)?;
    }
    finite(dot * scale)
}
enum Output {
    Forward(Tensor),
    Backward(StreamingAttentionGradients),
}
fn run(
    q: MatmulOperand<'_>,
    k: MatmulOperand<'_>,
    v: MatmulOperand<'_>,
    up: Option<&Tensor>,
    o: StreamingAttentionOptions<'_>,
) -> Result<Output> {
    let g = Geometry::new(q, k, v, o)?;
    g.limits(q, k, v, up, o)?;
    let q = Read::new(q)?;
    let k = Read::new(k)?;
    let v = Read::new(v)?;
    let u = up
        .map(|x| Read::new(MatmulOperand::DenseF32(x)))
        .transpose()?;
    let [b, h, m, dv] = g.out;
    let n = g.ks[2];
    let d = g.qs[3];
    let scale_f64 = o.scale.unwrap_or_else(|| 1. / (d as f64).sqrt());
    let scale = finite(scale_f64 as f32)?;
    if !scale_f64.is_finite() || scale_f64 < 0. || (scale_f64 > 0. && scale == 0.) {
        return Err(bad("invalid compact attention scale"));
    }
    if let Some(p) = o.dropout {
        if !p.probability.is_finite() || !(0.0..1.0).contains(&p.probability) {
            return Err(bad("invalid compact attention dropout"));
        }
        finite((1. / (1. - p.probability)) as f32)?;
    }
    let mut out = if up.is_none() {
        zeros(Layout::checked_numel(&g.out)?)?
    } else {
        vec![]
    };
    let mut gradients = if up.is_some() {
        Some((
            zeros(Layout::checked_numel(&g.qs)?)?,
            zeros(Layout::checked_numel(&g.ks)?)?,
            zeros(Layout::checked_numel(&g.vs)?)?,
        ))
    } else {
        None
    };
    let active_batches = if h == 0 || m == 0 || n == 0 { 0 } else { b };
    for bi in 0..active_batches {
        for hi in 0..h {
            let (qb, kb, vb) = g.heads(bi, hi);
            let bh = bi * h + hi;
            for i in 0..m {
                let qi = (qb * m + i) * d;
                let oi = (bh * m + i) * dv;
                let mut max = f32::NEG_INFINITY;
                let mut mass = 0.;
                // Online normalization, no per-row score storage.
                for j in 0..n {
                    if !g.allowed(bi, hi, i, j, o) {
                        continue;
                    }
                    let s = score(&q, &k, qi, (kb * n + j) * d, d, scale)?;
                    if mass == 0. {
                        max = s;
                        mass = 1.;
                    } else {
                        let nm = max.max(s);
                        mass = finite(mass * (max - nm).exp() + (s - nm).exp())?;
                        max = nm;
                    }
                }
                if mass == 0. {
                    continue;
                }
                let mut mean = 0.;
                for j in 0..n {
                    if !g.allowed(bi, hi, i, j, o) {
                        continue;
                    }
                    let p = (score(&q, &k, qi, (kb * n + j) * d, d, scale)? - max).exp() / mass;
                    let weight = finite(p * keep(o, bh, i, j))?;
                    if weight == 0. {
                        continue;
                    }
                    let vi = (vb * n + j) * dv;
                    for x in 0..dv {
                        let val = finite(v.lane(vi + x)?)?;
                        if let (Some(u), Some((_, _, gv))) = (&u, &mut gradients) {
                            let upstream = finite(u.lane(oi + x)?)?;
                            gv[vi + x] = finite(gv[vi + x] + weight * upstream)?;
                            mean = finite(mean + weight * upstream * val)?;
                        } else {
                            out[oi + x] = finite(out[oi + x] + weight * val)?;
                        }
                    }
                }
                if let (Some(u), Some((gq, gk, _))) = (&u, &mut gradients) {
                    // Third pass computes VJP of the un-dropped probabilities.
                    for j in 0..n {
                        if !g.allowed(bi, hi, i, j, o) {
                            continue;
                        }
                        let ki = (kb * n + j) * d;
                        let vi = (vb * n + j) * dv;
                        let p = (score(&q, &k, qi, ki, d, scale)? - max).exp() / mass;
                        if p == 0. {
                            continue;
                        }
                        let retain = keep(o, bh, i, j);
                        let mut dp = 0.;
                        if retain != 0. {
                            for x in 0..dv {
                                dp = finite(
                                    dp + finite(u.lane(oi + x)?)? * finite(v.lane(vi + x)?)?,
                                )?;
                            }
                            dp = finite(dp * retain)?;
                        }
                        let ds = finite(scale * p * (dp - mean))?;
                        for x in 0..d {
                            gq[qi + x] = finite(gq[qi + x] + ds * k.lane(ki + x)?)?;
                            gk[ki + x] = finite(gk[ki + x] + ds * q.lane(qi + x)?)?;
                        }
                    }
                }
            }
        }
    }
    Ok(if let Some((query, key, value)) = gradients {
        Output::Backward(StreamingAttentionGradients {
            query: Tensor::from_f32(query, &g.qs)?,
            key: Tensor::from_f32(key, &g.ks)?,
            value: Tensor::from_f32(value, &g.vs)?,
        })
    } else {
        Output::Forward(Tensor::from_f32(out, &g.out)?)
    })
}

/// Rank-4 BHSD attention using any F16/BF16 compact or F32 dense operands.
/// Returns F32 with native F32 accumulation; all compact bits are borrowed
/// and decoded per admitted lane, never widened into a whole input tensor.
/// Causal offset, broadcast boolean mask, GQA or ordinary batch/head
/// broadcasting, and deterministic probability dropout match the core
/// finite-profile attention options. Masked/fully-dropped value lanes are
/// not consumed. The limits count logical payload, not backing capacity.
pub fn compact_attention_forward(
    q: MatmulOperand<'_>,
    k: MatmulOperand<'_>,
    v: MatmulOperand<'_>,
    options: StreamingAttentionOptions<'_>,
) -> Result<Tensor> {
    match run(q, k, v, None, options)? {
        Output::Forward(y) => Ok(y),
        _ => Err(bad("compact attention did not produce output")),
    }
}

/// Recomputed first-order VJP with F32 upstream and F32 gradients in each
/// original logical input shape. GQA/broadcast contributions accumulate
/// to shared input lanes. No output, score or probability matrix allocated.
/// Gradients refer to decoded numeric inputs, not discrete compact bits.
pub fn compact_attention_backward(
    q: MatmulOperand<'_>,
    k: MatmulOperand<'_>,
    v: MatmulOperand<'_>,
    upstream: &Tensor,
    options: StreamingAttentionOptions<'_>,
) -> Result<StreamingAttentionGradients> {
    match run(q, k, v, Some(upstream), options)? {
        Output::Backward(g) => Ok(g),
        _ => Err(bad("compact attention did not produce gradients")),
    }
}
