//! Native scalar expression of a fixed binary32 numerical profile.
//! The range-reduction coefficients correspond to the pinned GGML AVX2/FMA
//! reference (which credits Arm optimized routines). This implementation
//! uses Rust scalar IEEE operations; there is no linked reference runtime.
//! See LICENSE-GGML-REFERENCE and the reproducible conformance notes.
use crate::{finite, mul, zeros, Error, Result};

/// Causal attention and gated activation arithmetic in layer-major prefill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefillArithmetic {
    #[default]
    Native,
    /// Four groups of eight FMA lanes, 256-position mask padding, and
    /// explicit F32 exponential range reduction. Requires head widths
    /// divisible by 32 and gated feed-forward widths divisible by 8.
    FixedFma32,
}

const LOG2_E: f32 = f32::from_bits(0x3fb8aa3b);
const LN2_HI: f32 = f32::from_bits(0x3f317200);
const LN2_LO: f32 = f32::from_bits(0x35bfbe8e);
const INTEGER_ROUND_BIAS: f32 = f32::from_bits(0x4b400000);
const EXP_C: [f32; 5] = [
    f32::from_bits(0x3f7ffff6),
    f32::from_bits(0x3efffedb),
    f32::from_bits(0x3e2aaf33),
    f32::from_bits(0x3d2b9f17),
    f32::from_bits(0x3c072010),
];

/// Degree-five approximation on the reduced interval, scaled by 2^n.
/// Each rounding point is deliberate; do not substitute ordinary exp.
fn exp_fma32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let n = x.mul_add(LOG2_E, INTEGER_ROUND_BIAS) - INTEGER_ROUND_BIAS;
    if n > 192.0 {
        return f32::INFINITY;
    }
    if n < -192.0 {
        return 0.0;
    }
    let remainder = (-n).mul_add(LN2_LO, (-n).mul_add(LN2_HI, x));
    let r2 = remainder * remainder;
    let low = EXP_C[2].mul_add(remainder, EXP_C[1]);
    let high = EXP_C[4].mul_add(remainder, EXP_C[3]);
    let correction = high.mul_add(r2, low).mul_add(r2, EXP_C[0] * remainder);
    let n = n as i32;
    let scale = |power: i32| f32::from_bits(((power + 127) as u32) << 23);
    if (-126..=126).contains(&n) {
        let factor = scale(n);
        correction.mul_add(factor, factor)
    } else {
        // Split the scaling to retain subnormals and the defined overflow
        // behavior without constructing an invalid exponent field.
        let first = if n <= 0 { -125 } else { 127 };
        let second = scale(n - first);
        correction.mul_add(second, second) * scale(first)
    }
}

/// Fixed 32-lane product with FMA accumulators and a specified reduction
/// tree. The strict profile does not silently change the tail arithmetic.
pub fn fixed_fma32_dot(x: &[f32], y: &[f32]) -> Result<f32> {
    if x.is_empty() || x.len() != y.len() || !x.len().is_multiple_of(32) {
        return Err(Error::Metadata("fixed FMA dot geometry"));
    }
    let mut lanes = [0.0f32; 32];
    for (a, b) in x.as_chunks::<32>().0.iter().zip(y.as_chunks::<32>().0) {
        for ((sum, &a), &b) in lanes.iter_mut().zip(a).zip(b) {
            *sum = a.mul_add(b, *sum);
        }
    }
    let combined: [f32; 8] =
        std::array::from_fn(|i| (lanes[i] + lanes[16 + i]) + (lanes[8 + i] + lanes[24 + i]));
    let halves: [f32; 4] = std::array::from_fn(|i| combined[i] + combined[4 + i]);
    let value = (halves[0] + halves[1]) + (halves[2] + halves[3]);
    if value.is_finite() {
        Ok(value)
    } else {
        Err(Error::Nonfinite)
    }
}

/// Explicit padded-row softmax. Negative infinity denotes a masked lane.
/// Positive infinity, NaN, and a fully masked row reject.
pub fn fixed_fma32_softmax(scores: &[f32]) -> Result<Vec<f32>> {
    if scores.is_empty() || !scores.len().is_multiple_of(8) {
        return Err(Error::Metadata("fixed FMA softmax geometry"));
    }
    if scores.iter().any(|&x| x.is_nan() || x == f32::INFINITY) {
        return Err(Error::Nonfinite);
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return Err(Error::Nonfinite);
    }
    let mut result = zeros(scores.len())?;
    let mut total = 0.0f64;
    for (src, out) in scores
        .as_chunks::<8>()
        .0
        .iter()
        .zip(result.as_chunks_mut::<8>().0)
    {
        for (y, &x) in out.iter_mut().zip(src) {
            *y = exp_fma32(x - max);
        }
        let a = (out[0] + out[4]) + (out[2] + out[6]);
        let b = (out[1] + out[5]) + (out[3] + out[7]);
        total += f64::from(a + b);
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(Error::Nonfinite);
    }
    let factor = (1.0 / total) as f32;
    for v in &mut result {
        *v *= factor;
    }
    finite(&result)?;
    Ok(result)
}

/// Native SwiGLU with the same fixed range-reduction profile.
pub fn fixed_fma32_swiglu(gate: &mut [f32], up: &[f32]) -> Result<()> {
    if gate.len() != up.len() || !gate.len().is_multiple_of(8) {
        return Err(Error::Metadata("fixed FMA SwiGLU geometry"));
    }
    finite(gate)?;
    finite(up)?;
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = (*g / (1.0 + exp_fma32(0.0 - *g))) * u;
    }
    finite(gate)
}

pub(crate) fn padded_positions(visible: usize) -> Result<usize> {
    mul(visible.div_ceil(256), 256)
}

pub(crate) fn attention(
    config: &aixr_decoder::Config,
    head: usize,
    query: &[f32],
    cache: &crate::pages::Cache,
) -> Result<Vec<f32>> {
    let kv_width = mul(head, config.kv_heads)?;
    let count = cache.visible();
    let padded = padded_positions(count)?;
    let mut output = zeros(mul(head, config.query_heads)?)?;
    let mut scores = zeros(padded)?;
    let mut row = zeros(padded)?;
    scores.fill(f32::NEG_INFINITY);
    let scale = 1.0 / (head as f32).sqrt();
    for h in 0..config.query_heads {
        let kh = h / (config.query_heads / config.kv_heads);
        let q = &query[h * head..(h + 1) * head];
        for (score, k) in scores.iter_mut().zip(cache.keys(kv_width)) {
            *score = fixed_fma32_dot(q, &k[kh * head..(kh + 1) * head])? * scale;
        }
        let probabilities = fixed_fma32_softmax(&scores)?;
        for j in 0..head {
            for (slot, v) in row.iter_mut().zip(cache.values(kv_width)) {
                *slot = v[kh * head + j];
            }
            output[h * head + j] = fixed_fma32_dot(&row, &probabilities)?;
        }
    }
    finite(&output)?;
    Ok(output)
}
