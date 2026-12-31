//! Native streaming scaled dot-product attention without a materialized
//! query×key score tensor. The running softmax is maintained per query row.

use super::*;

/// A dense, host boolean allow-mask in logical row-major order. The shape
/// must broadcast to [...batch, query_length, key_length]. True permits a
/// score and false excludes it before any dot product is computed.
#[derive(Clone, Copy, Debug)]
pub struct AttentionMask<'a> {
    pub values: &'a [bool],
    pub shape: &'a [usize],
}

/// Causal masking is top-left aligned: query position q attends to key
/// positions k <= q. For decode with an offset use an explicit allow-mask.
#[derive(Clone, Copy, Debug, Default)]
pub struct AttentionOptions<'a> {
    pub causal: bool,
    pub mask: Option<AttentionMask<'a>>,
    pub scale: Option<f64>,
}

struct AttentionLayout {
    batch: Vec<usize>,
    output: Vec<usize>,
    query_rows: usize,
    key_rows: usize,
    dot_width: usize,
    value_width: usize,
}

fn validate(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: AttentionOptions<'_>,
) -> Result<AttentionLayout> {
    let q = query.shape();
    let k = key.shape();
    let v = value.shape();
    if q.len() < 2 || k.len() < 2 || v.len() < 2 {
        return Err(Error::Shape("attention requires rank >= 2 tensors".into()));
    }
    let dot_width = q[q.len() - 1];
    let query_rows = q[q.len() - 2];
    let key_rows = k[k.len() - 2];
    let value_width = v[v.len() - 1];
    if dot_width == 0 || k[k.len() - 1] != dot_width || v[v.len() - 2] != key_rows {
        return Err(Error::Shape(
            "attention query/key depth or key/value sequence dimensions mismatch".into(),
        ));
    }
    if options.scale.is_some_and(|s| !s.is_finite() || s < 0.0) {
        return Err(Error::InvalidArgument(
            "attention scale must be finite and nonnegative".into(),
        ));
    }
    let qk_batch = broadcast_shape(&q[..q.len() - 2], &k[..k.len() - 2])?;
    let batch = broadcast_shape(&qk_batch, &v[..v.len() - 2])?;
    if let Some(mask) = options.mask {
        if checked_numel(mask.shape)? != mask.values.len() {
            return Err(Error::Shape(
                "attention mask size differs from shape".into(),
            ));
        }
        let mut score_shape = batch.clone();
        score_shape.push(query_rows);
        score_shape.push(key_rows);
        if broadcast_shape(mask.shape, &score_shape)? != score_shape {
            return Err(Error::Shape(
                "attention mask cannot broadcast to score shape".into(),
            ));
        }
    }
    let mut output = batch.clone();
    output.push(query_rows);
    output.push(value_width);
    Ok(AttentionLayout {
        batch,
        output,
        query_rows,
        key_rows,
        dot_width,
        value_width,
    })
}

fn attention_typed<T: Float>(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: AttentionOptions<'_>,
    layout: &AttentionLayout,
) -> Result<Tensor> {
    let n = checked_numel(&layout.output)?;
    let mut output = initialized(n, T::ZERO)?;
    let scale_f64 = options
        .scale
        .unwrap_or_else(|| 1.0 / (layout.dot_width as f64).sqrt());
    let scale = T::from_f64(scale_f64);
    if scale == T::INF || scale.is_nan() || (scale_f64 > 0.0 && scale == T::ZERO) {
        return Err(Error::InvalidArgument(
            "attention scale is outside native dtype range".into(),
        ));
    }
    if n == 0 || layout.key_rows == 0 {
        return T::tensor(output, &layout.output);
    }
    let q = T::read(query)?;
    let k = T::read(key)?;
    let v = T::read(value)?;
    let qs = broadcast_strides(&query.shape()[..query.shape().len() - 2], &layout.batch)?;
    let ks = broadcast_strides(&key.shape()[..key.shape().len() - 2], &layout.batch)?;
    let vs = broadcast_strides(&value.shape()[..value.shape().len() - 2], &layout.batch)?;
    let q_matrix = checked_product(layout.query_rows, layout.dot_width)?;
    let k_matrix = checked_product(layout.key_rows, layout.dot_width)?;
    let v_matrix = checked_product(layout.key_rows, layout.value_width)?;
    let out_matrix = checked_product(layout.query_rows, layout.value_width)?;
    let mask_strides = options
        .mask
        .map(|mask| {
            let mut shape = layout.batch.clone();
            shape.push(layout.query_rows);
            shape.push(layout.key_rows);
            broadcast_strides(mask.shape, &shape)
        })
        .transpose()?;
    let rank = layout.batch.len();
    for b in 0..checked_numel(&layout.batch)? {
        let q_base = strided_offset(b, &layout.batch, &qs) * q_matrix;
        let k_base = strided_offset(b, &layout.batch, &ks) * k_matrix;
        let v_base = strided_offset(b, &layout.batch, &vs) * v_matrix;
        let o_base = b * out_matrix;
        let mask_base = mask_strides
            .as_ref()
            .map(|strides| strided_offset(b, &layout.batch, &strides[..rank]))
            .unwrap_or(0);
        for qi in 0..layout.query_rows {
            let dest = &mut output
                [o_base + qi * layout.value_width..o_base + (qi + 1) * layout.value_width];
            let mut maximum = T::NEG_INF;
            let mut mass = T::ZERO;
            let mut infinities = 0usize;
            let mut allowed = 0usize;
            let mut has_nan = false;
            for ki in 0..layout.key_rows {
                if options.causal && ki > qi {
                    continue;
                }
                if let (Some(mask), Some(strides)) = (options.mask, mask_strides.as_ref()) {
                    if !mask.values[mask_base + qi * strides[rank] + ki * strides[rank + 1]] {
                        continue;
                    }
                }
                allowed += 1;
                let mut dot = T::ZERO;
                for d in 0..layout.dot_width {
                    dot = dot
                        + q[q_base + qi * layout.dot_width + d]
                            * k[k_base + ki * layout.dot_width + d];
                }
                let score = dot * scale;
                if score.is_nan() {
                    has_nan = true;
                    break;
                }
                if score == T::NEG_INF {
                    continue;
                }
                let current =
                    &v[v_base + ki * layout.value_width..v_base + (ki + 1) * layout.value_width];
                if score == T::INF {
                    infinities += 1;
                    if infinities == 1 {
                        dest.copy_from_slice(current);
                    } else {
                        let weight = T::ONE / T::from_usize(infinities);
                        blend(dest, current, T::ONE - weight, weight);
                    }
                    continue;
                }
                if infinities > 0 {
                    continue;
                }
                // Renormalize relative to a new running maximum. Track a
                // normalized weighted average instead of an unnormalized
                // numerator, avoiding large numerator overflow.
                if mass == T::ZERO {
                    dest.copy_from_slice(current);
                    maximum = score;
                    mass = T::ONE;
                    continue;
                }
                let new_max = max_value(maximum, score);
                let old_mass = mass * (maximum - new_max).exp();
                let new_weight = (score - new_max).exp();
                let total = old_mass + new_weight;
                blend(dest, current, old_mass / total, new_weight / total);
                maximum = new_max;
                mass = total;
            }
            if has_nan || (allowed > 0 && infinities == 0 && mass == T::ZERO) {
                dest.fill(T::NAN);
            }
            // A genuinely all-masked row stays zero. Masked keys are never
            // read, including keys/values containing NaN.
        }
    }
    T::tensor(output, &layout.output)
}
fn blend<T: Float>(dest: &mut [T], new: &[T], old_weight: T, new_weight: T) {
    if old_weight == T::ZERO {
        dest.copy_from_slice(new);
        return;
    }
    if new_weight == T::ZERO {
        return;
    }
    for (old, &v) in dest.iter_mut().zip(new) {
        *old = old_weight * (*old) + new_weight * v;
    }
}

/// Scaled dot-product attention with broadcast leading batch/head dimensions.
/// Q=[...,Q,D], K=[...,K,D], V=[...,K,V], output=[...,Q,V].
/// No full score matrix is allocated. For every query row, finite scores
/// update a stable online softmax-weighted average. All-masked rows yield
/// zero; NaN scores propagate; all permitted scores of -Inf yield NaN;
/// permitted +Inf scores split weight equally. Nonfinite values at exactly
/// zero weight do not contribute. Native F32/F64 arithmetic and promotion.
pub fn scaled_dot_product_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    options: AttentionOptions<'_>,
) -> Result<Tensor> {
    let layout = validate(query, key, value, options)?;
    let dtype = promoted(query, key).promote(value.dtype());
    match dtype {
        DType::F32 => attention_typed::<f32>(query, key, value, options, &layout),
        DType::F64 => attention_typed::<f64>(query, key, value, options, &layout),
    }
}
