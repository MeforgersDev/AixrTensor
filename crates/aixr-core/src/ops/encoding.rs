//! Native categorical encoding with explicit output geometry and payload.
use crate::{Error, Layout, Result, Tensor};

/// Infer one-hot output shape with a positive class count and inserted axis.
pub fn one_hot_shape(shape: &[usize], depth: usize, axis: usize) -> Result<Vec<usize>> {
    if depth == 0 || axis > shape.len() || i64::try_from(depth).is_err() {
        return Err(Error::Shape(
            "invalid one-hot depth or insertion axis".into(),
        ));
    }
    Layout::checked_numel(shape)?;
    let mut out = shape.to_vec();
    out.insert(axis, depth);
    Layout::checked_numel(&out)?;
    Ok(out)
}

/// Produce one-hot values in logical row-major order. Negative indices in
/// [-depth,-1] count from the end; all other invalid indices produce only off
/// values. Values are copied, not combined arithmetically, preserving bits.
/// The explicit element budget is checked before any output allocation.
pub fn one_hot_values<T: Copy>(
    indices: &[i64],
    shape: &[usize],
    depth: usize,
    axis: usize,
    off: T,
    on: T,
    max_elements: usize,
) -> Result<(Vec<T>, Vec<usize>)> {
    let out_shape = one_hot_shape(shape, depth, axis)?;
    let count = Layout::checked_numel(shape)?;
    let elements = Layout::checked_numel(&out_shape)?;
    if count != indices.len() {
        return Err(Error::Shape(
            "one-hot index count differs from shape".into(),
        ));
    }
    if depth > max_elements || elements > max_elements {
        return Err(Error::InvalidArgument(
            "one-hot output element budget exceeded".into(),
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(elements)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    out.resize(elements, off);
    if count != 0 {
        let inner = Layout::checked_numel(&shape[axis..])?;
        let depth_i = i64::try_from(depth).map_err(|_| Error::Overflow)?;
        for (i, &index) in indices.iter().enumerate() {
            let index = if index < 0 {
                index.checked_add(depth_i).ok_or(Error::Overflow)?
            } else {
                index
            };
            if index >= 0 && index < depth_i {
                let offset = (i / inner * depth + index as usize) * inner + i % inner;
                out[offset] = on;
            }
        }
    }
    Ok((out, out_shape))
}

/// Float payload one-hot encoding from explicit integer indices.
pub fn one_hot(
    indices: &[i64],
    shape: &[usize],
    depth: usize,
    axis: usize,
    values: &Tensor,
    max_elements: usize,
) -> Result<Tensor> {
    if values.shape() != [2] {
        return Err(Error::Shape("one-hot values require [off,on]".into()));
    }
    match values.dtype() {
        crate::DType::F32 => {
            let v = values.to_vec_f32()?;
            let (out, s) = one_hot_values(indices, shape, depth, axis, v[0], v[1], max_elements)?;
            Tensor::from_f32(out, &s)
        }
        crate::DType::F64 => {
            let v = values.to_vec_f64()?;
            let (out, s) = one_hot_values(indices, shape, depth, axis, v[0], v[1], max_elements)?;
            Tensor::from_f64(out, &s)
        }
    }
}

/// Checked exact signed integer range length. Compute in i128 so the
/// distance between opposite I64 extremes and abs(I64::MIN) are representable.
pub fn integer_range_len(start: i64, limit: i64, delta: i64, max_elements: usize) -> Result<usize> {
    if delta == 0 {
        return Err(Error::InvalidArgument(
            "range requires nonzero delta".into(),
        ));
    }
    let (a, b, d) = (i128::from(start), i128::from(limit), i128::from(delta));
    let distance = if d > 0 { b - a } else { a - b };
    if distance <= 0 {
        return Ok(0);
    }
    let step = d.abs();
    let len = usize::try_from(distance / step + i128::from(distance % step != 0))
        .map_err(|_| Error::Overflow)?;
    if len > max_elements {
        return Err(Error::InvalidArgument(
            "range element budget exceeded".into(),
        ));
    }
    Ok(len)
}

/// Native exact integer range. Each element is calculated with a wide
/// intermediate; no intermediate modular overflow or floating shape math.
pub fn integer_range(start: i64, limit: i64, delta: i64, max_elements: usize) -> Result<Vec<i64>> {
    let len = integer_range_len(start, limit, delta, max_elements)?;
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    for i in 0..len {
        let n = i128::from(start) + i as i128 * i128::from(delta);
        out.push(i64::try_from(n).map_err(|_| Error::Overflow)?);
    }
    Ok(out)
}

fn bounded_float_count(distance: f64, delta: f64, max_elements: usize) -> Result<usize> {
    if !distance.is_finite() || !delta.is_finite() || delta == 0.0 {
        return Err(Error::InvalidArgument(
            "floating range requires finite distance and nonzero finite delta".into(),
        ));
    }
    let count = (distance / delta).ceil().max(0.0);
    if !count.is_finite() || count >= 2.0f64.powi(usize::BITS as i32) {
        return Err(Error::Overflow);
    }
    let n = count as usize;
    if n > max_elements {
        return Err(Error::InvalidArgument(
            "range element budget exceeded".into(),
        ));
    }
    Ok(n)
}

/// F32 range shape follows source-precision subtraction and widened
/// division, then a checked ceil. This matches the ORT CPU float profile.
pub fn f32_range_len(start: f32, limit: f32, delta: f32, max_elements: usize) -> Result<usize> {
    if !start.is_finite() || !limit.is_finite() {
        return Err(Error::InvalidArgument("nonfinite range endpoint".into()));
    }
    bounded_float_count(f64::from(limit - start), f64::from(delta), max_elements)
}
/// Binary64 range shape, rejecting nonfinite or unbounded geometry.
pub fn f64_range_len(start: f64, limit: f64, delta: f64, max_elements: usize) -> Result<usize> {
    if !start.is_finite() || !limit.is_finite() {
        return Err(Error::InvalidArgument("nonfinite range endpoint".into()));
    }
    bounded_float_count(limit - start, delta, max_elements)
}
/// Source-precision sequential additions (not a fused multiplication),
/// matching the ONNX Runtime 1.22 CPU arithmetic order.
pub fn f32_range(start: f32, limit: f32, delta: f32, max_elements: usize) -> Result<Vec<f32>> {
    let count = f32_range_len(start, limit, delta, max_elements)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    let mut cursor = start;
    for i in 0..count {
        values.push(cursor);
        if i + 1 < count {
            cursor += delta;
        }
    }
    Ok(values)
}
pub fn f64_range(start: f64, limit: f64, delta: f64, max_elements: usize) -> Result<Vec<f64>> {
    let count = f64_range_len(start, limit, delta, max_elements)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    let mut cursor = start;
    for i in 0..count {
        values.push(cursor);
        if i + 1 < count {
            cursor += delta;
        }
    }
    Ok(values)
}
