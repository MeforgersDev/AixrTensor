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
