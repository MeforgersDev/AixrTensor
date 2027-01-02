//! Native prefix sums and trailing-matrix masks.
use crate::{DType, Error, Layout, Result, Tensor};

// In-place logical scan over row-major data. The running total is local to
// each lane, with addition order fixed by direction. Exclusive scan never
// evaluates the unused final addition, including checked integer overflow.
/// Scan a caller-owned dense, row-major slice in place. Shape and axis
/// are checked before touching data. Callback errors may leave this scratch
/// slice partially transformed; public immutable tensor operations use a
/// private copy, so an error never mutates the source tensor.
pub fn scan_add_in_place<T: Copy>(
    values: &mut [T],
    shape: &[usize],
    axis: usize,
    exclusive: bool,
    reverse: bool,
    zero: T,
    mut add: impl FnMut(T, T) -> Result<T>,
) -> Result<()> {
    if axis >= shape.len() || Layout::checked_numel(shape)? != values.len() {
        return Err(Error::Shape("invalid cumulative sum shape or axis".into()));
    }
    if values.is_empty() {
        return Ok(());
    }
    let inner = Layout::checked_numel(&shape[axis + 1..])?;
    let outer = Layout::checked_numel(&shape[..axis])?;
    let extent = shape[axis];
    for o in 0..outer {
        for lane in 0..inner {
            let mut total = zero;
            for step in 0..extent {
                let offset = if reverse { extent - 1 - step } else { step };
                let index = (o * extent + offset) * inner + lane;
                let next = values[index];
                if exclusive {
                    values[index] = total;
                    if step + 1 < extent {
                        total = add(total, next)?;
                    }
                } else {
                    total = add(total, next)?;
                    values[index] = total;
                }
            }
        }
    }
    Ok(())
}

/// Apply a triangular mask to a validated dense slice. Offsets are computed
/// in i128 so even the extreme signed I64 diagonals have defined behavior.
pub fn triangular_mask_in_place<T: Copy>(
    data: &mut [T],
    shape: &[usize],
    k: i64,
    upper: bool,
    zero: T,
) -> Result<()> {
    if shape.len() < 2 || Layout::checked_numel(shape)? != data.len() {
        return Err(Error::Shape("invalid triangular mask shape".into()));
    }
    if data.is_empty() {
        return Ok(());
    }
    let rows = shape[shape.len() - 2];
    let cols = shape[shape.len() - 1];
    let cells = rows.checked_mul(cols).ok_or(Error::Overflow)?;
    for matrix in data.chunks_exact_mut(cells) {
        for (row, values) in matrix.chunks_exact_mut(cols).enumerate() {
            for (col, value) in values.iter_mut().enumerate() {
                let offset = col as i128 - row as i128;
                let keep = if upper {
                    offset >= i128::from(k)
                } else {
                    offset <= i128::from(k)
                };
                if !keep {
                    *value = zero;
                }
            }
        }
    }
    Ok(())
}

/// Prefix sum along a canonical axis at the tensor's native float precision.
pub fn cumulative_sum(
    input: &Tensor,
    axis: usize,
    exclusive: bool,
    reverse: bool,
) -> Result<Tensor> {
    match input.dtype() {
        DType::F32 => {
            let mut data = input.to_vec_f32()?;
            scan_add_in_place(
                &mut data,
                input.shape(),
                axis,
                exclusive,
                reverse,
                0f32,
                |a, b| Ok(a + b),
            )?;
            Tensor::from_f32(data, input.shape())
        }
        DType::F64 => {
            let mut data = input.to_vec_f64()?;
            scan_add_in_place(
                &mut data,
                input.shape(),
                axis,
                exclusive,
                reverse,
                0f64,
                |a, b| Ok(a + b),
            )?;
            Tensor::from_f64(data, input.shape())
        }
    }
}

/// Retain an upper or lower triangle in every trailing matrix of a tensor.
/// Unselected values become positive zero; retained values are unchanged.
pub fn triangular(input: &Tensor, k: i64, upper: bool) -> Result<Tensor> {
    match input.dtype() {
        DType::F32 => {
            let mut data = input.to_vec_f32()?;
            triangular_mask_in_place(&mut data, input.shape(), k, upper, 0f32)?;
            Tensor::from_f32(data, input.shape())
        }
        DType::F64 => {
            let mut data = input.to_vec_f64()?;
            triangular_mask_in_place(&mut data, input.shape(), k, upper, 0f64)?;
            Tensor::from_f64(data, input.shape())
        }
    }
}
