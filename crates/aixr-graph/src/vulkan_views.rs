//! Checked logical-coordinate lowering for native GPU copies.
//! These helpers compute integer addresses only, never tensor values. Every
//! mapped element is copied by the device's validated resident gather kernel.
use crate::{
    error::{GraphError as E, Result},
    validate::ValueInfo,
};
use aixr_vulkan::AxisShape;

fn checked_product(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| E::Limit("Vulkan mapping shape product overflow".into()))
}

fn checked_u32(n: usize) -> Result<u32> {
    u32::try_from(n).map_err(|_| E::Limit("Vulkan mapping exceeds u32 range".into()))
}

/// Checks the backend's actual multiply order, including intermediate dims
/// on empty outer axes. A zero tensor does not excuse an overflowing shader.
pub(super) fn axis_shape(shape: &[usize], axis: usize) -> Result<AxisShape> {
    let width = *shape
        .get(axis)
        .ok_or_else(|| E::Validation("Vulkan axis out of bounds".into()))?;
    let outer = checked_product(&shape[..axis])?;
    let inner = checked_product(&shape[axis + 1..])?;
    let a = checked_u32(width)?;
    let b = checked_u32(inner)?;
    let c = checked_u32(outer)?;
    a.checked_mul(b)
        .and_then(|x| x.checked_mul(c))
        .ok_or_else(|| E::Limit("Vulkan axis shape exceeds u32".into()))?;
    Ok(AxisShape {
        outer,
        axis: width,
        inner,
    })
}

pub(super) fn check_axis_width(shape: AxisShape, width: usize) -> Result<()> {
    checked_u32(width)?
        .checked_mul(checked_u32(shape.inner)?)
        .and_then(|n| n.checked_mul(checked_u32(shape.outer).ok()?))
        .ok_or_else(|| E::Limit("Vulkan selected axis result exceeds u32".into()))?;
    Ok(())
}

fn contiguous_strides(shape: &[usize]) -> Result<Vec<usize>> {
    let mut strides = vec![1; shape.len()];
    let mut stride = 1usize;
    for (index, &width) in shape.iter().enumerate().rev() {
        strides[index] = stride;
        stride = stride
            .checked_mul(width)
            .ok_or_else(|| E::Limit("Vulkan mapping stride overflow".into()))?;
    }
    Ok(strides)
}

/// Output-linear to source-linear mapping. The source descriptor describes
/// logical values, not the original CPU view's physical storage: all graph
/// resident buffers are materialized logical contiguous arrays.
fn mapped_offsets(
    source: &ValueInfo,
    output: &ValueInfo,
    output_to_input: &[Option<usize>],
) -> Result<Vec<usize>> {
    if output_to_input.len() != output.shape.len() {
        return Err(E::Validation("Vulkan mapping rank mismatch".into()));
    }
    let count = checked_product(&output.shape)?;
    if output.elements != count || source.elements != checked_product(&source.shape)? {
        return Err(E::Validation(
            "Vulkan mapping element count mismatch".into(),
        ));
    }
    checked_u32(count)?;
    checked_u32(source.elements)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let input_strides = contiguous_strides(&source.shape)?;
    // A source axis may appear at most once. Dimensions not mapped must be
    // singleton; otherwise the mapping would silently discard source data.
    let mut seen = vec![false; source.shape.len()];
    for (dim, &src) in output.shape.iter().zip(output_to_input) {
        if let Some(s) = src {
            let n = *source
                .shape
                .get(s)
                .ok_or_else(|| E::Validation("Vulkan mapped axis invalid".into()))?;
            if seen[s] || (n != *dim && n != 1) {
                return Err(E::Validation("Vulkan mapped dimension mismatch".into()));
            }
            seen[s] = true;
        }
    }
    if seen
        .iter()
        .zip(&source.shape)
        .any(|(&seen, &d)| !seen && d != 1)
    {
        return Err(E::Validation(
            "Vulkan mapping discards non-singleton source axis".into(),
        ));
    }
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(count)
        .map_err(|_| E::Limit("Vulkan map allocation failed".into()))?;
    for linear in 0..count {
        let mut remainder = linear;
        let mut offset = 0usize;
        for axis in (0..output.shape.len()).rev() {
            let coord = remainder % output.shape[axis];
            remainder /= output.shape[axis];
            if let Some(s) = output_to_input[axis] {
                if source.shape[s] != 1 {
                    offset =
                        offset
                            .checked_add(coord.checked_mul(input_strides[s]).ok_or_else(|| {
                                E::Limit("Vulkan map multiplication overflow".into())
                            })?)
                            .ok_or_else(|| E::Limit("Vulkan map addition overflow".into()))?;
                }
            }
        }
        if offset >= source.elements {
            return Err(E::Validation("Vulkan generated index out of bounds".into()));
        }
        indices.push(offset);
    }
    Ok(indices)
}
pub(super) fn broadcast_indices(source: &ValueInfo, output: &ValueInfo) -> Result<Vec<usize>> {
    let pad = output
        .shape
        .len()
        .checked_sub(source.shape.len())
        .ok_or_else(|| E::Validation("Vulkan broadcast rank shrinks".into()))?;
    let map = (0..output.shape.len())
        .map(|i| i.checked_sub(pad))
        .collect::<Vec<_>>();
    mapped_offsets(source, output, &map)
}
pub(super) fn permutation_indices(
    source: &ValueInfo,
    output: &ValueInfo,
    permutation: &[usize],
) -> Result<Vec<usize>> {
    if source.shape.len() != permutation.len()
        || output.shape.len() != permutation.len()
        || permutation
            .iter()
            .zip(&output.shape)
            .any(|(&axis, &dim)| source.shape.get(axis) != Some(&dim))
    {
        return Err(E::Validation("Vulkan permutation mismatch".into()));
    }
    let map = permutation.iter().copied().map(Some).collect::<Vec<_>>();
    mapped_offsets(source, output, &map)
}
pub(super) fn map_work(output: &ValueInfo) -> Result<u64> {
    // Address generation traverses all axes then the shader validates each
    // address and gathers one element. This is a conservative scalar work
    // estimate, not a native instruction or timing measurement.
    (output.elements as u64)
        .checked_mul(output.shape.len() as u64 + 2)
        .ok_or_else(|| E::Limit("Vulkan map work overflow".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::FloatType;
    fn val(s: &[usize]) -> ValueInfo {
        ValueInfo {
            shape: s.to_vec(),
            dtype: FloatType::F32,
            elements: s.iter().product(),
            strides: vec![],
            contiguous: true,
        }
    }
    #[test]
    fn checked_broadcast_and_permutation_maps() {
        assert_eq!(
            broadcast_indices(&val(&[2, 1]), &val(&[3, 2, 4])).unwrap(),
            [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]
        );
        assert_eq!(broadcast_indices(&val(&[]), &val(&[2, 3])).unwrap(), [0; 6]);
        assert_eq!(
            permutation_indices(&val(&[2, 3, 2]), &val(&[3, 2, 2]), &[1, 0, 2]).unwrap(),
            [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]
        );
        assert!(broadcast_indices(&val(&[2]), &val(&[3])).is_err());
        assert!(permutation_indices(&val(&[2, 2]), &val(&[2, 2]), &[0, 0]).is_err());
        assert!(broadcast_indices(&val(&[1, 0]), &val(&[3, 0]))
            .unwrap()
            .is_empty());
    }
    #[test]
    fn axis_checked_before_native_dispatch() {
        assert_eq!(
            axis_shape(&[3, 2, 4], 1).unwrap(),
            AxisShape {
                outer: 3,
                axis: 2,
                inner: 4
            }
        );
        assert!(axis_shape(&[0, 65536, 65536], 1).is_err());
        assert!(check_axis_width(
            AxisShape {
                outer: 1,
                axis: 1,
                inner: 65536
            },
            65536
        )
        .is_err());
        assert!(axis_shape(&[1], 1).is_err());
    }
}
