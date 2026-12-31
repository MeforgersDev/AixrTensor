use crate::{Error, Result};
use std::sync::Arc;

/// Flatten a contiguous tensor into prefix × selected axis × suffix.
/// The caller must derive outer and inner from equal orthogonal logical
/// dimensions; this raw executor does not retain full tensor shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisShape {
    pub outer: usize,
    pub axis: usize,
    pub inner: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AxisDimensions {
    pub(crate) outer: u32,
    pub(crate) axis: u32,
    pub(crate) inner: u32,
    pub(crate) count: usize,
}
impl AxisDimensions {
    pub(crate) fn new(shape: AxisShape) -> Result<Self> {
        let outer = u32::try_from(shape.outer).map_err(|_| Error::Overflow)?;
        let axis = u32::try_from(shape.axis).map_err(|_| Error::Overflow)?;
        let inner = u32::try_from(shape.inner).map_err(|_| Error::Overflow)?;
        let count = axis
            .checked_mul(inner)
            .and_then(|n| n.checked_mul(outer))
            .ok_or(Error::Overflow)? as usize;
        Ok(Self {
            outer,
            axis,
            inner,
            count,
        })
    }
    pub(crate) fn with_axis(self, axis: usize) -> Result<Self> {
        Self::new(AxisShape {
            outer: self.outer as usize,
            axis,
            inner: self.inner as usize,
        })
    }
    pub(crate) fn check_len(self, len: usize) -> Result<()> {
        if len != self.count {
            return Err(Error::InvalidShape(format!(
                "axis buffer len {len}, expected {}",
                self.count
            )));
        }
        Ok(())
    }
}

/// Immutable resident integer indices (one u32 per element). Bounds depend
/// on the operation's axis extent and are validated by the device before use.
#[derive(Clone)]
pub struct GpuIndices {
    pub(crate) allocation: Arc<crate::device_pool::DeviceLease>,
    pub(crate) elements: usize,
}
impl GpuIndices {
    pub fn len(&self) -> usize {
        self.elements
    }
    pub fn is_empty(&self) -> bool {
        self.elements == 0
    }
    pub fn logical_bytes(&self) -> u64 {
        self.elements as u64 * 4
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.allocation.allocation_bytes
    }
}
impl std::fmt::Debug for GpuIndices {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuIndices")
            .field("elements", &self.elements)
            .finish_non_exhaustive()
    }
}

pub(crate) fn integer_words(indices: &[usize]) -> Result<Vec<u32>> {
    let mut words = Vec::new();
    words
        .try_reserve_exact(indices.len())
        .map_err(|e| Error::Internal(format!("index host allocation: {e}")))?;
    for &index in indices {
        words.push(u32::try_from(index).map_err(|_| Error::Overflow)?);
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_axis_extents_and_conversion_checked() {
        let axes = AxisDimensions::new(AxisShape {
            outer: 3,
            axis: 5,
            inner: 7,
        })
        .unwrap();
        assert_eq!(axes.count, 105);
        assert_eq!(axes.with_axis(2).unwrap().count, 42);
        assert!(axes.check_len(104).is_err());
        assert!(AxisDimensions::new(AxisShape {
            outer: 0,
            axis: u32::MAX as usize,
            inner: 2
        })
        .is_err());
        assert_eq!(
            integer_words(&[0, 7, u32::MAX as usize]).unwrap(),
            [0, 7, u32::MAX]
        );
        if usize::BITS > 32 {
            assert!(integer_words(&[usize::MAX]).is_err());
        }
    }
}
