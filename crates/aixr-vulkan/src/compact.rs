use crate::{memory::Allocation, Error, GpuBuffer, Result};
use aixr_precision::{CompactTensor, FloatClass, FloatFormat};
use std::sync::Arc;

/// Device-resident immutable compact IEEE F16/BF16 values. Each pair of
/// logical u16 values occupies a u32 word, low half first; an odd final
/// element has a zero high half. No row padding is inserted.
#[derive(Clone)]
pub struct GpuCompactTensor {
    pub(crate) allocation: Arc<crate::device_pool::DeviceLease>,
    pub(crate) shape: Vec<usize>,
    pub(crate) elements: usize,
    pub(crate) format: FloatFormat,
}
impl GpuCompactTensor {
    /// True only for the same native device range lease.
    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.allocation, &other.allocation)
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn format(&self) -> FloatFormat {
        self.format
    }
    pub fn len(&self) -> usize {
        self.elements
    }
    pub fn is_empty(&self) -> bool {
        self.elements == 0
    }
    pub fn payload_bytes(&self) -> u64 {
        self.elements as u64 * 2
    }
    pub fn packed_word_bytes(&self) -> u64 {
        self.elements.div_ceil(2) as u64 * 4
    }
    /// Includes driver alignment and any empty sentinel.
    pub fn allocation_bytes(&self) -> u64 {
        self.allocation.allocation_bytes
    }
}
impl std::fmt::Debug for GpuCompactTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuCompactTensor")
            .field("shape", &self.shape)
            .field("format", &self.format)
            .field("packed_word_bytes", &self.packed_word_bytes())
            .finish_non_exhaustive()
    }
}

/// Operand storage mode for native compact matrix/vector multiplication.
/// Dense F32 shape comes from the explicit operation dimensions; compact
/// tensor shape is additionally checked against its stored metadata.
#[derive(Debug, Clone, Copy)]
pub enum GpuCompactOperand<'a> {
    Compact(&'a GpuCompactTensor),
    F32(&'a GpuBuffer),
}
impl GpuCompactOperand<'_> {
    pub(crate) fn allocation(&self) -> &Allocation {
        match self {
            Self::Compact(v) => &v.allocation,
            Self::F32(v) => &v.allocation,
        }
    }
    pub(crate) fn tag(self) -> u32 {
        match self {
            Self::F32(_) => 0,
            Self::Compact(v) => match v.format {
                FloatFormat::F16 => 1,
                FloatFormat::Bf16 => 2,
            },
        }
    }
    pub(crate) fn check_shape(self, expected: &[usize], count: usize) -> Result<()> {
        match self {
            Self::Compact(v) if v.shape() != expected || v.len() != count => {
                Err(Error::InvalidShape(format!(
                    "compact operand shape {:?}, expected {expected:?}",
                    v.shape()
                )))
            }
            Self::F32(v) if v.len() != count => Err(Error::InvalidShape(format!(
                "dense operand len {}, expected {count}",
                v.len()
            ))),
            _ => Ok(()),
        }
    }
}

pub(crate) fn validate_compact(tensor: &CompactTensor) -> Result<()> {
    if !matches!(tensor.rank(), 1 | 2) {
        return Err(Error::InvalidShape(
            "compact Vulkan tensor requires rank 1 or 2".into(),
        ));
    }
    // The shader has u32 flat offsets even though the compact buffer's word
    // count is half the element count.
    u32::try_from(tensor.numel()).map_err(|_| Error::Overflow)?;
    for &bits in tensor.bits() {
        match tensor.format().classify(bits) {
            FloatClass::Infinite | FloatClass::QuietNan | FloatClass::SignalingNan => {
                return Err(Error::NonFinite {
                    operation: "compact operand upload",
                })
            }
            FloatClass::Subnormal if tensor.format() == FloatFormat::Bf16 => {
                return Err(Error::Unsupported(
                    "BF16 subnormal arithmetic is not qualified on Vulkan".into(),
                ))
            }
            _ => {}
        }
    }
    Ok(())
}

pub(crate) fn packed_words(bits: &[u16]) -> Result<Vec<u32>> {
    let mut words = Vec::new();
    words
        .try_reserve_exact(bits.len().div_ceil(2))
        .map_err(|e| Error::Internal(format!("compact host allocation: {e}")))?;
    for part in bits.chunks(2) {
        words.push(u32::from(part[0]) | (u32::from(part.get(1).copied().unwrap_or(0)) << 16));
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_words_and_input_domain() {
        assert_eq!(
            packed_words(&[0x1234, 0x5678, 0x9abc]).unwrap(),
            [0x56781234, 0x9abc]
        );
        assert!(validate_compact(
            &CompactTensor::from_bits(FloatFormat::F16, &[3], vec![0x0001, 0x8000, 0x7bff])
                .unwrap()
        )
        .is_ok());
        assert!(matches!(
            validate_compact(&CompactTensor::from_bits(FloatFormat::Bf16, &[1], vec![1]).unwrap()),
            Err(Error::Unsupported(_))
        ));
        for bits in [0x7c00, 0xfc00, 0x7e00, 0x7c01] {
            assert!(matches!(
                validate_compact(
                    &CompactTensor::from_bits(FloatFormat::F16, &[1], vec![bits]).unwrap()
                ),
                Err(Error::NonFinite { .. })
            ));
        }
    }
}
