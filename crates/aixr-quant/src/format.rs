use crate::{QuantError, Result};

/// Symmetric signed quantization code. The most negative representable
/// two's-complement integer is intentionally unused and rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantFormat {
    Q8,
    Q4,
}

impl QuantFormat {
    pub const fn bits(self) -> usize {
        match self {
            Self::Q8 => 8,
            Self::Q4 => 4,
        }
    }
    pub const fn max_code(self) -> i8 {
        match self {
            Self::Q8 => 127,
            Self::Q4 => 7,
        }
    }
    pub const fn min_code(self) -> i8 {
        -self.max_code()
    }
    pub(crate) const fn valid_code(self, code: i8) -> bool {
        code >= self.min_code() && code <= self.max_code()
    }
    pub(crate) fn packed_len(self, cells: usize) -> usize {
        match self {
            Self::Q8 => cells,
            Self::Q4 => cells / 2 + cells % 2,
        }
    }
    pub(crate) fn read(self, bytes: &[u8], index: usize) -> i8 {
        match self {
            Self::Q8 => bytes[index] as i8,
            Self::Q4 => {
                let raw = (bytes[index / 2] >> (4 * (index % 2))) & 0x0f;
                if raw >= 8 {
                    raw as i8 - 16
                } else {
                    raw as i8
                }
            }
        }
    }
    pub(crate) fn write(self, bytes: &mut [u8], index: usize, code: i8) {
        // Validated quantization produces only canonical codes.
        match self {
            Self::Q8 => bytes[index] = code as u8,
            Self::Q4 => {
                let shift = 4 * (index % 2);
                let mask = 0x0f << shift;
                let raw = ((code as u8) & 0x0f) << shift;
                bytes[index / 2] = (bytes[index / 2] & !mask) | raw;
            }
        }
    }
    pub(crate) const fn tag(self) -> u8 {
        match self {
            Self::Q8 => 1,
            Self::Q4 => 2,
        }
    }
    pub(crate) fn from_tag(tag: u8) -> Result<Self> {
        match tag {
            1 => Ok(Self::Q8),
            2 => Ok(Self::Q4),
            _ => Err(QuantError::InvalidEncoding(
                "unknown quantization format".into(),
            )),
        }
    }
}

/// Blocks never cross row boundaries; a row is the final axis of the tensor.
/// PerRow has a single scale per nonempty row. PerBlock can use an arbitrary
/// positive size; short final blocks store only their actual elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Granularity {
    PerRow,
    PerBlock { block_size: usize },
}
impl Granularity {
    pub(crate) fn effective_block(self, columns: usize) -> Result<usize> {
        match self {
            Self::PerRow => Ok(columns.max(1)),
            Self::PerBlock { block_size } if block_size > 0 => Ok(block_size),
            _ => Err(QuantError::InvalidGranularity),
        }
    }
}
