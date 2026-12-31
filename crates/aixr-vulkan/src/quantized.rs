use crate::{Error, GpuBuffer, Result};
use aixr_quant::{PackedWeights, QuantFormat};
use std::sync::Arc;

/// Checked metadata for a canonical contiguous output-row [N,K] weight.
#[derive(Debug, Clone, Copy)]
pub(crate) struct QuantLayout {
    pub(crate) rows: u32,
    pub(crate) columns: u32,
    pub(crate) block_size: u32,
    pub(crate) blocks_per_row: u32,
    pub(crate) row_bytes: u32,
    pub(crate) full_block_bytes: u32,
    pub(crate) bits: u32,
}
impl QuantLayout {
    pub(crate) fn new(weights: &PackedWeights) -> Result<Self> {
        if weights.shape().len() != 2 {
            return Err(Error::InvalidShape(
                "packed Vulkan weights must be rank 2 [N,K]".into(),
            ));
        }
        // If a specified block is larger than the row, the canonical storage
        // contains only its short final block. Clamping does not alter bytes.
        let rows = u32::try_from(weights.rows()).map_err(|_| Error::Overflow)?;
        let columns = u32::try_from(weights.columns()).map_err(|_| Error::Overflow)?;
        let block_size = u32::try_from(weights.block_size().min(weights.columns().max(1)))
            .map_err(|_| Error::Overflow)?;
        let blocks_per_row =
            u32::try_from(weights.blocks_per_row()).map_err(|_| Error::Overflow)?;
        let bits = weights.format().bits() as u32;
        let packed_len = |cells: u32| match bits {
            4 => cells / 2 + cells % 2,
            _ => cells,
        };
        let full_block_bytes = packed_len(block_size);
        let row_bytes = (columns / block_size)
            .checked_mul(full_block_bytes)
            .and_then(|n| n.checked_add(packed_len(columns % block_size)))
            .ok_or(Error::Overflow)?;
        let payload_count = rows.checked_mul(row_bytes).ok_or(Error::Overflow)?;
        let scale_count = rows.checked_mul(blocks_per_row).ok_or(Error::Overflow)?;
        if payload_count as usize != weights.packed_bytes().len()
            || scale_count as usize != weights.scales().len()
        {
            return Err(Error::InvalidShape(
                "canonical packed layout disagrees with device layout".into(),
            ));
        }
        // PackedWeights already proves canonical codes, zero-block invariants
        // and nibble padding. Check the narrower shader F32 decode contract
        // without ever allocating a dequantized dense matrix.
        if scale_count != 0 {
            for row in 0..weights.rows() {
                for block in 0..weights.blocks_per_row() {
                    let view = weights
                        .block(row, block)
                        .map_err(|e| Error::Internal(format!("canonical block: {e}")))?;
                    let scale = view.scale();
                    if scale != 0.0 && !scale.is_normal() {
                        return Err(Error::Unsupported(
                            "subnormal quantized scales are not qualified on Vulkan".into(),
                        ));
                    }
                    for i in 0..view.len() {
                        let code = view
                            .code(i)
                            .map_err(|e| Error::Internal(format!("canonical code: {e}")))?;
                        if !(scale * f32::from(code)).is_finite() {
                            return Err(Error::NonFinite {
                                operation: "quantized weight decode",
                            });
                        }
                    }
                }
            }
        }
        Ok(Self {
            rows,
            columns,
            block_size,
            blocks_per_row,
            row_bytes,
            full_block_bytes,
            bits,
        })
    }
}

/// Persistent immutable packed device weights. Payload retains the canonical
/// byte layout (including per-block Q4 nibble padding), expanded only to the
/// next u32 boundary for Vulkan storage access. Scales are separate native F32.
#[derive(Clone)]
pub struct GpuQuantizedWeights {
    pub(crate) payload: Arc<crate::device_pool::DeviceLease>,
    pub(crate) scales: GpuBuffer,
    pub(crate) layout: QuantLayout,
    pub(crate) payload_bytes: usize,
}
impl GpuQuantizedWeights {
    pub fn rows(&self) -> usize {
        self.layout.rows as usize
    }
    pub fn columns(&self) -> usize {
        self.layout.columns as usize
    }
    pub fn format(&self) -> QuantFormat {
        if self.layout.bits == 4 {
            QuantFormat::Q4
        } else {
            QuantFormat::Q8
        }
    }
    pub fn block_size(&self) -> usize {
        self.layout.block_size as usize
    }
    pub fn blocks_per_row(&self) -> usize {
        self.layout.blocks_per_row as usize
    }
    pub fn payload_bytes(&self) -> u64 {
        self.payload_bytes as u64
    }
    /// Actual transferred payload size, excluding the empty-buffer sentinel.
    pub fn packed_word_bytes(&self) -> u64 {
        (self.payload_bytes.div_ceil(4) as u64) * 4
    }
    pub fn scale_bytes(&self) -> u64 {
        self.scales.logical_bytes()
    }
    pub fn storage_bytes(&self) -> u64 {
        self.packed_word_bytes() + self.scale_bytes()
    }
    /// Vulkan allocation sizes, including driver alignment and empty sentinels.
    pub fn allocation_bytes(&self) -> u64 {
        self.payload
            .allocation_bytes
            .saturating_add(self.scales.allocation_bytes())
    }
}
impl std::fmt::Debug for GpuQuantizedWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuQuantizedWeights")
            .field("layout", &self.layout)
            .field("payload_bytes", &self.payload_bytes)
            .field("storage_bytes", &self.storage_bytes())
            .finish_non_exhaustive()
    }
}

/// Pack raw canonical bytes into shader-visible little-endian u32 words.
/// Padding appears only after the last payload byte, never between rows.
pub(crate) fn payload_words(bytes: &[u8]) -> Result<Vec<u32>> {
    let count = bytes.len().div_ceil(4);
    let mut words = Vec::new();
    words
        .try_reserve_exact(count)
        .map_err(|e| Error::Internal(format!("host packed-word allocation: {e}")))?;
    for chunk in bytes.chunks(4) {
        let mut word = [0; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        words.push(u32::from_le_bytes(word));
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aixr_quant::Granularity;
    #[test]
    fn exact_word_pack_and_layout() {
        assert_eq!(
            payload_words(&[0x12, 0x34, 0x56, 0x78, 0x9a]).unwrap(),
            [0x78563412, 0x9a]
        );
        let packed = PackedWeights::from_packed(
            &[2, 5],
            QuantFormat::Q4,
            Granularity::PerBlock { block_size: 3 },
            vec![1.; 4],
            vec![0x71, 0x09, 0x12, 0x97, 0x07, 0x13],
        )
        .unwrap();
        let l = QuantLayout::new(&packed).unwrap();
        assert_eq!(
            (
                l.row_bytes,
                l.full_block_bytes,
                l.blocks_per_row,
                l.block_size
            ),
            (3, 2, 2, 3)
        );
    }
}
