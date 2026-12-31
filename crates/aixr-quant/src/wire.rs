//! Canonical little-endian packed tensor encoding v1.
//! Header: 8-byte magic, format u8, granularity u8, rank u16, reserved u32,
//! block size u64 (0 for per-row), scale count u64, payload length u64;
//! followed by rank u64 dimensions, F32 scales, raw packed bytes and
//! IEEE CRC32. CRC is accidental corruption detection, not authentication.

use crate::layout::{add, mul, Layout};
use crate::{reserved, Granularity, PackedWeights, QuantError, QuantFormat, Result};

const MAGIC: &[u8; 8] = b"AIXRQ01\0";
const FIXED_HEADER: usize = 40;
const CHECKSUM_BYTES: usize = 4;

/// Caller-controlled allocation/size cap for untrusted wire data. The parser
/// verifies layout and compares declared sizes to actual bytes before allocating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireLimits {
    pub max_encoded_bytes: usize,
    pub max_elements: usize,
}
impl Default for WireLimits {
    fn default() -> Self {
        Self {
            max_encoded_bytes: usize::MAX,
            max_elements: usize::MAX,
        }
    }
}
fn invalid(reason: &str) -> QuantError {
    QuantError::InvalidEncoding(reason.into())
}
fn usize_from(bytes: [u8; 8]) -> Result<usize> {
    usize::try_from(u64::from_le_bytes(bytes)).map_err(|_| QuantError::Overflow)
}
fn push_usize(out: &mut Vec<u8>, value: usize) -> Result<()> {
    let value = u64::try_from(value).map_err(|_| QuantError::Overflow)?;
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}
fn wire_len(layout: &Layout) -> Result<usize> {
    let shape = mul(layout.shape.len(), 8)?;
    let scales = mul(layout.scale_count, 4)?;
    let len = add(
        add(
            add(add(FIXED_HEADER, shape)?, scales)?,
            layout.payload_bytes,
        )?,
        CHECKSUM_BYTES,
    )?;
    if len > isize::MAX as usize {
        return Err(QuantError::Overflow);
    }
    Ok(len)
}
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

impl PackedWeights {
    /// Number of bytes in the canonical serialized artifact (including
    /// format/shape metadata and checksum).
    pub fn encoded_len(&self) -> Result<usize> {
        wire_len(&self.layout)
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let len = self.encoded_len()?;
        let mut out = reserved(len)?;
        out.extend_from_slice(MAGIC);
        out.push(self.format.tag());
        let block = match self.granularity {
            Granularity::PerRow => {
                out.push(0);
                0
            }
            Granularity::PerBlock { block_size } => {
                out.push(1);
                block_size
            }
        };
        let rank = u16::try_from(self.shape().len()).map_err(|_| QuantError::Overflow)?;
        out.extend_from_slice(&rank.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        push_usize(&mut out, block)?;
        push_usize(&mut out, self.scales.len())?;
        push_usize(&mut out, self.payload.len())?;
        for &dimension in self.shape() {
            push_usize(&mut out, dimension)?;
        }
        for &scale in &self.scales {
            out.extend_from_slice(&scale.to_le_bytes());
        }
        out.extend_from_slice(&self.payload);
        let checksum = crc32(&out);
        out.extend_from_slice(&checksum.to_le_bytes());
        debug_assert_eq!(out.len(), len);
        Ok(out)
    }

    /// Strict parser for the v1 wire format. For untrusted inputs use
    /// from_bytes_with_limits to enforce application-specific size caps.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_with_limits(bytes, WireLimits::default())
    }

    pub fn from_bytes_with_limits(bytes: &[u8], limits: WireLimits) -> Result<Self> {
        if bytes.len() > limits.max_encoded_bytes {
            return Err(invalid("encoded size exceeds configured limit"));
        }
        if bytes.len() < FIXED_HEADER + CHECKSUM_BYTES {
            return Err(invalid("truncated header"));
        }
        if &bytes[..8] != MAGIC {
            return Err(invalid("wrong magic or unsupported version"));
        }
        let content_end = bytes.len() - CHECKSUM_BYTES;
        let expected_crc = u32::from_le_bytes(bytes[content_end..].try_into().unwrap());
        if crc32(&bytes[..content_end]) != expected_crc {
            return Err(invalid("checksum mismatch"));
        }
        let format = QuantFormat::from_tag(bytes[8])?;
        let rank = u16::from_le_bytes(bytes[10..12].try_into().unwrap()) as usize;
        if rank == 0 || rank > aixr_core::MAX_RANK {
            return Err(invalid("invalid rank"));
        }
        if bytes[12..16] != [0; 4] {
            return Err(invalid("nonzero reserved header bytes"));
        }
        let block_size = usize_from(bytes[16..24].try_into().unwrap())?;
        let granularity = match bytes[9] {
            0 if block_size == 0 => Granularity::PerRow,
            1 if block_size != 0 => Granularity::PerBlock { block_size },
            _ => return Err(invalid("invalid granularity/block size")),
        };
        let declared_scales = usize_from(bytes[24..32].try_into().unwrap())?;
        let declared_payload = usize_from(bytes[32..40].try_into().unwrap())?;
        let shape_end = add(FIXED_HEADER, mul(rank, 8)?)?;
        if shape_end > content_end {
            return Err(invalid("truncated shape"));
        }
        let mut shape = reserved(rank)?;
        for chunk in bytes[FIXED_HEADER..shape_end].as_chunks::<8>().0 {
            shape.push(usize_from(*chunk)?);
        }
        let layout = Layout::new(&shape, format, granularity)?;
        if layout.elements > limits.max_elements {
            return Err(invalid("logical element count exceeds configured limit"));
        }
        if declared_scales != layout.scale_count || declared_payload != layout.payload_bytes {
            return Err(invalid("declared scale/payload count does not match shape"));
        }
        if wire_len(&layout)? != bytes.len() {
            return Err(invalid("truncated or trailing payload bytes"));
        }
        let scales_end = add(shape_end, mul(layout.scale_count, 4)?)?;
        let mut scales = reserved(layout.scale_count)?;
        for chunk in bytes[shape_end..scales_end].as_chunks::<4>().0 {
            scales.push(f32::from_le_bytes(*chunk));
        }
        let mut payload = reserved(layout.payload_bytes)?;
        payload.extend_from_slice(&bytes[scales_end..content_end]);
        Self::from_validated_parts(format, granularity, layout, scales, payload)
    }
}

#[cfg(test)]
mod tests {
    use super::crc32;
    #[test]
    fn standard_crc32_golden() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }
}
