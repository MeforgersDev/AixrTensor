//! K-block wire format reader. This reads packed scalar values in logical
//! column order directly; no block-sized decoded buffer is allocated.
//! Layout contracts: GGML QK_K=256, type IDs 10–15.
use crate::{Error, Result, Type};
use aixr_precision::F16;

/// A checked view of one immutable 256-value K block. All possible code and
/// coefficient combinations are representable. Non-finite scales preserve
/// their numerical values here; execution callers can require finite scales.
#[derive(Clone, Copy)]
pub struct KBlock<'a> {
    dtype: Type,
    bytes: &'a [u8],
    d: f32,
    min: f32,
}
impl<'a> KBlock<'a> {
    pub fn new(dtype: Type, bytes: &'a [u8]) -> Result<Self> {
        if !dtype.is_k_quantized() || bytes.len() != dtype.block().1 {
            return Err(Error::Invalid("K block length/type"));
        }
        let h = |i: usize| F16::from_bits(u16::from_le_bytes([bytes[i], bytes[i + 1]])).to_f32();
        let (d, min) = match dtype {
            Type::Q2K => (h(80), h(82)),
            Type::Q3K => (h(108), 0.),
            Type::Q4K | Type::Q5K => (h(0), h(2)),
            Type::Q6K => (h(208), 0.),
            Type::Q8K => {
                // GGML's Q8_K includes cached signed 16-element sums used
                // in mixed dot kernels. Upstream's all-zero block path
                // leaves those bytes unspecified; a zero scale makes sums
                // irrelevant. Check metadata for nonzero blocks.
                let d = f32::from_le_bytes(bytes[..4].try_into().expect("checked width"));
                if d != 0. {
                    for g in 0..16 {
                        let expected: i16 = bytes[4 + g * 16..4 + (g + 1) * 16]
                            .iter()
                            .map(|&q| i16::from(q as i8))
                            .sum();
                        let found = i16::from_le_bytes([bytes[260 + 2 * g], bytes[261 + 2 * g]]);
                        if expected != found {
                            return Err(Error::Invalid("Q8_K block sums"));
                        }
                    }
                }
                (d, 0.)
            }
            _ => unreachable!("K format validated"),
        };
        Ok(Self {
            dtype,
            bytes,
            d,
            min,
        })
    }
    pub fn has_finite_scales(&self) -> bool {
        self.d.is_finite()
            && self.min.is_finite()
            && (self.dtype != Type::Q8K
                || self.bytes[4..260]
                    .iter()
                    .all(|&q| (self.d * f32::from(q as i8)).is_finite()))
    }
    pub fn value(&self, i: usize) -> Option<f32> {
        if i >= 256 {
            return None;
        }
        let b = self.bytes;
        let group16 = i / 16;
        let group32 = i / 32;
        let lane = i % 32;
        let page = i / 128;
        let plane = group32 % 4;
        Some(match self.dtype {
            Type::Q2K => {
                let sm = b[group16];
                let code = (b[16 + page * 32 + lane] >> (plane * 2)) & 3;
                (self.d * f32::from(sm & 15)) * f32::from(code) - self.min * f32::from(sm >> 4)
            }
            Type::Q3K => {
                let low4 = (b[96 + group16 % 8] >> (4 * (group16 / 8))) & 15;
                let hi2 = (b[104 + group16 % 4] >> (2 * (group16 / 4))) & 3;
                let scale = i32::from(low4 | (hi2 << 4)) - 32;
                let low2 = i32::from((b[32 + page * 32 + lane] >> (plane * 2)) & 3);
                let sign_correction = if b[lane] & (1 << group32) == 0 { 4 } else { 0 };
                (self.d * scale as f32) * (low2 - sign_correction) as f32
            }
            Type::Q4K | Type::Q5K => {
                // First four coefficients have six contiguous low bits. The
                // last four split their low nibble and the upper two bits.
                let (s, m) = if group32 < 4 {
                    (b[4 + group32] & 63, b[8 + group32] & 63)
                } else {
                    let packed = b[8 + group32];
                    (
                        (packed & 15) | ((b[group32] >> 6) * 16),
                        (packed >> 4) | ((b[4 + group32] >> 6) * 16),
                    )
                };
                let low_base = if self.dtype == Type::Q5K { 48 } else { 16 };
                let low = (b[low_base + (group32 / 2) * 32 + lane] >> ((group32 % 2) * 4)) & 15;
                let high = if self.dtype == Type::Q5K && b[16 + lane] & (1 << group32) != 0 {
                    16
                } else {
                    0
                };
                (self.d * f32::from(s)) * f32::from(low + high) - self.min * f32::from(m)
            }
            Type::Q6K => {
                let low_byte = b[page * 64 + (plane % 2) * 32 + lane];
                let low = (low_byte >> (4 * (plane / 2))) & 15;
                let high = (b[128 + page * 32 + lane] >> (2 * plane)) & 3;
                let code = i32::from(low | (high << 4)) - 32;
                let scale = b[192 + group16] as i8;
                (self.d * f32::from(scale)) * code as f32
            }
            Type::Q8K => self.d * f32::from(b[4 + i] as i8),
            _ => unreachable!("K format validated"),
        })
    }
    /// Ascending logical order, exactly 256 entries.
    pub fn values(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        (0..256).map(|i| self.value(i).expect("in-range K index"))
    }
}
