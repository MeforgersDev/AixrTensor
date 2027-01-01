//! Ternary and nonlinear low-bit GGUF wire formats. These are independent
//! bit-index and scale algorithms. The IQ4 reproduction levels are wire
//! constants required to interpret an existing encoded file, not a copied
//! upstream implementation. Actual reference parity uses the linked GGML
//! C type traits independently in the optional conformance runner.
use crate::{Error, Result, Type};
use aixr_precision::F16;

// Public decoding levels for the immutable IQ4 nonlinear wire codebook.
const IQ4_LEVELS: [i16; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
const TERNARY_LEVELS: [i16; 3] = [-1, 0, 1];

/// A borrowed, exact block reader. All encoded code positions can be
/// inspected without materializing a decoded buffer. Non-canonical TQ2
/// code 3 is decoded as +2, exactly as the upstream wire decoder; our
/// encoder never emits that fourth code. Nonfinite half scales are exposed
/// to the container reader and rejected by execution kernels.
#[derive(Clone, Copy)]
pub struct LowBitBlock<'a> {
    dtype: Type,
    bytes: &'a [u8],
    scale: f32,
}
impl<'a> LowBitBlock<'a> {
    pub fn new(dtype: Type, bytes: &'a [u8]) -> Result<Self> {
        if !dtype.is_lowbit() || bytes.len() != dtype.block().1 {
            return Err(Error::Invalid("low-bit block length/type"));
        }
        let offset = if matches!(dtype, Type::Iq4Nl | Type::Iq4Xs) {
            0
        } else {
            bytes.len() - 2
        };
        let scale = F16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32();
        Ok(Self {
            dtype,
            bytes,
            scale,
        })
    }
    pub fn has_finite_scale(&self) -> bool {
        self.scale.is_finite()
    }
    pub fn value(&self, i: usize) -> Option<f32> {
        if i >= self.dtype.block().0 {
            return None;
        }
        let b = self.bytes;
        let value = match self.dtype {
            Type::Iq4Nl => {
                let code = (b[2 + i % 16] >> (4 * (i / 16))) & 15;
                self.scale * IQ4_LEVELS[usize::from(code)] as f32
            }
            Type::Iq4Xs => {
                let group = i / 32;
                let inner = i % 32;
                let high = u16::from_le_bytes([b[2], b[3]]);
                let local = ((u16::from(b[4 + group / 2]) >> (4 * (group % 2))) & 15)
                    | (((high >> (2 * group)) & 3) << 4);
                let weight = (b[8 + group * 16 + inner % 16] >> (4 * (inner / 16))) & 15;
                (self.scale * (i32::from(local) - 32) as f32)
                    * IQ4_LEVELS[usize::from(weight)] as f32
            }
            Type::Tq2_0 => {
                let page = i / 128;
                let code = (b[page * 32 + i % 32] >> (2 * ((i % 128) / 32))) & 3;
                self.scale * (i16::from(code) - 1) as f32
            }
            Type::Tq1_0 | Type::Ptq1_0 => {
                let (octet, trit) = trit_address(self.dtype, i);
                // Fractional base-3 digit of an unsigned /256 interval.
                let shifted = (u32::from(b[octet]) * 3u32.pow(trit as u32)) % 256;
                let digit = (3 * shifted / 256) as i16 - 1;
                self.scale * digit as f32
            }
            _ => unreachable!("checked lowbit type"),
        };
        Some(value)
    }
    pub fn values(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        (0..self.dtype.block().0).map(|i| self.value(i).expect("checked index"))
    }
}
// Five base-3 digits interleaved by the wire lane count. The final
// group is four-digit padded to five. PTQ group128 uses 16 + 8 low
// lanes then two high lanes. TQ group256 uses 32 + 16 then four.
fn stages(dtype: Type) -> [(usize, usize); 3] {
    if dtype == Type::Tq1_0 {
        [(32, 5), (16, 5), (4, 4)]
    } else {
        [(16, 5), (8, 5), (2, 4)]
    }
}
fn trit_address(dtype: Type, mut i: usize) -> (usize, usize) {
    let mut offset = 0;
    for (span, digits) in stages(dtype) {
        let count = span * digits;
        if i < count {
            return (offset + i % span, i / span);
        }
        i -= count;
        offset += span;
    }
    unreachable!("checked logical index")
}
fn scale_bits(scale: f64) -> Result<(u16, f64)> {
    let h = F16::from_f32(scale as f32);
    let v = f64::from(h.to_f32());
    if v.is_finite() {
        Ok((h.to_bits(), v))
    } else {
        Err(Error::Invalid("lowbit scale overflow"))
    }
}
fn nearest(x: f64, scale: f64, levels: &[i16]) -> usize {
    // Independent discrete error minimization over the fixed wire levels.
    let mut chosen = 0;
    let mut cost = f64::INFINITY;
    for (i, &q) in levels.iter().enumerate() {
        let e = (x - scale * f64::from(q)).abs();
        if e < cost {
            cost = e;
            chosen = i;
        }
    }
    chosen
}
fn loss(x: &[f32], w: &[f64], scale: f64, levels: &[i16]) -> f64 {
    x.iter()
        .zip(w)
        .map(|(&x, &w)| {
            let x = f64::from(x);
            let q = nearest(x, scale, levels);
            let e = x - scale * f64::from(levels[q]);
            w * e * e
        })
        .sum()
}
// Deterministic weighted search. Candidate magnitudes based on the input
// extrema, then least-squares refinement of fixed integer assignments.
// No reference quantizer or codebook generation routine is linked here.
fn fit(x: &[f32], w: &[f64], levels: &[i16], signed_scale: bool) -> Result<(u16, f64)> {
    let max = x.iter().map(|v| f64::from(v.abs())).fold(0., f64::max);
    let max_level = levels.iter().map(|v| f64::from(v.abs())).fold(0., f64::max);
    let mut best = scale_bits(0.)?;
    let mut best_loss = loss(x, w, best.1, levels);
    for sign in if signed_scale {
        &[1., -1.][..]
    } else {
        &[1.][..]
    } {
        for i in 1..=32 {
            // Allow both clipping and non-clipped range.
            let candidate = match scale_bits(sign * max / max_level * i as f64 / 16.) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let mut proposal = candidate;
            for _ in 0..3 {
                let l = loss(x, w, proposal.1, levels);
                if l < best_loss {
                    best = proposal;
                    best_loss = l;
                }
                let (num, den) = x.iter().zip(w).fold((0., 0.), |(a, b), (&x, &w)| {
                    let q = f64::from(levels[nearest(f64::from(x), proposal.1, levels)]);
                    (a + w * q * f64::from(x), b + w * q * q)
                });
                if den == 0. {
                    break;
                }
                let scale = num / den;
                if !signed_scale && scale < 0. {
                    break;
                }
                let Ok(next) = scale_bits(scale) else {
                    break;
                };
                if next.0 == proposal.0 {
                    break;
                }
                proposal = next;
            }
        }
    }
    if !best_loss.is_finite() {
        return Err(Error::Invalid("lowbit weighted fit"));
    }
    Ok(best)
}
fn put_nibbles(dst: &mut [u8], x: &[f32], scale: f64) {
    for (i, &v) in x.iter().enumerate() {
        let code = nearest(f64::from(v), scale, &IQ4_LEVELS) as u8;
        dst[i % 16] |= code << (4 * (i / 16));
    }
}
pub(crate) fn encode(dtype: Type, x: &[f32], w: &[f64], out: &mut [u8]) -> Result<()> {
    if !dtype.is_lowbit()
        || x.len() != dtype.block().0
        || w.len() != x.len()
        || out.len() != dtype.block().1
    {
        return Err(Error::Invalid("lowbit encode shape"));
    }
    out.fill(0);
    match dtype {
        Type::Tq1_0 | Type::Ptq1_0 => {
            let (bits, scale) = fit(x, w, &TERNARY_LEVELS, false)?;
            let mut offset = 0;
            let mut base = 0;
            for (span, digits) in stages(dtype) {
                for lane in 0..span {
                    let mut code = 0u32;
                    for trit in 0..digits {
                        let i = base + lane + trit * span;
                        code = 3 * code + nearest(f64::from(x[i]), scale, &TERNARY_LEVELS) as u32;
                    }
                    // The high group encodes four significant trits and
                    // a trailing zero trit, i.e. multiply by 3.
                    if digits == 4 {
                        code *= 3;
                    }
                    out[offset + lane] = (code * 256).div_ceil(243) as u8;
                }
                offset += span;
                base += span * digits;
            }
            out[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
        }
        Type::Tq2_0 => {
            let (bits, scale) = fit(x, w, &TERNARY_LEVELS, false)?;
            for (i, &v) in x.iter().enumerate() {
                let q = nearest(f64::from(v), scale, &TERNARY_LEVELS) as u8;
                out[(i / 128) * 32 + i % 32] |= q << (2 * ((i % 128) / 32));
            }
            out[64..66].copy_from_slice(&bits.to_le_bytes());
        }
        Type::Iq4Nl => {
            let (bits, scale) = fit(x, w, &IQ4_LEVELS, true)?;
            out[0..2].copy_from_slice(&bits.to_le_bytes());
            put_nibbles(&mut out[2..], x, scale);
        }
        Type::Iq4Xs => {
            let mut local = [0.; 8];
            for g in 0..8 {
                local[g] = fit(
                    &x[g * 32..(g + 1) * 32],
                    &w[g * 32..(g + 1) * 32],
                    &IQ4_LEVELS,
                    true,
                )?
                .1;
            }
            let mag = local.iter().map(|v| v.abs()).fold(0., f64::max);
            let (bits, scale) = scale_bits(mag / 31.)?;
            out[..2].copy_from_slice(&bits.to_le_bytes());
            let mut high = 0u16;
            for g in 0..8 {
                let sub = if scale == 0. {
                    0
                } else {
                    (local[g] / scale).round_ties_even().clamp(-32., 31.) as i16
                };
                let wire = (sub + 32) as u16;
                high |= (wire >> 4) << (2 * g);
                out[4 + g / 2] |= ((wire & 15) as u8) << (4 * (g % 2));
                put_nibbles(
                    &mut out[8 + g * 16..8 + (g + 1) * 16],
                    &x[32 * g..32 * (g + 1)],
                    scale * f64::from(sub),
                );
            }
            out[2..4].copy_from_slice(&high.to_le_bytes());
        }
        _ => return Err(Error::Invalid("lowbit format")),
    }
    Ok(())
}
