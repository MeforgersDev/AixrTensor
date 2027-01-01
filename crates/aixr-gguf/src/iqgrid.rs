//! IQ grid wire decoding. Grid bytes are immutable published wire-codebook
//! constants, not an upstream executable algorithm. See wire/NOTICE.
use crate::{Error, Result, Type};
use aixr_precision::F16;

const IQ2_XXS: &[u8; 2048] = include_bytes!("wire/iq2xxs_grid.bin");
const IQ2_XS: &[u8; 4096] = include_bytes!("wire/iq2xs_grid.bin");
const IQ2_S: &[u8; 8192] = include_bytes!("wire/iq2s_grid.bin");
const IQ3_XXS: &[u8; 1024] = include_bytes!("wire/iq3xxs_grid.bin");
const IQ3_S: &[u8; 2048] = include_bytes!("wire/iq3s_grid.bin");
const IQ1: &[u8; 16384] = include_bytes!("wire/iq1s_grid.bin");

#[derive(Clone, Copy)]
pub struct IqGridBlock<'a> {
    dtype: Type,
    bytes: &'a [u8],
    scale: f32,
}
fn word(b: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([b[offset], b[offset + 1]])
}
fn dword(b: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        b[offset..offset + 4]
            .try_into()
            .expect("validated wire block"),
    )
}
fn nibble(b: u8, idx: usize) -> u8 {
    (b >> (4 * idx)) & 15
}
// Seven stored sign bits; parity determines eighth, yielding even sign count.
fn even_signs(v: u8) -> u8 {
    v | (((v.count_ones() & 1) as u8) << 7)
}
fn sign(v: u8, i: usize) -> f32 {
    if v & (1 << i) != 0 {
        -1.0
    } else {
        1.0
    }
}
impl<'a> IqGridBlock<'a> {
    pub fn new(dtype: Type, bytes: &'a [u8]) -> Result<Self> {
        if !dtype.is_iqgrid() || bytes.len() != dtype.block().1 {
            return Err(Error::Invalid("IQ grid block length/type"));
        }
        let bits = if dtype == Type::Iq1M {
            let mut assembled = 0u16;
            for n in 0..4 {
                assembled |= (word(bytes, 48 + 2 * n) >> 12) << (4 * n);
            }
            assembled
        } else {
            word(bytes, 0)
        };
        Ok(Self {
            dtype,
            bytes,
            scale: F16::from_bits(bits).to_f32(),
        })
    }
    pub fn has_finite_scale(&self) -> bool {
        self.scale.is_finite()
    }
    pub fn value(&self, i: usize) -> Option<f32> {
        if i >= 256 {
            return None;
        }
        let b = self.bytes;
        let d = self.scale;
        let group = i / 32;
        let lane = i % 8;
        let octet = i / 8;
        let within = octet % 4;
        let quartet = i / 4;
        let v = match self.dtype {
            Type::Iq2Xxs => {
                let base = 2 + group * 8;
                let control = dword(b, base + 4);
                let code = b[base + within] as usize;
                let s = even_signs(((control >> (7 * within)) & 127) as u8);
                let local = d * (0.5 + (control >> 28) as f32) * 0.25;
                local * f32::from(IQ2_XXS[code * 8 + lane]) * sign(s, lane)
            }
            Type::Iq2Xs => {
                let code = word(b, 2 + octet * 2);
                let local = d * (0.5 + f32::from(nibble(b[66 + group], within / 2))) * 0.25;
                local
                    * f32::from(IQ2_XS[(code as usize & 511) * 8 + lane])
                    * sign(even_signs((code >> 9) as u8), lane)
            }
            Type::Iq2S => {
                let code =
                    b[2 + octet] as usize + (((b[66 + group] >> (within * 2)) & 3) as usize) * 256;
                let local = d * (0.5 + f32::from(nibble(b[74 + group], within / 2))) * 0.25;
                local * f32::from(IQ2_S[code * 8 + lane]) * sign(b[34 + octet], lane)
            }
            Type::Iq3Xxs => {
                let control = dword(b, 66 + 4 * group);
                let local = d * (0.5 + (control >> 28) as f32) * 0.5;
                let s = even_signs(((control >> (7 * within)) & 127) as u8);
                local * f32::from(IQ3_XXS[(b[2 + quartet] as usize) * 4 + (i % 4)]) * sign(s, lane)
            }
            Type::Iq3S => {
                let code = b[2 + quartet] as usize
                    + (((b[66 + group] >> (quartet % 8)) & 1) as usize) * 256;
                let local = d * f32::from(1 + 2 * nibble(b[106 + group / 2], group % 2));
                local * f32::from(IQ3_S[code * 4 + i % 4]) * sign(b[74 + octet], lane)
            }
            Type::Iq1S => {
                let control = word(b, 34 + group * 2);
                let code = b[2 + octet] as usize + (((control >> (3 * within)) & 7) as usize) * 256;
                let local = d * f32::from(1 + 2 * ((control >> 12) & 7));
                let delta = if control & 0x8000 != 0 { -0.125 } else { 0.125 };
                local * (f32::from(IQ1[code * 8 + lane] as i8) + delta)
            }
            Type::Iq1M => {
                let control = nibble(b[32 + octet / 2], octet % 2);
                let code = b[octet] as usize + ((control & 7) as usize) * 256;
                let local_bits =
                    (word(b, 48 + 2 * (group / 2)) >> (6 * (group % 2) + 3 * (within / 2))) & 7;
                let local = d * f32::from(1 + 2 * local_bits);
                let delta = if control & 8 != 0 { -0.125 } else { 0.125 };
                local * (f32::from(IQ1[code * 8 + lane] as i8) + delta)
            }
            _ => unreachable!("validated IQ type"),
        };
        Some(v)
    }
    pub fn values(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        (0..256).map(|i| self.value(i).expect("bounded index"))
    }
}

#[derive(Clone, Copy, Debug)]
struct Choice {
    cost: f64,
    index: usize,
    signs: u8,
    delta: bool,
}
impl Default for Choice {
    fn default() -> Self {
        Self {
            cost: f64::INFINITY,
            index: 0,
            signs: 0,
            delta: false,
        }
    }
}
// Independent nearest-centroid solver. Sign decisions minimize weighted
// squared error separately for each centroid. For parity-constrained IQ
// formats, changing the cheapest lane is an exact parity correction.
fn positive_grid(grid: &[u8], width: usize, x: &[f32], w: &[f64], scale: f64) -> [Choice; 2] {
    let mut best = [Choice::default(); 2];
    for (index, centroid) in grid.chunks_exact(width).enumerate() {
        let mut cost = 0.;
        let mut signs = 0u8;
        let mut flip = (f64::INFINITY, 0);
        for lane in 0..width {
            let a = f64::from(x[lane]);
            let q = scale * f64::from(centroid[lane]);
            let pos = w[lane] * (a - q).powi(2);
            let neg = w[lane] * (a + q).powi(2);
            if neg < pos {
                signs |= 1 << lane;
            }
            cost += pos.min(neg);
            let penalty = (pos - neg).abs();
            if penalty < flip.0 {
                flip = (penalty, lane);
            }
        }
        let parity = signs.count_ones() as usize & 1;
        if cost < best[parity].cost {
            best[parity] = Choice {
                cost,
                index,
                signs,
                delta: false,
            };
        }
        if cost + flip.0 < best[parity ^ 1].cost {
            best[parity ^ 1] = Choice {
                cost: cost + flip.0,
                index,
                signs: signs ^ (1 << flip.1),
                delta: false,
            };
        }
    }
    best
}
fn minimum(a: Choice, b: Choice) -> Choice {
    if a.cost <= b.cost {
        a
    } else {
        b
    }
}
fn signed_grid(x: &[f32], w: &[f64], scale: f64, delta: bool) -> Choice {
    let adjustment = if delta { -0.125 } else { 0.125 };
    let mut best = Choice::default();
    for (index, word) in IQ1.as_chunks::<8>().0.iter().enumerate() {
        let cost = x
            .iter()
            .zip(w)
            .zip(word)
            .map(|((&x, &w), &code)| {
                let q = scale * (f64::from(code as i8) + adjustment);
                w * (f64::from(x) - q).powi(2)
            })
            .sum();
        if cost < best.cost {
            best = Choice {
                cost,
                index,
                signs: 0,
                delta,
            };
        }
    }
    best
}
fn select_octet(dtype: Type, x: &[f32], w: &[f64], scale: f64, delta: Option<bool>) -> [Choice; 2] {
    match dtype {
        Type::Iq2Xxs | Type::Iq2Xs | Type::Iq2S => {
            let grid = match dtype {
                Type::Iq2Xxs => IQ2_XXS.as_slice(),
                Type::Iq2Xs => IQ2_XS.as_slice(),
                _ => IQ2_S.as_slice(),
            };
            let c = positive_grid(grid, 8, x, w, scale);
            [
                if dtype == Type::Iq2S {
                    minimum(c[0], c[1])
                } else {
                    c[0]
                },
                Choice {
                    cost: 0.,
                    ..Default::default()
                },
            ]
        }
        Type::Iq3Xxs | Type::Iq3S => {
            let grid = if dtype == Type::Iq3Xxs {
                IQ3_XXS.as_slice()
            } else {
                IQ3_S.as_slice()
            };
            let a = positive_grid(grid, 4, &x[..4], &w[..4], scale);
            let b = positive_grid(grid, 4, &x[4..], &w[4..], scale);
            if dtype == Type::Iq3Xxs {
                if a[0].cost + b[0].cost <= a[1].cost + b[1].cost {
                    [a[0], b[0]]
                } else {
                    [a[1], b[1]]
                }
            } else {
                [minimum(a[0], a[1]), minimum(b[0], b[1])]
            }
        }
        Type::Iq1S | Type::Iq1M => {
            let a = if let Some(delta) = delta {
                signed_grid(x, w, scale, delta)
            } else {
                minimum(
                    signed_grid(x, w, scale, false),
                    signed_grid(x, w, scale, true),
                )
            };
            [
                a,
                Choice {
                    cost: 0.,
                    ..Default::default()
                },
            ]
        }
        _ => unreachable!("validated IQ type"),
    }
}
fn local_gain(dtype: Type, code: usize) -> f64 {
    match dtype {
        Type::Iq2Xxs | Type::Iq2Xs | Type::Iq2S => (code as f64 + 0.5) / 4.,
        Type::Iq3Xxs => (code as f64 + 0.5) / 2.,
        _ => (2 * code + 1) as f64,
    }
}
fn local_span(dtype: Type) -> usize {
    match dtype {
        Type::Iq2Xs | Type::Iq2S | Type::Iq1M => 16,
        _ => 32,
    }
}
fn scale_codes(dtype: Type) -> usize {
    match dtype {
        Type::Iq1S | Type::Iq1M => 8,
        _ => 16,
    }
}
fn set_u16(out: &mut [u8], offset: usize, value: u16) {
    out[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}
fn or_u16(out: &mut [u8], offset: usize, bits: u16) {
    set_u16(out, offset, word(out, offset) | bits)
}
fn or_u32(out: &mut [u8], offset: usize, bits: u32) {
    let v = dword(out, offset) | bits;
    out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
}
fn pack_local(
    dtype: Type,
    group: usize,
    scale: usize,
    delta: bool,
    choices: &[[Choice; 2]],
    out: &mut [u8],
) {
    let first = group * local_span(dtype) / 8;
    for (lane, c) in choices.iter().enumerate() {
        let oct = first + lane;
        let block = oct / 4;
        let lane = oct % 4;
        match dtype {
            Type::Iq2Xxs => {
                out[2 + block * 8 + lane] = c[0].index as u8;
                or_u32(
                    out,
                    6 + block * 8,
                    (u32::from(c[0].signs & 127) << (7 * lane)) | ((scale as u32) << 28),
                );
            }
            Type::Iq2Xs => {
                set_u16(
                    out,
                    2 + oct * 2,
                    c[0].index as u16 | (u16::from(c[0].signs & 127) << 9),
                );
                out[66 + block] |= (scale as u8) << (4 * (lane / 2));
            }
            Type::Iq2S => {
                out[2 + oct] = c[0].index as u8;
                out[34 + oct] = c[0].signs;
                out[66 + block] |= ((c[0].index >> 8) as u8) << (2 * lane);
                out[74 + block] |= (scale as u8) << (4 * (lane / 2));
            }
            Type::Iq3Xxs => {
                out[2 + oct * 2] = c[0].index as u8;
                out[3 + oct * 2] = c[1].index as u8;
                let signs = c[0].signs | (c[1].signs << 4);
                or_u32(
                    out,
                    66 + block * 4,
                    (u32::from(signs & 127) << (7 * lane)) | ((scale as u32) << 28),
                );
            }
            Type::Iq3S => {
                out[2 + oct * 2] = c[0].index as u8;
                out[3 + oct * 2] = c[1].index as u8;
                out[66 + block] |= ((c[0].index >> 8) as u8) << (2 * lane);
                out[66 + block] |= ((c[1].index >> 8) as u8) << (2 * lane + 1);
                out[74 + oct] = c[0].signs | (c[1].signs << 4);
                out[106 + block / 2] |= (scale as u8) << (4 * (block % 2));
            }
            Type::Iq1S => {
                out[2 + oct] = c[0].index as u8;
                or_u16(
                    out,
                    34 + 2 * block,
                    (((c[0].index >> 8) as u16) << (3 * lane))
                        | ((scale as u16) << 12)
                        | ((delta as u16) << 15),
                );
            }
            Type::Iq1M => {
                out[oct] = c[0].index as u8;
                out[32 + oct / 2] |=
                    (((c[0].index >> 8) as u8) | ((c[0].delta as u8) << 3)) << (4 * (oct % 2));
                or_u16(
                    out,
                    48 + 2 * (block / 2),
                    (scale as u16) << (6 * (block % 2) + 3 * (lane / 2)),
                );
            }
            _ => unreachable!("validated IQ type"),
        }
    }
}
fn fit_at_scale(dtype: Type, x: &[f32], w: &[f64], bits: u16) -> Result<(f64, Vec<u8>)> {
    let d = f64::from(F16::from_bits(bits).to_f32());
    if !d.is_finite() {
        return Err(Error::Invalid("IQ nonfinite scale"));
    }
    let mut out = vec![0; dtype.block().1];
    if dtype == Type::Iq1M {
        for j in 0..4 {
            or_u16(&mut out, 48 + 2 * j, ((bits >> (4 * j)) & 15) << 12);
        }
    } else {
        set_u16(&mut out, 0, bits);
    }
    for (group, (values, weights)) in x
        .chunks_exact(local_span(dtype))
        .zip(w.chunks_exact(local_span(dtype)))
        .enumerate()
    {
        let mut best = (f64::INFINITY, 0, false, Vec::new());
        for code in 0..scale_codes(dtype) {
            let scale = d * local_gain(dtype, code);
            let deltas: &[Option<bool>] = if dtype == Type::Iq1S {
                &[Some(false), Some(true)]
            } else {
                &[None]
            };
            for &delta in deltas {
                let choices: Vec<_> = values
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .zip(weights.as_chunks::<8>().0.iter())
                    .map(|(x, w)| select_octet(dtype, x, w, scale, delta))
                    .collect();
                let cost = choices.iter().flat_map(|c| c.iter()).map(|c| c.cost).sum();
                if cost < best.0 {
                    best = (cost, code, delta.unwrap_or(false), choices);
                }
            }
        }
        pack_local(dtype, group, best.1, best.2, &best.3, &mut out);
    }
    // Score actual wire-reconstructed binary32 values, not the fitting
    // approximation, so reported loss and scale decisions match execution.
    let cost = IqGridBlock::new(dtype, &out)?
        .values()
        .zip(x)
        .zip(w)
        .map(|((q, &x), &w)| w * (f64::from(x) - f64::from(q)).powi(2))
        .sum();
    Ok((cost, out))
}
/// Native deterministic weighted IQ grid encoder. Exhaustive local centroid
/// and scale search, with three independently fitted global binary16 scales.
/// The finite discrete search is a quality/latency tradeoff and does not
/// claim parity with the external quantizer's error-optimality.
pub(crate) fn encode(dtype: Type, x: &[f32], w: &[f64], out: &mut [u8]) -> Result<()> {
    let max = x.iter().map(|v| f64::from(*v).abs()).fold(0., f64::max);
    if max == 0. {
        out.fill(0);
        return Ok(());
    }
    let max_centroid = match dtype {
        Type::Iq2Xxs | Type::Iq2Xs | Type::Iq2S => 43.,
        Type::Iq3Xxs => 62.,
        Type::Iq3S => 15.,
        Type::Iq1S | Type::Iq1M => 1.125,
        _ => return Err(Error::Invalid("IQ format")),
    };
    let nominal = max / (max_centroid * local_gain(dtype, scale_codes(dtype) - 1));
    let mut best = (f64::INFINITY, Vec::new());
    for factor in [0.75, 1.0, 1.35] {
        let h = F16::from_f32((nominal * factor) as f32);
        if !h.to_f32().is_finite() {
            continue;
        }
        let candidate = fit_at_scale(dtype, x, w, h.to_bits())?;
        if candidate.0 < best.0 {
            best = candidate;
        }
    }
    if best.1.len() != out.len() {
        return Err(Error::Invalid("IQ scale or error overflow"));
    }
    out.copy_from_slice(&best.1);
    Ok(())
}
