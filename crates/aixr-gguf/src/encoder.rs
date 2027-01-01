//! Independent GGML wire-compatible encoders. Scale fitting is deliberately
//! independent of GGML's implementation; the format, not upstream rounding
//! policy or quantization quality, is the interoperable contract.
use crate::{Error, KBlock, Result, Type};
use aixr_precision::{Bf16, F16};

pub fn decode_block(dtype: Type, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    let (n, b) = dtype.block();
    if bytes.len() != b || out.len() != n {
        return Err(Error::Invalid("block length"));
    }
    let half = |i: usize| F16::from_bits(u16::from_le_bytes([bytes[i], bytes[i + 1]])).to_f32();
    match dtype {
        Type::F32 => out[0] = f32::from_bits(u32::from_le_bytes(bytes.try_into().unwrap())),
        Type::F16 => out[0] = half(0),
        Type::Bf16 => {
            out[0] = Bf16::from_bits(u16::from_le_bytes(bytes.try_into().unwrap())).to_f32()
        }
        Type::Q4_0 => {
            let d = half(0);
            for (i, x) in out.iter_mut().enumerate() {
                *x = d * (i32::from((bytes[2 + i % 16] >> (4 * (i / 16))) & 15) - 8) as f32;
            }
        }
        Type::Q8_0 => {
            let d = half(0);
            for (x, &q) in out.iter_mut().zip(&bytes[2..]) {
                *x = d * f32::from(q as i8);
            }
        }
        Type::Iq2Xxs
        | Type::Iq2Xs
        | Type::Iq3Xxs
        | Type::Iq1S
        | Type::Iq3S
        | Type::Iq2S
        | Type::Iq1M => {
            for (x, y) in out
                .iter_mut()
                .zip(crate::IqGridBlock::new(dtype, bytes)?.values())
            {
                *x = y;
            }
        }
        Type::Tq1_0 | Type::Tq2_0 | Type::Ptq1_0 | Type::Iq4Nl | Type::Iq4Xs => {
            for (x, y) in out
                .iter_mut()
                .zip(crate::LowBitBlock::new(dtype, bytes)?.values())
            {
                *x = y;
            }
        }
        _ => {
            for (x, y) in out.iter_mut().zip(KBlock::new(dtype, bytes)?.values()) {
                *x = y;
            }
        }
    }
    Ok(())
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeType {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Tq1_0,
    Tq2_0,
    Ptq1_0,
    Iq4Nl,
    Iq4Xs,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq3S,
    Iq2S,
    Iq1M,
}
impl EncodeType {
    pub fn dtype(self) -> Type {
        match self {
            Self::F32 => Type::F32,
            Self::F16 => Type::F16,
            Self::Bf16 => Type::Bf16,
            Self::Q4_0 => Type::Q4_0,
            Self::Q8_0 => Type::Q8_0,
            Self::Q2K => Type::Q2K,
            Self::Q3K => Type::Q3K,
            Self::Q4K => Type::Q4K,
            Self::Q5K => Type::Q5K,
            Self::Q6K => Type::Q6K,
            Self::Tq1_0 => Type::Tq1_0,
            Self::Tq2_0 => Type::Tq2_0,
            Self::Ptq1_0 => Type::Ptq1_0,
            Self::Iq4Nl => Type::Iq4Nl,
            Self::Iq4Xs => Type::Iq4Xs,
            Self::Iq2Xxs => Type::Iq2Xxs,
            Self::Iq2Xs => Type::Iq2Xs,
            Self::Iq3Xxs => Type::Iq3Xxs,
            Self::Iq1S => Type::Iq1S,
            Self::Iq3S => Type::Iq3S,
            Self::Iq2S => Type::Iq2S,
            Self::Iq1M => Type::Iq1M,
        }
    }
    pub fn file_type(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Bf16 => 32,
            Self::Q4_0 => 2,
            Self::Q8_0 => 7,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 14,
            Self::Q5K => 16,
            Self::Q6K => 18,
            Self::Tq1_0 => 36,
            Self::Tq2_0 => 37,
            Self::Ptq1_0 => 143,
            Self::Iq4Nl => 25,
            Self::Iq4Xs => 30,
            Self::Iq2Xxs => 19,
            Self::Iq2Xs => 20,
            Self::Iq3Xxs => 23,
            Self::Iq1S => 24,
            Self::Iq3S => 26,
            Self::Iq2S => 28,
            Self::Iq1M => 31,
        }
    }
}
impl std::str::FromStr for EncodeType {
    type Err = Error;
    fn from_str(x: &str) -> Result<Self> {
        Ok(match x {
            "f32" => Self::F32,
            "f16" => Self::F16,
            "bf16" => Self::Bf16,
            "q4_0" => Self::Q4_0,
            "q8_0" => Self::Q8_0,
            "q2k" => Self::Q2K,
            "q3k" => Self::Q3K,
            "q4k" => Self::Q4K,
            "q5k" => Self::Q5K,
            "q6k" => Self::Q6K,
            "tq1_0" => Self::Tq1_0,
            "tq2_0" => Self::Tq2_0,
            "ptq1_0" => Self::Ptq1_0,
            "iq4_nl" => Self::Iq4Nl,
            "iq4_xs" => Self::Iq4Xs,
            "iq2_xxs" => Self::Iq2Xxs,
            "iq2_xs" => Self::Iq2Xs,
            "iq3_xxs" => Self::Iq3Xxs,
            "iq1_s" => Self::Iq1S,
            "iq3_s" => Self::Iq3S,
            "iq2_s" => Self::Iq2S,
            "iq1_m" => Self::Iq1M,

            _ => return Err(Error::Invalid("encode dtype")),
        })
    }
}
fn half(value: f64) -> Result<(u16, f64)> {
    let h = F16::from_f32(value as f32);
    let d = f64::from(h.to_f32());
    if d.is_finite() {
        Ok((h.to_bits(), d))
    } else {
        Err(Error::Invalid("half scale overflow"))
    }
}
fn put_half(out: &mut [u8], i: usize, v: u16) {
    out[i..i + 2].copy_from_slice(&v.to_le_bytes())
}
fn metric(x: &[f32], w: &[f64], q: impl Fn(usize) -> f64) -> f64 {
    x.iter()
        .zip(w)
        .enumerate()
        .map(|(i, (&x, &w))| {
            let e = f64::from(x) - q(i);
            w * e * e
        })
        .sum()
}
fn code(x: f64, d: f64, lo: i32, hi: i32) -> i32 {
    if d == 0. {
        return 0;
    }
    (x / d)
        .round_ties_even()
        .clamp(f64::from(lo), f64::from(hi)) as i32
}
// Fit signed codes with deterministic bounded scale search and weighted
// least-squares refinement. Stored half rounding participates in scoring.
fn signed_fit(x: &[f32], w: &[f64], lo: i32, hi: i32) -> Result<f64> {
    let max = x.iter().copied().fold(0f32, f32::max) as f64;
    let min = x.iter().copied().fold(0f32, f32::min) as f64;
    let start = (max / f64::from(hi)).max(min / f64::from(lo));
    if start == 0. {
        return Ok(0.);
    }
    let mut best = (f64::INFINITY, 0.);
    for step in 0..=12 {
        let mut d = start * (0.70 + f64::from(step) * 0.05);
        for _ in 0..3 {
            let (_, d0) = half(d)?;
            let error = metric(x, w, |i| d0 * f64::from(code(f64::from(x[i]), d0, lo, hi)));
            if error < best.0 {
                best = (error, d0)
            }
            let (a, b) = x.iter().zip(w).fold((0., 0.), |(a, b), (&v, &w)| {
                let q = f64::from(code(f64::from(v), d0, lo, hi));
                (a + w * q * f64::from(v), b + w * q * q)
            });
            if b == 0. || a <= 0. {
                break;
            }
            d = a / b;
        }
    }
    Ok(best.1)
}
// Affine nonnegative minimum magnitude; fit bounded grouped grid.
fn affine_initial(x: &[f32], levels: u8) -> (f64, f64) {
    let min = f64::from(x.iter().copied().fold(0f32, f32::min));
    let max = f64::from(x.iter().copied().fold(0f32, f32::max));
    ((max - min) / f64::from(levels), -min)
}
fn affine_code(x: f32, d: f64, m: f64, max: u8) -> u8 {
    if d == 0. {
        0
    } else {
        ((f64::from(x) + m) / d)
            .round_ties_even()
            .clamp(0., f64::from(max)) as u8
    }
}
fn affine_coeff(
    x: &[f32],
    weights: &[f64],
    d: f64,
    m: f64,
    levels: u8,
    coeff_max: u8,
    ideal: (f64, f64),
) -> (u8, u8) {
    let center_s = if d == 0. {
        0
    } else {
        (ideal.0 / d)
            .round_ties_even()
            .clamp(0., f64::from(coeff_max)) as i32
    };
    let center_m = if m == 0. {
        0
    } else {
        (ideal.1 / m)
            .round_ties_even()
            .clamp(0., f64::from(coeff_max)) as i32
    };
    let mut best = (f64::INFINITY, 0, 0);
    for s in (center_s - 2).max(0)..=(center_s + 2).min(i32::from(coeff_max)) {
        for z in (center_m - 2).max(0)..=(center_m + 2).min(i32::from(coeff_max)) {
            let a = d * f64::from(s);
            let b = m * f64::from(z);
            let error = metric(x, weights, |i| {
                a * f64::from(affine_code(x[i], a, b, levels)) - b
            });
            if error < best.0 {
                best = (error, s as u8, z as u8)
            }
        }
    }
    (best.1, best.2)
}
fn unsigned_group_fit(dtype: Type, x: &[f32], w: &[f64], out: &mut [u8]) -> Result<()> {
    let small = dtype == Type::Q2K;
    let group_size = if small { 16 } else { 32 };
    let n_groups = 256 / group_size;
    let coeff_max = if small { 15 } else { 63 };
    let levels = match dtype {
        Type::Q2K => 3,
        Type::Q4K => 15,
        Type::Q5K => 31,
        _ => unreachable!(),
    };
    let mut ideals = [(0., 0.); 16];
    for (i, chunk) in x.chunks_exact(group_size).enumerate() {
        ideals[i] = affine_initial(chunk, levels);
    }
    let max_s = ideals.iter().map(|p| p.0).fold(0., f64::max);
    let max_m = ideals.iter().map(|p| p.1).fold(0., f64::max);
    let (bits_d, d) = half(max_s / f64::from(coeff_max))?;
    let (bits_m, m) = half(max_m / f64::from(coeff_max))?;
    put_half(out, if small { 80 } else { 0 }, bits_d);
    put_half(out, if small { 82 } else { 2 }, bits_m);
    for (g, &ideal) in ideals[..n_groups].iter().enumerate() {
        let range = g * group_size..(g + 1) * group_size;
        let (s, z) = affine_coeff(
            &x[range.clone()],
            &w[range.clone()],
            d,
            m,
            levels,
            coeff_max,
            ideal,
        );
        if small {
            out[g] = s | (z << 4)
        } else if g < 4 {
            out[4 + g] |= s;
            out[8 + g] |= z;
        } else {
            out[8 + g] = (s & 15) | ((z & 15) << 4);
            out[g] |= (s >> 4) << 6;
            out[4 + g] |= (z >> 4) << 6;
        }
        for i in range {
            let q = affine_code(x[i], d * f64::from(s), m * f64::from(z), levels);
            let lane = i % 32;
            if small {
                out[16 + (i / 128) * 32 + lane] |= q << (2 * ((i / 32) % 4))
            } else {
                let row = i / 32;
                let low_base = if dtype == Type::Q5K { 48 } else { 16 };
                out[low_base + (row / 2) * 32 + lane] |= (q & 15) << (4 * (row % 2));
                if dtype == Type::Q5K && q & 16 != 0 {
                    out[16 + lane] |= 1 << row;
                }
            }
        }
    }
    Ok(())
}
fn signed_group_fit(dtype: Type, x: &[f32], w: &[f64], out: &mut [u8]) -> Result<()> {
    let (lo, hi, max_s) = if dtype == Type::Q3K {
        (-4, 3, 31)
    } else {
        (-32, 31, 127)
    };
    let mut desired = [0f64; 16];
    for (g, c) in x.as_chunks::<16>().0.iter().enumerate() {
        // A grouped scale can exceed the representable FP16 scale because
        // the stored super-block coefficient is smaller by up to 127.
        let a = c.iter().copied().fold(0., f32::max) as f64 / f64::from(hi);
        let b = c.iter().copied().fold(0., f32::min) as f64 / f64::from(lo);
        desired[g] = a.max(b);
    }
    let (bits, d) = half(desired.iter().copied().fold(0., f64::max) / f64::from(max_s))?;
    put_half(out, if dtype == Type::Q3K { 108 } else { 208 }, bits);
    for (g, &ideal) in desired.iter().enumerate() {
        let center = if d == 0. {
            0
        } else {
            (ideal / d).round_ties_even().clamp(0., f64::from(max_s)) as i32
        };
        let xs = &x[g * 16..(g + 1) * 16];
        let ws = &w[g * 16..(g + 1) * 16];
        let mut best = (f64::INFINITY, 0);
        for s in (center - 3).max(0)..=(center + 3).min(max_s) {
            let a = d * f64::from(s);
            let e = metric(xs, ws, |i| a * f64::from(code(f64::from(xs[i]), a, lo, hi)));
            if e < best.0 {
                best = (e, s);
            }
        }
        if dtype == Type::Q3K {
            let s = (best.1 + 32) as u8;
            out[96 + g % 8] |= (s & 15) << (4 * (g / 8));
            out[104 + g % 4] |= (s >> 4) << (2 * (g / 4));
        } else {
            out[192 + g] = best.1 as u8;
        }
        for (i, &value) in x.iter().enumerate().take((g + 1) * 16).skip(g * 16) {
            let q = code(f64::from(value), d * f64::from(best.1), lo, hi);
            let lane = i % 32;
            let page = i / 128;
            let plane = (i / 32) % 4;
            if dtype == Type::Q3K {
                out[32 + page * 32 + lane] |= ((q & 3) as u8) << (plane * 2);
                if q >= 0 {
                    out[lane] |= 1 << (i / 32);
                }
            } else {
                let q = (q + 32) as u8;
                out[page * 64 + (plane % 2) * 32 + lane] |= (q & 15) << (4 * (plane / 2));
                out[128 + page * 32 + lane] |= (q >> 4) << (2 * plane);
            }
        }
    }
    Ok(())
}
/// Independent encoder. Weights are finite nonnegative importance values
/// (all-zero fitting falls back to uniform importance). Zero-weight
/// coordinates still participate in scale range and absolute error checks.
pub fn encode_block(format: EncodeType, x: &[f32], weights: &[f64], out: &mut [u8]) -> Result<()> {
    let dtype = format.dtype();
    let (n, b) = dtype.block();
    if x.len() != n
        || weights.len() != n
        || out.len() != b
        || x.iter().any(|x| !x.is_finite())
        || weights
            .iter()
            .any(|w| !w.is_finite() || *w < 0. || *w > 1e100)
    {
        return Err(Error::Invalid("encoder inputs"));
    }
    // Unobserved all-zero calibration ranges use uniform weights for scale
    // fitting, never an unqualified zero loss.
    let uniform = [1.; 256];
    let w = if weights.iter().all(|&w| w == 0.) {
        &uniform[..n]
    } else {
        weights
    };
    out.fill(0);
    match dtype {
        Type::F32 => out.copy_from_slice(&x[0].to_le_bytes()),
        Type::F16 => put_half(out, 0, half(f64::from(x[0]))?.0),
        Type::Bf16 => {
            let h = Bf16::from_f32(x[0]);
            if !h.to_f32().is_finite() {
                return Err(Error::Invalid("bf16 overflow"));
            }
            put_half(out, 0, h.to_bits());
        }
        Type::Q4_0 | Type::Q8_0 => {
            let (lo, hi) = if dtype == Type::Q4_0 {
                (-8, 7)
            } else {
                (-127, 127)
            };
            let s = signed_fit(x, w, lo, hi)?;
            put_half(out, 0, half(s)?.0);
            for (i, &v) in x.iter().enumerate() {
                let q = code(f64::from(v), s, lo, hi);
                if dtype == Type::Q4_0 {
                    out[2 + i % 16] |= ((q + 8) as u8) << (4 * (i / 16));
                } else {
                    out[i + 2] = (q as i8) as u8;
                }
            }
        }
        Type::Q2K | Type::Q4K | Type::Q5K => unsigned_group_fit(dtype, x, w, out)?,
        Type::Q3K | Type::Q6K => signed_group_fit(dtype, x, w, out)?,
        Type::Tq1_0 | Type::Tq2_0 | Type::Ptq1_0 | Type::Iq4Nl | Type::Iq4Xs => {
            crate::lowbit::encode(dtype, x, w, out)?
        }
        Type::Iq2Xxs
        | Type::Iq2Xs
        | Type::Iq3Xxs
        | Type::Iq1S
        | Type::Iq3S
        | Type::Iq2S
        | Type::Iq1M => crate::iqgrid::encode(dtype, x, w, out)?,
        Type::Q8K => unreachable!("activation-only format"),
    }
    Ok(())
}
