//! Closed-form normalization adjoints. Forward remains the exact native core
//! operation; recomputing the un-affined value avoids dividing by zero gain.
//! F32 tensors keep their native forward/storage dtype, with F64 widened
//! backward reductions and one rounding when the parent receives its VJP.
use aixr_core::{ops, DType, Error, Layout, Result, Tensor};

pub(crate) struct Config<'a> {
    pub scale: Option<&'a Tensor>,
    pub trailing_axes: usize,
    pub epsilon: f64,
    pub centered: bool,
    pub input_grad: bool,
    pub scale_grad: bool,
    pub bias_grad: bool,
}

pub(crate) struct Adjoints {
    pub input: Option<Tensor>,
    pub scale: Option<Tensor>,
    pub bias: Option<Tensor>,
}

fn zeros(len: usize) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| Error::Allocation("norm gradient buffer".into()))?;
    v.resize(len, 0.);
    Ok(v)
}

/// Return x=m*2^e, with 1<=abs(m)<2 for finite nonzero x.
/// Normalizing subnormals by an exact power of two avoids logarithm error.
fn split(x: f64) -> (f64, i32) {
    if x == 0. || !x.is_finite() {
        return (x, 0);
    }
    let bits = x.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    if exponent == 0 {
        let (m, e) = split(x * 18_014_398_509_481_984.); // 2^54
        return (m, e - 54);
    }
    let m = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1023_u64 << 52));
    (m, exponent - 1023)
}

/// Reassemble a scaled finite value with correct normal/subnormal ranges.
/// Exponent arithmetic happens before multiplication, so an intermediate
/// product need not fit a double if the final derivative does.
fn join(m: f64, e: i32) -> f64 {
    if m == 0. || !m.is_finite() {
        return m;
    }
    let (m, adjustment) = split(m);
    let e = e + adjustment;
    if e > 1023 {
        f64::INFINITY.copysign(m)
    } else if e >= -1022 {
        m * f64::from_bits(((e + 1023) as u64) << 52)
    } else if e >= -1074 {
        m * f64::from_bits(1_u64 << (e + 1074))
    } else if e == -1075 {
        // Half a minimum subnormal: ties-to-even when abs(m)==1.
        (m * 0.5) * f64::from_bits(1)
    } else {
        0_f64.copysign(m)
    }
}

fn product(a: f64, b: f64) -> (f64, i32) {
    if a == 0. || b == 0. || !a.is_finite() || !b.is_finite() {
        return (a * b, 0);
    }
    let (a, ea) = split(a);
    let (b, eb) = split(b);
    let (m, correction) = split(a * b);
    (m, ea + eb + correction)
}

/// Numerically stable population standard deviation in a scaled domain.
/// Center differences around a sample before dividing (near-constant lanes)
/// and fall back to differences of scaled values on opposite-sign overflow.
/// Epsilon enters via hypot instead of squaring an already tiny ratio.
fn inverse_std(row: &[f64], root_eps: f64, centered: bool) -> f64 {
    if row.iter().any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    if centered && row.iter().all(|&x| x == row[0]) {
        return root_eps.recip();
    }
    let magnitude = row.iter().fold(root_eps, |m, x| m.max(x.abs()));
    let n = row.len() as f64;
    let mut mean = 0.;
    let mut sum = 0.;
    if centered {
        let anchor = row[0];
        for (i, &x) in row.iter().enumerate() {
            let delta = x - anchor;
            let p = if delta.is_finite() {
                delta / magnitude
            } else {
                x / magnitude - anchor / magnitude
            };
            let delta = p - mean;
            mean += delta / (i + 1) as f64;
            sum += delta * (p - mean);
        }
    } else {
        for &x in row {
            let p = x / magnitude;
            sum += p * p;
        }
    }
    let denom = (sum / n).max(0.).sqrt().hypot(root_eps / magnitude);
    if denom <= 1. {
        // Product cannot overflow. It is at least sqrt(epsilon) up to
        // rounding error, including when epsilon is subnormal.
        (magnitude * denom).recip()
    } else {
        // Avoid overflowing the standard deviation before inversion.
        magnitude.recip() / denom
    }
}

/// Sum the two projections used by the adjoint in a bounded domain. Weighted
/// gradients are represented relative to the largest product exponent, so
/// g*gain need not itself be representable as a double.
fn projections(h: &[(f64, i32)], y: &[f64], exponent: i32, centered: bool) -> (f64, f64) {
    let count = y.len() as f64;
    let mut mean = 0.;
    let mut correlation = 0.;
    for (&(m, e), &v) in h.iter().zip(y) {
        let scaled = join(m, e - exponent);
        if centered {
            mean += scaled / count;
        }
        correlation += scaled * v / count;
    }
    (mean, correlation)
}

struct Row<'a> {
    x: &'a [f64],
    g: &'a [f64],
    y: &'a [f64],
    gain: Option<&'a [f64]>,
    root_eps: f64,
    centered: bool,
}

fn row_input_grad(row: Row<'_>, h: &mut [(f64, i32)], dx: &mut [f64]) {
    let Row {
        x,
        g,
        y,
        gain,
        root_eps,
        centered,
    } = row;
    let inv = inverse_std(x, root_eps, centered);
    if !inv.is_finite() || y.iter().any(|x| !x.is_finite()) {
        dx.fill(f64::NAN);
        return;
    }
    let mut exponent = i32::MIN;
    for (i, &g) in g.iter().enumerate() {
        h[i] = product(g, gain.map_or(1., |s| s[i]));
        let (m, e) = h[i];
        if !m.is_finite() {
            dx.fill(f64::NAN);
            return;
        }
        if m != 0. {
            exponent = exponent.max(e);
        }
    }
    if exponent == i32::MIN {
        dx.fill(0.);
        return;
    }

    // A single-element layer has identically zero normalized output. For
    // scalar RMS, the derivative is eps/std^3; computing 1-y*y may cancel
    // the entire nonzero result when epsilon is tiny relative to x*x.
    if x.len() == 1 {
        if centered {
            dx[0] = 0.;
        } else {
            let (h, eh) = h[0];
            let (r, er) = split(root_eps);
            let (s, es) = split(inv);
            dx[0] = join(h * r * r * s * s * s, eh + 2 * er + 3 * es);
        }
        return;
    }

    let (mean, correlation) = projections(h, y, exponent, centered);
    let (s, es) = split(inv);
    for i in 0..x.len() {
        let (m, e) = h[i];
        // y is the normalized (not affine-transformed) forward value.
        // Layer: dx=(h-mean(h)-y*mean(h*y))/std.
        // RMS:   dx=(h-y*mean(h*y))/std.
        let projected = join(m, e - exponent) - mean - y[i] * correlation;
        dx[i] = join(projected * s, exponent + es);
    }
}

pub(crate) fn backward(x: &Tensor, grad: &Tensor, cfg: Config<'_>) -> Result<Adjoints> {
    // Metadata was validated by the native core forward before the Tape
    // recorded this node; shapes and every value snapshot remain immutable.
    let shape = x.shape();
    let suffix = &shape[shape.len() - cfg.trailing_axes..];
    let mut out = Adjoints {
        input: None,
        scale: None,
        bias: None,
    };
    if x.numel() == 0 {
        // Empty batch: no lane execution, all connected gradients are zeros
        // (including nonempty affine parameters).
        if cfg.input_grad {
            out.input = Some(Tensor::zeros(shape, grad.dtype())?);
        }
        if cfg.scale_grad {
            out.scale = Some(Tensor::zeros(suffix, grad.dtype())?);
        }
        if cfg.bias_grad {
            out.bias = Some(Tensor::zeros(suffix, grad.dtype())?);
        }
        return Ok(out);
    }

    let width = Layout::checked_numel(suffix)?;
    let g = grad.to_vec_f64()?;
    let dtype = grad.dtype();
    let promoted = x.cast(dtype)?;
    let root_eps = if dtype == DType::F32 {
        f64::from((cfg.epsilon as f32).sqrt())
    } else {
        cfg.epsilon.sqrt()
    };
    // Native core recomputation also covers zero gain and mixed-dtype
    // operands. The same dtype is used even when only bias causes promotion.
    let normalized = if cfg.input_grad || cfg.scale_grad {
        if cfg.centered {
            ops::layer_norm(&promoted, cfg.trailing_axes, cfg.epsilon, None, None)?
        } else {
            ops::rms_norm(&promoted, cfg.trailing_axes, cfg.epsilon, None)?
        }
        .to_vec_f64()?
    } else {
        Vec::new()
    };
    if cfg.input_grad {
        let values = promoted.to_vec_f64()?;
        let gain = cfg.scale.map(Tensor::to_vec_f64).transpose()?;
        let mut dx = zeros(x.numel())?;
        let mut h = Vec::new();
        h.try_reserve_exact(width)
            .map_err(|_| Error::Allocation("norm gradient projection".into()))?;
        h.resize(width, (0., 0));
        for (((x, g), y), dx) in values
            .chunks_exact(width)
            .zip(g.chunks_exact(width))
            .zip(normalized.chunks_exact(width))
            .zip(dx.chunks_exact_mut(width))
        {
            row_input_grad(
                Row {
                    x,
                    g,
                    y,
                    gain: gain.as_deref(),
                    root_eps,
                    centered: cfg.centered,
                },
                &mut h,
                dx,
            );
        }
        out.input = Some(Tensor::from_f64(dx, shape)?.cast(dtype)?);
    }
    if cfg.scale_grad {
        let mut dw = zeros(width)?;
        for (g, y) in g.chunks_exact(width).zip(normalized.chunks_exact(width)) {
            for ((dw, &g), &y) in dw.iter_mut().zip(g).zip(y) {
                *dw += g * y;
            }
        }
        out.scale = Some(Tensor::from_f64(dw, suffix)?.cast(dtype)?);
    }
    if cfg.bias_grad {
        let mut db = zeros(width)?;
        for g in g.chunks_exact(width) {
            for (db, &g) in db.iter_mut().zip(g) {
                *db += g;
            }
        }
        out.bias = Some(Tensor::from_f64(db, suffix)?.cast(dtype)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_product_roundtrip_including_subnormals() {
        let min = f64::from_bits(1);
        for value in [min, -min, f64::MIN_POSITIVE, -1.3, 1e-200, 1e250, f64::MAX] {
            let (m, e) = split(value);
            assert_eq!(join(m, e).to_bits(), value.to_bits());
        }
        let (m, e) = product(1e308, 1e308);
        assert!(join(m, e).is_infinite());
        assert!((join(m, e - 1023) / 1.1125369292536007e308 - 1.).abs() < 1e-14);
        assert_eq!(join(1., -1075), 0.);
        assert_eq!(join(1.5, -1075), min);
        let (m, e) = product(-1e-200, 1e-200);
        assert_eq!(join(m, e), -0.);
        assert!(join(m, e + 400).is_finite() && join(m, e + 400) != 0.);
    }
}
