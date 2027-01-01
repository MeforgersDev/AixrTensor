//! Deterministic separable antialias filters for RGB u8. Each pass rounds and
//! clips to u8; coefficient support expands on reduction and truncates at
//! boundaries with renormalization, preserving constant colours.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFilter {
    Linear,
    Cubic,
    Lanczos3,
}
impl ImageFilter {
    fn radius(self) -> f64 {
        match self {
            Self::Linear => 1.,
            Self::Cubic => 2.,
            Self::Lanczos3 => 3.,
        }
    }
    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        if x >= self.radius() {
            return 0.;
        }
        match self {
            Self::Linear => 1. - x,
            Self::Cubic if x < 1. => ((1.5 * x - 2.5) * x * x) + 1.,
            Self::Cubic => (-0.5 * x + 2.5) * x * x - 4. * x + 2.,
            Self::Lanczos3 => {
                let sinc = |v: f64| {
                    if v == 0. {
                        1.
                    } else {
                        let t = std::f64::consts::PI * v;
                        t.sin() / t
                    }
                };
                sinc(x) * sinc(x / 3.)
            }
        }
    }
}
const SHIFT: u32 = 22;
const ONE: i64 = 1 << SHIFT;
struct Span {
    begin: usize,
    weights: Vec<i32>,
}
fn charge(src: usize, dst: usize, f: ImageFilter) -> Result<usize> {
    // Conservative maximum taps per coordinate, including clipped endpoints.
    let scale = (src as f64 / dst as f64).max(1.);
    let support = f.radius() * scale;
    if !support.is_finite() || support > usize::MAX as f64 / 2. {
        return Err(Error::Limit("image filter support"));
    }
    let taps = src.min(add(mul(support.ceil() as usize, 2)?, 1)?);
    mul(
        dst,
        add(
            std::mem::size_of::<Span>(),
            mul(taps, std::mem::size_of::<i32>())?,
        )?,
    )
}
fn coefficients(src: usize, dst: usize, f: ImageFilter) -> Result<Vec<Span>> {
    let ratio = src as f64 / dst as f64;
    let spread = ratio.max(1.);
    let radius = f.radius() * spread;
    let inv = 1. / spread;
    let mut out = Vec::new();
    out.try_reserve_exact(dst).map_err(|_| Error::Allocation)?;
    for j in 0..dst {
        let center = (j as f64 + 0.5) * ratio;
        let begin = ((center - radius + 0.5).max(0.) as usize).min(src);
        let end = ((center + radius + 0.5).max(0.) as usize).min(src);
        let sum = (begin..end)
            .map(|k| f.weight((k as f64 - center + 0.5) * inv))
            .sum::<f64>();
        if !sum.is_finite() || sum.abs() < f64::EPSILON || begin >= end {
            return Err(Error::Metadata("image empty filter"));
        }
        let mut weights = Vec::new();
        weights
            .try_reserve_exact(end - begin)
            .map_err(|_| Error::Allocation)?;
        for k in begin..end {
            let w = f.weight((k as f64 - center + 0.5) * inv) / sum;
            let q = (w * ONE as f64).round();
            if q < i32::MIN as f64 || q > i32::MAX as f64 {
                return Err(Error::Overflow);
            }
            weights.push(q as i32);
        }
        out.push(Span { begin, weights });
    }
    Ok(out)
}
fn pixel(samples: impl Iterator<Item = (u8, i32)>) -> u8 {
    let v = samples.fold(ONE / 2, |sum, (x, w)| sum + i64::from(x) * i64::from(w));
    (v >> SHIFT).clamp(0, 255) as u8
}
/// Fixed-point 22-bit antialias filter, with explicit independent horizontal
/// and vertical rounding. Source taps outside the image are excluded, not
/// repeated. This profile is distinct from the existing clamped bilinear API.
pub fn resize_antialiased(
    image: &Image,
    width: usize,
    height: usize,
    filter: ImageFilter,
    limits: ImageLimits,
) -> Result<Image> {
    let input = size(image.width, image.height, limits)?;
    if input != image.rgb.len() {
        return Err(Error::Metadata("image RGB extent"));
    }
    let out = size(width, height, limits)?;
    let intermediate = size(width, image.height, limits)?;
    let h = if width == image.width {
        0
    } else {
        charge(image.width, width, filter)?
    };
    let v = if height == image.height {
        0
    } else {
        charge(image.height, height, filter)?
    };
    if add(add(input, intermediate)?, add(out, add(h, v)?)?)? > limits.max_stage_bytes {
        return Err(Error::Limit("antialias working bytes"));
    }
    let horizontal = if width == image.width {
        image.rgb.clone()
    } else {
        let spans = coefficients(image.width, width, filter)?;
        let mut tmp = alloc(intermediate)?;
        for y in 0..image.height {
            for (x, s) in spans.iter().enumerate() {
                for c in 0..3 {
                    tmp[(y * width + x) * 3 + c] =
                        pixel(s.weights.iter().enumerate().map(|(k, &w)| {
                            let at = (y * image.width + s.begin + k) * 3 + c;
                            (image.rgb[at], w)
                        }));
                }
            }
        }
        tmp
    };
    let rgb = if height == image.height {
        horizontal
    } else {
        let spans = coefficients(image.height, height, filter)?;
        let mut dst = alloc(out)?;
        for (y, s) in spans.iter().enumerate() {
            for x in 0..width {
                for c in 0..3 {
                    dst[(y * width + x) * 3 + c] =
                        pixel(s.weights.iter().enumerate().map(|(k, &w)| {
                            let at = ((s.begin + k) * width + x) * 3 + c;
                            (horizontal[at], w)
                        }));
                }
            }
        }
        dst
    };
    Ok(Image { width, height, rgb })
}
