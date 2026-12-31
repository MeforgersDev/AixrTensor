//! Per-output-channel affine U8 weight storage. Input is [N,K], zero points
//! are unsigned integer codes with exact F32 per-channel decode, and the
//! native retained GEMM accumulates ascending K in F32 (no dense conversion).
use crate::{CpuError, Result};

fn bad(message: &str) -> CpuError {
    CpuError::InvalidConfig(message.into())
}

fn alloc<T>(count: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| CpuError::Allocation { elements: count })?;
    Ok(out)
}

#[derive(Debug, Clone, PartialEq)]
pub struct AffineWeights {
    n: usize,
    k: usize,
    scales: Vec<f32>,
    zero_points: Vec<u8>,
    codes: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineCalibration {
    pub max_abs_error: f64,
    pub rms_error: f64,
    pub source_bytes: usize,
    pub compact_capacity_bytes: usize,
}

impl AffineWeights {
    /// Import explicit per-channel parameters in row-major [N,K]. Reject
    /// nonfinite decode, negative or zero scales, and invalid extents.
    pub fn from_parts(
        n: usize,
        k: usize,
        scales: Vec<f32>,
        zero_points: Vec<u8>,
        codes: Vec<u8>,
        max_capacity_bytes: usize,
    ) -> Result<Self> {
        if scales.len() != n
            || zero_points.len() != n
            || codes.len() != n.checked_mul(k).ok_or(CpuError::Overflow)?
        {
            return Err(CpuError::Shape("affine [N,K] extents".into()));
        }
        let bytes = scales
            .capacity()
            .checked_mul(4)
            .and_then(|x| x.checked_add(zero_points.capacity()))
            .and_then(|x| x.checked_add(codes.capacity()))
            .ok_or(CpuError::Overflow)?;
        if bytes > max_capacity_bytes {
            return Err(bad("affine weight capacity cap"));
        }
        // All 256 possible codes must have finite decoded F32 values.
        for (&s, &z) in scales.iter().zip(&zero_points) {
            if !s.is_finite()
                || s <= 0.0
                || !(s * f32::from(z)).is_finite()
                || !(s * f32::from(255 - z)).is_finite()
            {
                return Err(bad("affine scale must be positive with finite decode"));
            }
        }
        Ok(Self {
            n,
            k,
            scales,
            zero_points,
            codes,
        })
    }

    /// Calibrate zero-inclusive finite range per output row. Round to nearest
    /// with halfway cases away from zero; the stored scale is rounded upward.
    /// Degenerate zero-range rows use scale=1,zp=0,code=0. Report errors
    /// against original F32 inputs and exact allocated capacity, not RSS.
    pub fn calibrate(
        n: usize,
        k: usize,
        values: &[f32],
        max_capacity_bytes: usize,
    ) -> Result<(Self, AffineCalibration)> {
        let count = n.checked_mul(k).ok_or(CpuError::Overflow)?;
        if values.len() != count {
            return Err(CpuError::Shape("affine calibration [N,K] extent".into()));
        }
        let needed = n
            .checked_mul(5)
            .and_then(|x| x.checked_add(count))
            .ok_or(CpuError::Overflow)?;
        if needed > max_capacity_bytes {
            return Err(bad("affine calibration byte cap"));
        }
        let mut scales = alloc(n)?;
        let mut zero_points = alloc(n)?;
        let mut codes = alloc(count)?;
        let mut max_abs = 0f64;
        let mut squares = 0f64;
        for row in 0..n {
            let channel = &values[row * k..(row + 1) * k];
            let (mut lo, mut hi) = (0f64, 0f64);
            for &x in channel {
                if !x.is_finite() {
                    return Err(bad("nonfinite affine calibration input"));
                }
                lo = lo.min(f64::from(x));
                hi = hi.max(f64::from(x));
            }
            let ideal = (hi - lo) / 255.0;
            let mut scale = if ideal == 0.0 { 1.0 } else { ideal as f32 };
            if ideal > 0.0 && f64::from(scale) < ideal {
                scale = f32::from_bits(scale.to_bits().checked_add(1).ok_or(CpuError::Overflow)?);
            }
            if !scale.is_finite() || scale <= 0.0 {
                return Err(bad("affine scale out of range"));
            }
            let z = (-lo / f64::from(scale)).round().clamp(0.0, 255.0) as u8;
            scales.push(scale);
            zero_points.push(z);
            for &x in channel {
                let q = (f64::from(x) / f64::from(scale)).round() + f64::from(z);
                let code = q.clamp(0.0, 255.0) as u8;
                let decoded = scale * f32::from(i16::from(code) - i16::from(z));
                if !decoded.is_finite() {
                    return Err(bad("affine calibration decode overflow"));
                }
                let e = (f64::from(decoded) - f64::from(x)).abs();
                max_abs = max_abs.max(e);
                squares += e * e;
                codes.push(code);
            }
        }
        let weights = Self::from_parts(n, k, scales, zero_points, codes, max_capacity_bytes)?;
        let report = AffineCalibration {
            max_abs_error: max_abs,
            rms_error: if count == 0 {
                0.0
            } else {
                (squares / count as f64).sqrt()
            },
            source_bytes: count.checked_mul(4).ok_or(CpuError::Overflow)?,
            compact_capacity_bytes: weights.capacity_bytes(),
        };
        Ok((weights, report))
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.n, self.k]
    }
    pub fn codes(&self) -> &[u8] {
        &self.codes
    }
    pub fn scales(&self) -> &[f32] {
        &self.scales
    }
    pub fn zero_points(&self) -> &[u8] {
        &self.zero_points
    }
    pub fn capacity_bytes(&self) -> usize {
        self.codes.capacity() + self.scales.capacity() * 4 + self.zero_points.capacity()
    }
    pub fn get(&self, n: usize, k: usize) -> Option<f32> {
        if n >= self.n || k >= self.k {
            return None;
        }
        Some(
            self.scales[n]
                * f32::from(i16::from(self.codes[n * self.k + k]) - i16::from(self.zero_points[n])),
        )
    }
}
