//! Native explicit architecture kernels. No feature name implies a kernel:
//! AMX and SVE return unsupported until their actual execution is present,
//! and NEON/AVX512 requests must pass the running host's feature detection.
use crate::{CpuError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsaKernel {
    Scalar,
    Avx512,
    Avx512Fma,
    Neon,
    Amx,
    Sve,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsaCapabilities {
    pub avx512: bool,
    pub avx512_fma: bool,
    /// Hardware (CPUID) tile flag only, not OS state permission.
    pub amx_tile_hardware: bool,
    pub neon: bool,
    pub sve: bool,
}
impl IsaCapabilities {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        let (avx512, avx512_fma, amx_tile_hardware) = {
            let avx512 = std::is_x86_feature_detected!("avx512f");
            let fma = std::is_x86_feature_detected!("fma");
            let amx = std::arch::x86_64::__cpuid_count(7, 0).edx & (1 << 24) != 0;
            (avx512, avx512 && fma, amx)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let (avx512, avx512_fma, amx_tile_hardware) = (false, false, false);
        #[cfg(target_arch = "aarch64")]
        let (neon, sve) = (
            std::arch::is_aarch64_feature_detected!("neon"),
            std::arch::is_aarch64_feature_detected!("sve"),
        );
        #[cfg(not(target_arch = "aarch64"))]
        let (neon, sve) = (false, false);
        Self {
            avx512,
            avx512_fma,
            amx_tile_hardware,
            neon,
            sve,
        }
    }
    pub fn supports(self, kernel: IsaKernel) -> bool {
        match kernel {
            IsaKernel::Scalar => true,
            IsaKernel::Avx512 => self.avx512,
            IsaKernel::Avx512Fma => self.avx512_fma,
            IsaKernel::Neon => self.neon,
            IsaKernel::Amx | IsaKernel::Sve => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsaGemmShape {
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsaGemmLimits {
    pub max_output_bytes: usize,
    pub max_multiply_adds: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsaGemmReport {
    pub kernel: IsaKernel,
    pub shape: IsaGemmShape,
    pub vector_width: usize,
    pub vector_output_elements: usize,
    pub scalar_output_elements: usize,
    pub vector_multiply_adds: u64,
    pub scalar_multiply_adds: u64,
    pub fused_multiply_add: bool,
}
pub struct IsaGemmOutcome<T> {
    pub values: Vec<T>,
    pub report: IsaGemmReport,
}

fn admission<T>(
    a: &[T],
    b: &[T],
    shape: IsaGemmShape,
    limits: IsaGemmLimits,
    kernel: IsaKernel,
    width: usize,
) -> Result<(usize, IsaGemmReport)> {
    if !IsaCapabilities::detect().supports(kernel) {
        return Err(CpuError::UnsupportedKernel(format!(
            "{kernel:?} unavailable on running host/backend"
        )));
    }
    let IsaGemmShape {
        rows: m,
        inner: k,
        cols: n,
    } = shape;
    let a_len = m.checked_mul(k).ok_or(CpuError::Overflow)?;
    let b_len = k.checked_mul(n).ok_or(CpuError::Overflow)?;
    let output = m.checked_mul(n).ok_or(CpuError::Overflow)?;
    if a_len != a.len() || b_len != b.len() {
        return Err(CpuError::Shape("ISA GEMM operand extent mismatch".into()));
    }
    let bytes = output
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(CpuError::Overflow)?;
    if bytes > limits.max_output_bytes {
        return Err(CpuError::InvalidConfig(
            "ISA output byte cap exceeded".into(),
        ));
    }
    let work = u64::try_from(output)
        .map_err(|_| CpuError::Overflow)?
        .checked_mul(u64::try_from(k).map_err(|_| CpuError::Overflow)?)
        .ok_or(CpuError::Overflow)?;
    if work > limits.max_multiply_adds {
        return Err(CpuError::InvalidConfig(
            "ISA arithmetic work cap exceeded".into(),
        ));
    }
    let vector_columns = if width == 1 { 0 } else { (n / width) * width };
    let vector_output = m.checked_mul(vector_columns).ok_or(CpuError::Overflow)?;
    let vector_work = u64::try_from(vector_output)
        .map_err(|_| CpuError::Overflow)?
        .checked_mul(k as u64)
        .ok_or(CpuError::Overflow)?;
    Ok((
        output,
        IsaGemmReport {
            kernel,
            shape,
            vector_width: width,
            vector_output_elements: vector_output,
            scalar_output_elements: output - vector_output,
            vector_multiply_adds: vector_work,
            scalar_multiply_adds: work - vector_work,
            fused_multiply_add: kernel == IsaKernel::Avx512Fma,
        },
    ))
}

macro_rules! gemm {
    ($name:ident,$ty:ty,$avx:ident,$neon:ident,$avx_width:expr,$neon_width:expr) => {
        pub fn $name(
            a: &[$ty],
            b: &[$ty],
            shape: IsaGemmShape,
            limits: IsaGemmLimits,
            kernel: IsaKernel,
        ) -> Result<IsaGemmOutcome<$ty>> {
            let width = match kernel {
                IsaKernel::Avx512 | IsaKernel::Avx512Fma => $avx_width,
                IsaKernel::Neon => $neon_width,
                _ => 1,
            };
            let (output, report) = admission(a, b, shape, limits, kernel, width)?;
            let mut values = Vec::new();
            values
                .try_reserve_exact(output)
                .map_err(|_| CpuError::Allocation { elements: output })?;
            values.resize(output, 0.);
            let IsaGemmShape {
                rows: m,
                inner: k,
                cols: n,
            } = shape;
            if output == 0 || k == 0 {
                return Ok(IsaGemmOutcome { values, report });
            }
            let vector_cols = if width == 1 { 0 } else { n / width * width };
            match kernel {
                #[cfg(target_arch = "x86_64")]
                IsaKernel::Avx512 | IsaKernel::Avx512Fma => unsafe {
                    // SAFETY: runtime admission checked AVX512F (and FMA for
                    // the explicit fused mode); checked lengths keep every
                    // full-width unaligned vector access in bounds.
                    x86::$avx(a, b, &mut values, shape, kernel == IsaKernel::Avx512Fma);
                },
                #[cfg(target_arch = "aarch64")]
                IsaKernel::Neon => unsafe {
                    arm::$neon(a, b, &mut values, shape);
                },
                IsaKernel::Scalar => {}
                _ => {
                    return Err(CpuError::UnsupportedKernel(format!(
                        "{kernel:?} kernel unavailable"
                    )))
                }
            }
            for row in 0..m {
                for col in vector_cols..n {
                    let mut acc: $ty = 0.;
                    for depth in 0..k {
                        let lhs = a[row * k + depth];
                        let rhs = b[depth * n + col];
                        acc = if report.fused_multiply_add {
                            lhs.mul_add(rhs, acc)
                        } else {
                            acc + lhs * rhs
                        };
                    }
                    values[row * n + col] = acc;
                }
            }
            Ok(IsaGemmOutcome { values, report })
        }
    };
}
gemm!(isa_gemm_f32, f32, avx_f32, neon_f32, 16, 4);
gemm!(isa_gemm_f64, f64, avx_f64, neon_f64, 8, 2);

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::IsaGemmShape;
    use std::arch::x86_64::*;
    macro_rules! kernel {
        ($name:ident,$ty:ty,$v:ty,$width:expr,$zero:ident,$load:ident,$set:ident,$add:ident,$mul:ident,$fma:ident,$store:ident) => {
            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn $name(
                a: &[$ty],
                b: &[$ty],
                out: &mut [$ty],
                shape: IsaGemmShape,
                fused: bool,
            ) {
                let IsaGemmShape {
                    rows: m,
                    inner: k,
                    cols: n,
                } = shape;
                // Four output rows share each loaded B vector within a K
                // iteration. Every lane visits the original ascending K order.
                for row in (0..m).step_by(4) {
                    let rows = (m - row).min(4);
                    for col in (0..n / $width * $width).step_by($width) {
                        let mut acc: [$v; 4] = [$zero(); 4];
                        for depth in 0..k {
                            let right = $load(b.as_ptr().add(depth * n + col));
                            for r in 0..rows {
                                let left = $set(a[(row + r) * k + depth]);
                                acc[r] = if fused {
                                    $fma(left, right, acc[r])
                                } else {
                                    $add(acc[r], $mul(left, right))
                                };
                            }
                        }
                        for r in 0..rows {
                            $store(out.as_mut_ptr().add((row + r) * n + col), acc[r]);
                        }
                    }
                }
            }
        };
    }
    kernel!(
        avx_f32,
        f32,
        __m512,
        16,
        _mm512_setzero_ps,
        _mm512_loadu_ps,
        _mm512_set1_ps,
        _mm512_add_ps,
        _mm512_mul_ps,
        _mm512_fmadd_ps,
        _mm512_storeu_ps
    );
    kernel!(
        avx_f64,
        f64,
        __m512d,
        8,
        _mm512_setzero_pd,
        _mm512_loadu_pd,
        _mm512_set1_pd,
        _mm512_add_pd,
        _mm512_mul_pd,
        _mm512_fmadd_pd,
        _mm512_storeu_pd
    );
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::IsaGemmShape;
    use std::arch::aarch64::*;
    macro_rules! kernel {
        ($name:ident,$ty:ty,$width:expr,$zero:ident,$load:ident,$add:ident,$mul:ident,$store:ident) => {
            #[target_feature(enable = "neon")]
            pub(super) unsafe fn $name(a: &[$ty], b: &[$ty], out: &mut [$ty], shape: IsaGemmShape) {
                let IsaGemmShape {
                    rows: m,
                    inner: k,
                    cols: n,
                } = shape;
                for row in 0..m {
                    for col in (0..n / $width * $width).step_by($width) {
                        let mut acc = $zero(0.);
                        for depth in 0..k {
                            let right = $load(b.as_ptr().add(depth * n + col));
                            acc = $add(acc, $mul(right, a[row * k + depth]));
                        }
                        $store(out.as_mut_ptr().add(row * n + col), acc);
                    }
                }
            }
        };
    }
    kernel!(
        neon_f32,
        f32,
        4,
        vdupq_n_f32,
        vld1q_f32,
        vaddq_f32,
        vmulq_n_f32,
        vst1q_f32
    );
    kernel!(
        neon_f64,
        f64,
        2,
        vdupq_n_f64,
        vld1q_f64,
        vaddq_f64,
        vmulq_n_f64,
        vst1q_f64
    );
}
