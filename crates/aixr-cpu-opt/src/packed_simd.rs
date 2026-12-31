//! Packed K-major micro-panels: A groups of four rows and B groups of two
//! vector-width column tiles. No cross-K reduction or reassociation.
use crate::{
    layout::MatrixDims, packing::PackingState, CpuError, GemmConfig, ResolvedKernel, Result,
};
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
struct Panel {
    rows: usize,
    cols: usize,
    depth: usize,
}
fn buffer<T: Copy + Default>(n: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| CpuError::Allocation { elements: n })?;
    out.resize(n, T::default());
    Ok(out)
}
fn plan<T>(
    dims: MatrixDims,
    cfg: &GemmConfig,
    width: usize,
    budget: usize,
) -> Option<(Panel, usize, usize, usize)> {
    let rows = dims.m.min(cfg.block_m);
    let cols = dims.n.min(cfg.block_n);
    let depth = dims.k.min(cfg.block_k);
    // Tiny panels and narrow vectors benefit from the original direct path.
    if rows < 4 || cols < width || depth < 16 {
        return None;
    }
    let a = rows.div_ceil(4).checked_mul(4)?.checked_mul(depth)?;
    let b = (cols / width).checked_mul(width)?.checked_mul(depth)?;
    let bytes = a.checked_add(b)?.checked_mul(std::mem::size_of::<T>())?;
    if bytes > budget {
        return None;
    }
    Some((Panel { rows, cols, depth }, a, b, bytes))
}
fn pack_a<T: Copy>(
    a: &[T],
    dst: &mut [T],
    stride: usize,
    row: usize,
    k0: usize,
    rows: usize,
    depth: usize,
) {
    for (g, start) in (0..rows).step_by(4).enumerate() {
        let panel = &mut dst[g * depth * 4..(g + 1) * depth * 4];
        let count = (rows - start).min(4);
        for p in 0..depth {
            for r in 0..count {
                panel[p * 4 + r] = a[(row + start + r) * stride + k0 + p];
            }
        }
    }
}
#[allow(clippy::too_many_arguments)] // Explicit source stride and panel geometry.
fn pack_b<T: Copy>(
    b: &[T],
    dst: &mut [T],
    stride: usize,
    col: usize,
    k0: usize,
    groups: usize,
    depth: usize,
    width: usize,
) {
    for g in 0..groups {
        let panel = &mut dst[g * depth * width..(g + 1) * depth * width];
        for p in 0..depth {
            let off = (k0 + p) * stride + col + g * width;
            panel[p * width..(p + 1) * width].copy_from_slice(&b[off..off + width]);
        }
    }
}
macro_rules! sep_ps {
    ($a:expr,$b:expr,$c:expr) => {
        _mm256_add_ps(_mm256_mul_ps($a, $b), $c)
    };
}
macro_rules! sep_pd {
    ($a:expr,$b:expr,$c:expr) => {
        _mm256_add_pd(_mm256_mul_pd($a, $b), $c)
    };
}
macro_rules! fma_ps {
    ($a:expr,$b:expr,$c:expr) => {
        _mm256_fmadd_ps($a, $b, $c)
    };
}
macro_rules! fma_pd {
    ($a:expr,$b:expr,$c:expr) => {
        _mm256_fmadd_pd($a, $b, $c)
    };
}
macro_rules! micro {
    ($name:ident,$t:ty,$features:literal,$lanes:expr,$zero:ident,$load:ident,$store:ident,$splat:ident,$mac:ident) => {
        /// Safety: AVX2 (and FMA for fused) available; A length depth*4,
        /// B length depth*2*lanes. C points to a disjoint live output tile
        /// with MR rows and at least 2*lanes columns per row. MR <= 4.
        #[target_feature(enable=$features)]
        unsafe fn $name<const MR: usize>(
            a: &[$t],
            b: &[$t],
            c: &mut [$t],
            stride: usize,
            depth: usize,
        ) {
            // Unaligned vector access; slice wrapper validates tile extent.
            unsafe {
                let mut lo = [$zero(); MR];
                let mut hi = [$zero(); MR];
                for r in 0..MR {
                    lo[r] = $load(c.as_ptr().add(r * stride));
                    hi[r] = $load(c.as_ptr().add(r * stride + $lanes));
                }
                for p in 0..depth {
                    let b0 = $load(b.as_ptr().add(p * 2 * $lanes));
                    let b1 = $load(b.as_ptr().add(p * 2 * $lanes + $lanes));
                    for r in 0..MR {
                        let x = $splat(*a.get_unchecked(p * 4 + r));
                        lo[r] = $mac!(x, b0, lo[r]);
                        hi[r] = $mac!(x, b1, hi[r]);
                    }
                }
                for r in 0..MR {
                    $store(c.as_mut_ptr().add(r * stride), lo[r]);
                    $store(c.as_mut_ptr().add(r * stride + $lanes), hi[r]);
                }
            }
        }
    };
}
micro!(
    micro32,
    f32,
    "avx2",
    8,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    sep_ps
);
micro!(
    micro64,
    f64,
    "avx2",
    4,
    _mm256_setzero_pd,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    sep_pd
);
micro!(
    micro32f,
    f32,
    "avx2,fma",
    8,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    fma_ps
);
micro!(
    micro64f,
    f64,
    "avx2,fma",
    4,
    _mm256_setzero_pd,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    fma_pd
);
macro_rules! rows{
    ($fun:ident,$r:expr,$($arg:expr),*)=>{match $r{
        1=>$fun::<1>($($arg),*),2=>$fun::<2>($($arg),*),3=>$fun::<3>($($arg),*),4=>$fun::<4>($($arg),*),_=>unreachable!()
    }};
}
macro_rules! matrix {
    ($name:ident,$t:ty,$width:expr,$strict:ident,$fused:ident) => {
        pub(crate) fn $name(
            a: &[$t],
            b: &[$t],
            c: &mut [$t],
            dims: MatrixDims,
            cfg: &GemmConfig,
            resolved: ResolvedKernel,
            state: &PackingState,
        ) -> Result<bool> {
            let MatrixDims { m, n, k } = dims;
            let Some((panel, alen, blen, bytes)) = plan::<$t>(dims, cfg, $width, state.budget)
            else {
                return Ok(false);
            };
            if a.len() != m.checked_mul(k).ok_or(CpuError::Overflow)?
                || b.len() != k.checked_mul(n).ok_or(CpuError::Overflow)?
                || c.len() != m.checked_mul(n).ok_or(CpuError::Overflow)?
            {
                return Err(CpuError::InternalShape(
                    "packed matrix buffer length".into(),
                ));
            }
            if !std::is_x86_feature_detected!("avx2")
                || resolved == ResolvedKernel::Scalar
                || (resolved.uses_fma() && !std::is_x86_feature_detected!("fma"))
            {
                return Err(CpuError::UnsupportedKernel(
                    "packed kernel feature precondition".into(),
                ));
            }
            let mut ap = buffer::<$t>(alen)?;
            let mut bp = buffer::<$t>(blen)?;
            let fused = resolved.uses_fma();
            // B panel reused across entire row partition. A panel reused across
            // all B microtiles within a column panel. K blocks always ascending.
            for jj in (0..n).step_by(panel.cols) {
                let cols = (n - jj).min(panel.cols);
                let groups = cols / $width;
                for kk in (0..k).step_by(panel.depth) {
                    let depth = (k - kk).min(panel.depth);
                    pack_b(b, &mut bp, n, jj, kk, groups, depth, $width);
                    for ii in (0..m).step_by(panel.rows) {
                        let row_count = (m - ii).min(panel.rows);
                        if groups > 0 {
                            pack_a(a, &mut ap, k, ii, kk, row_count, depth);
                        }
                        for (ag, local_row) in (0..row_count).step_by(4).enumerate() {
                            let mr = (row_count - local_row).min(4);
                            let row = ii + local_row;
                            for bg in 0..groups {
                                let col = jj + bg * $width;
                                let a_slice = &ap[ag * depth * 4..(ag + 1) * depth * 4];
                                let b_slice = &bp[bg * depth * $width..(bg + 1) * depth * $width];
                                let start = row * n + col;
                                let extent = (mr - 1) * n + $width;
                                let tile = &mut c[start..start + extent];
                                // Safety: feature checks above, exact panel slices,
                                // exclusive tile, row and column sizes bounded by matrix.
                                unsafe {
                                    if fused {
                                        rows!($fused, mr, a_slice, b_slice, tile, n, depth);
                                    } else {
                                        rows!($strict, mr, a_slice, b_slice, tile, n, depth);
                                    }
                                }
                            }
                            // Do not pad or evaluate absent columns. Scalar tails
                            // retain native arithmetic (including FMA and signed zeros).
                            for r in row..row + mr {
                                for col in jj + groups * $width..jj + cols {
                                    let mut sum = c[r * n + col];
                                    for p in kk..kk + depth {
                                        let x = a[r * k + p];
                                        let y = b[p * n + col];
                                        sum = if fused {
                                            x.mul_add(y, sum)
                                        } else {
                                            sum + x * y
                                        };
                                    }
                                    c[r * n + col] = sum;
                                }
                            }
                        }
                    }
                }
            }
            state.record(bytes);
            Ok(true)
        }
    };
}
matrix!(matrix_f32, f32, 16, micro32, micro32f);
matrix!(matrix_f64, f64, 8, micro64, micro64f);
