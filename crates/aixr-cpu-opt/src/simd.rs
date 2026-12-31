//! x86 register microkernels. Unsafe code is confined to checked vector-width
//! loads/stores. Public entry points resolve hardware support before dispatch.
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::layout::MatrixDims;
use crate::{GemmConfig, ResolvedKernel};

#[derive(Clone, Copy)]
struct MicroTile {
    row: usize,
    col: usize,
    dims: MatrixDims,
    k_start: usize,
    k_end: usize,
}

macro_rules! separate_ps {
    ($a:expr,$b:expr,$c:expr) => {
        _mm256_add_ps(_mm256_mul_ps($a, $b), $c)
    };
}
macro_rules! separate_pd {
    ($a:expr,$b:expr,$c:expr) => {
        _mm256_add_pd(_mm256_mul_pd($a, $b), $c)
    };
}
macro_rules! fused_ps {
    ($a:expr,$b:expr,$c:expr) => {
        _mm256_fmadd_ps($a, $b, $c)
    };
}
macro_rules! fused_pd {
    ($a:expr,$b:expr,$c:expr) => {
        _mm256_fmadd_pd($a, $b, $c)
    };
}

macro_rules! microkernel {
    ($name:ident,$t:ty,$features:literal,$lanes:expr,$zero:ident,$load:ident,$store:ident,$broadcast:ident,$combine:ident) => {
        /// # Safety
        /// The caller must establish CPU feature support, exact dense matrix
        /// slice lengths, a live disjoint mutable C row partition, row+MR<=m,
        /// col+LANES<=n, and k_start<=k_end<=k. All buffers remain live for
        /// this call. Unaligned loads/stores have no alignment precondition.
        #[target_feature(enable=$features)]
        unsafe fn $name<const MR: usize>(a: &[$t], b: &[$t], c: &mut [$t], tile: MicroTile) {
            let MicroTile {
                row,
                col,
                dims: MatrixDims { n, k, .. },
                k_start,
                k_end,
            } = tile;
            // SAFETY: matrix wrappers verify each vector-width column range,
            // each row range and exact matrix sizes before entering. A and B
            // are shared references while C is an exclusive worker slice.
            unsafe {
                let mut accum = [$zero(); MR];
                for (r, acc) in accum.iter_mut().enumerate() {
                    *acc = $load(c.as_ptr().add((row + r) * n + col));
                }
                for p in k_start..k_end {
                    let b_vec = $load(b.as_ptr().add(p * n + col));
                    for (r, acc) in accum.iter_mut().enumerate() {
                        let a_vec = $broadcast(*a.get_unchecked((row + r) * k + p));
                        *acc = $combine!(a_vec, b_vec, *acc);
                    }
                }
                for (r, &acc) in accum.iter().enumerate() {
                    $store(c.as_mut_ptr().add((row + r) * n + col), acc);
                }
            }
        }
    };
}
microkernel!(
    micro_f32,
    f32,
    "avx2",
    8,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    separate_ps
);
microkernel!(
    micro_f64,
    f64,
    "avx2",
    4,
    _mm256_setzero_pd,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    separate_pd
);
microkernel!(
    micro_f32_fma,
    f32,
    "avx2,fma",
    8,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_set1_ps,
    fused_ps
);
microkernel!(
    micro_f64_fma,
    f64,
    "avx2,fma",
    4,
    _mm256_setzero_pd,
    _mm256_loadu_pd,
    _mm256_storeu_pd,
    _mm256_set1_pd,
    fused_pd
);

macro_rules! rows_dispatch {
    ($fun:ident,$rows:expr,$($arg:expr),*)=>{match $rows{
        1=>$fun::<1>($($arg),*),
        2=>$fun::<2>($($arg),*),
        3=>$fun::<3>($($arg),*),
        4=>$fun::<4>($($arg),*),
        _=>unreachable!("row micro-tile is bounded to 1..=4"),
    }};
}
macro_rules! matrix_kernel {
    ($name:ident,$t:ty,$lanes:expr,$micro:ident,$fma_micro:ident) => {
        pub(crate) fn $name(
            a: &[$t],
            b: &[$t],
            c: &mut [$t],
            dims: MatrixDims,
            config: &GemmConfig,
            resolved: ResolvedKernel,
        ) {
            let MatrixDims { m, n, k } = dims;
            // Keep the unsafe boundary independently robust against invalid
            // internal callers. These require exact checked products, not
            // release-only debug assertions.
            assert_eq!(a.len(), m.checked_mul(k).expect("checked matrix A size"));
            assert_eq!(b.len(), k.checked_mul(n).expect("checked matrix B size"));
            assert_eq!(c.len(), m.checked_mul(n).expect("checked matrix C size"));
            assert!(std::is_x86_feature_detected!("avx2"));
            assert!(matches!(
                resolved,
                ResolvedKernel::Avx2 | ResolvedKernel::Avx2Fma
            ));
            let fused = resolved.uses_fma();
            assert!(!fused || std::is_x86_feature_detected!("fma"));
            for ii in (0..m).step_by(config.block_m) {
                let i_end = ii.saturating_add(config.block_m).min(m);
                for jj in (0..n).step_by(config.block_n) {
                    let j_end = jj.saturating_add(config.block_n).min(n);
                    for kk in (0..k).step_by(config.block_k) {
                        let k_end = kk.saturating_add(config.block_k).min(k);
                        let mut i = ii;
                        while i < i_end {
                            let rows = (i_end - i).min(4);
                            let mut j = jj;
                            while j_end - j >= $lanes {
                                // SAFETY: checked matrix sizes above; rows
                                // are at most 4 and i+rows<=m, j+LANES<=n.
                                // K visits the checked ascending block.
                                let tile = MicroTile {
                                    row: i,
                                    col: j,
                                    dims,
                                    k_start: kk,
                                    k_end,
                                };
                                unsafe {
                                    if fused {
                                        rows_dispatch!($fma_micro, rows, a, b, c, tile);
                                    } else {
                                        rows_dispatch!($micro, rows, a, b, c, tile);
                                    }
                                }
                                j += $lanes;
                            }
                            // Short column tiles use the identical native
                            // arithmetic mode and K ordering; no overread.
                            for row in i..i + rows {
                                for col in j..j_end {
                                    let mut acc = c[row * n + col];
                                    for p in kk..k_end {
                                        let x = a[row * k + p];
                                        let y = b[p * n + col];
                                        acc = if fused {
                                            x.mul_add(y, acc)
                                        } else {
                                            acc + x * y
                                        };
                                    }
                                    c[row * n + col] = acc;
                                }
                            }
                            i += rows;
                        }
                    }
                }
            }
        }
    };
}
matrix_kernel!(matrix_f32, f32, 8, micro_f32, micro_f32_fma);
matrix_kernel!(matrix_f64, f64, 4, micro_f64, micro_f64_fma);
