//! K-panel traversal for retained RHS weights. Partial accumulators live in
//! the caller-owned output bytes; no dense intermediate or panel re-pack.
//! Each output visits K strictly in ascending order across all panels.
use super::resident::{check, mul, ResidentRhs, ResidentTileStats, Storage};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ResolvedKernel;
use crate::{CpuError, Result};
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResidentAlgorithm {
    SingleRow,
    MultiRow,
    /// K-panel outer, groups of up to four rows inner, eight/four
    /// output columns per vector. Maximum bounds prevent tiny unbounded
    /// cancellation intervals and malicious tuning configurations.
    Blocked {
        block_k: usize,
    },
}

impl ResidentAlgorithm {
    pub fn validate(self) -> Result<()> {
        if let Self::Blocked { block_k } = self {
            if !(1..=4096).contains(&block_k) {
                return Err(CpuError::InvalidConfig(
                    "resident K block must be in 1..=4096".into(),
                ));
            }
        }
        Ok(())
    }
}

impl ResidentRhs {
    pub fn multiply_tile_algorithm(
        &self,
        m: usize,
        left: &[u8],
        range: Range<usize>,
        out: &mut [u8],
        cancelled: impl FnMut() -> bool,
        algorithm: ResidentAlgorithm,
    ) -> Result<ResidentTileStats> {
        algorithm.validate()?;
        match algorithm {
            ResidentAlgorithm::SingleRow => {
                self.multiply_tile_single_row(m, left, range, out, cancelled)
            }
            ResidentAlgorithm::MultiRow => self.multiply_tile(m, left, range, out, cancelled),
            ResidentAlgorithm::Blocked { block_k } => {
                self.validate_tile(m, left, &range, out)?;
                match &self.storage {
                    Storage::F32(b) => blocked32(self, b, left, range, out, cancelled, block_k),
                    Storage::F64(b) => blocked64(self, b, left, range, out, cancelled, block_k),
                }
            }
        }
    }

    /// Independent scalar-order oracle; intentionally indexes a logical RHS
    /// element and left value instead of reusing the optimized tile kernels.
    /// Byte-equivalence except for NaN payload/sign (IEEE category only).
    pub fn reference_tile(
        &self,
        m: usize,
        left: &[u8],
        range: Range<usize>,
        out: &mut [u8],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<()> {
        self.validate_tile(m, left, &range, out)?;
        check(&mut cancelled)?;
        macro_rules! oracle {
            ($t:ty,$weights:expr,$bytes:literal) => {
                for q in range.clone() {
                    let i = q / self.n;
                    let j = q % self.n;
                    let mut sum: $t = 0.;
                    for p in 0..self.k {
                        if p % 64 == 0 {
                            check(&mut cancelled)?;
                        }
                        let a = <$t>::from_le_bytes(
                            left[(i * self.k + p) * $bytes..(i * self.k + p + 1) * $bytes]
                                .try_into()
                                .expect("validated input extent"),
                        );
                        let b =
                            $weights[(j / self.width * self.k + p) * self.width + j % self.width];
                        sum += a * b;
                    }
                    let dst = (q - range.start) * $bytes;
                    out[dst..dst + $bytes].copy_from_slice(&sum.to_le_bytes());
                }
            };
        }
        match &self.storage {
            Storage::F32(b) => oracle!(f32, b, 4),
            Storage::F64(b) => oracle!(f64, b, 8),
        }
        check(&mut cancelled)
    }

    pub(super) fn validate_tile(
        &self,
        m: usize,
        left: &[u8],
        range: &Range<usize>,
        out: &[u8],
    ) -> Result<()> {
        let bytes = self.dtype().size_bytes();
        if left.len() != mul(mul(m, self.k)?, bytes)?
            || range.start > range.end
            || range.end > mul(m, self.n)?
            || out.len() != mul(range.end - range.start, bytes)?
        {
            return Err(CpuError::Shape("resident GEMM tile extent".into()));
        }
        Ok(())
    }
}

// Each row-group is decomposed into complete rows or a partial single row.
// The K-panel loop is outside the N-vector loop, so a bounded working set
// of weights plus up to four A row fragments can stay resident. Output bytes
// themselves carry partial accumulators, so no additional heap scratch.
macro_rules! blocked {
    ($name:ident,$t:ty,$bytes:literal,$lanes:literal,$vector:ident) => {
        fn $name(
            rhs: &ResidentRhs,
            b: &[$t],
            left: &[u8],
            range: Range<usize>,
            out: &mut [u8],
            mut cancelled: impl FnMut() -> bool,
            block_k: usize,
        ) -> Result<ResidentTileStats> {
            let mut stats = ResidentTileStats::default();
            check(&mut cancelled)?;
            // Exactly zero for empty K with no input reads; handles -0
            // consistently with the original initial +0 accumulation.
            out.fill(0);
            let mut i = range.start;
            while i < range.end {
                check(&mut cancelled)?;
                let row = i / rhs.n;
                let col_start = i % rhs.n;
                let columns = (rhs.n - col_start).min(range.end - i);
                let rows = if col_start == 0 && columns == rhs.n {
                    ((range.end - i) / rhs.n).min(4)
                } else {
                    1
                };
                let offset = (i - range.start) * $bytes;
                let aa = &left[row * rhs.k * $bytes..(row + rows) * rhs.k * $bytes];
                let dst_stride = if rows == 1 { columns } else { rhs.n };
                let cend = col_start + columns;
                for kb in (0..rhs.k).step_by(block_k) {
                    check(&mut cancelled)?;
                    let ke = kb.saturating_add(block_k).min(rhs.k);
                    stats.k_panels += 1;
                    let mut c = col_start;
                    while c < cend {
                        let lane = c % $lanes;
                        let first = c / $lanes * rhs.k * $lanes;
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        if rhs.kernel == ResolvedKernel::Avx2 && lane == 0 && cend - c >= $lanes {
                            let mut accum = [[0 as $t; $lanes]; 4];
                            for (r, vals) in accum.iter_mut().take(rows).enumerate() {
                                for (l, v) in vals.iter_mut().enumerate() {
                                    let p = offset + (r * dst_stride + c - col_start + l) * $bytes;
                                    *v =
                                        <$t>::from_le_bytes(out[p..p + $bytes].try_into().unwrap());
                                }
                            }
                            // Safety: complete vector panel; runtime AVX2;
                            // row extents, K endpoints and output verified.
                            unsafe {
                                $vector(
                                    aa,
                                    rhs.k,
                                    rows,
                                    kb,
                                    &b[first + kb * $lanes..first + ke * $lanes],
                                    &mut accum,
                                    &mut cancelled,
                                )?;
                            }
                            for (r, vals) in accum.iter().take(rows).enumerate() {
                                for (l, v) in vals.iter().enumerate() {
                                    let p = offset + (r * dst_stride + c - col_start + l) * $bytes;
                                    out[p..p + $bytes].copy_from_slice(&v.to_le_bytes());
                                }
                            }
                            stats.simd_groups += rows;
                            stats.multirow_blocks += usize::from(rows == 4);
                            c += $lanes;
                            continue;
                        }
                        for r in 0..rows {
                            let p = offset + (r * dst_stride + c - col_start) * $bytes;
                            let mut acc =
                                <$t>::from_le_bytes(out[p..p + $bytes].try_into().unwrap());
                            for k in kb..ke {
                                if k % 64 == 0 {
                                    check(&mut cancelled)?;
                                }
                                let aidx = (r * rhs.k + k) * $bytes;
                                let x = <$t>::from_le_bytes(
                                    aa[aidx..aidx + $bytes].try_into().unwrap(),
                                );
                                acc += x * b[first + k * $lanes + lane];
                            }
                            out[p..p + $bytes].copy_from_slice(&acc.to_le_bytes());
                            stats.scalar_elements += 1;
                        }
                        c += 1;
                    }
                }
                i += rows * columns;
            }
            check(&mut cancelled)?;
            Ok(stats)
        }
    };
}
blocked!(blocked32, f32, 4, 8, panel32);
blocked!(blocked64, f64, 8, 4, panel64);

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! panel {
    ($name:ident,$t:ty,$bytes:literal,$lanes:literal,$zero:ident,$load:ident,$splat:ident,$mul:ident,$add:ident,$store:ident) => {
        #[target_feature(enable = "avx2")]
        unsafe fn $name(
            a: &[u8],
            k: usize,
            rows: usize,
            start: usize,
            b: &[$t],
            accum: &mut [[$t; $lanes]; 4],
            cancelled: &mut impl FnMut() -> bool,
        ) -> Result<()> {
            let mut acc = [$zero(); 4];
            for r in 0..rows {
                acc[r] = unsafe { $load(accum[r].as_ptr()) };
            }
            for (p, _) in b.chunks_exact($lanes).enumerate() {
                if p % 64 == 0 {
                    check(cancelled)?;
                }
                let weights = unsafe { $load(b.as_ptr().add(p * $lanes)) };
                for r in 0..rows {
                    let offset = (r * k + start + p) * $bytes;
                    let x = <$t>::from_le_bytes(a[offset..offset + $bytes].try_into().unwrap());
                    acc[r] = $add(acc[r], $mul($splat(x), weights));
                }
            }
            for r in 0..rows {
                unsafe { $store(accum[r].as_mut_ptr(), acc[r]) };
            }
            Ok(())
        }
    };
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
panel!(
    panel32,
    f32,
    4,
    8,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_set1_ps,
    _mm256_mul_ps,
    _mm256_add_ps,
    _mm256_storeu_ps
);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
panel!(
    panel64,
    f64,
    8,
    4,
    _mm256_setzero_pd,
    _mm256_loadu_pd,
    _mm256_set1_pd,
    _mm256_mul_pd,
    _mm256_add_pd,
    _mm256_storeu_pd
);
