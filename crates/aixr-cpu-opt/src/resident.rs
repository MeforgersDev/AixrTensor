//! Retained K-major RHS panels for a strict rank-two GEMM with native
//! multiply-then-add rounding. The same immutable panels can be shared
//! across worker tiles and repeated executions without re-packing.
use crate::{CpuCapabilities, CpuError, KernelPolicy, ResolvedKernel, Result};
use aixr_core::DType;
use std::ops::Range;

#[derive(Debug)]
pub(super) enum Storage {
    F32(Vec<f32>),
    F64(Vec<f64>),
}
#[derive(Debug)]
pub struct ResidentRhs {
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) width: usize,
    pub(super) kernel: ResolvedKernel,
    pub(super) storage: Storage,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ResidentTileStats {
    pub simd_groups: usize,
    /// Number of actual four-row vector microtiles (counts one B panel load per K).
    pub multirow_blocks: usize,
    pub scalar_elements: usize,
    /// Number of actual row-group K panels executed in the blocked path.
    pub k_panels: usize,
}
pub(super) fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CpuError::Overflow)
}
fn pack<T: Copy + Default>(
    k: usize,
    n: usize,
    width: usize,
    budget: usize,
    mut data: impl ExactSizeIterator<Item = T>,
) -> Result<Vec<T>> {
    let input = mul(k, n)?;
    if data.len() != input {
        return Err(CpuError::Shape("resident RHS input length".into()));
    }
    let count = mul(mul(n.div_ceil(width), k)?, width)?;
    let bytes = mul(count, std::mem::size_of::<T>())?;
    if bytes > budget {
        return Err(CpuError::InvalidConfig(
            "resident RHS budget exceeded".into(),
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| CpuError::Allocation { elements: count })?;
    if mul(out.capacity(), std::mem::size_of::<T>())? > budget {
        return Err(CpuError::InvalidConfig(
            "actual resident RHS capacity exceeds budget".into(),
        ));
    }
    out.resize(count, T::default());
    // k × n input is conventional row-major; retained storage is grouped
    // by a column vector, then K, then vector lane. Padding is never used
    // as a logical output element.
    for i in 0..input {
        let p = i / n;
        let j = i % n;
        let index = (j / width * k + p) * width + j % width;
        out[index] = data
            .next()
            .ok_or_else(|| CpuError::Shape("short RHS iterator".into()))?;
    }
    if data.next().is_some() {
        return Err(CpuError::Shape("long RHS iterator".into()));
    }
    Ok(out)
}
impl ResidentRhs {
    /// Exact allocated payload cap, including column padding. Explicit
    /// non-FMA policy; Auto may select portable scalar on non-x86 hosts.
    pub fn new(
        dtype: DType,
        k: usize,
        n: usize,
        values: impl ExactSizeIterator<Item = f64>,
        budget: usize,
        policy: KernelPolicy,
    ) -> Result<Self> {
        if policy == KernelPolicy::Avx2Fma {
            return Err(CpuError::InvalidConfig(
                "resident strict GEMM disallows FMA".into(),
            ));
        }
        let kernel = CpuCapabilities::detect().resolve(policy)?;
        let (width, storage) = match dtype {
            DType::F32 => (
                8,
                Storage::F32(pack(k, n, 8, budget, values.map(|x| x as f32))?),
            ),
            DType::F64 => (4, Storage::F64(pack(k, n, 4, budget, values)?)),
        };
        Ok(Self {
            k,
            n,
            width,
            kernel,
            storage,
        })
    }
    pub fn dtype(&self) -> DType {
        match self.storage {
            Storage::F32(_) => DType::F32,
            Storage::F64(_) => DType::F64,
        }
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.k, self.n]
    }
    pub fn kernel(&self) -> ResolvedKernel {
        self.kernel
    }
    pub fn capacity_bytes(&self) -> usize {
        match &self.storage {
            Storage::F32(v) => v.capacity() * 4,
            Storage::F64(v) => v.capacity() * 8,
        }
    }
    /// Write only the requested output flat interval into a caller-owned
    /// exact byte slice. Left input is contiguous row-major LE bytes;
    /// no unaligned typed pointer cast, no scratch heap allocation.
    /// A failed/cancelled tile must not be published by its caller.
    pub fn multiply_tile(
        &self,
        m: usize,
        left: &[u8],
        range: Range<usize>,
        out: &mut [u8],
        cancelled: impl FnMut() -> bool,
    ) -> Result<ResidentTileStats> {
        self.multiply_tile_mode(m, left, range, out, cancelled, true)
    }
    /// Explicit reference control of the original single-row packed
    /// kernel; same storage, rounding, cancellation and output extent.
    /// This permits matched same-process before/after benchmarking.
    pub fn multiply_tile_single_row(
        &self,
        m: usize,
        left: &[u8],
        range: Range<usize>,
        out: &mut [u8],
        cancelled: impl FnMut() -> bool,
    ) -> Result<ResidentTileStats> {
        self.multiply_tile_mode(m, left, range, out, cancelled, false)
    }
    fn multiply_tile_mode(
        &self,
        m: usize,
        left: &[u8],
        range: Range<usize>,
        out: &mut [u8],
        cancelled: impl FnMut() -> bool,
        use_multirow: bool,
    ) -> Result<ResidentTileStats> {
        let bytes = self.dtype().size_bytes();
        if left.len() != mul(mul(m, self.k)?, bytes)?
            || range.start > range.end
            || range.end > mul(m, self.n)?
            || out.len() != mul(range.end - range.start, bytes)?
        {
            return Err(CpuError::Shape("resident GEMM tile extent".into()));
        }
        match &self.storage {
            Storage::F32(b) => tile32(self, b, left, range, out, cancelled, use_multirow),
            Storage::F64(b) => tile64(self, b, left, range, out, cancelled, use_multirow),
        }
    }
}
pub(super) fn check(cancelled: &mut impl FnMut() -> bool) -> Result<()> {
    if cancelled() {
        Err(CpuError::Cancelled)
    } else {
        Ok(())
    }
}

macro_rules! tile {
    ($name:ident,$t:ty,$bytes:expr,$lanes:expr,$simd:ident,$multi:ident) => {
        fn $name(
            rhs: &ResidentRhs,
            b: &[$t],
            left: &[u8],
            range: Range<usize>,
            out: &mut [u8],
            mut cancelled: impl FnMut() -> bool,
            _use_multirow: bool,
        ) -> Result<ResidentTileStats> {
            let mut stats = ResidentTileStats::default();
            check(&mut cancelled)?;
            let mut i = range.start;
            while i < range.end {
                check(&mut cancelled)?;
                let row = i / rhs.n;
                let j = i % rhs.n;
                let col_group = j / rhs.width;
                let lane = j % rhs.width;
                let first = col_group * rhs.k * rhs.width;
                let lhs_start = row * rhs.k * $bytes;
                let a = &left[lhs_start..lhs_start + rhs.k * $bytes];
                let offset = (i - range.start) * $bytes;
                // A tile that contains four complete rows can reuse each
                // RHS vector for four independent K-order accumulators.
                // Unaligned tile heads/tails stay in the original path.
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if _use_multirow
                    && rhs.kernel == ResolvedKernel::Avx2
                    && j == 0
                    && rhs.n >= $lanes
                    && (range.end - i) / rhs.n >= 4
                {
                    let row_bytes = rhs.k * $bytes;
                    let aa = &left[lhs_start..lhs_start + 4 * row_bytes];
                    let full = rhs.n / $lanes * $lanes;
                    for c in (0..full).step_by($lanes) {
                        check(&mut cancelled)?;
                        let first = c / $lanes * rhs.k * $lanes;
                        // Safety: four complete input/output rows and one
                        // full packed vector panel, runtime AVX2 selected.
                        let values = unsafe {
                            $multi(
                                aa,
                                row_bytes,
                                &b[first..first + rhs.k * $lanes],
                                &mut cancelled,
                            )?
                        };
                        for (r, lanes) in values.into_iter().enumerate() {
                            for (l, value) in lanes.into_iter().enumerate() {
                                let p = offset + (r * rhs.n + c + l) * $bytes;
                                out[p..p + $bytes].copy_from_slice(&value.to_le_bytes());
                            }
                        }
                        stats.simd_groups += 4;
                        stats.multirow_blocks += 1;
                    }
                    // Nonmultiple-N tails remain scalar with strict K
                    // order and never read the added padded lane as output.
                    for r in 0..4 {
                        let row = &aa[r * row_bytes..(r + 1) * row_bytes];
                        for c in full..rhs.n {
                            let first = c / $lanes * rhs.k * $lanes;
                            let mut value: $t = 0.0;
                            for (p, chunk) in row.chunks_exact($bytes).enumerate() {
                                if p % 64 == 0 {
                                    check(&mut cancelled)?;
                                }
                                let x =
                                    <$t>::from_le_bytes(chunk.try_into().expect("chunk extent"));
                                value += x * b[first + p * $lanes + c % $lanes];
                            }
                            let p = offset + (r * rhs.n + c) * $bytes;
                            out[p..p + $bytes].copy_from_slice(&value.to_le_bytes());
                            stats.scalar_elements += 1;
                        }
                    }
                    i += 4 * rhs.n;
                    continue;
                }
                // Full aligned vector group wholly inside this tile and row.
                // The selected kernel is resolved at construction.
                if rhs.kernel == ResolvedKernel::Avx2
                    && lane == 0
                    && rhs.n - j >= $lanes
                    && range.end - i >= $lanes
                {
                    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                    {
                        // Safety: runtime AVX2 detection, exact panel length,
                        // input and output extents checked above.
                        let v =
                            unsafe { $simd(a, &b[first..first + rhs.k * $lanes], &mut cancelled)? };
                        for (l, v) in v.into_iter().enumerate() {
                            let p = offset + l * $bytes;
                            out[p..p + $bytes].copy_from_slice(&v.to_le_bytes());
                        }
                        i += $lanes;
                        stats.simd_groups += 1;
                        continue;
                    }
                }
                let mut acc: $t = 0.0;
                for p in 0..rhs.k {
                    if p % 64 == 0 {
                        check(&mut cancelled)?;
                    }
                    let x = <$t>::from_le_bytes(
                        a[p * $bytes..(p + 1) * $bytes]
                            .try_into()
                            .expect("validated byte extent"),
                    );
                    acc += x * b[first + p * rhs.width + lane];
                }
                out[offset..offset + $bytes].copy_from_slice(&acc.to_le_bytes());
                stats.scalar_elements += 1;
                i += 1;
            }
            check(&mut cancelled)?;
            Ok(stats)
        }
    };
}
tile!(tile32, f32, 4, 8, group32, multi32);
tile!(tile64, f64, 8, 4, group64, multi64);

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! vector_group {
    ($name:ident,$t:ty,$bytes:expr,$lanes:expr,$zero:ident,$load:ident,$splat:ident,$mul:ident,$add:ident,$store:ident) => {
        #[target_feature(enable = "avx2")]
        unsafe fn $name(
            a: &[u8],
            b: &[$t],
            cancelled: &mut impl FnMut() -> bool,
        ) -> Result<[$t; $lanes]> {
            let mut acc = $zero();
            for (p, bytes) in a.chunks_exact($bytes).enumerate() {
                if p % 64 == 0 {
                    check(cancelled)?;
                }
                let v = <$t>::from_le_bytes(bytes.try_into().expect("chunk extent"));
                // Each lane visits K in exactly the same order; no FMA.
                let weights = unsafe { $load(b.as_ptr().add(p * $lanes)) };
                acc = $add(acc, $mul($splat(v), weights));
            }
            let mut out = [0.0; $lanes];
            unsafe { $store(out.as_mut_ptr(), acc) };
            Ok(out)
        }
    };
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
vector_group!(
    group32,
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
vector_group!(
    group64,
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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! multi_group {
    ($name:ident,$t:ty,$bytes:expr,$lanes:expr,$zero:ident,$load:ident,$splat:ident,$mul:ident,$add:ident,$store:ident) => {
        #[target_feature(enable = "avx2")]
        unsafe fn $name(
            a: &[u8],
            row_bytes: usize,
            b: &[$t],
            cancelled: &mut impl FnMut() -> bool,
        ) -> Result<[[$t; $lanes]; 4]> {
            let mut acc = [$zero(); 4];
            for p in 0..row_bytes / $bytes {
                if p % 64 == 0 {
                    check(cancelled)?;
                }
                // One B vector loaded, four independent A row values.
                let weights = unsafe { $load(b.as_ptr().add(p * $lanes)) };
                for r in 0..4 {
                    let start = r * row_bytes + p * $bytes;
                    let x = <$t>::from_le_bytes(
                        a[start..start + $bytes]
                            .try_into()
                            .expect("validated row extent"),
                    );
                    acc[r] = $add(acc[r], $mul($splat(x), weights));
                }
            }
            let mut values = [[0.; $lanes]; 4];
            for r in 0..4 {
                unsafe { $store(values[r].as_mut_ptr(), acc[r]) };
            }
            Ok(values)
        }
    };
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
multi_group!(
    multi32,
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
multi_group!(
    multi64,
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
