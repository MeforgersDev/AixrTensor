//! Strict hierarchical GEMM: one decoded row slab per outer K panel,
//! bounded inner-K micro-panels, and a four-row by vector-width register
//! tile. Every output accumulates K in ascending order; neither split K
//! nor FMA is introduced. Scratch is actual caller-accounted memory.
use crate::resident::{check, mul, Storage};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ResolvedKernel;
use crate::{CpuError, ResidentRhs, ResidentTileStats, Result};
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HierarchicalConfig {
    pub outer_k: usize,
    pub inner_k: usize,
    /// Number of full native vector groups in one outer N panel.
    pub vectors_per_n_panel: usize,
}

impl Default for HierarchicalConfig {
    fn default() -> Self {
        Self {
            outer_k: 128,
            inner_k: 32,
            vectors_per_n_panel: 4,
        }
    }
}
impl HierarchicalConfig {
    pub fn validate(self) -> Result<()> {
        if !(1..=4096).contains(&self.outer_k)
            || !(1..=self.outer_k).contains(&self.inner_k)
            || !(1..=256).contains(&self.vectors_per_n_panel)
        {
            return Err(CpuError::InvalidConfig(
                "hierarchical K/N panel bounds".into(),
            ));
        }
        Ok(())
    }
    pub fn scratch_bytes(self) -> Result<usize> {
        self.validate()?;
        // Four rows of each dtype, reserved once even with mixed graph types.
        mul(self.outer_k, 4 * (4 + 8))
    }
}

#[derive(Debug)]
pub struct HierarchicalScratch {
    f32_values: Vec<f32>,
    f64_values: Vec<f64>,
}
fn zeros<T: Default + Clone>(count: usize) -> Result<Vec<T>> {
    let mut x = Vec::new();
    x.try_reserve_exact(count)
        .map_err(|_| CpuError::Allocation { elements: count })?;
    x.resize(count, T::default());
    Ok(x)
}
impl HierarchicalScratch {
    pub fn new(config: HierarchicalConfig, budget: usize) -> Result<Self> {
        if config.scratch_bytes()? > budget {
            return Err(CpuError::InvalidConfig("worker scratch reservation".into()));
        }
        let count = mul(config.outer_k, 4)?;
        let f32_values: Vec<f32> = zeros(count)?;
        let bytes32 = mul(f32_values.capacity(), 4)?;
        if bytes32 > budget || mul(count, 8)? > budget - bytes32 {
            return Err(CpuError::InvalidConfig(
                "worker scratch actual F32 capacity".into(),
            ));
        }
        let f64_values: Vec<f64> = zeros(count)?;
        let size = bytes32
            .checked_add(mul(f64_values.capacity(), 8)?)
            .ok_or(CpuError::Overflow)?;
        if size > budget {
            return Err(CpuError::InvalidConfig(
                "worker scratch actual capacity".into(),
            ));
        }
        Ok(Self {
            f32_values,
            f64_values,
        })
    }
    pub fn capacity_bytes(&self) -> usize {
        self.f32_values.capacity() * 4 + self.f64_values.capacity() * 8
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HierarchicalEvidence {
    pub tile: ResidentTileStats,
    pub outer_k_panels: usize,
    pub inner_k_panels: usize,
    pub n_panels: usize,
    pub decoded_left_scalars: usize,
    pub scratch_capacity_bytes: usize,
}

impl ResidentRhs {
    // Explicit borrowed input, output, scratch and cancellation arguments document ownership.
    #[allow(clippy::too_many_arguments)]
    pub fn multiply_hierarchical(
        &self,
        m: usize,
        left: &[u8],
        range: Range<usize>,
        out: &mut [u8],
        config: HierarchicalConfig,
        scratch: &mut HierarchicalScratch,
        cancelled: impl FnMut() -> bool,
    ) -> Result<HierarchicalEvidence> {
        config.validate()?;
        self.validate_tile(m, left, &range, out)?;
        // Every reported panel/decoded scalar is bounded by logical work.
        // Verify arithmetic before entering the deeply nested native loops.
        mul(
            range.end - range.start,
            self.k.checked_add(1).ok_or(CpuError::Overflow)?,
        )?;
        let count = mul(config.outer_k, 4)?;
        if scratch.f32_values.len() < count || scratch.f64_values.len() < count {
            return Err(CpuError::InvalidConfig(
                "scratch smaller than compiled outer panel".into(),
            ));
        }
        let capacity = scratch.capacity_bytes();
        let mut evidence = match &self.storage {
            Storage::F32(b) => execute32(
                self,
                b,
                left,
                range,
                out,
                config,
                &mut scratch.f32_values,
                cancelled,
            )?,
            Storage::F64(b) => execute64(
                self,
                b,
                left,
                range,
                out,
                config,
                &mut scratch.f64_values,
                cancelled,
            )?,
        };
        evidence.scratch_capacity_bytes = capacity;
        Ok(evidence)
    }
}

macro_rules! execute {
    ($name:ident,$t:ty,$bytes:literal,$lanes:literal,$simd:ident) => {
        // Explicit borrowed input, output, scratch and cancellation arguments document ownership.
        #[allow(clippy::too_many_arguments)]
        fn $name(
            rhs: &ResidentRhs,
            b: &[$t],
            left: &[u8],
            range: Range<usize>,
            out: &mut [u8],
            config: HierarchicalConfig,
            slab: &mut [$t],
            mut cancelled: impl FnMut() -> bool,
        ) -> Result<HierarchicalEvidence> {
            let mut e = HierarchicalEvidence::default();
            check(&mut cancelled)?;
            out.fill(0);
            let mut q = range.start;
            while q < range.end {
                check(&mut cancelled)?;
                let row = q / rhs.n;
                let first_col = q % rhs.n;
                let columns = (rhs.n - first_col).min(range.end - q);
                let rows = if first_col == 0 && columns == rhs.n {
                    ((range.end - q) / rhs.n).min(4)
                } else {
                    1
                };
                let offset = (q - range.start) * $bytes;
                let stride = if rows == 1 { columns } else { rhs.n };
                let last_col = first_col + columns;
                for outer in (0..rhs.k).step_by(config.outer_k) {
                    check(&mut cancelled)?;
                    let length = (rhs.k - outer).min(config.outer_k);
                    e.outer_k_panels += 1;
                    // Decode the A slab once, independent of the number of B
                    // vectors. This memory is provided and charged by caller.
                    for r in 0..rows {
                        for p in 0..length {
                            if p % 64 == 0 {
                                check(&mut cancelled)?;
                            }
                            let idx = ((row + r) * rhs.k + outer + p) * $bytes;
                            slab[r * length + p] =
                                <$t>::from_le_bytes(left[idx..idx + $bytes].try_into().unwrap());
                        }
                    }
                    e.decoded_left_scalars += rows * length;
                    let mut np = first_col;
                    while np < last_col {
                        check(&mut cancelled)?;
                        // Align next boundary to a B vector group except for
                        // tile head/tail. This avoids losing complete vectors.
                        let n_span = $lanes * config.vectors_per_n_panel;
                        let np_end = last_col.min(np.saturating_add(n_span - np % $lanes));
                        e.n_panels += 1;
                        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                        let inner_count = length.div_ceil(config.inner_k);
                        let mut col = np;
                        while col < np_end {
                            check(&mut cancelled)?;
                            let group = col / $lanes * rhs.k * $lanes;
                            let lane = col % $lanes;
                            // Retain the register tile through all inner-K
                            // chunks in this outer slab. Partial sums touch
                            // output backing only at outer-K boundaries.
                            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                            if rhs.kernel == ResolvedKernel::Avx2
                                && lane == 0
                                && np_end - col >= $lanes
                            {
                                let mut acc = [[0.0 as $t; $lanes]; 4];
                                if outer != 0 {
                                    for (r, vals) in acc.iter_mut().take(rows).enumerate() {
                                        for (l, v) in vals.iter_mut().enumerate() {
                                            let idx = offset
                                                + (r * stride + col - first_col + l) * $bytes;
                                            *v = <$t>::from_le_bytes(
                                                out[idx..idx + $bytes].try_into().unwrap(),
                                            );
                                        }
                                    }
                                }
                                let bs = group + outer * $lanes;
                                // Safety: checked shape, spans and AVX2;
                                // all rows and vector groups are valid.
                                unsafe {
                                    $simd(
                                        slab,
                                        length,
                                        rows,
                                        config.inner_k,
                                        &b[bs..bs + length * $lanes],
                                        &mut acc,
                                        &mut cancelled,
                                    )?;
                                }
                                for (r, vals) in acc.iter().take(rows).enumerate() {
                                    for (l, v) in vals.iter().enumerate() {
                                        let idx =
                                            offset + (r * stride + col - first_col + l) * $bytes;
                                        out[idx..idx + $bytes].copy_from_slice(&v.to_le_bytes());
                                    }
                                }
                                e.inner_k_panels += inner_count;
                                e.tile.simd_groups += rows;
                                e.tile.multirow_blocks += usize::from(rows == 4);
                                col += $lanes;
                                continue;
                            }
                            for r in 0..rows {
                                let idx = offset + (r * stride + col - first_col) * $bytes;
                                let mut x = if outer == 0 {
                                    0.0
                                } else {
                                    <$t>::from_le_bytes(out[idx..idx + $bytes].try_into().unwrap())
                                };
                                for inner in (0..length).step_by(config.inner_k) {
                                    check(&mut cancelled)?;
                                    let len = (length - inner).min(config.inner_k);
                                    for p in inner..inner + len {
                                        if p % 64 == 0 {
                                            check(&mut cancelled)?;
                                        }
                                        x += slab[r * length + p]
                                            * b[group + (outer + p) * $lanes + lane];
                                    }
                                    e.inner_k_panels += 1;
                                }
                                out[idx..idx + $bytes].copy_from_slice(&x.to_le_bytes());
                                e.tile.scalar_elements += 1;
                            }
                            col += 1;
                        }
                        np = np_end;
                    }
                }
                q += rows * columns;
            }
            e.tile.k_panels = e.inner_k_panels;
            check(&mut cancelled)?;
            Ok(e)
        }
    };
}
execute!(execute32, f32, 4, 8, register32);
execute!(execute64, f64, 8, 4, register64);

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
macro_rules! register {
    ($name:ident,$t:ty,$lanes:literal,$zero:ident,$load:ident,$splat:ident,$mul:ident,$add:ident,$store:ident) => {
        #[target_feature(enable = "avx2")]
        unsafe fn $name(
            a: &[$t],
            stride: usize,
            rows: usize,
            inner_k: usize,
            b: &[$t],
            acc: &mut [[$t; $lanes]; 4],
            cancelled: &mut impl FnMut() -> bool,
        ) -> Result<()> {
            let mut registers = [$zero(); 4];
            for r in 0..rows {
                registers[r] = unsafe { $load(acc[r].as_ptr()) };
            }
            if rows == 4 {
                let (row0, rest) = a.split_at(stride);
                let (row1, rest) = rest.split_at(stride);
                let (row2, rest) = rest.split_at(stride);
                let row3 = &rest[..stride];
                for inner in (0..stride).step_by(inner_k) {
                    check(cancelled)?;
                    let finish = inner.saturating_add(inner_k).min(stride);
                    let bs = &b[inner * $lanes..finish * $lanes];
                    for (p, packed) in bs.chunks_exact($lanes).enumerate() {
                        if p % 64 == 0 {
                            check(cancelled)?;
                        }
                        let w = unsafe { $load(packed.as_ptr()) };
                        let q = inner + p;
                        registers[0] = $add(registers[0], $mul($splat(row0[q]), w));
                        registers[1] = $add(registers[1], $mul($splat(row1[q]), w));
                        registers[2] = $add(registers[2], $mul($splat(row2[q]), w));
                        registers[3] = $add(registers[3], $mul($splat(row3[q]), w));
                    }
                }
            } else {
                for inner in (0..stride).step_by(inner_k) {
                    check(cancelled)?;
                    let finish = inner.saturating_add(inner_k).min(stride);
                    let bs = &b[inner * $lanes..finish * $lanes];
                    for (p, packed) in bs.chunks_exact($lanes).enumerate() {
                        if p % 64 == 0 {
                            check(cancelled)?;
                        }
                        let w = unsafe { $load(packed.as_ptr()) };
                        for r in 0..rows {
                            registers[r] =
                                $add(registers[r], $mul($splat(a[r * stride + inner + p]), w));
                        }
                    }
                }
            }
            for r in 0..rows {
                unsafe { $store(acc[r].as_mut_ptr(), registers[r]) };
            }
            Ok(())
        }
    };
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
register!(
    register32,
    f32,
    8,
    _mm256_setzero_ps,
    _mm256_loadu_ps,
    _mm256_set1_ps,
    _mm256_mul_ps,
    _mm256_add_ps,
    _mm256_storeu_ps
);
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
register!(
    register64,
    f64,
    4,
    _mm256_setzero_pd,
    _mm256_loadu_pd,
    _mm256_set1_pd,
    _mm256_mul_pd,
    _mm256_add_pd,
    _mm256_storeu_pd
);
