//! Retained compact RHS packs, independent of dense F32 storage.
//! F16/BF16 retain 16-bit words, Q4 stores two signed nibbles per byte,
//! Q8 stores one signed byte, with exact per-output-feature block scales.
//! Every output accumulates decoded values in F32, ascending K, no FMA.
//! Construction accepts validated native packed data, never a dense
//! dequantized matrix; execution requires no heap scratch or expansion.
use crate::{CpuCapabilities, CpuError, KernelPolicy, ResolvedKernel, Result};
use aixr_precision::FloatFormat;
use aixr_quant::{PackedWeights, QuantFormat};
use std::ops::Range;

const LANES: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressedFormat {
    Float(FloatFormat),
    Symmetric(QuantFormat),
    AffineU8,
}

#[derive(Debug, Clone, Copy)]
pub enum CompressedLeft<'a> {
    /// Logical contiguous row-major F32 little endian.
    F32(&'a [u8]),
    /// Logical contiguous row-major compact words in their original format.
    Words {
        format: FloatFormat,
        bits: &'a [u16],
    },
    WordsLe {
        format: FloatFormat,
        bytes: &'a [u8],
    },
    Strided(crate::WeightByteView<'a>),
}

impl CompressedLeft<'_> {
    fn is_compact(self) -> bool {
        match self {
            Self::Words { .. } | Self::WordsLe { .. } => true,
            Self::Strided(v) => matches!(v.element(), crate::ViewElement::Compact(_)),
            Self::F32(_) => false,
        }
    }
    fn check(self, count: usize) -> Result<()> {
        let valid = match self {
            Self::F32(bytes) => bytes.len() == mul(count, 4)?,
            Self::Words { bits, .. } => bits.len() == count,
            Self::WordsLe { bytes, .. } => bytes.len() == mul(count, 2)?,
            Self::Strided(view) => {
                view.element() != crate::ViewElement::F64
                    && mul(view.shape()[0], view.shape()[1])? == count
            }
        };
        if !valid {
            return Err(CpuError::Shape("compressed left extent".into()));
        }
        Ok(())
    }

    #[inline(always)]
    fn read(self, index: usize) -> f32 {
        match self {
            Self::F32(bytes) => f32::from_le_bytes(
                bytes[index * 4..index * 4 + 4]
                    .try_into()
                    .expect("validated F32 extent"),
            ),
            Self::Words { format, bits } => format.decode_f32(bits[index]),
            Self::WordsLe { format, bytes } => {
                format.decode_f32(u16::from_le_bytes([bytes[index * 2], bytes[index * 2 + 1]]))
            }
            Self::Strided(view) => view.f32(index),
        }
    }
}

#[derive(Debug)]
enum Payload {
    Affine {
        codes: Vec<u8>,
        scales: Vec<f32>,
        zero_points: Vec<u8>,
    },
    Float {
        format: FloatFormat,
        words: Vec<u16>,
    },
    Quantized {
        format: QuantFormat,
        codes: Vec<u8>,
        scales: Vec<f32>,
        block_k: usize,
        blocks: usize,
    },
}

#[derive(Debug)]
pub struct ResidentCompressedRhs {
    k: usize,
    n: usize,
    kernel: ResolvedKernel,
    payload: Payload,
    capacity_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompressedTileStats {
    /// Count of actual vector groups, each up to eight logical columns.
    pub vector_groups: usize,
    /// Actual four-row AVX2 groups with one decoded RHS reused by four rows.
    pub multirow_blocks: usize,
    pub scalar_outputs: usize,
    /// Actual weight values expanded into registers/stack. Multirow reuse
    /// counts a shared RHS decode once (not once per output row). Vector padding
    /// is not counted because a vector group is admitted only if full.
    pub decoded_weight_values: usize,
    pub compact_left_reads: usize,
    pub output_elements: usize,
    /// Whole dense operand scratch payload bytes; always zero.
    pub dense_conversion_bytes: usize,
}

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CpuError::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(CpuError::Overflow)
}
fn bad(s: &str) -> CpuError {
    CpuError::InvalidConfig(s.into())
}
fn resolve(policy: KernelPolicy) -> Result<ResolvedKernel> {
    if policy == KernelPolicy::Avx2Fma {
        return Err(bad("compressed GEMM disallows FMA"));
    }
    CpuCapabilities::detect().resolve(policy)
}
fn reserve<T: Copy>(count: usize, value: T, budget: usize) -> Result<Vec<T>> {
    if mul(count, std::mem::size_of::<T>())? > budget {
        return Err(bad("compressed pack byte budget"));
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| CpuError::Allocation { elements: count })?;
    if mul(result.capacity(), std::mem::size_of::<T>())? > budget {
        return Err(bad("actual compressed capacity exceeds budget"));
    }
    result.resize(count, value);
    Ok(result)
}

impl ResidentCompressedRhs {
    /// Original row-major [K,N] compact values are retained exactly in
    /// grouped columns × K × 8 lanes without dense numeric conversion.
    pub fn from_compact(
        k: usize,
        n: usize,
        format: FloatFormat,
        bits: &[u16],
        byte_budget: usize,
        policy: KernelPolicy,
    ) -> Result<Self> {
        if bits.len() != mul(k, n)? {
            return Err(CpuError::Shape("compact RHS extent".into()));
        }
        let kernel = resolve(policy)?;
        let count = mul(mul(n.div_ceil(LANES), k)?, LANES)?;
        let mut words = reserve(count, 0u16, byte_budget)?;
        for (index, &value) in bits.iter().enumerate() {
            let p = index / n;
            let col = index % n;
            words[(col / LANES * k + p) * LANES + col % LANES] = value;
        }
        let capacity_bytes = mul(words.capacity(), 2)?;
        Ok(Self {
            k,
            n,
            kernel,
            payload: Payload::Float { format, words },
            capacity_bytes,
        })
    }

    /// Native Q4/Q8 input must be [N,K] canonical weight rows. Repack into
    /// grouped column lanes, retaining original scale/block boundaries.
    /// Source ownership is not retained; byte cap applies to the new pack.
    pub fn from_quantized(
        weights: &PackedWeights,
        byte_budget: usize,
        policy: KernelPolicy,
    ) -> Result<Self> {
        if weights.shape().len() != 2 {
            return Err(CpuError::Shape("quantized RHS requires [N,K]".into()));
        }
        let n = weights.rows();
        let k = weights.columns();
        let format = weights.format();
        let block_k = weights.block_size();
        let blocks = weights.blocks_per_row();
        let groups = n.div_ceil(LANES);
        let lane_bytes = match format {
            QuantFormat::Q8 => LANES,
            QuantFormat::Q4 => LANES / 2,
        };
        let code_count = mul(mul(groups, k)?, lane_bytes)?;
        let scale_count = mul(mul(groups, blocks)?, LANES)?;
        let total = add(code_count, mul(scale_count, 4)?)?;
        if total > byte_budget {
            return Err(bad("quantized pack byte budget"));
        }
        let kernel = resolve(policy)?;
        let mut codes = reserve(code_count, 0u8, byte_budget)?;
        let mut scales = reserve(scale_count, 0f32, byte_budget - codes.capacity())?;
        for col in 0..n {
            for block in 0..blocks {
                let view = weights
                    .block(col, block)
                    .map_err(|error| CpuError::Shape(error.to_string()))?;
                let scale = view.scale();
                scales[(col / LANES * blocks + block) * LANES + col % LANES] = scale;
                for local in 0..view.len() {
                    let p = block * block_k + local;
                    let q = view
                        .code(local)
                        .map_err(|error| CpuError::Shape(error.to_string()))?;
                    // FP32-only compute rejects an invalid finite decode
                    // before any native tile could publish an overflowed
                    // weight. NaN/Inf from inputs remain IEEE arithmetic.
                    if !(scale * f32::from(q)).is_finite() {
                        return Err(bad("Q operand exceeds finite F32"));
                    }
                    let start = (col / LANES * k + p) * lane_bytes;
                    match format {
                        QuantFormat::Q8 => codes[start + col % LANES] = q as u8,
                        QuantFormat::Q4 => {
                            let lane = col % LANES;
                            codes[start + lane / 2] |= ((q as u8) & 15) << (4 * (lane % 2));
                        }
                    }
                }
            }
        }
        let capacity_bytes = add(codes.capacity(), mul(scales.capacity(), 4)?)?;
        Ok(Self {
            k,
            n,
            kernel,
            payload: Payload::Quantized {
                format,
                codes,
                scales,
                block_k,
                blocks,
            },
            capacity_bytes,
        })
    }

    /// Per-channel affine U8 [N,K] source, packed into native column groups.
    pub fn from_affine(
        weights: &crate::AffineWeights,
        budget: usize,
        policy: KernelPolicy,
    ) -> Result<Self> {
        let [n, k] = weights.shape();
        let lanes = mul(n.div_ceil(LANES), LANES)?;
        let code_count = mul(lanes, k)?;
        let meta = mul(lanes, 5)?;
        if add(code_count, meta)? > budget {
            return Err(bad("affine pack byte budget"));
        }
        let kernel = resolve(policy)?;
        let mut codes = reserve(code_count, 0u8, budget)?;
        let mut scales = reserve(lanes, 1f32, budget - codes.capacity())?;
        let mut zero_points = reserve(
            lanes,
            0u8,
            budget - codes.capacity() - scales.capacity() * 4,
        )?;
        for c in 0..n {
            scales[c] = weights.scales()[c];
            zero_points[c] = weights.zero_points()[c];
            for p in 0..k {
                codes[(c / LANES * k + p) * LANES + c % LANES] = weights.codes()[c * k + p];
            }
        }
        let capacity_bytes = add(
            codes.capacity(),
            add(mul(scales.capacity(), 4)?, zero_points.capacity())?,
        )?;
        Ok(Self {
            k,
            n,
            kernel,
            payload: Payload::Affine {
                codes,
                scales,
                zero_points,
            },
            capacity_bytes,
        })
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.k, self.n]
    }
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }
    pub fn kernel(&self) -> ResolvedKernel {
        self.kernel
    }
    pub fn format(&self) -> CompressedFormat {
        match self.payload {
            Payload::Affine { .. } => CompressedFormat::AffineU8,
            Payload::Float { format, .. } => CompressedFormat::Float(format),
            Payload::Quantized { format, .. } => CompressedFormat::Symmetric(format),
        }
    }

    /// Execute disjoint flat tile into caller-owned exact-size F32 bytes.
    /// Cancelled work is not publishable; caller owns scratch until success.
    pub fn multiply_tile(
        &self,
        m: usize,
        left: CompressedLeft<'_>,
        range: Range<usize>,
        out: &mut [u8],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<CompressedTileStats> {
        left.check(mul(m, self.k)?)?;
        if range.start > range.end
            || range.end > mul(m, self.n)?
            || out.len() != mul(range.end - range.start, 4)?
        {
            return Err(CpuError::Shape("compressed GEMM tile extent".into()));
        }
        let mut stats = CompressedTileStats::default();
        // Check counters before work, so no wrap can hide unbounded decode.
        let count = range.end - range.start;
        mul(count, self.k)?;
        if cancelled() {
            return Err(CpuError::Cancelled);
        }
        let mut i = range.start;
        while i < range.end {
            if cancelled() {
                return Err(CpuError::Cancelled);
            }
            let row = i / self.n;
            let col = i % self.n;
            let dst = (i - range.start) * 4;
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if self.kernel == ResolvedKernel::Avx2
                && col == 0
                && self.n >= LANES
                && (range.end - i) / self.n >= 4
            {
                let full = self.n / LANES * LANES;
                for c in (0..full).step_by(LANES) {
                    if cancelled() {
                        return Err(CpuError::Cancelled);
                    }
                    // Safety: four complete rows, full vector columns, runtime feature.
                    let values = unsafe { vector(self, row, c / LANES, left, 4, &mut cancelled)? };
                    for (r, vals) in values.into_iter().enumerate() {
                        for (lane, value) in vals.into_iter().enumerate() {
                            let p = dst + (r * self.n + c + lane) * 4;
                            out[p..p + 4].copy_from_slice(&value.to_le_bytes());
                        }
                    }
                    stats.vector_groups += 4;
                    stats.multirow_blocks += 1;
                    stats.decoded_weight_values += LANES * self.k;
                    if left.is_compact() {
                        stats.compact_left_reads += 4 * self.k;
                    }
                }
                for r in 0..4 {
                    for c in full..self.n {
                        let mut acc = 0f32;
                        for p in 0..self.k {
                            if p % 64 == 0 && cancelled() {
                                return Err(CpuError::Cancelled);
                            }
                            acc += left.read((row + r) * self.k + p) * self.weight(p, c);
                        }
                        let p = dst + (r * self.n + c) * 4;
                        out[p..p + 4].copy_from_slice(&acc.to_le_bytes());
                        stats.scalar_outputs += 1;
                        stats.decoded_weight_values += self.k;
                        if left.is_compact() {
                            stats.compact_left_reads += self.k;
                        }
                    }
                }
                i += 4 * self.n;
                continue;
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            if self.kernel == ResolvedKernel::Avx2
                && col.is_multiple_of(LANES)
                && self.n - col >= LANES
                && range.end - i >= LANES
            {
                // Safety: runtime AVX2, complete group and validated A.
                let values = unsafe { vector(self, row, col / LANES, left, 1, &mut cancelled)? };
                for (lane, value) in values[0].into_iter().enumerate() {
                    out[dst + lane * 4..dst + lane * 4 + 4].copy_from_slice(&value.to_le_bytes());
                }
                stats.vector_groups += 1;
                stats.decoded_weight_values += LANES * self.k;
                if left.is_compact() {
                    stats.compact_left_reads += self.k;
                }
                i += LANES;
                continue;
            }
            let mut acc = 0f32;
            for p in 0..self.k {
                if p % 64 == 0 && cancelled() {
                    return Err(CpuError::Cancelled);
                }
                acc += left.read(row * self.k + p) * self.weight(p, col);
            }
            out[dst..dst + 4].copy_from_slice(&acc.to_le_bytes());
            stats.scalar_outputs += 1;
            stats.decoded_weight_values += self.k;
            if left.is_compact() {
                stats.compact_left_reads += self.k;
            }
            i += 1;
        }
        if cancelled() {
            return Err(CpuError::Cancelled);
        }
        stats.output_elements = count;
        Ok(stats)
    }

    #[inline(always)]
    fn weight(&self, p: usize, col: usize) -> f32 {
        let group = col / LANES;
        let lane = col % LANES;
        match &self.payload {
            Payload::Affine {
                codes,
                scales,
                zero_points,
            } => {
                let q = codes[(group * self.k + p) * LANES + lane];
                scales[col] * f32::from(i16::from(q) - i16::from(zero_points[col]))
            }
            Payload::Float { format, words } => {
                format.decode_f32(words[(group * self.k + p) * LANES + lane])
            }
            Payload::Quantized {
                format,
                codes,
                scales,
                block_k,
                blocks,
            } => {
                let scale = scales[(group * blocks + p / block_k) * LANES + lane];
                let q = match format {
                    QuantFormat::Q8 => codes[(group * self.k + p) * LANES + lane] as i8,
                    QuantFormat::Q4 => {
                        let v = (codes[(group * self.k + p) * (LANES / 2) + lane / 2]
                            >> (4 * (lane % 2)))
                            & 15;
                        (v as i8 ^ 8) - 8
                    }
                };
                scale * f32::from(q)
            }
        }
    }
}
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn vector(
    rhs: &ResidentCompressedRhs,
    row: usize,
    group: usize,
    left: CompressedLeft<'_>,
    rows: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<[[f32; LANES]; 4]> {
    let mut acc = [_mm256_setzero_ps(); 4];
    let half_fast = std::is_x86_feature_detected!("f16c");
    for p in 0..rhs.k {
        if p % 64 == 0 && cancelled() {
            return Err(CpuError::Cancelled);
        }
        let weights = match &rhs.payload {
            Payload::Affine {
                codes,
                scales,
                zero_points,
            } => {
                let raw = unsafe {
                    _mm_loadl_epi64(codes.as_ptr().add((group * rhs.k + p) * LANES).cast())
                };
                let zeros =
                    unsafe { _mm_loadl_epi64(zero_points.as_ptr().add(group * LANES).cast()) };
                let q = _mm256_sub_epi32(_mm256_cvtepu8_epi32(raw), _mm256_cvtepu8_epi32(zeros));
                let scale = unsafe { _mm256_loadu_ps(scales.as_ptr().add(group * LANES)) };
                _mm256_mul_ps(_mm256_cvtepi32_ps(q), scale)
            }
            Payload::Float {
                format: FloatFormat::Bf16,
                words,
            } => {
                // Zero extend eight BF16 words then shift their exact
                // exponent/mantissa/sign into F32 representation.
                let source = unsafe {
                    _mm_loadu_si128(words.as_ptr().add((group * rhs.k + p) * LANES).cast())
                };
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(source)))
            }
            Payload::Float {
                format: FloatFormat::F16,
                words,
            } if half_fast => {
                // F16C separately detected, portable exact decode otherwise.
                let source = unsafe {
                    _mm_loadu_si128(words.as_ptr().add((group * rhs.k + p) * LANES).cast())
                };
                unsafe { f16c(source) }
            }
            Payload::Quantized {
                format: QuantFormat::Q8,
                codes,
                scales,
                block_k,
                blocks,
            } => {
                let ptr = codes.as_ptr();
                let raw = unsafe { _mm_loadl_epi64(ptr.add((group * rhs.k + p) * LANES).cast()) };
                let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(raw));
                let s = unsafe {
                    _mm256_loadu_ps(scales.as_ptr().add((group * blocks + p / block_k) * LANES))
                };
                _mm256_mul_ps(q, s)
            }
            Payload::Quantized {
                format: QuantFormat::Q4,
                codes,
                scales,
                block_k,
                blocks,
            } => {
                let index = (group * rhs.k + p) * (LANES / 2);
                let raw = u32::from_le_bytes(codes[index..index + 4].try_into().unwrap());
                let bytes = _mm_cvtsi32_si128(raw as i32);
                let nibble_mask = _mm_set1_epi8(15);
                let lo = _mm_and_si128(bytes, nibble_mask);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(bytes), nibble_mask);
                let interleaved = _mm_unpacklo_epi8(lo, hi);
                let byte_eight = _mm_set1_epi8(8);
                let signed = _mm_sub_epi8(_mm_xor_si128(interleaved, byte_eight), byte_eight);
                let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(signed));
                let scale = unsafe {
                    _mm256_loadu_ps(scales.as_ptr().add((group * blocks + p / block_k) * LANES))
                };
                _mm256_mul_ps(q, scale)
            }
            // Portable half expansion if F16C unavailable; multiply/add
            // below remains native AVX2.
            _ => {
                let w: [f32; LANES] =
                    std::array::from_fn(|lane| rhs.weight(p, group * LANES + lane));
                unsafe { _mm256_loadu_ps(w.as_ptr()) }
            }
        };
        for (r, s) in acc.iter_mut().enumerate().take(rows) {
            *s = _mm256_add_ps(
                *s,
                _mm256_mul_ps(_mm256_set1_ps(left.read((row + r) * rhs.k + p)), weights),
            );
        }
    }
    let mut out = [[0f32; LANES]; 4];
    for r in 0..rows {
        unsafe { _mm256_storeu_ps(out[r].as_mut_ptr(), acc[r]) };
    }
    Ok(out)
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx,f16c")]
unsafe fn f16c(value: __m128i) -> __m256 {
    _mm256_cvtph_ps(value)
}
