//! Native retained compact dot-product kernels. VNNI uses genuine
//! VPDPBUSD with widened, bounded partial accumulators. BF16 uses
//! VDPBF16PS paired accumulation. CPU features are checked before the
//! explicit intrinsic path; scalar reference is a separate selection.
use crate::{CpuError, Result};
mod block;
pub use block::{BlockDotLimits, BlockDotOutcome, BlockDotReport, BlockDotRhs};
const LANES: usize = 16;
const VNNI_GROUP: usize = 4;
const BF16_GROUP: usize = 2;
// 32768 terms/group of chunks * 255 * 128 < i32::MAX.
#[cfg(target_arch = "x86_64")]
const MAX_VNNI_TERMS_PER_CHUNK: usize = 32768;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompactDotKernel {
    ScalarReference,
    Avx512Vnni,
    Avx512Bf16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactDotCapabilities {
    pub avx512_vnni: bool,
    pub avx512_bf16: bool,
}
impl CompactDotCapabilities {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        return Self {
            avx512_vnni: std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vnni"),
            avx512_bf16: std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bf16"),
        };
        #[cfg(not(target_arch = "x86_64"))]
        Self {
            avx512_vnni: false,
            avx512_bf16: false,
        }
    }
    pub fn supports(self, kernel: CompactDotKernel) -> bool {
        match kernel {
            CompactDotKernel::ScalarReference => true,
            CompactDotKernel::Avx512Vnni => self.avx512_vnni,
            CompactDotKernel::Avx512Bf16 => self.avx512_bf16,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct CompactDotLimits {
    pub max_pack_bytes: usize,
    pub max_output_bytes: usize,
    pub max_logical_products: u64,
    /// Counts padded native lane products as well as useful products.
    pub max_native_lane_products: u64,
}
impl Default for CompactDotLimits {
    fn default() -> Self {
        Self {
            max_pack_bytes: 64 << 20,
            max_output_bytes: 64 << 20,
            max_logical_products: 1_000_000_000,
            max_native_lane_products: 2_000_000_000,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactDotReport {
    pub kernel: CompactDotKernel,
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
    pub logical_products: u64,
    pub native_instructions: u64,
    pub native_lane_products: u64,
    pub packed_bytes: usize,
    pub output_bytes: usize,
    pub widened_accumulator_chunks: u64,
    pub signed_offset_correction: bool,
}
pub struct CompactDotOutcome<T> {
    pub values: Vec<T>,
    pub report: CompactDotReport,
}
#[derive(Clone, Copy)]
pub enum ByteDotLhs<'a> {
    Unsigned(&'a [u8]),
    Signed(&'a [i8]),
}
impl ByteDotLhs<'_> {
    fn len(self) -> usize {
        match self {
            Self::Unsigned(x) => x.len(),
            Self::Signed(x) => x.len(),
        }
    }
    fn value(self, i: usize) -> i64 {
        match self {
            Self::Unsigned(x) => i64::from(x[i]),
            Self::Signed(x) => i64::from(x[i]),
        }
    }
    #[cfg(target_arch = "x86_64")]
    fn encoded(self, i: usize) -> u8 {
        match self {
            Self::Unsigned(x) => x[i],
            Self::Signed(x) => (x[i] as u8) ^ 0x80,
        }
    }
    fn is_signed(self) -> bool {
        matches!(self, Self::Signed(_))
    }
}
fn err(s: &str) -> CpuError {
    CpuError::InvalidConfig(s.into())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CpuError::Overflow)
}
fn product(a: usize, b: usize, c: usize) -> Result<u64> {
    u64::try_from(a)
        .map_err(|_| CpuError::Overflow)?
        .checked_mul(u64::try_from(b).map_err(|_| CpuError::Overflow)?)
        .and_then(|v| v.checked_mul(u64::try_from(c).ok()?))
        .ok_or(CpuError::Overflow)
}
fn reserve<T: Clone>(count: usize, value: T) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| CpuError::Allocation { elements: count })?;
    out.resize(count, value);
    Ok(out)
}
#[derive(Clone, Copy)]
struct Geometry {
    k: usize,
    n: usize,
    groups: usize,
    tiles: usize,
    group: usize,
    packed: usize,
}
struct DotAdmission {
    rows: usize,
    len: usize,
    output_element_bytes: usize,
    packed_bytes: usize,
    limits: CompactDotLimits,
    kernel: CompactDotKernel,
    allowed: CompactDotKernel,
    signed: bool,
}
impl Geometry {
    fn new(k: usize, n: usize, group: usize) -> Result<Self> {
        let groups = k.div_ceil(group);
        let tiles = n.div_ceil(LANES);
        let packed = mul(mul(groups, tiles)?, mul(group, LANES)?)?;
        Ok(Self {
            k,
            n,
            groups,
            tiles,
            group,
            packed,
        })
    }
    fn position(self, p: usize, c: usize) -> usize {
        // Length and products are checked during construction; all callers
        // are inside validated ranges or the explicitly padded tile.
        ((c / LANES * self.groups + p / self.group) * LANES + c % LANES) * self.group
            + p % self.group
    }
    fn admission(self, admission: DotAdmission) -> Result<(usize, CompactDotReport)> {
        let DotAdmission {
            rows,
            len,
            output_element_bytes,
            packed_bytes,
            limits,
            kernel,
            allowed,
            signed,
        } = admission;
        if kernel != CompactDotKernel::ScalarReference && kernel != allowed {
            return Err(err("compact dot kernel does not match operand format"));
        }
        if !CompactDotCapabilities::detect().supports(kernel) {
            return Err(CpuError::UnsupportedKernel(format!(
                "{kernel:?} unavailable"
            )));
        }
        if len != mul(rows, self.k)? {
            return Err(CpuError::Shape("compact dot LHS extent".into()));
        }
        let output = mul(rows, self.n)?;
        let bytes = mul(output, output_element_bytes)?;
        let logical = product(rows, self.k, self.n)?;
        let instructions = if kernel == CompactDotKernel::ScalarReference {
            0
        } else {
            product(rows, self.tiles, self.groups)?
        };
        let lane_products = instructions
            .checked_mul((LANES * self.group) as u64)
            .ok_or(CpuError::Overflow)?;
        if packed_bytes > limits.max_pack_bytes
            || bytes > limits.max_output_bytes
            || logical > limits.max_logical_products
            || lane_products > limits.max_native_lane_products
        {
            return Err(err("compact dot admission budget exceeded"));
        }
        Ok((
            output,
            CompactDotReport {
                kernel,
                rows,
                inner: self.k,
                cols: self.n,
                logical_products: logical,
                native_instructions: instructions,
                native_lane_products: lane_products,
                packed_bytes,
                output_bytes: bytes,
                widened_accumulator_chunks: 0,
                signed_offset_correction: signed,
            },
        ))
    }
}

/// Retained RHS in native VNNI lane order: four signed K bytes per output
/// channel, sixteen channels per 512-bit block; padded channels/K are zero.
pub struct VnniDotRhs {
    g: Geometry,
    bytes: Vec<i8>,
    column_sums: Vec<i64>,
}
impl VnniDotRhs {
    pub fn pack(rhs: &[i8], k: usize, n: usize, limits: CompactDotLimits) -> Result<Self> {
        let g = Geometry::new(k, n, VNNI_GROUP)?;
        if rhs.len() != mul(k, n)? {
            return Err(CpuError::Shape("VNNI RHS extent".into()));
        }
        // Bound even the widened unsigned dot and signed correction.
        let _ = i64::try_from(k)
            .ok()
            .and_then(|k| k.checked_mul(32640))
            .ok_or(CpuError::Overflow)?;
        let total = g.packed.checked_add(mul(n, 8)?).ok_or(CpuError::Overflow)?;
        if total > limits.max_pack_bytes {
            return Err(err("VNNI packed byte cap"));
        }
        let mut bytes = reserve(g.packed, 0i8)?;
        let mut sums = reserve(n, 0i64)?;
        for p in 0..k {
            for c in 0..n {
                let v = rhs[p * n + c];
                bytes[g.position(p, c)] = v;
                sums[c] += i64::from(v);
            }
        }
        let actual = bytes
            .capacity()
            .checked_add(mul(sums.capacity(), 8)?)
            .ok_or(CpuError::Overflow)?;
        if actual > limits.max_pack_bytes {
            return Err(err("actual VNNI packed capacity exceeds cap"));
        }
        Ok(Self {
            g,
            bytes,
            column_sums: sums,
        })
    }
    pub fn packed_bytes(&self) -> usize {
        self.bytes.capacity() + self.column_sums.capacity() * 8
    }
    pub fn multiply(
        &self,
        lhs: ByteDotLhs<'_>,
        rows: usize,
        limits: CompactDotLimits,
        kernel: CompactDotKernel,
    ) -> Result<CompactDotOutcome<i64>> {
        let g = self.g;
        let (len, report) = g.admission(DotAdmission {
            rows,
            len: lhs.len(),
            output_element_bytes: 8,
            packed_bytes: self.packed_bytes(),
            limits,
            kernel,
            allowed: CompactDotKernel::Avx512Vnni,
            signed: lhs.is_signed() && kernel != CompactDotKernel::ScalarReference,
        })?;
        #[cfg(target_arch = "x86_64")]
        let mut report = report;
        let mut values = reserve(len, 0i64)?;
        if mul(values.capacity(), 8)? > limits.max_output_bytes {
            return Err(err("actual VNNI output capacity exceeds cap"));
        }
        if len == 0 || g.k == 0 {
            return Ok(CompactDotOutcome { values, report });
        }
        match kernel {
            CompactDotKernel::ScalarReference => {
                for r in 0..rows {
                    for c in 0..g.n {
                        let mut v = 0i64;
                        for p in 0..g.k {
                            v += lhs.value(r * g.k + p) * i64::from(self.bytes[g.position(p, c)]);
                        }
                        values[r * g.n + c] = v;
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            CompactDotKernel::Avx512Vnni => {
                // SAFETY: admission checks runtime native features, tensor
                // spans and all packed geometry, and output is disjoint.
                unsafe {
                    vnni_kernel(self, lhs, rows, &mut values);
                }
                report.widened_accumulator_chunks = product(
                    rows,
                    g.tiles,
                    g.groups.div_ceil(MAX_VNNI_TERMS_PER_CHUNK / VNNI_GROUP),
                )?;
            }
            _ => {
                return Err(CpuError::UnsupportedKernel(
                    "native VNNI target unavailable".into(),
                ))
            }
        }
        Ok(CompactDotOutcome { values, report })
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512vnni")]
unsafe fn vnni_kernel(rhs: &VnniDotRhs, lhs: ByteDotLhs<'_>, rows: usize, out: &mut [i64]) {
    use std::arch::x86_64::*;
    let g = rhs.g;
    let chunk = MAX_VNNI_TERMS_PER_CHUNK / VNNI_GROUP;
    for r in 0..rows {
        for tile in 0..g.tiles {
            let mut widened = [0i64; LANES];
            for start in (0..g.groups).step_by(chunk) {
                let mut accum = _mm512_setzero_si512();
                let end = (start + chunk).min(g.groups);
                for group in start..end {
                    let mut input = [0u8; VNNI_GROUP];
                    for (j, b) in input.iter_mut().enumerate() {
                        let p = group * VNNI_GROUP + j;
                        if p < g.k {
                            *b = lhs.encoded(r * g.k + p);
                        }
                    }
                    let a = _mm512_set1_epi32(i32::from_le_bytes(input));
                    let offset = (tile * g.groups + group) * LANES * VNNI_GROUP;
                    let b = _mm512_loadu_si512(rhs.bytes.as_ptr().add(offset).cast());
                    accum = _mm512_dpbusd_epi32(accum, a, b);
                }
                let mut partial = [0i32; LANES];
                _mm512_storeu_si512(partial.as_mut_ptr().cast(), accum);
                for (wide, v) in widened.iter_mut().zip(partial) {
                    *wide += i64::from(v);
                }
            }
            let count = (g.n - tile * LANES).min(LANES);
            for (j, wide) in widened[..count].iter().enumerate() {
                let col = tile * LANES + j;
                let correction = if lhs.is_signed() {
                    128 * rhs.column_sums[col]
                } else {
                    0
                };
                out[r * g.n + col] = *wide - correction;
            }
        }
    }
}

/// Retained BF16 pairs with genuine F32 accumulation. Input storage uses
/// raw BF16 bits, finite normal or signed zero only. BF16 subnormal and
/// nonfinite operands reject explicitly: the native instruction uses
/// hardware denormal semantics and does not promise scalar IEEE parity.
pub struct Bf16DotRhs {
    g: Geometry,
    bits: Vec<u16>,
}
fn bf16_value(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}
fn bf16_supported(v: u16) -> bool {
    let exponent = v & 0x7f80;
    exponent != 0x7f80 && (exponent != 0 || v & 0x007f == 0)
}
impl Bf16DotRhs {
    pub fn pack(rhs: &[u16], k: usize, n: usize, limits: CompactDotLimits) -> Result<Self> {
        let g = Geometry::new(k, n, BF16_GROUP)?;
        if rhs.len() != mul(k, n)? {
            return Err(CpuError::Shape("BF16 RHS extent".into()));
        }
        if !rhs.iter().all(|&v| bf16_supported(v)) {
            return Err(err("BF16 nonfinite or subnormal operand"));
        }
        if mul(g.packed, 2)? > limits.max_pack_bytes {
            return Err(err("BF16 packed byte cap"));
        }
        let mut bits = reserve(g.packed, 0u16)?;
        for p in 0..k {
            for c in 0..n {
                bits[g.position(p, c)] = rhs[p * n + c];
            }
        }
        if mul(bits.capacity(), 2)? > limits.max_pack_bytes {
            return Err(err("actual BF16 packed capacity exceeds cap"));
        }
        Ok(Self { g, bits })
    }
    pub fn packed_bytes(&self) -> usize {
        self.bits.capacity() * 2
    }
    pub fn multiply(
        &self,
        lhs: &[u16],
        rows: usize,
        limits: CompactDotLimits,
        kernel: CompactDotKernel,
    ) -> Result<CompactDotOutcome<f32>> {
        let g = self.g;
        let (len, report) = g.admission(DotAdmission {
            rows,
            len: lhs.len(),
            output_element_bytes: 4,
            packed_bytes: self.packed_bytes(),
            limits,
            kernel,
            allowed: CompactDotKernel::Avx512Bf16,
            signed: false,
        })?;
        if !lhs.iter().all(|&v| bf16_supported(v)) {
            return Err(err("BF16 nonfinite or subnormal operand"));
        }
        let mut values = reserve(len, 0f32)?;
        if mul(values.capacity(), 4)? > limits.max_output_bytes {
            return Err(err("actual BF16 output capacity exceeds cap"));
        }
        if len == 0 || g.k == 0 {
            return Ok(CompactDotOutcome { values, report });
        }
        match kernel {
            CompactDotKernel::ScalarReference => {
                for r in 0..rows {
                    for c in 0..g.n {
                        let mut sum = 0f64;
                        for p in 0..g.k {
                            sum += f64::from(bf16_value(lhs[r * g.k + p]))
                                * f64::from(bf16_value(self.bits[g.position(p, c)]));
                        }
                        values[r * g.n + c] = sum as f32;
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            CompactDotKernel::Avx512Bf16 => {
                // SAFETY: exact runtime AVX512BF16/F capability and checked
                // geometry; each vector load addresses a full packed pair.
                unsafe {
                    bf16_kernel(self, lhs, rows, &mut values);
                }
            }
            _ => {
                return Err(CpuError::UnsupportedKernel(
                    "native BF16 target unavailable".into(),
                ))
            }
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(err("BF16 dot output not finite"));
        }
        Ok(CompactDotOutcome { values, report })
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bf16")]
unsafe fn bf16_kernel(rhs: &Bf16DotRhs, lhs: &[u16], rows: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let g = rhs.g;
    for r in 0..rows {
        for tile in 0..g.tiles {
            let mut accum = _mm512_setzero_ps();
            for group in 0..g.groups {
                let p = group * BF16_GROUP;
                let first = lhs[r * g.k + p];
                let second = if p + 1 < g.k { lhs[r * g.k + p + 1] } else { 0 };
                let pair = u32::from(first) | (u32::from(second) << 16);
                let a: __m512bh = std::mem::transmute(_mm512_set1_epi32(pair as i32));
                let offset = (tile * g.groups + group) * LANES * BF16_GROUP;
                let b: __m512bh =
                    std::mem::transmute(_mm512_loadu_si512(rhs.bits.as_ptr().add(offset).cast()));
                accum = _mm512_dpbf16_ps(accum, a, b);
            }
            let mut tmp = [0f32; LANES];
            _mm512_storeu_ps(tmp.as_mut_ptr(), accum);
            let count = (g.n - tile * LANES).min(LANES);
            out[r * g.n + tile * LANES..r * g.n + tile * LANES + count]
                .copy_from_slice(&tmp[..count]);
        }
    }
}

/// Per-output-channel U8 affine weights packed directly into signed native
/// VNNI lanes. Activation scales/zero points are per input row, represented
/// by the same validated AffineWeights container. No dense float RHS or
/// expanded/transposed scratch is constructed.
pub struct AffineDotRhs {
    raw: VnniDotRhs,
    scales: Vec<f32>,
    zeros: Vec<u8>,
}
pub struct AffineDotOutcome {
    /// Exact centered integer products before scale multiplication.
    pub integer_accumulators: Vec<i64>,
    /// Each exact integer accumulator is multiplied by the two F32 stored
    /// scales in F64 and rounded once to F32. This is a distinct numerical
    /// contract from ascending-K dequantized F32 multiply-add rounding.
    pub values: Vec<f32>,
    pub report: CompactDotReport,
    pub parameter_bytes: usize,
}
impl AffineDotRhs {
    pub fn from_weights(weights: &crate::AffineWeights, limits: CompactDotLimits) -> Result<Self> {
        let [n, k] = weights.shape();
        let g = Geometry::new(k, n, VNNI_GROUP)?;
        // The *centered* products can be 255*255 each; bound the output and
        // use i128 for intermediate compensation to prevent false overflow.
        i64::try_from(k)
            .ok()
            .and_then(|k| k.checked_mul(65025))
            .ok_or(CpuError::Overflow)?;
        let parameter_bytes = mul(n, 5)?;
        let total = g
            .packed
            .checked_add(mul(n, 8)?)
            .and_then(|x| x.checked_add(parameter_bytes))
            .ok_or(CpuError::Overflow)?;
        if total > limits.max_pack_bytes {
            return Err(err("affine native packed byte cap"));
        }
        let mut bytes = reserve(g.packed, 0i8)?;
        let mut column_sums = reserve(n, 0i64)?;
        let mut scales = reserve(n, 0f32)?;
        let mut zeros = reserve(n, 0u8)?;
        scales.copy_from_slice(weights.scales());
        zeros.copy_from_slice(weights.zero_points());
        for c in 0..n {
            for p in 0..k {
                let shifted = (weights.codes()[c * k + p] ^ 0x80) as i8;
                bytes[g.position(p, c)] = shifted;
                column_sums[c] += i64::from(shifted);
            }
        }
        let actual = bytes
            .capacity()
            .checked_add(mul(column_sums.capacity(), 8)?)
            .and_then(|v| v.checked_add(scales.capacity().checked_mul(4)?))
            .and_then(|v| v.checked_add(zeros.capacity()))
            .ok_or(CpuError::Overflow)?;
        if actual > limits.max_pack_bytes {
            return Err(err("actual affine packed capacity exceeds cap"));
        }
        Ok(Self {
            raw: VnniDotRhs {
                g,
                bytes,
                column_sums,
            },
            scales,
            zeros,
        })
    }
    pub fn packed_bytes(&self) -> usize {
        self.raw.packed_bytes() + self.scales.capacity() * 4 + self.zeros.capacity()
    }
    pub fn multiply(
        &self,
        activation: &crate::AffineWeights,
        limits: CompactDotLimits,
        kernel: CompactDotKernel,
    ) -> Result<AffineDotOutcome> {
        let [rows, k] = activation.shape();
        let g = self.raw.g;
        if k != g.k {
            return Err(CpuError::Shape("affine activation K mismatch".into()));
        }
        let len = mul(rows, g.n)?;
        let resident_bytes = self.packed_bytes();
        let output_bytes = mul(len, 12)?;
        if resident_bytes > limits.max_pack_bytes || output_bytes > limits.max_output_bytes {
            return Err(err("affine dot combined byte cap"));
        }
        let mut raw = self.raw.multiply(
            ByteDotLhs::Unsigned(activation.codes()),
            rows,
            limits,
            kernel,
        )?;
        let mut values = reserve(len, 0f32)?;
        let actual_output = mul(raw.values.capacity(), 8)?
            .checked_add(mul(values.capacity(), 4)?)
            .ok_or(CpuError::Overflow)?;
        if actual_output > limits.max_output_bytes {
            return Err(err("actual affine output capacity exceeds cap"));
        }
        if len == 0 || k == 0 {
            raw.report.packed_bytes = resident_bytes;
            raw.report.output_bytes = actual_output;
            return Ok(AffineDotOutcome {
                integer_accumulators: raw.values,
                values,
                report: raw.report,
                parameter_bytes: self.scales.capacity() * 4 + self.zeros.capacity(),
            });
        }
        for i in 0..rows {
            let az = i128::from(activation.zero_points()[i]);
            let row_sum = activation.codes()[i * k..(i + 1) * k]
                .iter()
                .map(|&v| i128::from(v))
                .sum::<i128>();
            let a_scale = f64::from(activation.scales()[i]);
            for j in 0..g.n {
                // w_signed = w_unsigned - 128.
                // centered = dot(a,w_signed) + (128-w_z)*sum(a)
                //           - a_z*sum(w_signed) - a_z*(128-w_z)*K
                let shift = 128 - i128::from(self.zeros[j]);
                let t = i * g.n + j;
                let corrected = i128::from(raw.values[t]) + shift * row_sum
                    - az * i128::from(self.raw.column_sums[j])
                    - az * shift * k as i128;
                let corrected = i64::try_from(corrected).map_err(|_| CpuError::Overflow)?;
                let float = (corrected as f64 * a_scale * f64::from(self.scales[j])) as f32;
                if !float.is_finite() {
                    return Err(err("affine dot output not finite"));
                }
                raw.values[t] = corrected;
                values[t] = float;
            }
        }
        raw.report.packed_bytes = resident_bytes;
        raw.report.output_bytes = actual_output;
        Ok(AffineDotOutcome {
            integer_accumulators: raw.values,
            values,
            report: raw.report,
            parameter_bytes: self.scales.capacity() * 4 + self.zeros.capacity(),
        })
    }
}
