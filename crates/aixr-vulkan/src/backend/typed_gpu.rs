//! Strict native integer/bool storage, dispatch and N-D broadcast. There
//! is no floating-point conversion or CPU arithmetic fallback. Bool/U8
//! use packed bytes in aligned u32 words; the last padding lanes are zero. I64 uses two u32 words and optional shaderInt64.
use super::*;

mod argsort;
mod conditional;
mod fusion;
pub use argsort::{ArgsortPlan, ArgsortResult, TopKPlan, TopKResult};
pub use fusion::F32FusionOp;
mod float64;
mod float_bridge;
mod float_matmul;
mod gather;
mod indirect;
pub use indirect::IndirectPrefixResult;
mod layout;
mod matmul;
mod reduction;
mod scatter;
pub use layout::{GpuTypedView, TypedLayout, TypedViewDescriptor};
pub use matmul::{TypedMatmulAccumulator, TypedMatmulAlgorithm};
pub use reduction::{
    TypedReduction, TypedReductionAlgorithm, TypedReductionLimits, TypedReductionPreference,
};
pub use scatter::TypedScatter;
pub const MAX_TYPED_RANK: usize = 16;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedDType {
    I32 = 0,
    U8 = 1,
    Bool = 2,
    I64 = 3,
    U64 = 4,
    F32 = 5,
    F64 = 6,
    I8 = 7,
    I16 = 8,
    U16 = 9,
    U32 = 10,
}
impl TypedDType {
    pub fn logical_element_bytes(self) -> u64 {
        match self {
            Self::I32 | Self::F32 | Self::U32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
            Self::U8 | Self::Bool | Self::I8 => 1,
            Self::I16 | Self::U16 => 2,
        }
    }
    /// Width of the scalar payload, excluding final four-byte alignment.
    /// Use resident_bytes_for for actual device traffic.
    pub fn resident_element_bytes(self) -> u64 {
        self.logical_element_bytes()
    }
    pub fn is_packed(self) -> bool {
        self.logical_element_bytes() < 4
    }
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
    pub fn is_integer(self) -> bool {
        !self.is_float() && self != Self::Bool
    }
    fn is_wide(self) -> bool {
        matches!(self, Self::I64 | Self::U64 | Self::F64)
    }
    /// Exact physical u32-word payload including up to three padding bytes.
    pub fn resident_bytes_for(self, count: usize) -> Result<u64> {
        u64::try_from(self.resident_words(count)?)
            .map_err(|_| Error::Overflow)?
            .checked_mul(4)
            .ok_or(Error::Overflow)
    }
    fn resident_words(self, count: usize) -> Result<usize> {
        if self.is_packed() {
            Ok(count.div_ceil((4 / self.logical_element_bytes()) as usize))
        } else {
            count
                .checked_mul(if self.is_wide() { 2 } else { 1 })
                .ok_or(Error::Overflow)
        }
    }
    fn word_kernel(self) -> Kernel {
        if self.is_wide() {
            Kernel::TypedI64
        } else {
            Kernel::TypedWords
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedOverflow {
    Checked = 0,
    Saturating = 1,
    Wrapping = 2,
}
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedArithmetic {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Rem = 4,
    Min = 5,
    Max = 6,
}
/// Explicit resident arithmetic strategy. LaneAtomic is the general prior
/// packed kernel; WordOwned specializes U8 to four byte lanes per invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedPackedStrategy {
    LaneAtomic,
    WordOwned,
}
/// Evidence of actual backing reuse by a consuming arithmetic call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedReuse {
    UniqueOwned,
    DistinctOutput,
}
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedUnary {
    Neg = 7,
    Abs = 8,
}
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedCompare {
    Eq = 9,
    Ne = 10,
    Lt = 11,
    Le = 12,
    Gt = 13,
    Ge = 14,
}
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedLogical {
    And = 15,
    Or = 16,
    Xor = 17,
}

/// Host values intentionally cannot be confused with floating operands.
#[derive(Clone, Copy, Debug)]
pub enum TypedHostData<'a> {
    I32(&'a [i32]),
    I64(&'a [i64]),
    U64(&'a [u64]),
    /// Raw IEEE bits; upload preserves signed zero and all payload bits.
    F32Bits(&'a [u32]),
    F64Bits(&'a [u64]),
    U8(&'a [u8]),
    I8(&'a [i8]),
    I16(&'a [i16]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    Bool(&'a [bool]),
}
impl TypedHostData<'_> {
    pub fn dtype(self) -> TypedDType {
        match self {
            Self::I32(_) => TypedDType::I32,
            Self::I64(_) => TypedDType::I64,
            Self::U64(_) => TypedDType::U64,
            Self::F32Bits(_) => TypedDType::F32,
            Self::F64Bits(_) => TypedDType::F64,
            Self::U8(_) => TypedDType::U8,
            Self::I8(_) => TypedDType::I8,
            Self::I16(_) => TypedDType::I16,
            Self::U16(_) => TypedDType::U16,
            Self::U32(_) => TypedDType::U32,
            Self::Bool(_) => TypedDType::Bool,
        }
    }
    pub fn len(self) -> usize {
        match self {
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U64(v) | Self::F64Bits(v) => v.len(),
            Self::F32Bits(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }
    fn to_words(self) -> Result<Vec<u32>> {
        let mut words = reserve(self.dtype().resident_words(self.len())?)?;
        match self {
            Self::I32(v) => words.extend(v.iter().map(|&x| x as u32)),
            Self::I64(v) => {
                for &n in v {
                    let b = n as u64;
                    words.extend([b as u32, (b >> 32) as u32]);
                }
            }
            Self::U64(v) | Self::F64Bits(v) => {
                for &b in v {
                    words.extend([b as u32, (b >> 32) as u32]);
                }
            }
            Self::F32Bits(v) | Self::U32(v) => words.extend_from_slice(v),
            Self::I8(v) => words.extend(v.chunks(4).map(|chunk| {
                let mut bytes = [0; 4];
                for (out, &x) in bytes.iter_mut().zip(chunk) {
                    *out = x as u8;
                }
                u32::from_le_bytes(bytes)
            })),
            Self::I16(v) => words.extend(v.chunks(2).map(|chunk| {
                u32::from(chunk[0] as u16)
                    | (u32::from(chunk.get(1).copied().unwrap_or(0) as u16) << 16)
            })),
            Self::U16(v) => words.extend(v.chunks(2).map(|chunk| {
                u32::from(chunk[0]) | (u32::from(chunk.get(1).copied().unwrap_or(0)) << 16)
            })),
            Self::U8(v) => words.extend(v.chunks(4).map(|chunk| {
                let mut bytes = [0; 4];
                bytes[..chunk.len()].copy_from_slice(chunk);
                u32::from_le_bytes(bytes)
            })),
            Self::Bool(v) => words.extend(v.chunks(4).map(|chunk| {
                let mut bytes = [0; 4];
                for (b, &value) in bytes.iter_mut().zip(chunk) {
                    *b = u8::from(value);
                }
                u32::from_le_bytes(bytes)
            })),
        }
        Ok(words)
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypedValues {
    I32(Vec<i32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    F32Bits(Vec<u32>),
    F64Bits(Vec<u64>),
    U8(Vec<u8>),
    I8(Vec<i8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    Bool(Vec<bool>),
}
impl TypedValues {
    pub fn dtype(&self) -> TypedDType {
        match self {
            Self::I32(_) => TypedDType::I32,
            Self::I64(_) => TypedDType::I64,
            Self::U64(_) => TypedDType::U64,
            Self::F32Bits(_) => TypedDType::F32,
            Self::F64Bits(_) => TypedDType::F64,
            Self::U8(_) => TypedDType::U8,
            Self::I8(_) => TypedDType::I8,
            Self::I16(_) => TypedDType::I16,
            Self::U16(_) => TypedDType::U16,
            Self::U32(_) => TypedDType::U32,
            Self::Bool(_) => TypedDType::Bool,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U64(v) | Self::F64Bits(v) => v.len(),
            Self::F32Bits(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Immutable contiguous Vulkan typed tensor. It is impossible to pass this
/// directly to a float kernel: raw storage is private. Clone/reshape aliases
/// retain the same device lease across native submissions.
#[derive(Clone, Debug)]
pub struct GpuTypedTensor {
    storage: GpuBuffer,
    shape: Vec<usize>,
    dtype: TypedDType,
}
impl GpuTypedTensor {
    pub fn allocation_attribution(&self) -> crate::ResourceAttribution {
        self.storage.allocation_attribution()
    }
    pub fn name_allocation(&self, name: &str) -> Result<()> {
        self.storage.name_allocation(name)
    }

    pub fn dtype(&self) -> TypedDType {
        self.dtype
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn len(&self) -> usize {
        if self.shape.contains(&0) {
            0
        } else {
            self.shape.iter().product()
        }
    }
    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }
    pub fn logical_bytes(&self) -> u64 {
        self.len() as u64 * self.dtype.logical_element_bytes()
    }
    /// Actual resident payload, including up to three packed-byte tail padding bytes.
    pub fn resident_bytes(&self) -> u64 {
        self.storage.logical_bytes()
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.storage.allocation_bytes()
    }
    /// True only when the two immutable native tensors retain the same actual device range lease.
    pub fn shares_storage(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.storage.allocation, &other.storage.allocation)
    }
}

fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|e| Error::Internal(format!("typed host allocation: {e}")))?;
    Ok(out)
}

/// Bound every axis, including zero-element tensors. Reverse-order stride
/// products must be representable as uint shader addresses even if a later
/// outer zero dimension empties the tensor.
fn strides(shape: &[usize]) -> Result<(usize, Vec<u32>)> {
    if shape.len() > MAX_TYPED_RANK {
        return Err(Error::Limit {
            name: "typed Vulkan rank",
            requested: shape.len() as u64,
            maximum: MAX_TYPED_RANK as u64,
        });
    }
    let mut out = vec![0; shape.len()];
    let mut count = 1u32;
    for (axis, &d) in shape.iter().enumerate().rev() {
        out[axis] = count;
        count = count
            .checked_mul(u32::try_from(d).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)?;
    }
    Ok((count as usize, out))
}
fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    if rank > MAX_TYPED_RANK {
        return Err(Error::Limit {
            name: "typed Vulkan rank",
            requested: rank as u64,
            maximum: MAX_TYPED_RANK as u64,
        });
    }
    let mut out = vec![1; rank];
    for (k, dim) in out.iter_mut().enumerate().rev() {
        let ai = k.checked_sub(rank - a.len()).map_or(1, |i| a[i]);
        let bi = k.checked_sub(rank - b.len()).map_or(1, |i| b[i]);
        *dim = if ai == bi || bi == 1 {
            ai
        } else if ai == 1 {
            bi
        } else {
            return Err(Error::InvalidShape(format!(
                "typed broadcast axis {k} incompatible dimensions {ai} and {bi}"
            )));
        };
    }
    Ok(out)
}
fn aligned_strides(input: &[usize], output: &[usize]) -> Result<Vec<u32>> {
    let (_, raw) = strides(input)?;
    if input.len() > output.len() {
        return Err(Error::InvalidShape(
            "typed broadcast would remove axes".into(),
        ));
    }
    let leading = output.len() - input.len();
    let mut result = vec![0; output.len()];
    for (axis, (&d, &stride)) in input.iter().zip(&raw).enumerate() {
        let out_axis = leading + axis;
        if d != output[out_axis] && d != 1 {
            return Err(Error::InvalidShape(
                "typed broadcast cannot expand axis".into(),
            ));
        }
        if d != 1 {
            result[out_axis] = stride;
        }
    }
    Ok(result)
}
pub(super) struct WordPlan {
    pub(super) kernel: Kernel,
    pub(super) shape: Vec<usize>,
    pub(super) elements: usize,
    pub(super) params: Vec<u32>,
    pub(super) groups: [u32; 3],
}
impl WordPlan {
    fn packed_word_owned(&mut self, dtype: TypedDType) {
        self.params[1] |= 0x8000_0000;
        self.groups = [
            groups_for(
                (self.elements as u32).div_ceil((4 / dtype.logical_element_bytes()) as u32),
                64,
            ),
            1,
            1,
        ];
    }
    fn is_word_owned(&self) -> bool {
        self.kernel == Kernel::TypedWords
            && self.params.get(1).is_some_and(|x| x & 0x8000_0000 != 0)
    }
    fn new(
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        shape: Vec<usize>,
        op: u32,
        policy: TypedOverflow,
    ) -> Result<Self> {
        let (elements, _) = strides(&shape)?;
        let a_stride = aligned_strides(a.shape(), &shape)?;
        let b_stride = aligned_strides(b.shape(), &shape)?;
        let count = u32::try_from(elements).map_err(|_| Error::Overflow)?;
        let mut params = vec![count, op, policy as u32, a.dtype as u32, shape.len() as u32];
        for axis in (0..shape.len()).rev() {
            params.extend([shape[axis] as u32, a_stride[axis], b_stride[axis]]);
        }
        Ok(Self {
            kernel: a.dtype.word_kernel(),
            shape,
            elements,
            params,
            groups: [groups_for(count, 64), 1, 1],
        })
    }
}

impl VulkanBackend {
    fn typed_check(&self, input: &GpuTypedTensor) -> Result<()> {
        self.check(&input.storage)
    }

    /// Preflight shape and word backing without allocating or uploading.
    /// U8/Bool backing packs four logical bytes per aligned word.
    pub fn validate_typed_shape(&self, shape: &[usize]) -> Result<usize> {
        self.validate_typed_shape_dtype(shape, TypedDType::I32)
    }

    /// Exact physical storage and optional native shader capability admission.
    pub fn validate_typed_shape_dtype(&self, shape: &[usize], dtype: TypedDType) -> Result<usize> {
        self.check_health()?;
        if dtype.is_wide() && !self.info().shader_int64 {
            return Err(Error::Unsupported(format!(
                "native {dtype:?} requires advertised shaderInt64"
            )));
        }
        dtype.word_kernel().check_descriptor_limits(&self.ctx)?;
        let (elements, _) = strides(shape)?;
        memory::f32_buffer_bytes(
            dtype.resident_words(elements)?,
            self.info().max_storage_buffer_range,
        )?;
        if elements != 0 {
            check_dispatch(
                [groups_for(elements as u32, 64), 1, 1],
                self.info().max_compute_work_group_count,
            )?;
            // The longest parameter block carries exactly three words
            // for each axis plus five header words, plus one status word.
            memory::f32_buffer_bytes(5 + 3 * shape.len(), self.info().max_storage_buffer_range)?;
        }
        Ok(elements)
    }

    pub fn upload_typed(&self, data: TypedHostData<'_>, shape: &[usize]) -> Result<GpuTypedTensor> {
        let elements = self.validate_typed_shape_dtype(shape, data.dtype())?;
        if elements != data.len() {
            return Err(Error::InvalidShape(format!(
                "typed upload has {} values, shape requires {elements}",
                data.len()
            )));
        }
        let words = data.to_words()?;
        let storage = self.empty_or_output(data.dtype().resident_words(elements)?)?;
        if elements != 0 {
            let bytes = storage.logical_bytes();
            let mut staging = self.acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_u32(&words)?;
            self.copy_upload(&staging, &storage.allocation, bytes)?;
            staging.finish();
            add_counter(&self.stats.tensor_upload_bytes, bytes);
        }
        Ok(GpuTypedTensor {
            storage,
            shape: shape.to_vec(),
            dtype: data.dtype(),
        })
    }

    fn download_words(&self, input: &GpuBuffer, validation: bool) -> Result<Vec<u32>> {
        self.check(input)?;
        let bytes = input.logical_bytes();
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let mut staging = self.acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
        let duration = self.ctx.submit(|command| unsafe {
            self.ctx.device.cmd_copy_buffer(
                command,
                input.allocation.buffer,
                staging.buffer,
                &[vk::BufferCopy::default().size(bytes)],
            );
            barrier(
                &self.ctx,
                command,
                staging.buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_READ,
            );
        })?;
        self.stats.completed(duration);
        let result = staging.read_u32(input.len())?;
        staging.finish();
        add_counter(&self.stats.download_bytes, bytes);
        if validation {
            add_counter(&self.stats.validation_download_bytes, bytes);
        }
        Ok(result)
    }

    /// Explicit readback of canonical packed FP16/BF16 words. No arithmetic
    /// reinterpretation, widening or requantization is performed.
    pub fn download_compact_tensor(
        &self,
        input: &crate::GpuCompactTensor,
    ) -> Result<aixr_precision::CompactTensor> {
        let words = GpuBuffer {
            allocation: input.allocation.clone(),
            elements: input.elements.div_ceil(2),
        };
        let words = self.download_words(&words, false)?;
        let mut bits = reserve(input.elements)?;
        for word in words {
            bits.push(word as u16);
            if bits.len() < input.elements {
                bits.push((word >> 16) as u16);
            } else if word >> 16 != 0 {
                return Err(Error::Internal("compact tail padding is nonzero".into()));
            }
        }
        aixr_precision::CompactTensor::from_bits(input.format, &input.shape, bits)
            .map_err(|e| Error::Internal(format!("compact readback metadata: {e}")))
    }

    pub fn download_typed(&self, input: &GpuTypedTensor) -> Result<TypedValues> {
        self.typed_check(input)?;
        let words = self.download_words(&input.storage, false)?;
        Ok(match input.dtype {
            TypedDType::I64 => {
                let (pairs, tail) = words.as_chunks::<2>();
                if !tail.is_empty() {
                    return Err(Error::Internal("odd I64 resident word count".into()));
                }
                let mut result = reserve(pairs.len())?;
                for &[lo, hi] in pairs {
                    result.push((u64::from(lo) | (u64::from(hi) << 32)) as i64);
                }
                TypedValues::I64(result)
            }
            TypedDType::U64 | TypedDType::F64 => {
                let (pairs, tail) = words.as_chunks::<2>();
                if !tail.is_empty() {
                    return Err(Error::Internal("odd wide resident word count".into()));
                }
                let mut result = reserve(pairs.len())?;
                result.extend(
                    pairs
                        .iter()
                        .map(|&[lo, hi]| u64::from(lo) | (u64::from(hi) << 32)),
                );
                if input.dtype == TypedDType::U64 {
                    TypedValues::U64(result)
                } else {
                    TypedValues::F64Bits(result)
                }
            }
            TypedDType::F32 => TypedValues::F32Bits(words),
            TypedDType::U32 => TypedValues::U32(words),
            TypedDType::I8 => {
                let mut result = reserve(input.len())?;
                result.extend(
                    words
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .take(input.len())
                        .map(|b| b as i8),
                );
                TypedValues::I8(result)
            }
            TypedDType::I16 => {
                let mut result = reserve(input.len())?;
                result.extend(
                    words
                        .into_iter()
                        .flat_map(|v| [v as u16, (v >> 16) as u16])
                        .take(input.len())
                        .map(|v| v as i16),
                );
                TypedValues::I16(result)
            }
            TypedDType::U16 => {
                let mut result = reserve(input.len())?;
                result.extend(
                    words
                        .into_iter()
                        .flat_map(|v| [v as u16, (v >> 16) as u16])
                        .take(input.len()),
                );
                TypedValues::U16(result)
            }
            TypedDType::I32 => {
                let mut result = reserve(words.len())?;
                result.extend(words.into_iter().map(|x| x as i32));
                TypedValues::I32(result)
            }
            TypedDType::U8 => {
                let mut result = reserve(input.len())?;
                result.extend(
                    words
                        .into_iter()
                        .flat_map(u32::to_le_bytes)
                        .take(input.len()),
                );
                TypedValues::U8(result)
            }
            TypedDType::Bool => {
                let mut result = reserve(input.len())?;
                for byte in words
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .take(input.len())
                {
                    result.push(match byte {
                        0 => false,
                        1 => true,
                        _ => return Err(Error::Internal("noncanonical device Bool byte".into())),
                    });
                }
                TypedValues::Bool(result)
            }
        })
    }

    fn binary_types(&self, a: &GpuTypedTensor, b: &GpuTypedTensor) -> Result<()> {
        self.typed_check(a)?;
        self.typed_check(b)?;
        if a.dtype != b.dtype {
            return Err(Error::InvalidShape(
                "implicit typed Vulkan promotion forbidden".into(),
            ));
        }
        Ok(())
    }

    /// Execute checked, saturating or wrapping arithmetic on native I32/U8.
    /// All overflow decisions are made by the integer shader. Checked error
    /// and zero-divisor status is a single 4-byte device readback; failures
    /// never expose computed output. If both errors exist, zero divisor wins.
    pub fn typed_arithmetic(
        &self,
        op: TypedArithmetic,
        policy: TypedOverflow,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
    ) -> Result<GpuTypedTensor> {
        self.typed_arithmetic_strategy(op, policy, a, b, TypedPackedStrategy::LaneAtomic)
    }
    fn arithmetic_plan(
        &self,
        op: TypedArithmetic,
        policy: TypedOverflow,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        strategy: TypedPackedStrategy,
    ) -> Result<(WordPlan, bool)> {
        self.binary_types(a, b)?;
        if !a.dtype.is_integer() {
            return Err(Error::Unsupported(
                "typed arithmetic requires integer dtype".into(),
            ));
        }
        let may_error = matches!(op, TypedArithmetic::Div | TypedArithmetic::Rem)
            || (policy == TypedOverflow::Checked
                && matches!(
                    op,
                    TypedArithmetic::Add | TypedArithmetic::Sub | TypedArithmetic::Mul
                ));
        let shape = broadcast_shape(a.shape(), b.shape())?;
        let mut plan = WordPlan::new(a, b, shape, op as u32, policy)?;
        if strategy == TypedPackedStrategy::WordOwned {
            if !a.dtype.is_packed() {
                return Err(Error::Unsupported(
                    "packed word strategy requires packed integer dtype".into(),
                ));
            }
            plan.packed_word_owned(a.dtype);
        }
        Ok((plan, may_error))
    }
    /// Compare explicitly selected packed strategies under identical
    /// semantics, shape and native device, without hidden CPU fallback.
    pub fn typed_arithmetic_strategy(
        &self,
        op: TypedArithmetic,
        policy: TypedOverflow,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        strategy: TypedPackedStrategy,
    ) -> Result<GpuTypedTensor> {
        let (plan, check) = self.arithmetic_plan(op, policy, a, b, strategy)?;
        self.dispatch_typed(a, b, a.dtype, plan, check)
    }
    /// Consumes the destination tensor and reuses its native backing only if
    /// it is the sole owner (including in-flight and view/reshape leases),
    /// exact output shape, and the arithmetic policy cannot fail on values.
    /// Packed U8 uses one complete word per invocation. A broadcast/aliased/
    /// checked-fallible operand gets a distinct output instead.
    pub fn typed_arithmetic_owned(
        &self,
        op: TypedArithmetic,
        policy: TypedOverflow,
        a: GpuTypedTensor,
        b: &GpuTypedTensor,
    ) -> Result<(GpuTypedTensor, TypedReuse)> {
        let strategy = if a.dtype.is_packed() {
            TypedPackedStrategy::WordOwned
        } else {
            TypedPackedStrategy::LaneAtomic
        };
        let (plan, check) = self.arithmetic_plan(op, policy, &a, b, strategy)?;
        let reuse = !check
            && !a.is_empty()
            && plan.shape == a.shape
            && Arc::strong_count(&a.storage.allocation) == 1
            && !Arc::ptr_eq(&a.storage.allocation, &b.storage.allocation);
        // The caller moved a into this function, so a sole strong reference
        // cannot be cloned by any other safe thread after this check. A
        // retained native event/view increases the same lease's strong count.
        if reuse {
            let output = a.storage.clone();
            Ok((
                self.dispatch_typed_output(&a, b, None, a.dtype, plan, false, Some(output))?,
                TypedReuse::UniqueOwned,
            ))
        } else {
            Ok((
                self.dispatch_typed(&a, b, a.dtype, plan, check)?,
                TypedReuse::DistinctOutput,
            ))
        }
    }
    pub fn typed_unary(
        &self,
        op: TypedUnary,
        policy: TypedOverflow,
        a: &GpuTypedTensor,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        if !a.dtype.is_integer() {
            return Err(Error::Unsupported(
                "typed unary requires integer dtype".into(),
            ));
        }
        let may_error = policy == TypedOverflow::Checked
            && (a.dtype != TypedDType::U8 || op == TypedUnary::Neg);
        let plan = WordPlan::new(a, a, a.shape.clone(), op as u32, policy)?;
        self.dispatch_typed(a, a, a.dtype, plan, may_error)
    }

    pub fn typed_compare(
        &self,
        op: TypedCompare,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
    ) -> Result<GpuTypedTensor> {
        self.binary_types(a, b)?;
        if a.dtype.is_float() {
            return self.typed_float_compare(op, a, b);
        }
        if a.dtype == TypedDType::Bool && !matches!(op, TypedCompare::Eq | TypedCompare::Ne) {
            return Err(Error::Unsupported("Bool ordering is not supported".into()));
        }
        let shape = broadcast_shape(a.shape(), b.shape())?;
        let plan = WordPlan::new(a, b, shape, op as u32, TypedOverflow::Wrapping)?;
        self.dispatch_typed(a, b, TypedDType::Bool, plan, false)
    }

    pub fn typed_logical(
        &self,
        op: TypedLogical,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
    ) -> Result<GpuTypedTensor> {
        self.binary_types(a, b)?;
        if a.dtype != TypedDType::Bool {
            return Err(Error::Unsupported("logical operation requires Bool".into()));
        }
        let shape = broadcast_shape(a.shape(), b.shape())?;
        let plan = WordPlan::new(a, b, shape, op as u32, TypedOverflow::Wrapping)?;
        self.dispatch_typed(a, b, TypedDType::Bool, plan, false)
    }

    pub fn typed_not(&self, a: &GpuTypedTensor) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        if a.dtype != TypedDType::Bool {
            return Err(Error::Unsupported("Not requires Bool".into()));
        }
        let plan = WordPlan::new(a, a, a.shape.clone(), 18, TypedOverflow::Wrapping)?;
        self.dispatch_typed(a, a, TypedDType::Bool, plan, false)
    }

    /// Checked contiguous reshape is an alias, not a transfer or dispatch.
    pub fn typed_reshape(&self, a: &GpuTypedTensor, shape: &[usize]) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        if self.validate_typed_shape_dtype(shape, a.dtype)? != a.len() {
            return Err(Error::InvalidShape(
                "typed reshape changes element count".into(),
            ));
        }
        Ok(GpuTypedTensor {
            storage: a.storage.clone(),
            shape: shape.to_vec(),
            dtype: a.dtype,
        })
    }

    /// Explicit materialized native broadcast. Broadcasting is also fused
    /// directly into the address mapping in arithmetic and comparison.
    pub fn typed_broadcast(&self, a: &GpuTypedTensor, shape: &[usize]) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        self.validate_typed_shape_dtype(shape, a.dtype)?;
        let plan = WordPlan::new(a, a, shape.to_vec(), 19, TypedOverflow::Wrapping)?;
        self.dispatch_typed(a, a, a.dtype, plan, false)
    }

    /// Strict same-width typed integer casts. Bool exact converts canonical
    /// 0/1 directly; I32 -> U8 obeys the explicit overflow policy. U8 -> I32
    /// is exact under all policies. Bool identity is handled by reshape/alias.
    pub fn typed_cast_integer(
        &self,
        a: &GpuTypedTensor,
        to: TypedDType,
        policy: TypedOverflow,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        if a.dtype.is_float() || to.is_float() {
            return Err(Error::Unsupported(
                "integer cast requires integer storage".into(),
            ));
        }
        if to == TypedDType::Bool {
            return Err(Error::Unsupported(
                "integer cast target Bool requires truthy".into(),
            ));
        }
        if a.dtype == to {
            return Ok(GpuTypedTensor {
                storage: a.storage.clone(),
                shape: a.shape.clone(),
                dtype: to,
            });
        }
        if matches!(
            a.dtype,
            TypedDType::I8 | TypedDType::I16 | TypedDType::U16 | TypedDType::U32
        ) || matches!(
            to,
            TypedDType::I8 | TypedDType::I16 | TypedDType::U16 | TypedDType::U32
        ) {
            if !self.info().shader_int64 {
                return Err(Error::Unsupported(
                    "cross-width integer cast requires shaderInt64".into(),
                ));
            }
            let mut plan = WordPlan::new(a, a, a.shape.clone(), 44, policy)?;
            plan.kernel = Kernel::TypedI64;
            plan.params = vec![a.len() as u32, 44, policy as u32, a.dtype as u32, to as u32];
            return self.dispatch_typed(a, a, to, plan, policy == TypedOverflow::Checked);
        }
        let op = match (a.dtype, to) {
            (TypedDType::I32, TypedDType::U8) => 21,
            (TypedDType::I32 | TypedDType::U8 | TypedDType::Bool, TypedDType::U64) => 34,
            (TypedDType::I64, TypedDType::U64) => 35,
            (TypedDType::U64, TypedDType::I64) => 36,
            (TypedDType::U64, TypedDType::I32) => 37,
            (TypedDType::U64, TypedDType::U8) => 38,
            (TypedDType::I32 | TypedDType::U8 | TypedDType::Bool, TypedDType::I64) => 27,
            (TypedDType::I64, TypedDType::I32) => 28,
            (TypedDType::I64, TypedDType::U8) => 29,
            (TypedDType::Bool | TypedDType::U8, TypedDType::I32) => 22,
            (TypedDType::Bool, TypedDType::U8) => 33,
            _ => return Err(Error::Unsupported("typed cast dtype pair".into())),
        };
        let mut plan = WordPlan::new(a, a, a.shape.clone(), op, policy)?;
        if matches!(op, 27 | 34) {
            plan.kernel = Kernel::TypedI64;
        }
        self.dispatch_typed(
            a,
            a,
            to,
            plan,
            matches!(op, 21 | 28 | 29 | 34 | 35 | 36 | 37 | 38) && policy == TypedOverflow::Checked,
        )
    }
    /// Native integer truthiness. Negative I32 values are nonzero and no
    /// conversion through float or host arithmetic is performed.
    pub fn typed_truthy(&self, a: &GpuTypedTensor) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        if !a.dtype.is_integer() {
            return Err(Error::Unsupported("truthy requires integer input".into()));
        }
        let plan = WordPlan::new(a, a, a.shape.clone(), 23, TypedOverflow::Wrapping)?;
        self.dispatch_typed(a, a, TypedDType::Bool, plan, false)
    }
    /// Exact integer/IEEE conversions use a shaderInt64 bit implementation:
    /// checked conversion in both directions, no hardware floating round-trip.
    /// RoundFloat accepts only F32/F64 width conversion and canonicalizes a
    /// changing-width NaN to a quiet NaN preserving its sign.
    pub fn typed_cast_float(
        &self,
        a: &GpuTypedTensor,
        to: TypedDType,
        round_float: bool,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        if a.dtype == to {
            if a.dtype.is_float() {
                return Ok(a.clone());
            }
            return Err(Error::Unsupported(
                "typed float cast requires a float dtype".into(),
            ));
        }
        let permitted = if round_float {
            a.dtype.is_float() && to.is_float()
        } else {
            (a.dtype.is_integer() && to.is_float()) || (a.dtype.is_float() && to.is_integer())
        };
        if !permitted {
            return Err(Error::Unsupported(
                "typed float cast dtype/policy combination".into(),
            ));
        }
        if !self.info().shader_int64 {
            return Err(Error::Unsupported(
                "native IEEE cast requires advertised shaderInt64".into(),
            ));
        }
        let op = if round_float {
            41
        } else if a.dtype.is_float() {
            40
        } else {
            39
        };
        let mut plan = WordPlan::new(a, a, a.shape.clone(), op, TypedOverflow::Checked)?;
        plan.kernel = Kernel::TypedI64;
        plan.params = vec![a.len() as u32, op, 0, a.dtype as u32, to as u32];
        self.dispatch_typed(a, a, to, plan, !round_float)
    }
    fn dispatch_typed(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        dtype: TypedDType,
        plan: WordPlan,
        check_status: bool,
    ) -> Result<GpuTypedTensor> {
        self.dispatch_typed_extra(a, b, None, dtype, plan, check_status)
    }
    fn dispatch_typed_extra(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        extra: Option<&GpuTypedTensor>,
        dtype: TypedDType,
        plan: WordPlan,
        check_status: bool,
    ) -> Result<GpuTypedTensor> {
        self.dispatch_typed_output(a, b, extra, dtype, plan, check_status, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn dispatch_typed_output(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        extra: Option<&GpuTypedTensor>,
        dtype: TypedDType,
        plan: WordPlan,
        check_status: bool,
        reused: Option<GpuBuffer>,
    ) -> Result<GpuTypedTensor> {
        if plan.elements != self.validate_typed_shape_dtype(&plan.shape, dtype)? {
            return Err(Error::Internal(
                "typed plan shape changed after validation".into(),
            ));
        }
        if matches!(
            plan.kernel,
            Kernel::TypedI64
                | Kernel::TypedScatter
                | Kernel::TypedParallelReduce64
                | Kernel::TypedTiledMatmul64
        ) && !self.info().shader_int64
        {
            return Err(Error::Unsupported(
                "native I64 requires advertised shaderInt64".into(),
            ));
        }
        if matches!(plan.kernel, Kernel::TypedF64 | Kernel::TypedRangeF64)
            && !self.info().shader_float64
        {
            return Err(Error::Unsupported(
                "native F64 requires advertised shaderFloat64".into(),
            ));
        }
        let is_word_owned = plan.is_word_owned();
        let reusing = reused.is_some();
        let output = match reused {
            Some(owned) => owned,
            None => self.empty_or_output(dtype.resident_words(plan.elements)?)?,
        };
        if !output.is_empty() {
            // Device-local status initialized by a native fill command; no
            // staging data or CPU scalar reduction. Atomic storage updates
            // cross workgroups without races. Status is always bound.
            let status = self.empty_or_output(1)?;
            let params = self.upload_params(&plan.params)?;
            let pipeline = self.pipeline(plan.kernel)?;
            let mut bindings: Vec<&memory::Allocation> = vec![
                &a.storage.allocation,
                &b.storage.allocation,
                &output.allocation,
                &status.allocation,
                &params,
            ];
            if let Some(t) = extra {
                bindings.push(&t.storage.allocation);
            }
            let descriptors = pipeline.descriptors(&bindings)?;
            let probe = self.dispatch_probe(plan.kernel.name(), plan.groups)?;
            let duration = self.ctx.submit(|command| unsafe {
                let dev = &self.ctx.device;
                dev.cmd_fill_buffer(command, status.allocation.buffer, 0, 4, 0);
                barrier(
                    &self.ctx,
                    command,
                    status.allocation.buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                );
                if reusing {
                    // Prior submissions and in-place bindings need an explicit
                    // read/write dependency on the same device allocation.
                    barrier(
                        &self.ctx,
                        command,
                        output.allocation.buffer,
                        vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    );
                }
                if dtype.is_packed() && !is_word_owned {
                    // Each lane owns a disjoint byte. Fill padding/initial bits on
                    // device; atomicOr merges concurrent output lanes in one word.
                    dev.cmd_fill_buffer(
                        command,
                        output.allocation.buffer,
                        0,
                        output.logical_bytes(),
                        0,
                    );
                    barrier(
                        &self.ctx,
                        command,
                        output.allocation.buffer,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::AccessFlags::TRANSFER_WRITE,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                    );
                }
                probe.start(command);
                dev.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
                dev.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &[descriptors.set],
                    &[],
                );
                dev.cmd_dispatch(command, plan.groups[0], plan.groups[1], plan.groups[2]);
                barrier(
                    &self.ctx,
                    command,
                    output.allocation.buffer,
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
                );
                // When no invocation overflows, status is still the transfer
                // fill value. Include TRANSFER_WRITE as well as any atomic
                // SHADER_WRITE in the dependency before explicit readback.
                barrier(
                    &self.ctx,
                    command,
                    status.allocation.buffer,
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                );
                probe.end(command);
            })?;
            self.stats.completed(duration);
            add_counter(&self.stats.dispatches, 1);
            probe.complete(duration)?;
            if check_status {
                match self.download_words(&status, true)?.as_slice() {
                    [0] => (),
                    [1] => return Err(Error::TypedIntegerOverflow),
                    [2 | 3] => return Err(Error::TypedZeroDivisor),
                    [4..=7] => {
                        return Err(Error::InvalidShape(
                            "typed Vulkan index, scan axis or range length outside bounds".into(),
                        ))
                    }
                    _ => return Err(Error::Internal("invalid typed arithmetic status".into())),
                }
            }
        }
        Ok(GpuTypedTensor {
            storage: output,
            shape: plan.shape,
            dtype,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_and_broadcast_metadata_checked_without_device() {
        assert_eq!(strides(&[]).unwrap(), (1, vec![]));
        assert_eq!(strides(&[2, 1, 3]).unwrap(), (6, vec![3, 3, 1]));
        assert_eq!(strides(&[0, 3]).unwrap(), (0, vec![3, 1]));
        assert!(strides(&[1; MAX_TYPED_RANK + 1]).is_err());
        assert!(strides(&[0, u32::MAX as usize, 2]).is_err());
        if usize::BITS > 32 {
            assert!(strides(&[0, usize::MAX]).is_err());
        }
        assert_eq!(broadcast_shape(&[2, 1, 3], &[1, 4, 1]).unwrap(), [2, 4, 3]);
        assert_eq!(broadcast_shape(&[0, 3], &[1, 3]).unwrap(), [0, 3]);
        assert_eq!(broadcast_shape(&[], &[]).unwrap(), []);
        assert!(broadcast_shape(&[0, 3], &[2, 3]).is_err());
        assert_eq!(aligned_strides(&[2, 1, 3], &[2, 4, 3]).unwrap(), [3, 0, 1]);
        assert_eq!(aligned_strides(&[1, 4, 1], &[2, 4, 3]).unwrap(), [0, 1, 0]);
        assert_eq!(aligned_strides(&[], &[2, 4, 3]).unwrap(), [0, 0, 0]);
        assert!(aligned_strides(&[2, 3], &[3]).is_err());
        assert!(aligned_strides(&[2, 3], &[4, 3]).is_err());
    }
}
