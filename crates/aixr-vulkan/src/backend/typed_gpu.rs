//! Strict native integer/bool storage, dispatch and N-D broadcast. There
//! is no floating-point conversion or CPU arithmetic fallback. Bool/U8
//! use widened u32 words. I64 uses two u32 words and optional shaderInt64.
use super::*;

mod gather;
mod layout;
mod matmul;
mod reduction;
pub use reduction::{TypedReduction, TypedReductionLimits};
pub const MAX_TYPED_RANK: usize = 16;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypedDType {
    I32 = 0,
    U8 = 1,
    Bool = 2,
    I64 = 3,
}
impl TypedDType {
    pub fn logical_element_bytes(self) -> u64 {
        match self {
            Self::I32 => 4,
            Self::I64 => 8,
            Self::U8 | Self::Bool => 1,
        }
    }
    pub fn resident_element_bytes(self) -> u64 {
        self.words_per_element() as u64 * 4
    }
    fn words_per_element(self) -> usize {
        if self == Self::I64 {
            2
        } else {
            1
        }
    }
    fn resident_words(self, count: usize) -> Result<usize> {
        count
            .checked_mul(self.words_per_element())
            .ok_or(Error::Overflow)
    }
    fn word_kernel(self) -> Kernel {
        if self == Self::I64 {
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
    U8(&'a [u8]),
    Bool(&'a [bool]),
}
impl TypedHostData<'_> {
    pub fn dtype(self) -> TypedDType {
        match self {
            Self::I32(_) => TypedDType::I32,
            Self::I64(_) => TypedDType::I64,
            Self::U8(_) => TypedDType::U8,
            Self::Bool(_) => TypedDType::Bool,
        }
    }
    pub fn len(self) -> usize {
        match self {
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U8(v) => v.len(),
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
            Self::U8(v) => words.extend(v.iter().map(|&x| u32::from(x))),
            Self::Bool(v) => words.extend(v.iter().map(|&x| u32::from(x))),
        }
        Ok(words)
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypedValues {
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    Bool(Vec<bool>),
}
impl TypedValues {
    pub fn dtype(&self) -> TypedDType {
        match self {
            Self::I32(_) => TypedDType::I32,
            Self::I64(_) => TypedDType::I64,
            Self::U8(_) => TypedDType::U8,
            Self::Bool(_) => TypedDType::Bool,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U8(v) => v.len(),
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
    pub fn dtype(&self) -> TypedDType {
        self.dtype
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn len(&self) -> usize {
        self.storage.len() / self.dtype.words_per_element()
    }
    pub fn is_empty(&self) -> bool {
        self.storage.is_empty()
    }
    pub fn logical_bytes(&self) -> u64 {
        self.len() as u64 * self.dtype.logical_element_bytes()
    }
    /// Actual resident word payload; includes U8/Bool widening overhead.
    pub fn resident_bytes(&self) -> u64 {
        self.storage.logical_bytes()
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.storage.allocation_bytes()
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
struct WordPlan {
    kernel: Kernel,
    shape: Vec<usize>,
    elements: usize,
    params: Vec<u32>,
    groups: [u32; 3],
}
impl WordPlan {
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
    /// A U8/Bool logical byte requires four bytes of resident word storage.
    pub fn validate_typed_shape(&self, shape: &[usize]) -> Result<usize> {
        self.validate_typed_shape_dtype(shape, TypedDType::I32)
    }

    /// Exact physical storage and optional native shader capability admission.
    pub fn validate_typed_shape_dtype(&self, shape: &[usize], dtype: TypedDType) -> Result<usize> {
        self.check_health()?;
        if dtype == TypedDType::I64 && !self.info().shader_int64 {
            return Err(Error::Unsupported(
                "native I64 requires advertised shaderInt64".into(),
            ));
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
            TypedDType::I32 => {
                let mut result = reserve(words.len())?;
                result.extend(words.into_iter().map(|x| x as i32));
                TypedValues::I32(result)
            }
            TypedDType::U8 => {
                let mut result = reserve(words.len())?;
                for word in words {
                    result.push(
                        u8::try_from(word)
                            .map_err(|_| Error::Internal("noncanonical device U8 word".into()))?,
                    );
                }
                TypedValues::U8(result)
            }
            TypedDType::Bool => {
                let mut result = reserve(words.len())?;
                for word in words {
                    result.push(match word {
                        0 => false,
                        1 => true,
                        _ => return Err(Error::Internal("noncanonical device Bool word".into())),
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
        self.binary_types(a, b)?;
        if a.dtype == TypedDType::Bool {
            return Err(Error::Unsupported("arithmetic on Bool".into()));
        }
        let may_error = matches!(op, TypedArithmetic::Div | TypedArithmetic::Rem)
            || (policy == TypedOverflow::Checked
                && matches!(
                    op,
                    TypedArithmetic::Add | TypedArithmetic::Sub | TypedArithmetic::Mul
                ));
        let shape = broadcast_shape(a.shape(), b.shape())?;
        let plan = WordPlan::new(a, b, shape, op as u32, policy)?;
        self.dispatch_typed(a, b, a.dtype, plan, may_error)
    }

    pub fn typed_unary(
        &self,
        op: TypedUnary,
        policy: TypedOverflow,
        a: &GpuTypedTensor,
    ) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        if a.dtype == TypedDType::Bool {
            return Err(Error::Unsupported("integer unary operation on Bool".into()));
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
        if to == TypedDType::Bool {
            return Err(Error::Unsupported(
                "integer cast target Bool requires truthy".into(),
            ));
        }
        if a.dtype == to || (to == TypedDType::I32 && a.dtype == TypedDType::U8) {
            // DType reinterpretation between U8 and I32 is exact because U8
            // storage uses canonical widened words, not packed bytes.
            return Ok(GpuTypedTensor {
                storage: a.storage.clone(),
                shape: a.shape.clone(),
                dtype: to,
            });
        }
        let op = match (a.dtype, to) {
            (TypedDType::I32, TypedDType::U8) => 21,
            (TypedDType::I32 | TypedDType::U8 | TypedDType::Bool, TypedDType::I64) => 27,
            (TypedDType::I64, TypedDType::I32) => 28,
            (TypedDType::I64, TypedDType::U8) => 29,
            (TypedDType::Bool, TypedDType::I32 | TypedDType::U8) => 22,
            _ => return Err(Error::Unsupported("typed cast dtype pair".into())),
        };
        let mut plan = WordPlan::new(a, a, a.shape.clone(), op, policy)?;
        if op == 27 {
            plan.kernel = Kernel::TypedI64;
        }
        self.dispatch_typed(
            a,
            a,
            to,
            plan,
            matches!(op, 21 | 28 | 29) && policy == TypedOverflow::Checked,
        )
    }
    /// Native integer truthiness. Negative I32 values are nonzero and no
    /// conversion through float or host arithmetic is performed.
    pub fn typed_truthy(&self, a: &GpuTypedTensor) -> Result<GpuTypedTensor> {
        self.typed_check(a)?;
        if a.dtype == TypedDType::Bool {
            return Err(Error::Unsupported("truthy requires integer input".into()));
        }
        let plan = WordPlan::new(a, a, a.shape.clone(), 23, TypedOverflow::Wrapping)?;
        self.dispatch_typed(a, a, TypedDType::Bool, plan, false)
    }
    fn dispatch_typed(
        &self,
        a: &GpuTypedTensor,
        b: &GpuTypedTensor,
        dtype: TypedDType,
        plan: WordPlan,
        check_status: bool,
    ) -> Result<GpuTypedTensor> {
        if plan.elements != self.validate_typed_shape_dtype(&plan.shape, dtype)? {
            return Err(Error::Internal(
                "typed plan shape changed after validation".into(),
            ));
        }
        if plan.kernel == Kernel::TypedI64 && !self.info().shader_int64 {
            return Err(Error::Unsupported(
                "native I64 requires advertised shaderInt64".into(),
            ));
        }
        let output = self.empty_or_output(dtype.resident_words(plan.elements)?)?;
        if !output.is_empty() {
            // Device-local status initialized by a native fill command; no
            // staging data or CPU scalar reduction. Atomic storage updates
            // cross workgroups without races. Status is always bound.
            let status = self.empty_or_output(1)?;
            let params = self.upload_params(&plan.params)?;
            let pipeline = self.pipeline(plan.kernel)?;
            let descriptors = pipeline.descriptors(&[
                &a.storage.allocation,
                &b.storage.allocation,
                &output.allocation,
                &status.allocation,
                &params,
            ])?;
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
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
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
            })?;
            self.stats.completed(duration);
            add_counter(&self.stats.dispatches, 1);
            if check_status {
                match self.download_words(&status, true)?.as_slice() {
                    [0] => (),
                    [1] => return Err(Error::TypedIntegerOverflow),
                    [2 | 3] => return Err(Error::TypedZeroDivisor),
                    [4] => {
                        return Err(Error::InvalidShape(
                            "typed Vulkan gather index outside axis".into(),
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
