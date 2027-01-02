//! Checked eager tensor facade. CPU and resident Vulkan operations are explicit.
use aixr_core::{ops, DType, Error, Layout, Result, Tensor};
pub use aixr_integer::OverflowPolicy;
use aixr_integer::{Arithmetic, BoolOp, TypedTensor};
use aixr_precision::{CompactTensor, FloatFormat, MatmulOperand};
#[cfg(feature = "cuda")]
use std::rc::Rc;
use std::sync::Arc;
mod attention;
#[cfg(feature = "vulkan")]
pub use attention::{EagerResidentRaggedGradients, EagerResidentRaggedResult};
mod compact_ops;
mod program;
mod public_ops;
pub use attention::{
    EagerAttentionDiffOptions, EagerAttentionGradients, EagerAttentionOptions,
    EagerAttentionTangents, EagerRaggedExecution, EagerRaggedGradientExecution,
    EagerRaggedGradients, EagerRaggedResult,
};
pub use program::{
    EagerProgram, EagerProgramLimits, EagerProgramNode, EagerProgramOp, EagerValueSpec,
    ProgramAttentionOptions, ValueId,
};
pub use public_ops::{
    EagerMatmulOutcome, EagerPreparedMatmul, EagerPreparedOutcome, EagerSortResult, MatmulExecution,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementType {
    F32,
    F64,
    F16,
    BF16,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Bool,
}
impl ElementType {
    pub const fn byte_width(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            _ => 1,
        }
    }
    fn dense(self) -> Option<DType> {
        match self {
            Self::F32 => Some(DType::F32),
            Self::F64 => Some(DType::F64),
            _ => None,
        }
    }
    fn compact(self) -> Option<FloatFormat> {
        match self {
            Self::F16 => Some(FloatFormat::F16),
            Self::BF16 => Some(FloatFormat::Bf16),
            _ => None,
        }
    }
    #[cfg(feature = "vulkan")]
    fn is_int(self) -> bool {
        self.dense().is_none() && self.compact().is_none() && self != Self::Bool
    }
}
#[derive(Clone)]
pub enum EagerDevice {
    Cpu,
    #[cfg(feature = "vulkan")]
    Vulkan(Arc<aixr_vulkan::VulkanBackend>),
    /// CUDA driver session is thread-bound. Enabling CUDA makes EagerTensor !Send/!Sync.
    #[cfg(feature = "cuda")]
    Cuda(Rc<aixr_cuda::Session>),
}
impl std::fmt::Debug for EagerDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => f.write_str("Cpu"),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(b) => f.debug_tuple("Vulkan").field(&Arc::as_ptr(b)).finish(),
            #[cfg(feature = "cuda")]
            Self::Cuda(b) => f.debug_tuple("Cuda").field(&b.info().ordinal).finish(),
        }
    }
}
impl EagerDevice {
    pub fn same_context(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Cpu, Self::Cpu) => true,
            #[cfg(feature = "vulkan")]
            (Self::Vulkan(a), Self::Vulkan(b)) => Arc::ptr_eq(a, b),
            #[cfg(feature = "cuda")]
            (Self::Cuda(a), Self::Cuda(b)) => Rc::ptr_eq(a, b),
            #[cfg(any(feature = "cuda", feature = "vulkan"))]
            _ => false,
        }
    }
}
#[derive(Clone)]
enum Storage {
    Dense(Tensor),
    Compact(Arc<CompactTensor>),
    I8(TypedTensor<i8>),
    I16(TypedTensor<i16>),
    I32(TypedTensor<i32>),
    I64(TypedTensor<i64>),
    U8(TypedTensor<u8>),
    U16(TypedTensor<u16>),
    U32(TypedTensor<u32>),
    U64(TypedTensor<u64>),
    Bool(TypedTensor<bool>),
    #[cfg(feature = "vulkan")]
    Gpu(aixr_vulkan::GpuTypedTensor, Arc<aixr_vulkan::VulkanBackend>),
    #[cfg(feature = "cuda")]
    Cuda(Rc<aixr_cuda::Buffer>, Vec<usize>, Rc<aixr_cuda::Session>),
    #[cfg(feature = "vulkan")]
    GpuCompact(
        aixr_vulkan::GpuCompactTensor,
        Vec<usize>,
        Arc<aixr_vulkan::VulkanBackend>,
    ),
}
/// Immutable tensor value retaining its actual native storage and execution context.
#[derive(Clone)]
pub struct EagerTensor(Storage);
impl std::fmt::Debug for EagerTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EagerTensor")
            .field("dtype", &self.dtype())
            .field("shape", &self.shape())
            .field("device", &self.device())
            .finish()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unary {
    Neg,
    Abs,
    Relu,
    Exp,
    Log,
    Sqrt,
    Tanh,
    Sigmoid,
    Silu,
}
fn unsupported(message: &str) -> Error {
    Error::Unsupported(message.into())
}
fn precision_error(e: aixr_precision::PrecisionError) -> Error {
    Error::InvalidArgument(e.to_string())
}
impl From<Tensor> for EagerTensor {
    fn from(t: Tensor) -> Self {
        Self(Storage::Dense(t))
    }
}
impl From<CompactTensor> for EagerTensor {
    fn from(t: CompactTensor) -> Self {
        Self(Storage::Compact(Arc::new(t)))
    }
}
impl From<TypedTensor<i8>> for EagerTensor {
    fn from(t: TypedTensor<i8>) -> Self {
        Self(Storage::I8(t))
    }
}
impl From<TypedTensor<i16>> for EagerTensor {
    fn from(t: TypedTensor<i16>) -> Self {
        Self(Storage::I16(t))
    }
}
impl From<TypedTensor<i32>> for EagerTensor {
    fn from(t: TypedTensor<i32>) -> Self {
        Self(Storage::I32(t))
    }
}
impl From<TypedTensor<i64>> for EagerTensor {
    fn from(t: TypedTensor<i64>) -> Self {
        Self(Storage::I64(t))
    }
}
impl From<TypedTensor<u8>> for EagerTensor {
    fn from(t: TypedTensor<u8>) -> Self {
        Self(Storage::U8(t))
    }
}
impl From<TypedTensor<u16>> for EagerTensor {
    fn from(t: TypedTensor<u16>) -> Self {
        Self(Storage::U16(t))
    }
}
impl From<TypedTensor<u32>> for EagerTensor {
    fn from(t: TypedTensor<u32>) -> Self {
        Self(Storage::U32(t))
    }
}
impl From<TypedTensor<u64>> for EagerTensor {
    fn from(t: TypedTensor<u64>) -> Self {
        Self(Storage::U64(t))
    }
}
impl From<TypedTensor<bool>> for EagerTensor {
    fn from(t: TypedTensor<bool>) -> Self {
        Self(Storage::Bool(t))
    }
}

impl EagerTensor {
    pub fn dtype(&self) -> ElementType {
        match &self.0 {
            Storage::Dense(t) => match t.dtype() {
                DType::F32 => ElementType::F32,
                DType::F64 => ElementType::F64,
            },
            Storage::Compact(t) => match t.format() {
                FloatFormat::F16 => ElementType::F16,
                FloatFormat::Bf16 => ElementType::BF16,
            },
            Storage::I8(_) => ElementType::I8,
            Storage::I16(_) => ElementType::I16,
            Storage::I32(_) => ElementType::I32,
            Storage::I64(_) => ElementType::I64,
            Storage::U8(_) => ElementType::U8,
            Storage::U16(_) => ElementType::U16,
            Storage::U32(_) => ElementType::U32,
            Storage::U64(_) => ElementType::U64,
            Storage::Bool(_) => ElementType::Bool,
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, _) => gpu_dtype(t.dtype()),
            #[cfg(feature = "cuda")]
            Storage::Cuda(..) => ElementType::F32,
            #[cfg(feature = "vulkan")]
            Storage::GpuCompact(t, _, _) => match t.format() {
                FloatFormat::F16 => ElementType::F16,
                FloatFormat::Bf16 => ElementType::BF16,
            },
        }
    }
    pub fn shape(&self) -> &[usize] {
        match &self.0 {
            Storage::Dense(t) => t.shape(),
            Storage::Compact(t) => t.shape(),
            Storage::I8(t) => t.shape(),
            Storage::I16(t) => t.shape(),
            Storage::I32(t) => t.shape(),
            Storage::I64(t) => t.shape(),
            Storage::U8(t) => t.shape(),
            Storage::U16(t) => t.shape(),
            Storage::U32(t) => t.shape(),
            Storage::U64(t) => t.shape(),
            Storage::Bool(t) => t.shape(),
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, _) => t.shape(),
            #[cfg(feature = "cuda")]
            Storage::Cuda(_, shape, _) => shape,
            #[cfg(feature = "vulkan")]
            Storage::GpuCompact(_, shape, _) => shape,
        }
    }
    pub fn device(&self) -> EagerDevice {
        match &self.0 {
            #[cfg(feature = "vulkan")]
            Storage::Gpu(_, b) | Storage::GpuCompact(_, _, b) => EagerDevice::Vulkan(b.clone()),
            #[cfg(feature = "cuda")]
            Storage::Cuda(_, _, b) => EagerDevice::Cuda(b.clone()),
            _ => EagerDevice::Cpu,
        }
    }
    pub fn logical_bytes(&self) -> Result<usize> {
        Layout::checked_numel(self.shape())?
            .checked_mul(self.dtype().byte_width())
            .ok_or(Error::Overflow)
    }
    pub fn as_dense(&self) -> Option<&Tensor> {
        if let Storage::Dense(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }
    pub fn as_compact(&self) -> Option<&CompactTensor> {
        if let Storage::Compact(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }
    pub fn as_i8(&self) -> Option<&TypedTensor<i8>> {
        if let Storage::I8(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }
    pub fn as_i16(&self) -> Option<&TypedTensor<i16>> {
        if let Storage::I16(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }
    pub fn as_i32(&self) -> Option<&TypedTensor<i32>> {
        if let Storage::I32(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }
    pub fn as_i64(&self) -> Option<&TypedTensor<i64>> {
        if let Storage::I64(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }
    pub fn as_u8(&self) -> Option<&TypedTensor<u8>> {
        if let Storage::U8(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }
    pub fn as_u16(&self) -> Option<&TypedTensor<u16>> {
        if let Storage::U16(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }
    pub fn as_u32(&self) -> Option<&TypedTensor<u32>> {
        if let Storage::U32(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }
    pub fn as_u64(&self) -> Option<&TypedTensor<u64>> {
        if let Storage::U64(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }
    pub fn as_bool(&self) -> Option<&TypedTensor<bool>> {
        if let Storage::Bool(t) = &self.0 {
            Some(t)
        } else {
            None
        }
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Storage::Dense(a), Storage::Dense(b)) => a.shares_storage(b),
            (Storage::Compact(a), Storage::Compact(b)) => Arc::ptr_eq(a, b),
            #[cfg(feature = "cuda")]
            (Storage::Cuda(a, _, _), Storage::Cuda(b, _, _)) => Rc::ptr_eq(a, b),
            (Storage::I8(a), Storage::I8(b)) => a.shares_storage(b),
            (Storage::I16(a), Storage::I16(b)) => a.shares_storage(b),
            (Storage::I32(a), Storage::I32(b)) => a.shares_storage(b),
            (Storage::I64(a), Storage::I64(b)) => a.shares_storage(b),
            (Storage::U8(a), Storage::U8(b)) => a.shares_storage(b),
            (Storage::U16(a), Storage::U16(b)) => a.shares_storage(b),
            (Storage::U32(a), Storage::U32(b)) => a.shares_storage(b),
            (Storage::U64(a), Storage::U64(b)) => a.shares_storage(b),
            (Storage::Bool(a), Storage::Bool(b)) => a.shares_storage(b),
            #[cfg(feature = "vulkan")]
            (Storage::Gpu(a, _), Storage::Gpu(b, _)) => a.shares_storage(b),
            #[cfg(feature = "vulkan")]
            (Storage::GpuCompact(a, _, _), Storage::GpuCompact(b, _, _)) => a.shares_storage(b),
            _ => false,
        }
    }
    /// Explicit independent packed storage copy. The GPU route copies native
    /// resident packed words without widening or host transfer.
    pub fn copy_compact(&self) -> Result<Self> {
        match &self.0 {
            Storage::Compact(t) => {
                let mut bits = Vec::new();
                bits.try_reserve_exact(t.numel())
                    .map_err(|e| Error::Allocation(e.to_string()))?;
                bits.extend_from_slice(t.bits());
                Ok(CompactTensor::from_bits(t.format(), t.shape(), bits)
                    .map_err(precision_error)?
                    .into())
            }
            #[cfg(feature = "vulkan")]
            Storage::GpuCompact(t, shape, b) => Ok(Self(Storage::GpuCompact(
                b.copy_compact_tensor(t).map_err(gpu_error)?,
                shape.clone(),
                b.clone(),
            ))),
            _ => Err(unsupported("copy_compact requires compact storage")),
        }
    }
    /// Checked reshape. CPU compact shape changes explicitly copy packed bits; GPU compact reshapes alias.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        match &self.0 {
            #[cfg(feature = "cuda")]
            Storage::Cuda(buffer, _, b) => {
                if Layout::checked_numel(shape)? != buffer.len() {
                    return Err(Error::Shape("CUDA reshape changes element count".into()));
                }
                Ok(Self(Storage::Cuda(
                    buffer.clone(),
                    shape.to_vec(),
                    b.clone(),
                )))
            }
            Storage::Dense(t) => Ok(t.reshape(shape)?.into()),
            Storage::I8(t) => Ok(t.reshape(shape)?.into()),
            Storage::I16(t) => Ok(t.reshape(shape)?.into()),
            Storage::I32(t) => Ok(t.reshape(shape)?.into()),
            Storage::I64(t) => Ok(t.reshape(shape)?.into()),
            Storage::U8(t) => Ok(t.reshape(shape)?.into()),
            Storage::U16(t) => Ok(t.reshape(shape)?.into()),
            Storage::U32(t) => Ok(t.reshape(shape)?.into()),
            Storage::U64(t) => Ok(t.reshape(shape)?.into()),
            Storage::Bool(t) => Ok(t.reshape(shape)?.into()),
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, b) => Ok(Self(Storage::Gpu(
                b.typed_reshape(t, shape).map_err(gpu_error)?,
                b.clone(),
            ))),
            Storage::Compact(_) if shape == self.shape() => Ok(self.clone()),
            Storage::Compact(t) => {
                Ok(
                    CompactTensor::from_bits(t.format(), shape, t.bits().to_vec())
                        .map_err(precision_error)?
                        .into(),
                )
            }
            #[cfg(feature = "vulkan")]
            Storage::GpuCompact(t, _, b) => {
                let native = compact_gpu_shape(shape)?;
                Ok(Self(Storage::GpuCompact(
                    b.compact_reshape(t, &native).map_err(gpu_error)?,
                    shape.to_vec(),
                    b.clone(),
                )))
            }
        }
    }
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        match &self.0 {
            Storage::Dense(t) => Ok(t.slice(axis, start, end, step)?.into()),
            Storage::I8(t) => Ok(t.slice(axis, start, end, step)?.into()),
            Storage::I16(t) => Ok(t.slice(axis, start, end, step)?.into()),
            Storage::I32(t) => Ok(t.slice(axis, start, end, step)?.into()),
            Storage::I64(t) => Ok(t.slice(axis, start, end, step)?.into()),
            Storage::U8(t) => Ok(t.slice(axis, start, end, step)?.into()),
            Storage::U16(t) => Ok(t.slice(axis, start, end, step)?.into()),
            Storage::U32(t) => Ok(t.slice(axis, start, end, step)?.into()),
            Storage::U64(t) => Ok(t.slice(axis, start, end, step)?.into()),
            Storage::Bool(t) => Ok(t.slice(axis, start, end, step)?.into()),
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, b) => Ok(Self(Storage::Gpu(
                b.typed_slice(t, axis, start, end, step)
                    .map_err(gpu_error)?,
                b.clone(),
            ))),
            Storage::Compact(t) => compact_ops::remap(t, |x| x.slice(axis, start, end, step)),
            #[cfg(any(feature = "vulkan", feature = "cuda"))]
            _ => Err(unsupported(
                "GPU compact slice unavailable; explicit precision conversion required",
            )),
        }
    }
    /// CPU views share storage; Vulkan remaps may allocate device storage.
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        match &self.0 {
            Storage::Dense(t) => Ok(t.permute(axes)?.into()),
            Storage::I8(t) => Ok(t.permute(axes)?.into()),
            Storage::I16(t) => Ok(t.permute(axes)?.into()),
            Storage::I32(t) => Ok(t.permute(axes)?.into()),
            Storage::I64(t) => Ok(t.permute(axes)?.into()),
            Storage::U8(t) => Ok(t.permute(axes)?.into()),
            Storage::U16(t) => Ok(t.permute(axes)?.into()),
            Storage::U32(t) => Ok(t.permute(axes)?.into()),
            Storage::U64(t) => Ok(t.permute(axes)?.into()),
            Storage::Bool(t) => Ok(t.permute(axes)?.into()),
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, b) => Ok(Self(Storage::Gpu(
                b.typed_permute(t, axes).map_err(gpu_error)?,
                b.clone(),
            ))),
            Storage::Compact(t) => compact_ops::remap(t, |x| x.permute(axes)),
            #[cfg(any(feature = "vulkan", feature = "cuda"))]
            _ => Err(unsupported(
                "GPU compact permute unavailable; explicit precision conversion required",
            )),
        }
    }
    /// CPU views share storage; Vulkan remaps may allocate device storage.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        match &self.0 {
            Storage::Dense(t) => Ok(t.broadcast_to(shape)?.into()),
            Storage::I8(t) => Ok(t.broadcast_to(shape)?.into()),
            Storage::I16(t) => Ok(t.broadcast_to(shape)?.into()),
            Storage::I32(t) => Ok(t.broadcast_to(shape)?.into()),
            Storage::I64(t) => Ok(t.broadcast_to(shape)?.into()),
            Storage::U8(t) => Ok(t.broadcast_to(shape)?.into()),
            Storage::U16(t) => Ok(t.broadcast_to(shape)?.into()),
            Storage::U32(t) => Ok(t.broadcast_to(shape)?.into()),
            Storage::U64(t) => Ok(t.broadcast_to(shape)?.into()),
            Storage::Bool(t) => Ok(t.broadcast_to(shape)?.into()),
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, b) => Ok(Self(Storage::Gpu(
                b.typed_broadcast(t, shape).map_err(gpu_error)?,
                b.clone(),
            ))),
            Storage::Compact(t) => compact_ops::remap(t, |x| x.broadcast_to(shape)),
            #[cfg(any(feature = "vulkan", feature = "cuda"))]
            _ => Err(unsupported(
                "GPU compact broadcast unavailable; explicit precision conversion required",
            )),
        }
    }
    /// Explicit conversion. Integer width changes use caller policy; int/float
    /// conversions are exact, floating conversions follow native IEEE rounding.
    pub fn to_dtype(&self, dtype: ElementType, policy: OverflowPolicy) -> Result<Self> {
        if self.dtype() == dtype {
            return Ok(self.clone());
        }
        match &self.0 {
            #[cfg(feature="cuda")] Storage::Cuda(..)=>Err(unsupported("CUDA dtype cast requires explicit CPU transfer; only F32 resident storage supported")),
            Storage::Dense(t) => cast_dense(t, dtype),
            Storage::Compact(t) => {
                if let Some(d) = dtype.dense() {
                    Ok(t.to_tensor(d).map_err(precision_error)?.into())
                } else if let Some(f) = dtype.compact() {
                    compact_ops::cast_compact(t, f)
                } else {
                    Err(unsupported(
                        "compact to integer/bool: explicitly unpack first",
                    ))
                }
            }
            Storage::I8(t) => cast_integer(t, dtype, policy),
            Storage::I16(t) => cast_integer(t, dtype, policy),
            Storage::I32(t) => cast_integer(t, dtype, policy),
            Storage::I64(t) => cast_integer(t, dtype, policy),
            Storage::U8(t) => cast_integer(t, dtype, policy),
            Storage::U16(t) => cast_integer(t, dtype, policy),
            Storage::U32(t) => cast_integer(t, dtype, policy),
            Storage::U64(t) => cast_integer(t, dtype, policy),
            Storage::Bool(t) => match dtype {
                ElementType::I8 => Ok(t.to_integer::<i8>()?.into()),
                ElementType::I16 => Ok(t.to_integer::<i16>()?.into()),
                ElementType::I32 => Ok(t.to_integer::<i32>()?.into()),
                ElementType::I64 => Ok(t.to_integer::<i64>()?.into()),
                ElementType::U8 => Ok(t.to_integer::<u8>()?.into()),
                ElementType::U16 => Ok(t.to_integer::<u16>()?.into()),
                ElementType::U32 => Ok(t.to_integer::<u32>()?.into()),
                ElementType::U64 => Ok(t.to_integer::<u64>()?.into()),
                _ => Err(unsupported(
                    "Boolean conversion requires integer destination",
                )),
            },
            #[cfg(feature = "vulkan")]
            Storage::GpuCompact(t, shape, b) => {
                if dtype != ElementType::F32 {
                    return Err(unsupported("resident compact cast supports F32 destination; cast through F32 explicitly"));
                }
                let raw = b.f32_from_compact(t).map_err(gpu_error)?;
                Ok(Self(Storage::Gpu(
                    b.typed_f32_from_buffer(&raw, shape).map_err(gpu_error)?,
                    b.clone(),
                )))
            }
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, b) => {
                if let Some(f) = dtype.compact() {
                    if self.dtype() != ElementType::F32 {
                        return Err(unsupported(
                            "resident compact cast requires F32; convert explicitly",
                        ));
                    }
                    let raw = b.typed_f32_buffer(t).map_err(gpu_error)?;
                    let shape = t.shape();
                    let native = compact_gpu_shape(shape)?;
                    return Ok(Self(Storage::GpuCompact(
                        b.compact_from_f32(&raw, &native, f).map_err(gpu_error)?,
                        shape.to_vec(),
                        b.clone(),
                    )));
                }
                let to = to_gpu_dtype(dtype)?;
                let out = if self.dtype().is_int() && dtype == ElementType::Bool {
                    b.typed_truthy(t)
                } else if (self.dtype().is_int() || self.dtype() == ElementType::Bool)
                    && dtype.is_int()
                {
                    b.typed_cast_integer(t, to, gpu_policy(policy))
                } else {
                    b.typed_cast_float(
                        t,
                        to,
                        self.dtype().dense().is_some() && dtype.dense().is_some(),
                    )
                }
                .map_err(gpu_error)?;
                Ok(Self(Storage::Gpu(out, b.clone())))
            }
        }
    }
    /// Explicit transfer. Cross-context Vulkan transfers require an explicit CPU hop.
    pub fn to_device(&self, target: &EagerDevice) -> Result<Self> {
        if self.device().same_context(target) {
            return Ok(self.clone());
        }
        match (target, &self.0) {
            #[cfg(feature = "vulkan")]
            (EagerDevice::Cpu, Storage::Gpu(t, b)) => gpu_download(t, b),
            #[cfg(feature = "vulkan")]
            (EagerDevice::Cpu, Storage::GpuCompact(t, shape, b)) => {
                let compact = b.download_compact_tensor(t).map_err(gpu_error)?;
                Ok(
                    CompactTensor::from_bits(compact.format(), shape, compact.bits().to_vec())
                        .map_err(precision_error)?
                        .into(),
                )
            }
            #[cfg(feature = "cuda")]
            (EagerDevice::Cpu, Storage::Cuda(buffer, shape, session)) => {
                Ok(Tensor::from_f32(session.download(buffer).map_err(cuda_error)?, shape)?.into())
            }
            #[cfg(feature = "vulkan")]
            (EagerDevice::Vulkan(b), _) if matches!(self.device(), EagerDevice::Cpu) => {
                gpu_upload(self, b)
            }
            #[cfg(feature = "cuda")]
            (EagerDevice::Cuda(b), _) if matches!(self.device(), EagerDevice::Cpu) => {
                let t = self
                    .as_dense()
                    .filter(|d| d.dtype() == DType::F32)
                    .ok_or_else(|| unsupported("CUDA upload requires explicit CPU F32 tensor"))?;
                let data = t.to_vec_f32()?;
                let buffer = b.upload(&data).map_err(cuda_error)?;
                Ok(Self(Storage::Cuda(
                    Rc::new(buffer),
                    self.shape().to_vec(),
                    b.clone(),
                )))
            }
            _ => Err(unsupported(
                "different accelerator contexts require explicit CPU hop",
            )),
        }
    }

    /// Explicit independent native CUDA copy. No CPU transfer.
    #[cfg(feature = "cuda")]
    pub fn copy_cuda(&self) -> Result<Self> {
        if let Storage::Cuda(t, shape, session) = &self.0 {
            Ok(Self(Storage::Cuda(
                Rc::new(session.copy_buffer(t).map_err(cuda_error)?),
                shape.clone(),
                session.clone(),
            )))
        } else {
            Err(unsupported("copy_cuda requires resident CUDA F32"))
        }
    }

    pub fn binary(&self, b: &Self, op: Binary, policy: OverflowPolicy) -> Result<Self> {
        if !self.device().same_context(&b.device()) {
            return Err(unsupported(
                "different device contexts; transfer explicitly",
            ));
        }
        match (&self.0, &b.0) {
            #[cfg(feature = "cuda")]
            (Storage::Cuda(a, shape, session), Storage::Cuda(b, bshape, _)) => {
                if shape != bshape {
                    return Err(Error::Shape("CUDA binary requires identical shapes".into()));
                }
                let operation = match op {
                    Binary::Add => aixr_cuda::Binary::Add,
                    Binary::Sub => aixr_cuda::Binary::Sub,
                    Binary::Mul => aixr_cuda::Binary::Mul,
                    _ => return Err(unsupported("CUDA binary supports Add/Sub/Mul")),
                };
                Ok(Self(Storage::Cuda(
                    Rc::new(session.binary(a, b, operation).map_err(cuda_error)?),
                    shape.clone(),
                    session.clone(),
                )))
            }
            (Storage::Compact(a), Storage::Compact(b)) => compact_ops::binary(a, b, op),
            #[cfg(feature = "vulkan")]
            (Storage::GpuCompact(a, shape, backend), Storage::GpuCompact(b, bshape, _)) => {
                if shape != bshape || a.format() != b.format() {
                    return Err(unsupported("resident compact binary requires equal logical shape and precision; remap or cast explicitly"));
                }
                let out = backend
                    .compact_binary_buffers(gpu_binary(op), a, b, a.format())
                    .map_err(gpu_error)?;
                Ok(Self(Storage::GpuCompact(
                    out,
                    shape.clone(),
                    backend.clone(),
                )))
            }
            (Storage::Dense(a), Storage::Dense(b)) => Ok(match op {
                Binary::Add => ops::add(a, b),
                Binary::Sub => ops::sub(a, b),
                Binary::Mul => ops::mul(a, b),
                Binary::Div => ops::div(a, b),
                Binary::Min => ops::minimum(a, b),
                Binary::Max => ops::maximum(a, b),
            }?
            .into()),
            (Storage::I8(a), Storage::I8(b)) => Ok(a.arithmetic(b, int_op(op), policy)?.into()),
            (Storage::I16(a), Storage::I16(b)) => Ok(a.arithmetic(b, int_op(op), policy)?.into()),
            (Storage::I32(a), Storage::I32(b)) => Ok(a.arithmetic(b, int_op(op), policy)?.into()),
            (Storage::I64(a), Storage::I64(b)) => Ok(a.arithmetic(b, int_op(op), policy)?.into()),
            (Storage::U8(a), Storage::U8(b)) => Ok(a.arithmetic(b, int_op(op), policy)?.into()),
            (Storage::U16(a), Storage::U16(b)) => Ok(a.arithmetic(b, int_op(op), policy)?.into()),
            (Storage::U32(a), Storage::U32(b)) => Ok(a.arithmetic(b, int_op(op), policy)?.into()),
            (Storage::U64(a), Storage::U64(b)) => Ok(a.arithmetic(b, int_op(op), policy)?.into()),
            #[cfg(feature = "vulkan")]
            (Storage::Gpu(a, backend), Storage::Gpu(b, _)) => {
                if a.dtype() != b.dtype() {
                    return Err(Error::DType(
                        "GPU mixed dtype requires explicit cast".into(),
                    ));
                }
                let out = match a.dtype() {
                    aixr_vulkan::TypedDType::F32 => backend.typed_f32_binary(gpu_binary(op), a, b),
                    aixr_vulkan::TypedDType::F64 => backend.typed_f64_binary(gpu_binary(op), a, b),
                    _ => backend.typed_arithmetic(gpu_int_op(op), gpu_policy(policy), a, b),
                }
                .map_err(gpu_error)?;
                Ok(Self(Storage::Gpu(out, backend.clone())))
            }
            _ => Err(unsupported(
                "binary dtype combination unsupported; cast explicitly",
            )),
        }
    }
    /// Native elementwise unary operation. Compact results round once to
    /// their input format; resident compact kernels reject nonfinite outputs.
    pub fn unary(&self, op: Unary, policy: OverflowPolicy) -> Result<Self> {
        match &self.0 {
            Storage::Dense(t) => Ok(match op {
                Unary::Neg => ops::neg(t),
                Unary::Abs => ops::abs(t),
                Unary::Relu => ops::relu(t),
                Unary::Exp => ops::exp(t),
                Unary::Log => ops::log(t),
                Unary::Sqrt => ops::sqrt(t),
                Unary::Tanh => ops::tanh(t),
                Unary::Sigmoid => ops::sigmoid(t),
                Unary::Silu => ops::silu(t),
            }?
            .into()),
            Storage::Compact(t) => compact_ops::unary(t, op),
            Storage::I8(t) => Ok(match op {
                Unary::Neg => t.negate(policy),
                Unary::Abs => t.abs(policy),
                _ => Err(unsupported("integer unary supports Neg/Abs")),
            }?
            .into()),
            Storage::I16(t) => Ok(match op {
                Unary::Neg => t.negate(policy),
                Unary::Abs => t.abs(policy),
                _ => Err(unsupported("integer unary supports Neg/Abs")),
            }?
            .into()),
            Storage::I32(t) => Ok(match op {
                Unary::Neg => t.negate(policy),
                Unary::Abs => t.abs(policy),
                _ => Err(unsupported("integer unary supports Neg/Abs")),
            }?
            .into()),
            Storage::I64(t) => Ok(match op {
                Unary::Neg => t.negate(policy),
                Unary::Abs => t.abs(policy),
                _ => Err(unsupported("integer unary supports Neg/Abs")),
            }?
            .into()),
            Storage::U8(t) => Ok(match op {
                Unary::Neg => t.negate(policy),
                Unary::Abs => t.abs(policy),
                _ => Err(unsupported("integer unary supports Neg/Abs")),
            }?
            .into()),
            Storage::U16(t) => Ok(match op {
                Unary::Neg => t.negate(policy),
                Unary::Abs => t.abs(policy),
                _ => Err(unsupported("integer unary supports Neg/Abs")),
            }?
            .into()),
            Storage::U32(t) => Ok(match op {
                Unary::Neg => t.negate(policy),
                Unary::Abs => t.abs(policy),
                _ => Err(unsupported("integer unary supports Neg/Abs")),
            }?
            .into()),
            Storage::U64(t) => Ok(match op {
                Unary::Neg => t.negate(policy),
                Unary::Abs => t.abs(policy),
                _ => Err(unsupported("integer unary supports Neg/Abs")),
            }?
            .into()),
            #[cfg(feature = "vulkan")]
            Storage::GpuCompact(t, shape, b) => Ok(Self(Storage::GpuCompact(
                b.compact_unary_buffer(gpu_unary(op), t, t.format())
                    .map_err(gpu_error)?,
                shape.clone(),
                b.clone(),
            ))),
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, b) => {
                let out = match t.dtype() {
                    aixr_vulkan::TypedDType::F32 => b.typed_f32_unary(gpu_unary(op), t),
                    aixr_vulkan::TypedDType::F64 => b.typed_f64_unary(gpu_unary(op), t),
                    _ => b.typed_unary(
                        match op {
                            Unary::Neg => aixr_vulkan::TypedUnary::Neg,
                            Unary::Abs => aixr_vulkan::TypedUnary::Abs,
                            _ => return Err(unsupported("integer unary supports Neg/Abs")),
                        },
                        gpu_policy(policy),
                        t,
                    ),
                }
                .map_err(gpu_error)?;
                Ok(Self(Storage::Gpu(out, b.clone())))
            }
            _ => Err(unsupported("unary not supported for this storage")),
        }
    }
    /// Unweighted layer/RMS normalization of one or more trailing axes.
    /// CPU compact and GPU compact emit F32 with no widened input buffer.
    pub fn normalize_trailing(
        &self,
        trailing_axes: usize,
        epsilon: f32,
        rms: bool,
    ) -> Result<Self> {
        if trailing_axes == 0
            || trailing_axes > self.shape().len()
            || epsilon <= 0.
            || !epsilon.is_normal()
        {
            return Err(Error::InvalidArgument(
                "normalization requires trailing axes and positive normal epsilon".into(),
            ));
        }
        match &self.0 {
            Storage::Dense(t) => Ok(if rms {
                ops::rms_norm(t, trailing_axes, epsilon.into(), None)?
            } else {
                ops::layer_norm(t, trailing_axes, epsilon.into(), None, None)?
            }
            .into()),
            Storage::Compact(t) => compact_ops::normalize(t, trailing_axes, epsilon, rms),
            #[cfg(feature = "vulkan")]
            Storage::GpuCompact(t, shape, b) => {
                let split = shape.len() - trailing_axes;
                let rows = Layout::checked_numel(&shape[..split])?;
                let cols = Layout::checked_numel(&shape[split..])?;
                let raw = b
                    .compact_norm_rows_buffer(t, rows, cols, epsilon, rms)
                    .map_err(gpu_error)?;
                Ok(Self(Storage::Gpu(
                    b.typed_f32_from_buffer(&raw, shape).map_err(gpu_error)?,
                    b.clone(),
                )))
            }
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, b) if self.dtype() == ElementType::F32 => {
                let shape = t.shape();
                let split = shape.len() - trailing_axes;
                let rows = Layout::checked_numel(&shape[..split])?;
                let cols = Layout::checked_numel(&shape[split..])?;
                let raw = b.typed_f32_buffer(t).map_err(gpu_error)?;
                let result = if rms {
                    b.rms_norm_rows_buffer(&raw, rows, cols, epsilon)
                } else {
                    b.layer_norm_rows_buffer(&raw, rows, cols, epsilon)
                }
                .map_err(gpu_error)?;
                Ok(Self(Storage::Gpu(
                    b.typed_f32_from_buffer(&result, shape).map_err(gpu_error)?,
                    b.clone(),
                )))
            }
            _ => Err(unsupported("normalization not supported for this storage")),
        }
    }
    /// Sum over selected axes. Compact CPU inputs accumulate to F32. Integer
    /// arithmetic applies explicit overflow policy; Boolean sums are rejected.
    pub fn sum(&self, axes: &[usize], keepdim: bool, policy: OverflowPolicy) -> Result<Self> {
        match &self.0 {
            Storage::Dense(t) => Ok(ops::sum(t, axes, keepdim)?.into()),
            Storage::Compact(t) => compact_ops::sum(t, axes, keepdim),
            #[cfg(feature = "vulkan")]
            Storage::GpuCompact(t, shape, b) => {
                let (rows, cols, out_shape) = compact_gpu_reduction_geometry(shape, axes, keepdim)?;
                let raw = if axes.is_empty() {
                    b.f32_from_compact(t).map_err(gpu_error)?
                } else {
                    b.compact_sum_rows_buffer(t, rows, cols)
                        .map_err(gpu_error)?
                };
                Ok(Self(Storage::Gpu(
                    b.typed_f32_from_buffer(&raw, &out_shape)
                        .map_err(gpu_error)?,
                    b.clone(),
                )))
            }
            Storage::I8(t) => Ok(t
                .reduce_axes(axes, keepdim, aixr_integer::Reduction::Sum, policy)?
                .into()),
            Storage::I16(t) => Ok(t
                .reduce_axes(axes, keepdim, aixr_integer::Reduction::Sum, policy)?
                .into()),
            Storage::I32(t) => Ok(t
                .reduce_axes(axes, keepdim, aixr_integer::Reduction::Sum, policy)?
                .into()),
            Storage::I64(t) => Ok(t
                .reduce_axes(axes, keepdim, aixr_integer::Reduction::Sum, policy)?
                .into()),
            Storage::U8(t) => Ok(t
                .reduce_axes(axes, keepdim, aixr_integer::Reduction::Sum, policy)?
                .into()),
            Storage::U16(t) => Ok(t
                .reduce_axes(axes, keepdim, aixr_integer::Reduction::Sum, policy)?
                .into()),
            Storage::U32(t) => Ok(t
                .reduce_axes(axes, keepdim, aixr_integer::Reduction::Sum, policy)?
                .into()),
            Storage::U64(t) => Ok(t
                .reduce_axes(axes, keepdim, aixr_integer::Reduction::Sum, policy)?
                .into()),
            #[cfg(feature = "vulkan")]
            Storage::Gpu(t, b) => {
                let limits = aixr_vulkan::TypedReductionLimits::default();
                let out = match t.dtype() {
                    aixr_vulkan::TypedDType::F32 => {
                        b.typed_f32_reduce(t, axes, keepdim, aixr_vulkan::RowReduction::Sum, limits)
                    }
                    aixr_vulkan::TypedDType::F64 => {
                        b.typed_f64_reduce(t, axes, keepdim, aixr_vulkan::RowReduction::Sum, limits)
                    }
                    aixr_vulkan::TypedDType::Bool => {
                        return Err(unsupported(
                            "Boolean sum requires explicit integer conversion",
                        ))
                    }
                    _ => b.typed_reduce_axes(
                        t,
                        axes,
                        keepdim,
                        aixr_vulkan::TypedReduction::Sum,
                        gpu_policy(policy),
                        limits,
                    ),
                }
                .map_err(gpu_error)?;
                Ok(Self(Storage::Gpu(out, b.clone())))
            }
            _ => Err(unsupported(
                "sum unsupported for this storage; convert explicitly",
            )),
        }
    }
    pub fn logical(&self, b: &Self, op: BoolOp) -> Result<Self> {
        if !self.device().same_context(&b.device()) {
            return Err(unsupported("different device contexts"));
        }
        match (&self.0, &b.0) {
            (Storage::Bool(a), Storage::Bool(b)) => Ok(a.logical(b, op)?.into()),
            #[cfg(feature = "vulkan")]
            (Storage::Gpu(a, backend), Storage::Gpu(b, _)) => Ok(Self(Storage::Gpu(
                backend
                    .typed_logical(
                        match op {
                            BoolOp::And => aixr_vulkan::TypedLogical::And,
                            BoolOp::Or => aixr_vulkan::TypedLogical::Or,
                            BoolOp::Xor => aixr_vulkan::TypedLogical::Xor,
                        },
                        a,
                        b,
                    )
                    .map_err(gpu_error)?,
                backend.clone(),
            ))),
            _ => Err(unsupported("logical requires Boolean operands")),
        }
    }
    pub fn matmul(&self, b: &Self, policy: OverflowPolicy) -> Result<Self> {
        if !self.device().same_context(&b.device()) {
            return Err(unsupported(
                "different device contexts; transfer explicitly",
            ));
        }
        #[cfg(feature = "vulkan")]
        if matches!(self.0, Storage::GpuCompact(..)) || matches!(b.0, Storage::GpuCompact(..)) {
            return gpu_compact_matmul(self, b);
        }
        match (&self.0, &b.0) {
            #[cfg(feature = "cuda")]
            (Storage::Cuda(a, shape, session), Storage::Cuda(b, bshape, _)) => {
                let [m, k] = shape.as_slice() else {
                    return Err(Error::Shape("CUDA matmul requires rank-2".into()));
                };
                let [kb, n] = bshape.as_slice() else {
                    return Err(Error::Shape("CUDA matmul requires rank-2".into()));
                };
                if k != kb {
                    return Err(Error::Shape("matmul contraction mismatch".into()));
                }
                Ok(Self(Storage::Cuda(
                    Rc::new(session.matmul(a, b, *m, *k, *n).map_err(cuda_error)?),
                    vec![*m, *n],
                    session.clone(),
                )))
            }
            (Storage::Dense(a), Storage::Dense(b)) => Ok(ops::matmul(a, b)?.into()),
            (Storage::I8(a), Storage::I8(b)) => Ok(a.matmul(b, policy)?.into()),
            (Storage::I16(a), Storage::I16(b)) => Ok(a.matmul(b, policy)?.into()),
            (Storage::I32(a), Storage::I32(b)) => Ok(a.matmul(b, policy)?.into()),
            (Storage::I64(a), Storage::I64(b)) => Ok(a.matmul(b, policy)?.into()),
            (Storage::U8(a), Storage::U8(b)) => Ok(a.matmul(b, policy)?.into()),
            (Storage::U16(a), Storage::U16(b)) => Ok(a.matmul(b, policy)?.into()),
            (Storage::U32(a), Storage::U32(b)) => Ok(a.matmul(b, policy)?.into()),
            (Storage::U64(a), Storage::U64(b)) => Ok(a.matmul(b, policy)?.into()),
            #[cfg(feature = "vulkan")]
            (Storage::Gpu(a, backend), Storage::Gpu(b, _)) => {
                if a.dtype() != b.dtype() {
                    return Err(Error::DType(
                        "GPU mixed dtype requires explicit cast".into(),
                    ));
                }
                let limits = aixr_vulkan::TypedReductionLimits::default();
                let out = match a.dtype() {
                    aixr_vulkan::TypedDType::F32 => backend.typed_f32_matmul(a, b, limits),
                    aixr_vulkan::TypedDType::F64 => backend.typed_f64_matmul(a, b, limits),
                    _ => backend.typed_matmul(a, b, gpu_policy(policy), limits),
                }
                .map_err(gpu_error)?;
                Ok(Self(Storage::Gpu(out, backend.clone())))
            }
            _ => {
                let a = compact_operand(self)?;
                let b = compact_operand(b)?;
                Ok(aixr_precision::matmul(a, b, Default::default())
                    .map_err(precision_error)?
                    .tensor
                    .into())
            }
        }
    }
}
fn compact_operand(t: &EagerTensor) -> Result<MatmulOperand<'_>> {
    match &t.0 {
        Storage::Compact(c) => Ok(MatmulOperand::Compact(c)),
        Storage::Dense(d) if d.dtype() == DType::F32 => Ok(MatmulOperand::DenseF32(d)),
        _ => Err(unsupported("compact matmul requires compact/F32 operands")),
    }
}
fn int_op(op: Binary) -> Arithmetic {
    match op {
        Binary::Add => Arithmetic::Add,
        Binary::Sub => Arithmetic::Sub,
        Binary::Mul => Arithmetic::Mul,
        Binary::Div => Arithmetic::Div,
        Binary::Min => Arithmetic::Min,
        Binary::Max => Arithmetic::Max,
    }
}
fn cast_dense(t: &Tensor, dtype: ElementType) -> Result<EagerTensor> {
    if let Some(d) = dtype.dense() {
        return Ok(t.cast(d)?.into());
    }
    if let Some(f) = dtype.compact() {
        return Ok(CompactTensor::from_tensor(f, t)
            .map_err(precision_error)?
            .into());
    }
    match dtype {
        ElementType::I8 => Ok(TypedTensor::<i8>::from_float_exact(t)?.into()),
        ElementType::I16 => Ok(TypedTensor::<i16>::from_float_exact(t)?.into()),
        ElementType::I32 => Ok(TypedTensor::<i32>::from_float_exact(t)?.into()),
        ElementType::I64 => Ok(TypedTensor::<i64>::from_float_exact(t)?.into()),
        ElementType::U8 => Ok(TypedTensor::<u8>::from_float_exact(t)?.into()),
        ElementType::U16 => Ok(TypedTensor::<u16>::from_float_exact(t)?.into()),
        ElementType::U32 => Ok(TypedTensor::<u32>::from_float_exact(t)?.into()),
        ElementType::U64 => Ok(TypedTensor::<u64>::from_float_exact(t)?.into()),
        _ => Err(unsupported("float to bool unsupported")),
    }
}
fn cast_integer<T: aixr_integer::Int>(
    t: &TypedTensor<T>,
    dtype: ElementType,
    policy: OverflowPolicy,
) -> Result<EagerTensor> {
    if let Some(d) = dtype.dense() {
        return Ok(t.to_float_exact(d)?.into());
    }
    if dtype == ElementType::Bool {
        return Ok(t.truthy()?.into());
    }
    match dtype {
        ElementType::I8 => Ok(t.cast::<i8>(policy)?.into()),
        ElementType::I16 => Ok(t.cast::<i16>(policy)?.into()),
        ElementType::I32 => Ok(t.cast::<i32>(policy)?.into()),
        ElementType::I64 => Ok(t.cast::<i64>(policy)?.into()),
        ElementType::U8 => Ok(t.cast::<u8>(policy)?.into()),
        ElementType::U16 => Ok(t.cast::<u16>(policy)?.into()),
        ElementType::U32 => Ok(t.cast::<u32>(policy)?.into()),
        ElementType::U64 => Ok(t.cast::<u64>(policy)?.into()),
        _ => Err(unsupported(
            "integer to compact requires explicit float conversion",
        )),
    }
}
#[cfg(feature = "vulkan")]
fn gpu_error(e: aixr_vulkan::Error) -> Error {
    Error::InvalidArgument(e.to_string())
}
#[cfg(feature = "vulkan")]
fn gpu_dtype(t: aixr_vulkan::TypedDType) -> ElementType {
    match t {
        aixr_vulkan::TypedDType::F32 => ElementType::F32,
        aixr_vulkan::TypedDType::F64 => ElementType::F64,
        aixr_vulkan::TypedDType::I8 => ElementType::I8,
        aixr_vulkan::TypedDType::I16 => ElementType::I16,
        aixr_vulkan::TypedDType::I32 => ElementType::I32,
        aixr_vulkan::TypedDType::I64 => ElementType::I64,
        aixr_vulkan::TypedDType::U8 => ElementType::U8,
        aixr_vulkan::TypedDType::U16 => ElementType::U16,
        aixr_vulkan::TypedDType::U32 => ElementType::U32,
        aixr_vulkan::TypedDType::U64 => ElementType::U64,
        aixr_vulkan::TypedDType::Bool => ElementType::Bool,
    }
}
#[cfg(feature = "vulkan")]
fn to_gpu_dtype(t: ElementType) -> Result<aixr_vulkan::TypedDType> {
    Ok(match t {
        ElementType::F32 => aixr_vulkan::TypedDType::F32,
        ElementType::F64 => aixr_vulkan::TypedDType::F64,
        ElementType::I8 => aixr_vulkan::TypedDType::I8,
        ElementType::I16 => aixr_vulkan::TypedDType::I16,
        ElementType::I32 => aixr_vulkan::TypedDType::I32,
        ElementType::I64 => aixr_vulkan::TypedDType::I64,
        ElementType::U8 => aixr_vulkan::TypedDType::U8,
        ElementType::U16 => aixr_vulkan::TypedDType::U16,
        ElementType::U32 => aixr_vulkan::TypedDType::U32,
        ElementType::U64 => aixr_vulkan::TypedDType::U64,
        ElementType::Bool => aixr_vulkan::TypedDType::Bool,
        _ => {
            return Err(unsupported(
                "compact Vulkan storage not exposed by this facade",
            ))
        }
    })
}
#[cfg(feature = "vulkan")]
fn gpu_policy(p: OverflowPolicy) -> aixr_vulkan::TypedOverflow {
    match p {
        OverflowPolicy::Checked => aixr_vulkan::TypedOverflow::Checked,
        OverflowPolicy::Wrapping => aixr_vulkan::TypedOverflow::Wrapping,
        OverflowPolicy::Saturating => aixr_vulkan::TypedOverflow::Saturating,
    }
}
#[cfg(feature = "vulkan")]
fn gpu_binary(op: Binary) -> aixr_vulkan::BinaryOp {
    use aixr_vulkan::BinaryOp::*;
    match op {
        Binary::Add => Add,
        Binary::Sub => Sub,
        Binary::Mul => Mul,
        Binary::Div => Div,
        Binary::Min => Minimum,
        Binary::Max => Maximum,
    }
}
#[cfg(feature = "vulkan")]
fn gpu_int_op(op: Binary) -> aixr_vulkan::TypedArithmetic {
    use aixr_vulkan::TypedArithmetic::*;
    match op {
        Binary::Add => Add,
        Binary::Sub => Sub,
        Binary::Mul => Mul,
        Binary::Div => Div,
        Binary::Min => Min,
        Binary::Max => Max,
    }
}
#[cfg(feature = "vulkan")]
fn gpu_upload(t: &EagerTensor, b: &Arc<aixr_vulkan::VulkanBackend>) -> Result<EagerTensor> {
    use aixr_vulkan::TypedHostData as H;
    let shape = t.shape();
    if let Storage::Compact(c) = &t.0 {
        let native = compact_gpu_shape(shape)?;
        let view = CompactTensor::from_bits(c.format(), &native, c.bits().to_vec())
            .map_err(precision_error)?;
        let stored = b.upload_compact_tensor(&view).map_err(gpu_error)?;
        return Ok(EagerTensor(Storage::GpuCompact(
            stored,
            shape.to_vec(),
            b.clone(),
        )));
    }
    let out = match &t.0 {
        Storage::Dense(d) => match d.dtype() {
            DType::F32 => b.upload_typed(
                H::F32Bits(
                    &d.to_vec_f32()?
                        .into_iter()
                        .map(f32::to_bits)
                        .collect::<Vec<_>>(),
                ),
                shape,
            ),
            DType::F64 => b.upload_typed(
                H::F64Bits(
                    &d.to_vec_f64()?
                        .into_iter()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>(),
                ),
                shape,
            ),
        },
        Storage::I8(d) => b.upload_typed(H::I8(&d.to_vec()?), shape),
        Storage::I16(d) => b.upload_typed(H::I16(&d.to_vec()?), shape),
        Storage::I32(d) => b.upload_typed(H::I32(&d.to_vec()?), shape),
        Storage::I64(d) => b.upload_typed(H::I64(&d.to_vec()?), shape),
        Storage::U8(d) => b.upload_typed(H::U8(&d.to_vec()?), shape),
        Storage::U16(d) => b.upload_typed(H::U16(&d.to_vec()?), shape),
        Storage::U32(d) => b.upload_typed(H::U32(&d.to_vec()?), shape),
        Storage::U64(d) => b.upload_typed(H::U64(&d.to_vec()?), shape),
        Storage::Bool(d) => b.upload_typed(H::Bool(&d.to_vec()?), shape),
        _ => {
            return Err(unsupported(
                "compact device transfer unavailable in eager facade",
            ))
        }
    }
    .map_err(gpu_error)?;
    Ok(EagerTensor(Storage::Gpu(out, b.clone())))
}
#[cfg(feature = "vulkan")]
fn gpu_download(
    t: &aixr_vulkan::GpuTypedTensor,
    b: &Arc<aixr_vulkan::VulkanBackend>,
) -> Result<EagerTensor> {
    use aixr_vulkan::TypedValues as V;
    Ok(match b.download_typed(t).map_err(gpu_error)? {
        V::F32Bits(x) => {
            Tensor::from_f32(x.into_iter().map(f32::from_bits).collect(), t.shape())?.into()
        }
        V::F64Bits(x) => {
            Tensor::from_f64(x.into_iter().map(f64::from_bits).collect(), t.shape())?.into()
        }
        V::I8(x) => TypedTensor::<i8>::from_vec(x, t.shape())?.into(),
        V::I16(x) => TypedTensor::<i16>::from_vec(x, t.shape())?.into(),
        V::I32(x) => TypedTensor::<i32>::from_vec(x, t.shape())?.into(),
        V::I64(x) => TypedTensor::<i64>::from_vec(x, t.shape())?.into(),
        V::U8(x) => TypedTensor::<u8>::from_vec(x, t.shape())?.into(),
        V::U16(x) => TypedTensor::<u16>::from_vec(x, t.shape())?.into(),
        V::U32(x) => TypedTensor::<u32>::from_vec(x, t.shape())?.into(),
        V::U64(x) => TypedTensor::<u64>::from_vec(x, t.shape())?.into(),
        V::Bool(x) => TypedTensor::<bool>::from_vec(x, t.shape())?.into(),
    })
}

/// Flatten the logical leading axes while preserving the final row width.
/// A scalar becomes a one-element matrix. Backend validation checks limits.
#[cfg(feature = "vulkan")]
fn compact_gpu_shape(shape: &[usize]) -> Result<[usize; 2]> {
    Layout::checked_numel(shape)?;
    if let Some((&width, leading)) = shape.split_last() {
        Ok([Layout::checked_numel(leading)?, width])
    } else {
        Ok([1, 1])
    }
}

#[cfg(feature = "vulkan")]
enum ResidentFloat {
    F32(aixr_vulkan::GpuBuffer),
    Compact(aixr_vulkan::GpuCompactTensor),
}
#[cfg(feature = "vulkan")]
impl ResidentFloat {
    fn operand(&self) -> aixr_vulkan::GpuCompactOperand<'_> {
        match self {
            Self::F32(v) => aixr_vulkan::GpuCompactOperand::F32(v),
            Self::Compact(v) => aixr_vulkan::GpuCompactOperand::Compact(v),
        }
    }
}
#[cfg(feature = "vulkan")]
fn resident_float(value: &EagerTensor, shape: &[usize; 2]) -> Result<ResidentFloat> {
    match &value.0 {
        Storage::Gpu(t, b) if value.dtype() == ElementType::F32 => Ok(ResidentFloat::F32(
            b.typed_f32_buffer(t).map_err(gpu_error)?,
        )),
        Storage::GpuCompact(t, _, b) => Ok(ResidentFloat::Compact(
            b.compact_reshape(t, shape).map_err(gpu_error)?,
        )),
        _ => Err(unsupported(
            "resident attention/matmul needs F32 or compact operands",
        )),
    }
}
#[cfg(feature = "vulkan")]
fn gpu_compact_matmul(a: &EagerTensor, b: &EagerTensor) -> Result<EagerTensor> {
    let EagerDevice::Vulkan(backend) = a.device() else {
        return Err(unsupported("resident Vulkan required"));
    };
    let [m, k] = *a.shape() else {
        return Err(Error::Shape("compact matmul requires rank-2".into()));
    };
    let [kb, n] = *b.shape() else {
        return Err(Error::Shape("compact matmul requires rank-2".into()));
    };
    if k != kb {
        return Err(Error::Shape("matmul contraction mismatch".into()));
    }
    let aa = resident_float(a, &[m, k])?;
    let bb = resident_float(b, &[k, n])?;
    let raw = backend
        .compact_matmul_buffers(aa.operand(), bb.operand(), m, k, n)
        .map_err(gpu_error)?;
    let out = backend
        .typed_f32_from_buffer(&raw, &[m, n])
        .map_err(gpu_error)?;
    Ok(EagerTensor(Storage::Gpu(out, backend)))
}

#[cfg(feature = "vulkan")]
fn gpu_unary(op: Unary) -> aixr_vulkan::UnaryOp {
    use aixr_vulkan::UnaryOp::*;
    match op {
        Unary::Neg => Neg,
        Unary::Abs => Abs,
        Unary::Relu => Relu,
        Unary::Exp => Exp,
        Unary::Log => Log,
        Unary::Sqrt => Sqrt,
        Unary::Tanh => Tanh,
        Unary::Sigmoid => Sigmoid,
        Unary::Silu => Silu,
    }
}
#[cfg(feature = "vulkan")]
fn compact_gpu_reduction_geometry(
    shape: &[usize],
    axes: &[usize],
    keepdim: bool,
) -> Result<(usize, usize, Vec<usize>)> {
    let output = aixr_integer::reduce_shape(shape, axes, keepdim)?;
    let split = shape.len() - axes.len();
    // Axes may be supplied in any order; duplicate validation is performed by reduce_shape.
    if !(split..shape.len()).all(|i| axes.contains(&i)) {
        return Err(unsupported(
            "resident compact reduction requires contiguous trailing axes",
        ));
    }
    Ok((
        Layout::checked_numel(&shape[..split])?,
        Layout::checked_numel(&shape[split..])?,
        output,
    ))
}

#[cfg(feature = "cuda")]
fn cuda_error(e: aixr_cuda::Error) -> Error {
    Error::InvalidArgument(e.to_string())
}
