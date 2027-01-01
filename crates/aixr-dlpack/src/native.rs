//! Native CPU storage discriminant for interchange. Integer payloads never
//! pass through floating point and arbitrary foreign bytes are not Rust bools.
use crate::{
    error::{err, ErrorKind, Result},
    DLPackDType,
};
use crate::{Complex32, Complex64, ComplexBFloat, ComplexHalf, ComplexTensor};
use aixr_core::Tensor;
use aixr_integer::{
    BoolTensor, I16Tensor, I32Tensor, I64Tensor, I8Tensor, U16Tensor, U32Tensor, U64Tensor,
    U8Tensor,
};
use aixr_precision::{CompactTensor, FloatFormat};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub enum NativeTensor {
    Float(Tensor),
    I8(I8Tensor),
    I16(I16Tensor),
    U16(U16Tensor),
    U32(U32Tensor),
    U64(U64Tensor),
    Complex32(ComplexTensor<ComplexHalf>),
    BComplex32(ComplexTensor<ComplexBFloat>),
    Complex64(ComplexTensor<Complex32>),
    Complex128(ComplexTensor<Complex64>),
    Compact(Arc<CompactTensor>),
    I32(I32Tensor),
    I64(I64Tensor),
    U8(U8Tensor),
    Bool(BoolTensor),
}

impl NativeTensor {
    pub fn dtype(&self) -> DLPackDType {
        match self {
            Self::Float(t) => t.dtype().into(),
            Self::I8(_) => DLPackDType::I8,
            Self::I16(_) => DLPackDType::I16,
            Self::U16(_) => DLPackDType::U16,
            Self::U32(_) => DLPackDType::U32,
            Self::U64(_) => DLPackDType::U64,
            Self::Complex32(_) => DLPackDType::Complex32,
            Self::BComplex32(_) => DLPackDType::BComplex32,
            Self::Complex64(_) => DLPackDType::Complex64,
            Self::Complex128(_) => DLPackDType::Complex128,
            Self::Compact(t) => match t.format() {
                FloatFormat::F16 => DLPackDType::F16,
                FloatFormat::Bf16 => DLPackDType::BF16,
            },
            Self::I32(_) => DLPackDType::I32,
            Self::I64(_) => DLPackDType::I64,
            Self::U8(_) => DLPackDType::U8,
            Self::Bool(_) => DLPackDType::Bool,
        }
    }
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Float(t) => t.shape(),
            Self::I8(t) => t.shape(),
            Self::I16(t) => t.shape(),
            Self::U16(t) => t.shape(),
            Self::U32(t) => t.shape(),
            Self::U64(t) => t.shape(),
            Self::Complex32(t) => t.shape(),
            Self::BComplex32(t) => t.shape(),
            Self::Complex64(t) => t.shape(),
            Self::Complex128(t) => t.shape(),
            Self::Compact(t) => t.shape(),
            Self::I32(t) => t.shape(),
            Self::I64(t) => t.shape(),
            Self::U8(t) => t.shape(),
            Self::Bool(t) => t.shape(),
        }
    }
    pub fn numel(&self) -> usize {
        match self {
            Self::Float(t) => t.numel(),
            Self::I8(t) => t.numel(),
            Self::I16(t) => t.numel(),
            Self::U16(t) => t.numel(),
            Self::U32(t) => t.numel(),
            Self::U64(t) => t.numel(),
            Self::Complex32(t) => t.numel(),
            Self::BComplex32(t) => t.numel(),
            Self::Complex64(t) => t.numel(),
            Self::Complex128(t) => t.numel(),
            Self::Compact(t) => t.numel(),
            Self::I32(t) => t.numel(),
            Self::I64(t) => t.numel(),
            Self::U8(t) => t.numel(),
            Self::Bool(t) => t.numel(),
        }
    }
    pub fn rank(&self) -> usize {
        self.shape().len()
    }
    pub fn logical_bytes(&self) -> Result<usize> {
        self.numel()
            .checked_mul(self.dtype().size_bytes())
            .ok_or_else(|| {
                err(
                    ErrorKind::Overflow,
                    "native interchange logical bytes overflow",
                )
            })
    }
    pub fn as_float(&self) -> Result<&Tensor> {
        match self {
            Self::Float(t) => Ok(t),
            _ => Err(err(
                ErrorKind::UnsupportedDType,
                "requested floating tensor for nonfloat handle",
            )),
        }
    }
}
impl From<Tensor> for NativeTensor {
    fn from(value: Tensor) -> Self {
        Self::Float(value)
    }
}
impl From<I32Tensor> for NativeTensor {
    fn from(value: I32Tensor) -> Self {
        Self::I32(value)
    }
}
impl From<I64Tensor> for NativeTensor {
    fn from(value: I64Tensor) -> Self {
        Self::I64(value)
    }
}
impl From<U8Tensor> for NativeTensor {
    fn from(value: U8Tensor) -> Self {
        Self::U8(value)
    }
}
impl From<BoolTensor> for NativeTensor {
    fn from(value: BoolTensor) -> Self {
        Self::Bool(value)
    }
}

impl From<I8Tensor> for NativeTensor {
    fn from(t: I8Tensor) -> Self {
        Self::I8(t)
    }
}

impl From<I16Tensor> for NativeTensor {
    fn from(t: I16Tensor) -> Self {
        Self::I16(t)
    }
}

impl From<U16Tensor> for NativeTensor {
    fn from(t: U16Tensor) -> Self {
        Self::U16(t)
    }
}

impl From<U32Tensor> for NativeTensor {
    fn from(t: U32Tensor) -> Self {
        Self::U32(t)
    }
}

impl From<U64Tensor> for NativeTensor {
    fn from(t: U64Tensor) -> Self {
        Self::U64(t)
    }
}

impl From<ComplexTensor<Complex32>> for NativeTensor {
    fn from(t: ComplexTensor<Complex32>) -> Self {
        Self::Complex64(t)
    }
}

impl From<ComplexTensor<Complex64>> for NativeTensor {
    fn from(t: ComplexTensor<Complex64>) -> Self {
        Self::Complex128(t)
    }
}

impl From<CompactTensor> for NativeTensor {
    fn from(t: CompactTensor) -> Self {
        Self::Compact(Arc::new(t))
    }
}

impl From<ComplexTensor<ComplexHalf>> for NativeTensor {
    fn from(t: ComplexTensor<ComplexHalf>) -> Self {
        Self::Complex32(t)
    }
}
impl From<ComplexTensor<ComplexBFloat>> for NativeTensor {
    fn from(t: ComplexTensor<ComplexBFloat>) -> Self {
        Self::BComplex32(t)
    }
}
