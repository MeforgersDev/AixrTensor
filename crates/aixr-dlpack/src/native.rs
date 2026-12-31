//! Native CPU storage discriminant for interchange. Integer payloads never
//! pass through floating point and arbitrary foreign bytes are not Rust bools.
use crate::{
    error::{err, ErrorKind, Result},
    DLPackDType,
};
use aixr_core::Tensor;
use aixr_integer::{BoolTensor, I32Tensor, I64Tensor, U8Tensor};

#[derive(Debug, Clone)]
pub enum NativeTensor {
    Float(Tensor),
    I32(I32Tensor),
    I64(I64Tensor),
    U8(U8Tensor),
    Bool(BoolTensor),
}

impl NativeTensor {
    pub fn dtype(&self) -> DLPackDType {
        match self {
            Self::Float(t) => t.dtype().into(),
            Self::I32(_) => DLPackDType::I32,
            Self::I64(_) => DLPackDType::I64,
            Self::U8(_) => DLPackDType::U8,
            Self::Bool(_) => DLPackDType::Bool,
        }
    }
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Float(t) => t.shape(),
            Self::I32(t) => t.shape(),
            Self::I64(t) => t.shape(),
            Self::U8(t) => t.shape(),
            Self::Bool(t) => t.shape(),
        }
    }
    pub fn numel(&self) -> usize {
        match self {
            Self::Float(t) => t.numel(),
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
