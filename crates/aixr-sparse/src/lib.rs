//! Canonical finite sparse matrices. Missing entries represent positive zero.
//! Explicit zeros are removed when building from coordinates or dense storage.
//! CSR input must already be canonical. Nonfinite operands are rejected so
//! skipped structural zeros cannot mask IEEE invalid products.
mod block_batch;
mod execute;
pub use block_batch::{
    BlockCsr, BlockStorageReport, SparseBatch, SparseBudget, SparseGraphExecution,
    SparseGraphGradients, SparseGraphPlan, SparseLayerGradient, SparseMatrix, SparsePlanStats,
};
mod reduce;
mod storage;
pub use aixr_core::{DType, Error, Result, Tensor};
pub use reduce::{Axis, Reduction};
pub use storage::{Coo, Csr, StorageReport};

fn checked_area(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols).ok_or(Error::Overflow)
}

fn reserved<T>(len: usize) -> Result<Vec<T>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    Ok(vec)
}

fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut result = reserved(len)?;
    result.resize(len, value);
    Ok(result)
}

fn finite<T: Float>(x: T) -> Result<T> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::InvalidArgument(
            "nonfinite sparse operand or result".into(),
        ))
    }
}

pub(crate) trait Float:
    Copy
    + Default
    + PartialEq
    + PartialOrd
    + std::ops::Add<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
{
    const ZERO: Self;
    const NAN: Self;
    fn is_finite(self) -> bool;
    fn from_usize(x: usize) -> Self;
    fn tensor(data: Vec<Self>, shape: &[usize]) -> Result<Tensor>;
}
macro_rules! float {
    ($t:ty, $f:ident) => {
        impl Float for $t {
            const ZERO: Self = 0.0;
            const NAN: Self = Self::NAN;
            fn is_finite(self) -> bool {
                self.is_finite()
            }
            fn from_usize(x: usize) -> Self {
                x as Self
            }
            fn tensor(data: Vec<Self>, shape: &[usize]) -> Result<Tensor> {
                Tensor::$f(data, shape)
            }
        }
    };
}
float!(f32, from_f32);
float!(f64, from_f64);

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Values {
    F32(Vec<f32>),
    F64(Vec<f64>),
}
impl Values {
    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }
    fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
        }
    }
    fn f64(&self, i: usize) -> f64 {
        match self {
            Self::F32(v) => v[i] as f64,
            Self::F64(v) => v[i],
        }
    }
    fn to_f64(&self) -> Result<Vec<f64>> {
        let mut result = reserved(self.len())?;
        result.extend((0..self.len()).map(|i| self.f64(i)));
        Ok(result)
    }
}
