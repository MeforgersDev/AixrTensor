//! Native computation over imported scalar tensors. This deliberately exposes
//! only operations implemented by the retained storage format; no conversion
//! to F64 for integer arithmetic, and compact floating matmul accumulates F32
//! directly from native 16-bit words.
use crate::{
    error::{err, ErrorKind as K},
    ComplexOp, DLPackDType, ImportLimits, NativeTensor, Result,
};
use aixr_core::Layout;
use aixr_integer::{Arithmetic, OverflowPolicy, Reduction};

fn check_shape(shape: &[usize], dtype: DLPackDType, limits: ImportLimits) -> Result<usize> {
    if shape.len() > limits.max_rank {
        return Err(err(K::InvalidRank, "operation output rank exceeds limit"));
    }
    let n = Layout::checked_numel(shape)?;
    let bytes = n
        .checked_mul(dtype.size_bytes())
        .ok_or_else(|| err(K::Overflow, "operation allocation overflow"))?;
    if n > limits.max_elements
        || bytes > limits.max_logical_bytes
        || bytes > limits.max_touched_span_bytes
    {
        return Err(err(K::Limit, "operation output exceeds limits"));
    }
    Ok(n)
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut shape = vec![1; rank];
    for (i, dim) in shape.iter_mut().enumerate() {
        let x = a.get(i.wrapping_sub(rank - a.len())).copied().unwrap_or(1);
        let y = b.get(i.wrapping_sub(rank - b.len())).copied().unwrap_or(1);
        *dim = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(err(K::InvalidShape, "incompatible broadcast dimensions"));
        };
    }
    Ok(shape)
}

impl NativeTensor {
    /// Native integer binary operation, exact same dtype and broadcast shape.
    pub fn integer_binary(
        &self,
        rhs: &Self,
        op: Arithmetic,
        policy: OverflowPolicy,
        limits: ImportLimits,
    ) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(err(
                K::UnsupportedDType,
                "integer operands must have identical dtype",
            ));
        }
        check_shape(
            &broadcast_shape(self.shape(), rhs.shape())?,
            self.dtype(),
            limits,
        )?;
        macro_rules! native {
            ($($variant:ident),+) => {
                match (self, rhs) {
                    $((Self::$variant(a), Self::$variant(b)) => Ok(Self::$variant(a.arithmetic(b, op, policy)?)),)+
                    _ => Err(err(K::UnsupportedDType, "integer arithmetic requires integer storage"))
                }
            };
        }
        native!(I8, I16, I32, I64, U8, U16, U32, U64)
    }

    /// Row-major ordered reduction; each intermediate obeys the given policy.
    pub fn integer_reduce(
        &self,
        axis: Option<usize>,
        op: Reduction,
        policy: OverflowPolicy,
        limits: ImportLimits,
    ) -> Result<Self> {
        check_shape(self.shape(), self.dtype(), limits)?;
        if axis.is_some_and(|a| a >= self.rank()) {
            return Err(err(K::InvalidShape, "invalid reduction axis"));
        }
        macro_rules! native {
            ($($variant:ident),+) => {
                match self {
                    $(Self::$variant(t) => Ok(Self::$variant(t.reduce(axis, op, policy)?)),)+
                    _ => Err(err(K::UnsupportedDType, "integer reduction requires integer storage"))
                }
            };
        }
        native!(I8, I16, I32, I64, U8, U16, U32, U64)
    }

    /// Native integer matrix multiplication. Every product and ordered sum
    /// obeys the same overflow policy. A caller-supplied MAC bound is checked
    /// before output computation. The result allocation is bounded separately.
    pub fn integer_matmul(
        &self,
        rhs: &Self,
        policy: OverflowPolicy,
        limits: ImportLimits,
        max_mac: usize,
    ) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(err(
                K::UnsupportedDType,
                "integer operands require same dtype",
            ));
        }
        let shape = aixr_integer::matmul_shape(self.shape(), rhs.shape())?;
        let n = check_shape(&shape, self.dtype(), limits)?;
        let k = *self
            .shape()
            .last()
            .ok_or_else(|| err(K::InvalidShape, "matrix rank must be positive"))?;
        if n.checked_mul(k)
            .ok_or_else(|| err(K::Overflow, "integer MAC count overflow"))?
            > max_mac
        {
            return Err(err(K::Limit, "integer matrix work exceeds MAC limit"));
        }
        macro_rules! native {
            ($($variant:ident),+) => {
                match (self, rhs) {
                    $((Self::$variant(a), Self::$variant(b)) => Ok(Self::$variant(a.matmul(b, policy)?)),)+
                    _ => Err(err(K::UnsupportedDType, "integer matmul requires integer storage"))
                }
            };
        }
        native!(I8, I16, I32, I64, U8, U16, U32, U64)
    }

    /// Complex elementwise equal-shape or scalar operation in native precision.
    pub fn complex_binary(&self, rhs: &Self, op: ComplexOp, limits: ImportLimits) -> Result<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(err(
                K::UnsupportedDType,
                "complex operands must have identical dtype",
            ));
        }
        let shape = if self.shape().is_empty() {
            rhs.shape()
        } else {
            self.shape()
        };
        check_shape(shape, self.dtype(), limits)?;
        match (self, rhs) {
            (Self::Complex32(a), Self::Complex32(b)) => Ok(a.arithmetic(b, op)?.into()),
            (Self::BComplex32(a), Self::BComplex32(b)) => Ok(a.arithmetic(b, op)?.into()),
            (Self::Complex64(a), Self::Complex64(b)) => Ok(a.arithmetic(b, op)?.into()),
            (Self::Complex128(a), Self::Complex128(b)) => Ok(a.arithmetic(b, op)?.into()),
            _ => Err(err(
                K::UnsupportedDType,
                "complex arithmetic requires matching complex storage",
            )),
        }
    }

    /// Direct F16/BF16 mixed-compact 2-D multiply -> F32 native tensor.
    /// Does not materialize dense compact operands; no implicit output cast.
    pub fn compact_matmul(&self, rhs: &Self, limits: ImportLimits, max_mac: usize) -> Result<Self> {
        let (Self::Compact(a), Self::Compact(b)) = (self, rhs) else {
            return Err(err(
                K::UnsupportedDType,
                "compact matmul requires compact floating storage",
            ));
        };
        let ([m, k], [bk, n]) = (a.shape(), b.shape()) else {
            return Err(err(K::InvalidShape, "compact matmul requires rank two"));
        };
        if k != bk {
            return Err(err(K::InvalidShape, "compact contraction mismatch"));
        }
        let elements = check_shape(&[*m, *n], DLPackDType::F32, limits)?;
        if elements
            .checked_mul(*k)
            .ok_or_else(|| err(K::Overflow, "compact MAC count overflow"))?
            > max_mac
        {
            return Err(err(K::Limit, "compact matrix work exceeds MAC limit"));
        }
        Ok(aixr_precision::matmul_compact(a, b, Default::default())?
            .tensor
            .into())
    }
}
