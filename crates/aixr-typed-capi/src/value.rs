use crate::error::*;
use crate::pointers;
use aixr_core::{ops, DType, Layout, Tensor};
use aixr_integer::{
    Arithmetic, BoolOp, BoolTensor, Compare, I32Tensor, I64Tensor, OverflowPolicy, Reduction,
    U8Tensor,
};
use std::ffi::c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    I32 = 1,
    I64 = 2,
    U8 = 3,
    Bool = 4,
    F32 = 5,
    F64 = 6,
}
impl TryFrom<u32> for Kind {
    type Error = Failure;
    fn try_from(x: u32) -> Result<Self> {
        Ok(match x {
            1 => Self::I32,
            2 => Self::I64,
            3 => Self::U8,
            4 => Self::Bool,
            5 => Self::F32,
            6 => Self::F64,
            _ => return Err(Failure::new(DTYPE_ERROR, "unknown dtype")),
        })
    }
}
impl Kind {
    pub fn width(self) -> usize {
        match self {
            Self::I32 | Self::F32 => 4,
            Self::I64 | Self::F64 => 8,
            _ => 1,
        }
    }
    fn float(self) -> Result<DType> {
        match self {
            Self::F32 => Ok(DType::F32),
            Self::F64 => Ok(DType::F64),
            _ => Err(dtype()),
        }
    }
}
fn dtype() -> Failure {
    Failure::new(DTYPE_ERROR, "operation not valid for this dtype")
}
fn arg() -> Failure {
    Failure::new(INVALID_ARGUMENT, "unknown operation or overflow policy")
}
pub fn policy(x: u32) -> Result<OverflowPolicy> {
    Ok(match x {
        0 => OverflowPolicy::Checked,
        1 => OverflowPolicy::Saturating,
        2 => OverflowPolicy::Wrapping,
        _ => return Err(arg()),
    })
}
fn arithmetic(x: u32) -> Result<Arithmetic> {
    Ok(match x {
        0 => Arithmetic::Add,
        1 => Arithmetic::Sub,
        2 => Arithmetic::Mul,
        3 => Arithmetic::Div,
        4 => Arithmetic::Rem,
        5 => Arithmetic::Min,
        6 => Arithmetic::Max,
        _ => return Err(arg()),
    })
}
fn compare(x: u32) -> Result<Compare> {
    Ok(match x {
        0 => Compare::Eq,
        1 => Compare::Ne,
        2 => Compare::Lt,
        3 => Compare::Le,
        4 => Compare::Gt,
        5 => Compare::Ge,
        _ => return Err(arg()),
    })
}
fn logic(x: u32) -> Result<BoolOp> {
    Ok(match x {
        0 => BoolOp::And,
        1 => BoolOp::Or,
        2 => BoolOp::Xor,
        _ => return Err(arg()),
    })
}
fn reduction(x: u32) -> Result<Reduction> {
    Ok(match x {
        0 => Reduction::Sum,
        1 => Reduction::Product,
        2 => Reduction::Min,
        3 => Reduction::Max,
        _ => return Err(arg()),
    })
}

#[derive(Debug, Clone)]
pub enum Value {
    I32(I32Tensor),
    I64(I64Tensor),
    U8(U8Tensor),
    Bool(BoolTensor),
    Float(Tensor),
}
macro_rules! dispatch {
    ($self:expr, $a:ident => $body:expr) => {
        match $self {
            Value::I32($a) => $body,
            Value::I64($a) => $body,
            Value::U8($a) => $body,
            Value::Bool($a) => $body,
            Value::Float($a) => $body,
        }
    };
}
pub fn bytes(kind: Kind, shape: &[usize]) -> Result<usize> {
    // Bound logical shape even for empty axes; no huge metadata or output work.
    if shape.iter().any(|&d| d > 16_777_216) {
        return Err(Failure::new(LIMIT, "dimension exceeds ABI limit"));
    }
    let n = Layout::checked_numel(shape)?;
    if n > 16_777_216 {
        return Err(Failure::new(LIMIT, "element count exceeds ABI limit"));
    }
    n.checked_mul(kind.width())
        .ok_or_else(|| Failure::new(OVERFLOW, "byte count overflow"))
}
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![1; n];
    for i in 0..n {
        let x = a.len().checked_sub(i + 1).map_or(1, |j| a[j]);
        let y = b.len().checked_sub(i + 1).map_or(1, |j| b[j]);
        out[n - i - 1] = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(Failure::new(SHAPE_ERROR, "broadcast mismatch"));
        };
    }
    Ok(out)
}
impl Value {
    pub fn kind(&self) -> Kind {
        match self {
            Self::I32(_) => Kind::I32,
            Self::I64(_) => Kind::I64,
            Self::U8(_) => Kind::U8,
            Self::Bool(_) => Kind::Bool,
            Self::Float(x) => match x.dtype() {
                DType::F32 => Kind::F32,
                DType::F64 => Kind::F64,
            },
        }
    }
    pub fn shape(&self) -> &[usize] {
        dispatch!(self,x=>x.shape())
    }
    pub fn numel(&self) -> usize {
        dispatch!(self,x=>x.numel())
    }
    pub fn bytes(&self) -> Result<usize> {
        bytes(self.kind(), self.shape())
    }
    pub unsafe fn create(kind: Kind, shape: &[usize], p: *const c_void, n: usize) -> Result<Self> {
        if n != bytes(kind, shape)? {
            return Err(Failure::new(
                SHAPE_ERROR,
                "input bytes do not match shape and dtype",
            ));
        }
        let count = n / kind.width();
        macro_rules! input {
            ($t:ty) => {
                unsafe { pointers::copy_input(p.cast::<$t>(), count)? }
            };
        }
        Ok(match kind {
            Kind::I32 => Self::I32(I32Tensor::from_vec(input!(i32), shape)?),
            Kind::I64 => Self::I64(I64Tensor::from_vec(input!(i64), shape)?),
            Kind::U8 => Self::U8(U8Tensor::from_vec(input!(u8), shape)?),
            Kind::Bool => {
                let raw = input!(u8);
                if raw.iter().any(|&x| x > 1) {
                    return Err(Failure::new(INVALID_ARGUMENT, "bool bytes must be 0 or 1"));
                }
                Self::Bool(BoolTensor::from_vec(
                    raw.into_iter().map(|x| x == 1).collect(),
                    shape,
                )?)
            }
            Kind::F32 => Self::Float(Tensor::from_f32(input!(f32), shape)?),
            Kind::F64 => Self::Float(Tensor::from_f64(input!(f64), shape)?),
        })
    }
    /// Byte size query does not materialize values. Caller guarantees typed aligned destination.
    pub unsafe fn read(
        &self,
        expected: Kind,
        p: *mut c_void,
        capacity: usize,
        required: *mut usize,
    ) -> Result<()> {
        if self.kind() != expected {
            return Err(dtype());
        }
        pointers::validate(required, 1)?;
        let n = self.bytes()?;
        if p.is_null() && capacity != 0 {
            return Err(Failure::new(NULL_POINTER, "null output"));
        }
        if !p.is_null() && capacity >= n {
            match expected {
                Kind::I32 => pointers::validate(p.cast::<i32>(), self.numel())?,
                Kind::I64 => pointers::validate(p.cast::<i64>(), self.numel())?,
                Kind::F32 => pointers::validate(p.cast::<f32>(), self.numel())?,
                Kind::F64 => pointers::validate(p.cast::<f64>(), self.numel())?,
                _ => pointers::validate(p.cast::<u8>(), n)?,
            }
        }
        unsafe { pointers::write_one(required, n)? };
        if p.is_null() && capacity == 0 {
            return Ok(());
        }
        if capacity < n {
            return Err(Failure::new(
                BUFFER_TOO_SMALL,
                "output byte capacity insufficient",
            ));
        }
        if n == 0 {
            return Ok(());
        }
        // Materialized native values are independent; all initialized bits are legal for
        // numeric types. Bool is explicitly encoded as C uint8_t, never foreign Rust bool.
        macro_rules! copy {
            ($v:expr,$t:ty) => {{
                let v: Vec<$t> = $v;
                unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), p.cast::<$t>(), v.len()) }
            }};
        }
        match self {
            Self::I32(x) => copy!(x.to_vec()?, i32),
            Self::I64(x) => copy!(x.to_vec()?, i64),
            Self::U8(x) => copy!(x.to_vec()?, u8),
            Self::Bool(x) => copy!(x.to_vec()?.into_iter().map(u8::from).collect(), u8),
            Self::Float(x) => match expected {
                Kind::F32 => copy!(x.to_vec_f32()?, f32),
                Kind::F64 => copy!(x.to_vec_f64()?, f64),
                _ => return Err(dtype()),
            },
        }
        Ok(())
    }
    pub fn cast(&self, k: Kind, p: OverflowPolicy) -> Result<Self> {
        if k == self.kind() {
            return Ok(self.clone());
        }
        macro_rules! int {
            ($x:expr) => {
                match k {
                    Kind::I32 => Self::I32($x.cast(p)?),
                    Kind::I64 => Self::I64($x.cast(p)?),
                    Kind::U8 => Self::U8($x.cast(p)?),
                    Kind::Bool => Self::Bool($x.truthy()?),
                    Kind::F32 | Kind::F64 => Self::Float($x.to_float_exact(k.float()?)?),
                }
            };
        }
        Ok(match self {
            Self::I32(x) => int!(x),
            Self::I64(x) => int!(x),
            Self::U8(x) => int!(x),
            Self::Bool(x) => match k {
                Kind::I32 => Self::I32(x.to_integer()?),
                Kind::I64 => Self::I64(x.to_integer()?),
                Kind::U8 => Self::U8(x.to_integer()?),
                Kind::F32 | Kind::F64 => {
                    Self::Float(x.to_integer::<u8>()?.to_float_exact(k.float()?)?)
                }
                Kind::Bool => unreachable!(),
            },
            Self::Float(x) => match k {
                Kind::I32 => Self::I32(I32Tensor::from_float_exact(x)?),
                Kind::I64 => Self::I64(I64Tensor::from_float_exact(x)?),
                Kind::U8 => Self::U8(U8Tensor::from_float_exact(x)?),
                Kind::F32 | Kind::F64 => Self::Float(x.cast(k.float()?)?),
                Kind::Bool => return Err(dtype()),
            },
        })
    }
    pub fn arithmetic(&self, b: &Self, op: u32, p: OverflowPolicy) -> Result<Self> {
        let op = arithmetic(op)?;
        Ok(match (self, b) {
            (Self::I32(x), Self::I32(y)) => Self::I32(x.arithmetic(y, op, p)?),
            (Self::I64(x), Self::I64(y)) => Self::I64(x.arithmetic(y, op, p)?),
            (Self::U8(x), Self::U8(y)) => Self::U8(x.arithmetic(y, op, p)?),
            (Self::Float(x), Self::Float(y)) if x.dtype() == y.dtype() => {
                if p != OverflowPolicy::Checked {
                    return Err(Failure::new(
                        UNSUPPORTED,
                        "integer policy not applicable to floating arithmetic",
                    ));
                }
                Self::Float(match op {
                    Arithmetic::Add => ops::add(x, y),
                    Arithmetic::Sub => ops::sub(x, y),
                    Arithmetic::Mul => ops::mul(x, y),
                    Arithmetic::Div => ops::div(x, y),
                    Arithmetic::Min => ops::minimum(x, y),
                    Arithmetic::Max => ops::maximum(x, y),
                    Arithmetic::Rem => {
                        return Err(Failure::new(UNSUPPORTED, "float remainder not supported"))
                    }
                }?)
            }
            _ => return Err(dtype()),
        })
    }
    pub fn compare(&self, b: &Self, op: u32) -> Result<Self> {
        let op = compare(op)?;
        Ok(Self::Bool(match (self, b) {
            (Self::I32(x), Self::I32(y)) => x.compare(y, op)?,
            (Self::I64(x), Self::I64(y)) => x.compare(y, op)?,
            (Self::U8(x), Self::U8(y)) => x.compare(y, op)?,
            _ => return Err(dtype()),
        }))
    }
    pub fn logical(&self, b: &Self, op: u32) -> Result<Self> {
        match (self, b) {
            (Self::Bool(x), Self::Bool(y)) => Ok(Self::Bool(x.logical(y, logic(op)?)?)),
            _ => Err(dtype()),
        }
    }
    pub fn not(&self) -> Result<Self> {
        match self {
            Self::Bool(x) => Ok(Self::Bool(x.not()?)),
            _ => Err(dtype()),
        }
    }
    pub fn reduce(&self, op: u32, axis: Option<usize>, p: OverflowPolicy) -> Result<Self> {
        let op = reduction(op)?;
        Ok(match self {
            Self::I32(x) => Self::I32(x.reduce(axis, op, p)?),
            Self::I64(x) => Self::I64(x.reduce(axis, op, p)?),
            Self::U8(x) => Self::U8(x.reduce(axis, op, p)?),
            _ => return Err(dtype()),
        })
    }
}
