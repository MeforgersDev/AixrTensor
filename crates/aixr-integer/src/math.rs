use crate::tensor::broadcast_shape;
use crate::{arg, coords, filled, reserved, shape_err, Element, Error, Result, TypedTensor};
use aixr_core::Layout;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverflowPolicy {
    Checked,
    Saturating,
    Wrapping,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arithmetic {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Min,
    Max,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compare {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Product,
    Min,
    Max,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoolOp {
    And,
    Or,
    Xor,
}
/// Native integral scalar, sealed through Element. The i128 intermediate
/// represents operands and all binary operations except a U64 product above
/// i128::MAX; that case uses exact low bits or saturation as appropriate.
pub trait Int: Element + Ord {
    const MIN: i128;
    const MAX: i128;
    fn widen(self) -> i128;
    fn truncate(x: i128) -> Self;
}
macro_rules! int{($($t:ty),*)=>{$(impl Int for $t{
    const MIN:i128=<$t>::MIN as i128;
    const MAX:i128=<$t>::MAX as i128;
    fn widen(self)->i128{self as i128}
    fn truncate(x:i128)->Self{x as Self}
})*};}
int!(i8, i16, i32, i64, u8, u16, u32, u64);
pub(crate) fn narrow<T: Int>(x: i128, policy: OverflowPolicy) -> Result<T> {
    Ok(match policy {
        OverflowPolicy::Checked => {
            if x < T::MIN || x > T::MAX {
                return Err(Error::Overflow);
            }
            T::truncate(x)
        }
        OverflowPolicy::Saturating => T::truncate(x.clamp(T::MIN, T::MAX)),
        OverflowPolicy::Wrapping => T::truncate(x),
    })
}
pub(crate) fn arithmetic<T: Int>(x: T, y: T, op: Arithmetic, policy: OverflowPolicy) -> Result<T> {
    let (x, y) = (x.widen(), y.widen());
    let r = match op {
        Arithmetic::Add => x + y,
        Arithmetic::Sub => x - y,
        Arithmetic::Mul => match x.checked_mul(y) {
            Some(product) => product,
            // Only two U64 operands can overflow i128. Their product is
            // positive and exceeds the destination maximum; wrapping i128
            // retains the exact low 64 bits of the mathematical product.
            None => {
                return match policy {
                    OverflowPolicy::Checked => Err(Error::Overflow),
                    OverflowPolicy::Saturating => Ok(T::truncate(T::MAX)),
                    OverflowPolicy::Wrapping => Ok(T::truncate(x.wrapping_mul(y))),
                }
            }
        },
        Arithmetic::Div => {
            if y == 0 {
                return Err(arg("integer division by zero"));
            }
            x / y
        }
        Arithmetic::Rem => {
            if y == 0 {
                return Err(arg("integer remainder by zero"));
            }
            x % y
        }
        Arithmetic::Min => x.min(y),
        Arithmetic::Max => x.max(y),
    };
    narrow(r, policy)
}
fn binary<A: Element, B: Element, C: Element>(
    a: &TypedTensor<A>,
    b: &TypedTensor<B>,
    mut f: impl FnMut(A, B) -> Result<C>,
) -> Result<TypedTensor<C>> {
    let shape = broadcast_shape(a.shape(), b.shape())?;
    let a = a.broadcast_to(&shape)?;
    let b = b.broadcast_to(&shape)?;
    let mut out = reserved(a.numel())?;
    for (i, j) in a.layout.logical_offsets().zip(b.layout.logical_offsets()) {
        out.push(f(a.storage[i], b.storage[j])?);
    }
    TypedTensor::from_vec(out, &shape)
}
fn reduced(shape: &[usize], axis: Option<usize>) -> Result<(Vec<usize>, usize)> {
    if let Some(a) = axis {
        if a >= shape.len() {
            return Err(shape_err("reduction axis outside rank"));
        }
        let mut out = shape.to_vec();
        let width = out.remove(a);
        Ok((out, width))
    } else {
        Ok((vec![], Layout::checked_numel(shape)?))
    }
}
fn lane(indices: &[usize], shape: &[usize], axis: Option<usize>) -> usize {
    if let Some(a) = axis {
        indices
            .iter()
            .zip(shape)
            .enumerate()
            .filter(|(i, _)| *i != a)
            .fold(0, |flat, (_, (&i, &d))| flat * d + i)
    } else {
        0
    }
}
impl<T: Int> TypedTensor<T> {
    /// Native logical prefix sum with the explicitly selected overflow policy.
    pub fn cumulative_sum(
        &self,
        axis: usize,
        exclusive: bool,
        reverse: bool,
        policy: OverflowPolicy,
    ) -> Result<Self> {
        let mut data = self.to_vec()?;
        aixr_core::ops::scan_add_in_place(
            &mut data,
            self.shape(),
            axis,
            exclusive,
            reverse,
            T::truncate(0),
            |a, b| arithmetic(a, b, Arithmetic::Add, policy),
        )?;
        Self::from_vec(data, self.shape())
    }

    pub fn arithmetic(&self, b: &Self, op: Arithmetic, policy: OverflowPolicy) -> Result<Self> {
        binary(self, b, |x, y| arithmetic(x, y, op, policy))
    }
    pub fn negate(&self, policy: OverflowPolicy) -> Result<Self> {
        let mut out = reserved(self.numel())?;
        for i in self.layout.logical_offsets() {
            out.push(narrow(-self.storage[i].widen(), policy)?);
        }
        Self::from_vec(out, self.shape())
    }
    pub fn abs(&self, policy: OverflowPolicy) -> Result<Self> {
        let mut out = reserved(self.numel())?;
        for i in self.layout.logical_offsets() {
            out.push(narrow(self.storage[i].widen().abs(), policy)?);
        }
        Self::from_vec(out, self.shape())
    }
    pub fn compare(&self, b: &Self, op: Compare) -> Result<TypedTensor<bool>> {
        binary(self, b, |x, y| {
            Ok(match op {
                Compare::Eq => x == y,
                Compare::Ne => x != y,
                Compare::Lt => x < y,
                Compare::Le => x <= y,
                Compare::Gt => x > y,
                Compare::Ge => x >= y,
            })
        })
    }
    /// None reduces every axis. Accumulates in native dtype in logical order;
    /// per-step overflow policy matters, especially for saturation/cancellation.
    pub fn reduce(
        &self,
        axis: Option<usize>,
        op: Reduction,
        policy: OverflowPolicy,
    ) -> Result<Self> {
        let (shape, width) = reduced(self.shape(), axis)?;
        let n = Layout::checked_numel(&shape)?;
        if width == 0 && n > 0 && matches!(op, Reduction::Min | Reduction::Max) {
            return Err(arg("empty extrema have no identity"));
        }
        let initial = match op {
            Reduction::Sum => 0,
            Reduction::Product => 1,
            Reduction::Min => T::MAX,
            Reduction::Max => T::MIN,
        };
        let mut out = filled(n, T::truncate(initial))?;
        let op = match op {
            Reduction::Sum => Arithmetic::Add,
            Reduction::Product => Arithmetic::Mul,
            Reduction::Min => Arithmetic::Min,
            Reduction::Max => Arithmetic::Max,
        };
        let mut index = vec![0; self.rank()];
        for (flat, i) in self.layout.logical_offsets().enumerate() {
            coords(flat, self.shape(), &mut index);
            let l = lane(&index, self.shape(), axis);
            out[l] = arithmetic(out[l], self.storage[i], op, policy)?;
        }
        Self::from_vec(out, &shape)
    }
}
impl TypedTensor<bool> {
    pub fn logical(&self, b: &Self, op: BoolOp) -> Result<Self> {
        binary(self, b, |x, y| {
            Ok(match op {
                BoolOp::And => x && y,
                BoolOp::Or => x || y,
                BoolOp::Xor => x ^ y,
            })
        })
    }
    pub fn not(&self) -> Result<Self> {
        let mut out = reserved(self.numel())?;
        out.extend(self.layout.logical_offsets().map(|i| !self.storage[i]));
        Self::from_vec(out, self.shape())
    }
    pub fn all(&self, axis: Option<usize>) -> Result<Self> {
        self.bool_reduce(axis, true)
    }
    pub fn any(&self, axis: Option<usize>) -> Result<Self> {
        self.bool_reduce(axis, false)
    }
    fn bool_reduce(&self, axis: Option<usize>, all: bool) -> Result<Self> {
        let (shape, _) = reduced(self.shape(), axis)?;
        let mut out = filled(Layout::checked_numel(&shape)?, all)?;
        let mut index = vec![0; self.rank()];
        for (flat, i) in self.layout.logical_offsets().enumerate() {
            coords(flat, self.shape(), &mut index);
            let l = lane(&index, self.shape(), axis);
            out[l] = if all {
                out[l] && self.storage[i]
            } else {
                out[l] || self.storage[i]
            };
        }
        Self::from_vec(out, &shape)
    }
}
