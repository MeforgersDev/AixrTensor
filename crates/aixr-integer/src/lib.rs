//! Typed immutable integer and Boolean tensors. No implicit cross-dtype casts.
mod cast;
mod indexing;
mod nd_index;
pub use nd_index::{axis_gather_shape, axis_index_plan, nd_gather_shape, nd_index_plan, IndexPlan};
mod math;
mod nd;
pub use nd::{concat_shape, matmul_shape, reduce_shape, stack_shape};
mod tensor;
pub use aixr_core::{Error, Result};
pub use math::{Arithmetic, BoolOp, Compare, Int, OverflowPolicy, Reduction};
pub use tensor::{Element, TypedTensor};
pub type I8Tensor = TypedTensor<i8>;
pub type I16Tensor = TypedTensor<i16>;
pub type U16Tensor = TypedTensor<u16>;
pub type U32Tensor = TypedTensor<u32>;
pub type U64Tensor = TypedTensor<u64>;
pub type I32Tensor = TypedTensor<i32>;
pub type I64Tensor = TypedTensor<i64>;
pub type U8Tensor = TypedTensor<u8>;
pub type BoolTensor = TypedTensor<bool>;

fn shape_err(s: &str) -> Error {
    Error::Shape(s.into())
}
fn arg(s: &str) -> Error {
    Error::InvalidArgument(s.into())
}
fn reserved<T>(n: usize) -> Result<Vec<T>> {
    let mut d = Vec::new();
    d.try_reserve_exact(n)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    Ok(d)
}
fn filled<T: Clone>(n: usize, x: T) -> Result<Vec<T>> {
    let mut d = reserved(n)?;
    d.resize(n, x);
    Ok(d)
}
fn coords(mut flat: usize, shape: &[usize], out: &mut [usize]) {
    for i in (0..shape.len()).rev() {
        out[i] = flat % shape[i];
        flat /= shape[i];
    }
}
