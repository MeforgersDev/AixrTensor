use crate::math::arithmetic;
use crate::{
    coords, reserved, shape_err, Arithmetic, Element, Error, Int, OverflowPolicy, Result,
    TypedTensor,
};
use aixr_core::Layout;
fn check<T: Element>(a: &TypedTensor<T>, axis: usize, ids: &TypedTensor<i64>) -> Result<()> {
    if axis >= a.rank() || ids.rank() != a.rank() {
        return Err(shape_err("gather/scatter axis or rank mismatch"));
    }
    for i in 0..a.rank() {
        if i != axis && a.shape()[i] != ids.shape()[i] {
            return Err(shape_err("gather/scatter non-axis dimensions differ"));
        }
    }
    Ok(())
}
fn id(x: i64, width: usize) -> Result<usize> {
    let i = usize::try_from(x)
        .map_err(|_| Error::Bounds("negative or unrepresentable index".into()))?;
    if i >= width {
        return Err(Error::Bounds("index outside axis".into()));
    }
    Ok(i)
}
impl<T: Element> TypedTensor<T> {
    /// Same-rank gather with exact non-axis dimensions. Negative indices rejected.
    pub fn gather(&self, axis: usize, ids: &TypedTensor<i64>) -> Result<Self> {
        check(self, axis, ids)?;
        let mut out = reserved(ids.numel())?;
        let mut index = vec![0; self.rank()];
        for (flat, offset) in ids.layout.logical_offsets().enumerate() {
            coords(flat, ids.shape(), &mut index);
            index[axis] = id(ids.storage[offset], self.shape()[axis])?;
            out.push(self.get(&index)?);
        }
        Self::from_vec(out, ids.shape())
    }
    /// Immutable set scatter; duplicate destinations use last logical source.
    pub fn scatter(&self, axis: usize, ids: &TypedTensor<i64>, src: &Self) -> Result<Self> {
        self.scatter_impl(axis, ids, src, |_, y| Ok(y))
    }
    pub(crate) fn scatter_impl(
        &self,
        axis: usize,
        ids: &TypedTensor<i64>,
        src: &Self,
        mut f: impl FnMut(T, T) -> Result<T>,
    ) -> Result<Self> {
        check(self, axis, ids)?;
        if ids.shape() != src.shape() {
            return Err(shape_err("scatter source and index shapes differ"));
        }
        let mut out = self.to_vec()?;
        let dense = Layout::contiguous(self.shape())?;
        let mut index = vec![0; self.rank()];
        for (flat, (i, j)) in ids
            .layout
            .logical_offsets()
            .zip(src.layout.logical_offsets())
            .enumerate()
        {
            coords(flat, ids.shape(), &mut index);
            index[axis] = id(ids.storage[i], self.shape()[axis])?;
            let dst = dense.index_offset(&index)?;
            out[dst] = f(out[dst], src.storage[j])?;
        }
        Self::from_vec(out, self.shape())
    }
}
impl<T: Int> TypedTensor<T> {
    pub fn scatter_add(
        &self,
        axis: usize,
        ids: &TypedTensor<i64>,
        src: &Self,
        policy: OverflowPolicy,
    ) -> Result<Self> {
        self.scatter_impl(axis, ids, src, |x, y| {
            arithmetic(x, y, Arithmetic::Add, policy)
        })
    }
}
