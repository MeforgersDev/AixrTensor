//! Integral coordinate plans for native N-D gathers and immutable scatters.
//! Plans store one checked logical block start per tuple, not a full dense
//! index array. No index is converted to floating point.
use crate::math::arithmetic;
use crate::{
    arg, coords, reserved, shape_err, Arithmetic, Element, Error, Int, OverflowPolicy, Result,
    TypedTensor,
};
use aixr_core::Layout;
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn index(x: i64, width: usize) -> Result<usize> {
    let x = usize::try_from(x)
        .map_err(|_| Error::Bounds("negative or unrepresentable index".into()))?;
    if x >= width {
        return Err(Error::Bounds("index outside axis".into()));
    }
    Ok(x)
}
/// Arbitrary-rank axis gather: data prefix + index shape + data suffix.
pub fn axis_gather_shape(data: &[usize], axis: usize, indices: &[usize]) -> Result<Vec<usize>> {
    Layout::checked_numel(data)?;
    Layout::checked_numel(indices)?;
    if axis >= data.len() {
        return Err(shape_err("gather axis outside rank"));
    }
    let rank = data.len() - 1 + indices.len();
    if rank > aixr_core::MAX_RANK {
        return Err(shape_err("axis gather output rank exceeds limit"));
    }
    let mut out = reserved(rank)?;
    out.extend_from_slice(&data[..axis]);
    out.extend_from_slice(indices);
    out.extend_from_slice(&data[axis + 1..]);
    Layout::checked_numel(&out)?;
    Ok(out)
}
/// Coordinate gather with explicit batch prefix. Last index dimension is
/// tuple length in 1..=data.rank-batch_dims; all other dimensions are queries.
/// Output shape = indices[..-1] ++ data[batch_dims+tuple_length..].
pub fn nd_gather_shape(data: &[usize], indices: &[usize], batch_dims: usize) -> Result<Vec<usize>> {
    Layout::checked_numel(data)?;
    Layout::checked_numel(indices)?;
    if indices.is_empty() || batch_dims >= indices.len() || batch_dims > data.len() {
        return Err(shape_err("invalid gather_nd index rank or batch_dims"));
    }
    let tuple = indices[indices.len() - 1];
    if tuple == 0 || tuple > data.len() - batch_dims {
        return Err(shape_err(
            "coordinate tuple length outside 1..=unbatched rank",
        ));
    }
    if data[..batch_dims] != indices[..batch_dims] {
        return Err(shape_err("coordinate batch prefix mismatch"));
    }
    let suffix = &data[batch_dims + tuple..];
    let rank = indices.len() - 1 + suffix.len();
    if rank > aixr_core::MAX_RANK {
        return Err(shape_err("coordinate gather output rank exceeds limit"));
    }
    let mut out = reserved(rank)?;
    out.extend_from_slice(&indices[..indices.len() - 1]);
    out.extend_from_slice(suffix);
    Layout::checked_numel(&out)?;
    Ok(out)
}
/// Checked logical block mapping. Construct only via validating constructors.
/// Starts are omitted for empty outputs, but supplied indices are still
/// checked even if an untouched prefix/suffix dimension makes output empty.
#[derive(Debug, Clone)]
pub struct IndexPlan {
    source_shape: Vec<usize>,
    output_shape: Vec<usize>,
    starts: Vec<usize>,
    block: usize,
    elements: usize,
}
impl IndexPlan {
    pub fn source_shape(&self) -> &[usize] {
        &self.source_shape
    }
    pub fn output_shape(&self) -> &[usize] {
        &self.output_shape
    }
    pub fn elements(&self) -> usize {
        self.elements
    }
    pub fn block_len(&self) -> usize {
        self.block
    }
    /// Materialize checked host offsets for a native flat gather/scatter kernel.
    /// Integer/Boolean execution below uses block plan directly.
    pub fn flat_indices(&self) -> Result<Vec<usize>> {
        let mut result = reserved(self.elements)?;
        for &start in &self.starts {
            for local in 0..self.block {
                result.push(add(start, local)?);
            }
        }
        Ok(result)
    }
    pub fn gather<T: Element>(&self, source: &TypedTensor<T>) -> Result<TypedTensor<T>> {
        if source.shape() != self.source_shape {
            return Err(shape_err("index plan source shape differs"));
        }
        let mut out = reserved(self.elements)?;
        for &start in &self.starts {
            for local in 0..self.block {
                out.push(source.get_linear(add(start, local)?)?);
            }
        }
        TypedTensor::from_vec(out, &self.output_shape)
    }
    fn scatter<T: Element>(
        &self,
        base: &TypedTensor<T>,
        updates: &TypedTensor<T>,
        mut combine: impl FnMut(T, T) -> Result<T>,
    ) -> Result<TypedTensor<T>> {
        if base.shape() != self.source_shape || updates.shape() != self.output_shape {
            return Err(shape_err("index plan scatter shapes differ"));
        }
        let mut out = base.to_vec()?;
        let mut sequence = 0usize;
        for &start in &self.starts {
            for local in 0..self.block {
                let idx = add(start, local)?;
                out[idx] = combine(out[idx], updates.get_linear(sequence)?)?;
                sequence = add(sequence, 1)?;
            }
        }
        TypedTensor::from_vec(out, &self.source_shape)
    }
    /// Last logical update wins for duplicate coordinates.
    pub fn scatter_set<T: Element>(
        &self,
        base: &TypedTensor<T>,
        updates: &TypedTensor<T>,
    ) -> Result<TypedTensor<T>> {
        self.scatter(base, updates, |_, y| Ok(y))
    }
    /// Duplicate coordinates accumulate in logical tuple order, and then
    /// logical suffix order within each tuple. Overflow policy is applied to
    /// *every* addition, never just the final sum.
    pub fn scatter_add<T: Int>(
        &self,
        base: &TypedTensor<T>,
        updates: &TypedTensor<T>,
        policy: OverflowPolicy,
    ) -> Result<TypedTensor<T>> {
        self.scatter(base, updates, |x, y| {
            arithmetic(x, y, Arithmetic::Add, policy)
        })
    }
}
pub fn axis_index_plan(data: &[usize], axis: usize, ids: &TypedTensor<i64>) -> Result<IndexPlan> {
    let output_shape = axis_gather_shape(data, axis, ids.shape())?;
    let elements = Layout::checked_numel(&output_shape)?;
    if elements == 0 {
        for off in ids.layout.logical_offsets() {
            index(ids.storage[off], data[axis])?;
        }
        return Ok(IndexPlan {
            source_shape: data.to_vec(),
            output_shape,
            starts: Vec::new(),
            block: 0,
            elements,
        });
    }
    let mut selected = reserved(ids.numel())?;
    for off in ids.layout.logical_offsets() {
        selected.push(index(ids.storage[off], data[axis])?);
    }
    let block = Layout::checked_numel(&data[axis + 1..])?;
    let prefixes = Layout::checked_numel(&data[..axis])?;
    let count = mul(prefixes, selected.len())?;
    let mut starts = reserved(count)?;
    for p in 0..prefixes {
        for &idx in &selected {
            starts.push(mul(add(mul(p, data[axis])?, idx)?, block)?);
        }
    }
    Ok(IndexPlan {
        source_shape: data.to_vec(),
        output_shape,
        starts,
        block,
        elements,
    })
}
pub fn nd_index_plan(
    data: &[usize],
    ids: &TypedTensor<i64>,
    batch_dims: usize,
) -> Result<IndexPlan> {
    let output_shape = nd_gather_shape(data, ids.shape(), batch_dims)?;
    let elements = Layout::checked_numel(&output_shape)?;
    let tuple = ids.shape()[ids.rank() - 1];
    let query_shape = &ids.shape()[..ids.rank() - 1];
    let queries = Layout::checked_numel(query_shape)?;
    // When suffix is empty the product of its unused extents may overflow;
    // no data addresses are needed. Validate only supplied coordinates.
    let block = if elements == 0 {
        0
    } else {
        Layout::checked_numel(&data[batch_dims + tuple..])?
    };
    let mut starts = reserved(if elements == 0 { 0 } else { queries })?;
    let mut coords_buf = vec![0; query_shape.len()];
    for query in 0..queries {
        let mut prefix = 0usize;
        if elements != 0 {
            coords(query, query_shape, &mut coords_buf);
            for d in 0..batch_dims {
                prefix = add(mul(prefix, data[d])?, coords_buf[d])?;
            }
        }
        for p in 0..tuple {
            let x = index(
                ids.get_linear(add(mul(query, tuple)?, p)?)?,
                data[batch_dims + p],
            )?;
            if elements != 0 {
                prefix = add(mul(prefix, data[batch_dims + p])?, x)?;
            }
        }
        if elements != 0 {
            starts.push(mul(prefix, block)?);
        }
    }
    if elements != 0 && mul(starts.len(), block)? != elements {
        return Err(arg("index plan length mismatch"));
    }
    Ok(IndexPlan {
        source_shape: data.to_vec(),
        output_shape,
        starts,
        block,
        elements,
    })
}
impl<T: Element> TypedTensor<T> {
    /// Rank-one index vector (unlike gather, which requires same rank).
    pub fn index_select(&self, axis: usize, ids: &TypedTensor<i64>) -> Result<Self> {
        if ids.rank() != 1 {
            return Err(shape_err("index_select requires rank-one indices"));
        }
        self.gather_axis(axis, ids)
    }
    /// Insert the entire index tensor shape in place of the selected axis.
    pub fn gather_axis(&self, axis: usize, ids: &TypedTensor<i64>) -> Result<Self> {
        axis_index_plan(self.shape(), axis, ids)?.gather(self)
    }
    pub fn gather_nd(&self, ids: &TypedTensor<i64>, batch_dims: usize) -> Result<Self> {
        nd_index_plan(self.shape(), ids, batch_dims)?.gather(self)
    }
    pub fn scatter_nd_set(
        &self,
        ids: &TypedTensor<i64>,
        updates: &Self,
        batch_dims: usize,
    ) -> Result<Self> {
        nd_index_plan(self.shape(), ids, batch_dims)?.scatter_set(self, updates)
    }
}
impl<T: Int> TypedTensor<T> {
    pub fn scatter_nd_add(
        &self,
        ids: &TypedTensor<i64>,
        updates: &Self,
        batch_dims: usize,
        policy: OverflowPolicy,
    ) -> Result<Self> {
        nd_index_plan(self.shape(), ids, batch_dims)?.scatter_add(self, updates, policy)
    }
}
