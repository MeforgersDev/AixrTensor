//! Native n-dimensional integral matmul, joins and selected-axis reductions.
use crate::math::arithmetic;
use crate::tensor::broadcast_shape;
use crate::{
    arg, coords, filled, reserved, shape_err, Arithmetic, Element, Error, Int, OverflowPolicy,
    Reduction, Result, TypedTensor,
};
use aixr_core::Layout;

struct MatmulLayout {
    output: Vec<usize>,
    batch: Vec<usize>,
    left_batch: Vec<usize>,
    right_batch: Vec<usize>,
    m: usize,
    k: usize,
    n: usize,
}
impl MatmulLayout {
    fn new(a: &[usize], b: &[usize]) -> Result<Self> {
        Layout::checked_numel(a)?;
        Layout::checked_numel(b)?;
        if a.is_empty() || b.is_empty() {
            return Err(shape_err("matmul requires rank >=1"));
        }
        let av = a.len() == 1;
        let bv = b.len() == 1;
        let (m, k, ab) = if av {
            (1, a[0], &[][..])
        } else {
            (a[a.len() - 2], a[a.len() - 1], &a[..a.len() - 2])
        };
        let (bk, n, bb) = if bv {
            (b[0], 1, &[][..])
        } else {
            (b[b.len() - 2], b[b.len() - 1], &b[..b.len() - 2])
        };
        if k != bk {
            return Err(shape_err("matmul contraction mismatch"));
        }
        let batch = broadcast_shape(ab, bb)?;
        let mut output = batch.clone();
        if !av {
            output.push(m);
        }
        if !bv {
            output.push(n);
        }
        Layout::checked_numel(&output)?;
        Ok(Self {
            output,
            batch,
            left_batch: ab.to_vec(),
            right_batch: bb.to_vec(),
            m,
            k,
            n,
        })
    }
}
/// NumPy-style trailing broadcast matrix/vector result shape, checked.
pub fn matmul_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    Ok(MatmulLayout::new(a, b)?.output)
}
fn project(coord: &[usize], batch: &[usize]) -> usize {
    let delta = coord.len() - batch.len();
    batch.iter().enumerate().fold(0, |flat, (i, &dim)| {
        flat * dim + if dim == 1 { 0 } else { coord[delta + i] }
    })
}
impl<T: Int> TypedTensor<T> {
    /// Native integer matrix/vector product, batch broadcast. Each product
    /// is narrowed under policy, then each K-ordered addition is narrowed
    /// separately. No widened accumulation or implicit float conversion.
    pub fn matmul(&self, b: &Self, policy: OverflowPolicy) -> Result<Self> {
        let l = MatmulLayout::new(self.shape(), b.shape())?;
        let size = Layout::checked_numel(&l.output)?;
        if size == 0 {
            return Self::from_vec(Vec::new(), &l.output);
        }
        let mut out = filled(size, T::truncate(0))?;
        if l.k == 0 {
            return Self::from_vec(out, &l.output);
        }
        let av = self.to_vec()?;
        let bv = b.to_vec()?;
        let am = l.m.checked_mul(l.k).ok_or(Error::Overflow)?;
        let bm = l.k.checked_mul(l.n).ok_or(Error::Overflow)?;
        let cm = l.m.checked_mul(l.n).ok_or(Error::Overflow)?;
        let batches = size / cm;
        let mut coord = vec![0; l.batch.len()];
        for batch in 0..batches {
            coords(batch, &l.batch, &mut coord);
            let ai = project(&coord, &l.left_batch)
                .checked_mul(am)
                .ok_or(Error::Overflow)?;
            let bi = project(&coord, &l.right_batch)
                .checked_mul(bm)
                .ok_or(Error::Overflow)?;
            for i in 0..l.m {
                for j in 0..l.n {
                    let mut sum = T::truncate(0);
                    for p in 0..l.k {
                        let product = arithmetic(
                            av[ai + i * l.k + p],
                            bv[bi + p * l.n + j],
                            Arithmetic::Mul,
                            policy,
                        )?;
                        sum = arithmetic(sum, product, Arithmetic::Add, policy)?;
                    }
                    out[batch * cm + i * l.n + j] = sum;
                }
            }
        }
        Self::from_vec(out, &l.output)
    }
}
/// Validate same-rank concat and checked summed axis extent.
pub fn concat_shape(shapes: &[&[usize]], axis: usize) -> Result<Vec<usize>> {
    let first = *shapes
        .first()
        .ok_or_else(|| arg("concat needs at least one input"))?;
    if axis >= first.len() {
        return Err(shape_err("concat axis outside rank"));
    }
    let mut out = first.to_vec();
    out[axis] = 0;
    for shape in shapes {
        Layout::checked_numel(shape)?;
        if shape.len() != first.len()
            || shape
                .iter()
                .enumerate()
                .any(|(i, d)| i != axis && *d != first[i])
        {
            return Err(shape_err("concat non-axis shape mismatch"));
        }
        out[axis] = out[axis].checked_add(shape[axis]).ok_or(Error::Overflow)?;
    }
    Layout::checked_numel(&out)?;
    Ok(out)
}
/// Validate equal shapes and insert stack axis (including scalar inputs).
pub fn stack_shape(shapes: &[&[usize]], axis: usize) -> Result<Vec<usize>> {
    let first = *shapes
        .first()
        .ok_or_else(|| arg("stack needs at least one input"))?;
    if axis > first.len() {
        return Err(shape_err("stack axis outside rank"));
    }
    for &s in shapes {
        if s != first {
            return Err(shape_err("stack input shape mismatch"));
        }
    }
    let mut out = first.to_vec();
    out.insert(axis, shapes.len());
    Layout::checked_numel(&out)?;
    Ok(out)
}
impl<T: Element> TypedTensor<T> {
    pub fn concat(tensors: &[&Self], axis: usize) -> Result<Self> {
        let shapes: Vec<_> = tensors.iter().map(|t| t.shape()).collect();
        let out = concat_shape(&shapes, axis)?;
        let size = Layout::checked_numel(&out)?;
        if size == 0 {
            return Self::from_vec(Vec::new(), &out);
        }
        let inner = Layout::checked_numel(&out[axis + 1..])?;
        let outer = Layout::checked_numel(&out[..axis])?;
        let inputs: Vec<_> = tensors.iter().map(|t| t.to_vec()).collect::<Result<_>>()?;
        let mut values = reserved(size)?;
        for i in 0..outer {
            for (t, v) in tensors.iter().zip(&inputs) {
                let block = t.shape()[axis].checked_mul(inner).ok_or(Error::Overflow)?;
                values.extend_from_slice(&v[i * block..(i + 1) * block]);
            }
        }
        Self::from_vec(values, &out)
    }
    pub fn stack(tensors: &[&Self], axis: usize) -> Result<Self> {
        let shapes: Vec<_> = tensors.iter().map(|t| t.shape()).collect();
        let out = stack_shape(&shapes, axis)?;
        let size = Layout::checked_numel(&out)?;
        if size == 0 {
            return Self::from_vec(Vec::new(), &out);
        }
        let first = tensors[0].shape();
        let block = Layout::checked_numel(&first[axis..])?;
        let outer = Layout::checked_numel(&first[..axis])?;
        let inputs: Vec<_> = tensors.iter().map(|t| t.to_vec()).collect::<Result<_>>()?;
        let mut values = reserved(size)?;
        for i in 0..outer {
            for v in &inputs {
                values.extend_from_slice(&v[i * block..(i + 1) * block]);
            }
        }
        Self::from_vec(values, &out)
    }
}
struct ReduceLayout {
    shape: Vec<usize>,
    reduced: Vec<bool>,
    empty_lane: bool,
}
impl ReduceLayout {
    fn new(shape: &[usize], axes: &[usize], keepdim: bool) -> Result<Self> {
        Layout::checked_numel(shape)?;
        let mut reduced = vec![false; shape.len()];
        for &a in axes {
            if a >= shape.len() || reduced[a] {
                return Err(shape_err("invalid or duplicate reduction axis"));
            }
            reduced[a] = true;
        }
        let out: Vec<_> = shape
            .iter()
            .zip(&reduced)
            .filter_map(|(&d, &r)| {
                if r {
                    if keepdim {
                        Some(1)
                    } else {
                        None
                    }
                } else {
                    Some(d)
                }
            })
            .collect();
        Layout::checked_numel(&out)?;
        let empty_lane = shape.iter().zip(&reduced).any(|(&d, &r)| r && d == 0);
        Ok(Self {
            shape: out,
            reduced,
            empty_lane,
        })
    }
    fn lane(&self, coord: &[usize], shape: &[usize]) -> usize {
        shape
            .iter()
            .zip(coord)
            .zip(&self.reduced)
            .filter(|(_, r)| !**r)
            .fold(0, |flat, ((&d, &i), _)| flat * d + i)
    }
}
/// Empty axes are identity. Nonselected axes remain in original order.
pub fn reduce_shape(shape: &[usize], axes: &[usize], keepdim: bool) -> Result<Vec<usize>> {
    Ok(ReduceLayout::new(shape, axes, keepdim)?.shape)
}
impl<T: Int> TypedTensor<T> {
    /// Per-lane accumulation in logical row-major order, independent of axes
    /// order in the call. Native per-step overflow policy.
    pub fn reduce_axes(
        &self,
        axes: &[usize],
        keepdim: bool,
        op: Reduction,
        policy: OverflowPolicy,
    ) -> Result<Self> {
        let l = ReduceLayout::new(self.shape(), axes, keepdim)?;
        if axes.is_empty() {
            return Ok(self.clone());
        }
        let size = Layout::checked_numel(&l.shape)?;
        if l.empty_lane && size > 0 && matches!(op, Reduction::Min | Reduction::Max) {
            return Err(arg("empty extrema have no identity"));
        }
        let (initial, bin) = match op {
            Reduction::Sum => (0, Arithmetic::Add),
            Reduction::Product => (1, Arithmetic::Mul),
            Reduction::Min => (T::MAX, Arithmetic::Min),
            Reduction::Max => (T::MIN, Arithmetic::Max),
        };
        let mut out = filled(size, T::truncate(initial))?;
        let mut coord = vec![0; self.rank()];
        for (flat, off) in self.layout.logical_offsets().enumerate() {
            coords(flat, self.shape(), &mut coord);
            let lane = l.lane(&coord, self.shape());
            out[lane] = arithmetic(out[lane], self.storage[off], bin, policy)?;
        }
        Self::from_vec(out, &l.shape)
    }
}
impl TypedTensor<bool> {
    pub fn all_axes(&self, axes: &[usize], keepdim: bool) -> Result<Self> {
        self.reduce_bool_axes(axes, keepdim, true)
    }
    pub fn any_axes(&self, axes: &[usize], keepdim: bool) -> Result<Self> {
        self.reduce_bool_axes(axes, keepdim, false)
    }
    fn reduce_bool_axes(&self, axes: &[usize], keepdim: bool, all: bool) -> Result<Self> {
        let l = ReduceLayout::new(self.shape(), axes, keepdim)?;
        if axes.is_empty() {
            return Ok(self.clone());
        }
        let mut out = filled(Layout::checked_numel(&l.shape)?, all)?;
        let mut coord = vec![0; self.rank()];
        for (flat, off) in self.layout.logical_offsets().enumerate() {
            coords(flat, self.shape(), &mut coord);
            let lane = l.lane(&coord, self.shape());
            out[lane] = if all {
                out[lane] && self.storage[off]
            } else {
                out[lane] || self.storage[off]
            };
        }
        Self::from_vec(out, &l.shape)
    }
}
