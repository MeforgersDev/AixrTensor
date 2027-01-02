//! Additional eager operations over logical row-major host views.
use super::*;
use std::cmp::Ordering;

/// Exact host-side indices, with the logical shape of the result. The
/// indices never pass through floating-point storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexResult {
    pub indices: Vec<usize>,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct SortResult {
    pub values: Tensor,
    pub indices: IndexResult,
}

struct Lanes {
    width: usize,
    outer: usize,
    inner: usize,
}
impl Lanes {
    fn new(shape: &[usize], axis: usize) -> Result<Self> {
        ensure_axis(shape, axis)?;
        Ok(Self {
            width: shape[axis],
            outer: checked_numel(&shape[..axis])?,
            inner: checked_numel(&shape[axis + 1..])?,
        })
    }
    fn offset(&self, o: usize, i: usize, k: usize) -> usize {
        (o * self.width + k) * self.inner + i
    }
}

fn arg<T: Float>(a: &Tensor, axis: usize, keepdim: bool, largest: bool) -> Result<IndexResult> {
    ensure_axis(a.shape(), axis)?;
    let mut shape = a.shape().to_vec();
    if keepdim {
        shape[axis] = 1;
    } else {
        shape.remove(axis);
    }
    let n = checked_numel(&shape)?;
    if n == 0 {
        return Ok(IndexResult {
            indices: vec![],
            shape,
        });
    }
    let lanes = Lanes::new(a.shape(), axis)?;
    if lanes.width == 0 {
        return Err(Error::InvalidArgument("argmin/argmax empty lane".into()));
    }
    let input = T::read(a)?;
    let mut indices = reserve(n)?;
    for o in 0..lanes.outer {
        for i in 0..lanes.inner {
            let mut best = 0;
            for k in 1..lanes.width {
                let cur = input[lanes.offset(o, i, k)];
                let old = input[lanes.offset(o, i, best)];
                if cur.is_nan() && !old.is_nan()
                    || !cur.is_nan() && !old.is_nan() && if largest { cur > old } else { cur < old }
                {
                    best = k;
                }
            }
            indices.push(best);
        }
    }
    Ok(IndexResult { indices, shape })
}

/// First maximum per lane, with first NaN taking precedence. Equal values
/// (including signed zeros) retain the first index.
pub fn argmax(a: &Tensor, axis: usize, keepdim: bool) -> Result<IndexResult> {
    match a.dtype() {
        DType::F32 => arg::<f32>(a, axis, keepdim, true),
        DType::F64 => arg::<f64>(a, axis, keepdim, true),
    }
}
/// First minimum per lane, with first NaN taking precedence.
pub fn argmin(a: &Tensor, axis: usize, keepdim: bool) -> Result<IndexResult> {
    match a.dtype() {
        DType::F32 => arg::<f32>(a, axis, keepdim, false),
        DType::F64 => arg::<f64>(a, axis, keepdim, false),
    }
}

fn sort_impl<T: Float>(a: &Tensor, axis: usize, k: usize, descending: bool) -> Result<SortResult> {
    ensure_axis(a.shape(), axis)?;
    if k > a.shape()[axis] {
        return Err(Error::Bounds("topk exceeds axis extent".into()));
    }
    let mut shape = a.shape().to_vec();
    shape[axis] = k;
    let n = checked_numel(&shape)?;
    let mut output = initialized(n, T::ZERO)?;
    let mut indices = initialized(n, 0usize)?;
    if n > 0 {
        let lanes = Lanes::new(a.shape(), axis)?;
        let input = T::read(a)?;
        let mut order = reserve(lanes.width)?;
        for o in 0..lanes.outer {
            for i in 0..lanes.inner {
                order.clear();
                order.extend(0..lanes.width);
                order.sort_unstable_by(|&x, &y| {
                    let v = input[lanes.offset(o, i, x)];
                    let w = input[lanes.offset(o, i, y)];
                    let cmp = match (v.is_nan(), w.is_nan()) {
                        (true, true) => Ordering::Equal,
                        (true, false) => Ordering::Greater,
                        (false, true) => Ordering::Less,
                        (false, false) => {
                            let c = v.partial_cmp(&w).unwrap_or(Ordering::Equal);
                            if descending {
                                c.reverse()
                            } else {
                                c
                            }
                        }
                    };
                    cmp.then_with(|| x.cmp(&y))
                });
                for (j, &src) in order[..k].iter().enumerate() {
                    let dest = (o * k + j) * lanes.inner + i;
                    output[dest] = input[lanes.offset(o, i, src)];
                    indices[dest] = src;
                }
            }
        }
    }
    Ok(SortResult {
        values: T::tensor(output, &shape)?,
        indices: IndexResult { indices, shape },
    })
}

/// Sort along one axis, preserving original order of ties and putting NaNs
/// last in both directions. Values preserve native dtype and bits.
pub fn sort(a: &Tensor, axis: usize, descending: bool) -> Result<SortResult> {
    ensure_axis(a.shape(), axis)?;
    topk(a, axis, a.shape()[axis], descending)
}
/// Return sorted top (largest=true) or bottom k elements and exact indices.
pub fn topk(a: &Tensor, axis: usize, k: usize, largest: bool) -> Result<SortResult> {
    match a.dtype() {
        DType::F32 => sort_impl::<f32>(a, axis, k, largest),
        DType::F64 => sort_impl::<f64>(a, axis, k, largest),
    }
}

// Scale each lane before computing Welford moments, preventing overflow in
// mean/delta even for finite values of opposite sign near f64::MAX.
fn moments(
    a: &Tensor,
    axes: &[usize],
    keepdim: bool,
    correction: usize,
    stddev: bool,
) -> Result<Tensor> {
    let mut reduced = vec![false; a.rank()];
    for &axis in axes {
        ensure_axis(a.shape(), axis)?;
        if reduced[axis] {
            return Err(Error::InvalidArgument("duplicate reduction axis".into()));
        }
        reduced[axis] = true;
    }
    let shape: Vec<_> = a
        .shape()
        .iter()
        .zip(&reduced)
        .filter_map(|(&d, &r)| if r { keepdim.then_some(1) } else { Some(d) })
        .collect();
    let n = checked_numel(&shape)?;
    if n == 0 {
        return Tensor::zeros(&shape, a.dtype());
    }
    let logical = row_major_strides(&shape)?;
    let mut strides = Vec::with_capacity(a.rank());
    let mut j = 0;
    for &r in &reduced {
        if r {
            strides.push(0);
            j += usize::from(keepdim);
        } else {
            strides.push(logical[j]);
            j += 1;
        }
    }
    let values = a.to_vec_f64()?;
    let mut scale = initialized(n, 0.0f64)?;
    let mut bad = initialized(n, false)?;
    for (i, &v) in values.iter().enumerate() {
        let dest = strided_offset(i, a.shape(), &strides);
        if !v.is_finite() {
            bad[dest] = true;
        } else {
            scale[dest] = scale[dest].max(v.abs());
        }
    }
    let mut count = initialized(n, 0usize)?;
    let mut mean = initialized(n, 0.0f64)?;
    let mut m2 = initialized(n, 0.0f64)?;
    for (i, &v) in values.iter().enumerate() {
        let dest = strided_offset(i, a.shape(), &strides);
        count[dest] += 1;
        if !bad[dest] && scale[dest] != 0.0 {
            let x = v / scale[dest];
            let delta = x - mean[dest];
            mean[dest] += delta / count[dest] as f64;
            m2[dest] += delta * (x - mean[dest]);
        }
    }
    let mut out = reserve(n)?;
    for i in 0..n {
        let x = if bad[i] || count[i] <= correction {
            f64::NAN
        } else {
            let normalized = (m2[i].max(0.0) / (count[i] - correction) as f64).sqrt();
            let sd = normalized * scale[i];
            if stddev {
                sd
            } else {
                sd * sd
            }
        };
        out.push(x);
    }
    Tensor::from_f64(out, &shape)?.cast(a.dtype())
}
/// Variance over explicit axes; divisor N-correction. If N<=correction or
/// any lane input is nonfinite, return NaN. Empty axes reduce singleton
/// lanes. F32 input uses widened f64 moments and rounds output to F32.
pub fn variance(a: &Tensor, axes: &[usize], keepdim: bool, correction: usize) -> Result<Tensor> {
    moments(a, axes, keepdim, correction, false)
}
/// Standard deviation with the same correction and nonfinite policy.
pub fn stddev(a: &Tensor, axes: &[usize], keepdim: bool, correction: usize) -> Result<Tensor> {
    moments(a, axes, keepdim, correction, true)
}

fn select_impl<T: Float>(
    mask: &[bool],
    ms: &[usize],
    a: &Tensor,
    b: &Tensor,
    shape: &[usize],
) -> Result<Tensor> {
    let n = checked_numel(shape)?;
    let mut out = reserve(n)?;
    if n > 0 {
        let av = T::read(a)?;
        let bv = T::read(b)?;
        let ast = broadcast_strides(a.shape(), shape)?;
        let bst = broadcast_strides(b.shape(), shape)?;
        let mst = broadcast_strides(ms, shape)?;
        for i in 0..n {
            out.push(if mask[strided_offset(i, shape, &mst)] {
                av[strided_offset(i, shape, &ast)]
            } else {
                bv[strided_offset(i, shape, &bst)]
            });
        }
    }
    T::tensor(out, shape)
}
/// Broadcast a host boolean mask and both branches to common shape. Only
/// the selected branch contributes, including for NaN and infinity values.
pub fn where_select(mask: &[bool], mask_shape: &[usize], a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if crate::Layout::checked_numel(mask_shape)? != mask.len() {
        return Err(Error::Shape("mask length mismatch".into()));
    }
    let shape = broadcast_shape(&broadcast_shape(a.shape(), b.shape())?, mask_shape)?;
    match promoted(a, b) {
        DType::F32 => select_impl::<f32>(mask, mask_shape, a, b, &shape),
        DType::F64 => select_impl::<f64>(mask, mask_shape, a, b, &shape),
    }
}

fn update_impl<T: Float>(
    a: &Tensor,
    axis: usize,
    indices: &[usize],
    values: &Tensor,
) -> Result<Tensor> {
    let mut dst = T::read(a)?;
    let src = T::read(values)?;
    if !src.is_empty() {
        let lanes = Lanes::new(a.shape(), axis)?;
        let width = indices.len();
        for o in 0..lanes.outer {
            for (j, &k) in indices.iter().enumerate() {
                let start = (o * width + j) * lanes.inner;
                let dest = lanes.offset(o, 0, k);
                dst[dest..dest + lanes.inner].copy_from_slice(&src[start..start + lanes.inner]);
            }
        }
    }
    T::tensor(dst, a.shape())
}
/// Immutable axis update; source has destination shape with axis replaced
/// by indices.len(). Duplicate destinations use last-write-wins, exact
/// integer indices and equal dtype required. All indices checked first.
pub fn index_update(a: &Tensor, axis: usize, indices: &[usize], values: &Tensor) -> Result<Tensor> {
    ensure_axis(a.shape(), axis)?;
    if indices.iter().any(|&i| i >= a.shape()[axis]) {
        return Err(Error::Bounds("update index exceeds extent".into()));
    }
    let mut shape = a.shape().to_vec();
    shape[axis] = indices.len();
    if shape != values.shape() {
        return Err(Error::Shape("update source shape differs".into()));
    }
    if a.dtype() != values.dtype() {
        return Err(Error::DType("update requires equal dtype".into()));
    }
    match a.dtype() {
        DType::F32 => update_impl::<f32>(a, axis, indices, values),
        DType::F64 => update_impl::<f64>(a, axis, indices, values),
    }
}
/// Immutable contiguous slice update starting at an existing axis index.
pub fn slice_update(a: &Tensor, axis: usize, start: usize, values: &Tensor) -> Result<Tensor> {
    ensure_axis(a.shape(), axis)?;
    ensure_axis(values.shape(), axis)?;
    let end = checked_add(start, values.shape()[axis])?;
    if end > a.shape()[axis] {
        return Err(Error::Bounds("slice update exceeds extent".into()));
    }
    let mut indices = reserve(end - start)?;
    indices.extend(start..end);
    index_update(a, axis, &indices, values)
}

/// Stateless/reproducible SplitMix64 uniforms in [0,1), with 24/53 random
/// mantissa bits for F32/F64. Same shape/dtype/seed produces identical bits.
/// Not cryptographically secure; seed is explicitly supplied by the caller.
pub fn random_uniform(shape: &[usize], dtype: DType, seed: u64) -> Result<Tensor> {
    let n = crate::Layout::checked_numel(shape)?;
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    };
    match dtype {
        DType::F32 => {
            let mut out = reserve(n)?;
            for _ in 0..n {
                out.push((next() >> 40) as f32 * (1.0 / 16777216.0));
            }
            Tensor::from_f32(out, shape)
        }
        DType::F64 => {
            let mut out = reserve(n)?;
            for _ in 0..n {
                out.push((next() >> 11) as f64 * (1.0 / 9007199254740992.0));
            }
            Tensor::from_f64(out, shape)
        }
    }
}
