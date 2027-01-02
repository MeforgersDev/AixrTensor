//! Direct CPU half operations. Inputs are decoded one element at a time.
use super::*;
use aixr_integer::reduce_shape;

fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| Error::Allocation(e.to_string()))?;
    Ok(v)
}
pub(super) fn remap(
    t: &CompactTensor,
    f: impl FnOnce(&TypedTensor<u16>) -> Result<TypedTensor<u16>>,
) -> Result<EagerTensor> {
    // We materialize only raw u16 words, not widened floating data.
    let mut bits = reserve(t.numel())?;
    bits.extend_from_slice(t.bits());
    let base = TypedTensor::from_vec(bits, t.shape())?;
    let v = f(&base)?;
    Ok(CompactTensor::from_bits(t.format(), v.shape(), v.to_vec()?)
        .map_err(precision_error)?
        .into())
}
pub(super) fn cast_compact(t: &CompactTensor, format: FloatFormat) -> Result<EagerTensor> {
    let mut bits = reserve(t.numel())?;
    bits.extend(
        t.bits()
            .iter()
            .map(|&x| format.encode_f64(t.format().decode_f64(x))),
    );
    Ok(CompactTensor::from_bits(format, t.shape(), bits)
        .map_err(precision_error)?
        .into())
}
fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1; rank];
    for i in 0..rank {
        let x = if i < rank - a.len() {
            1
        } else {
            a[i - (rank - a.len())]
        };
        let y = if i < rank - b.len() {
            1
        } else {
            b[i - (rank - b.len())]
        };
        out[i] = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(Error::Shape("compact broadcast mismatch".into()));
        };
    }
    Ok(out)
}
fn broadcast_index(mut flat: usize, out: &[usize], source: &[usize]) -> Result<usize> {
    let skip = out.len() - source.len();
    let mut idx = 0usize;
    let mut stride = 1usize;
    for i in (0..out.len()).rev() {
        let coord = flat % out[i];
        flat /= out[i];
        if i >= skip {
            let d = source[i - skip];
            if d != 1 {
                idx = idx
                    .checked_add(coord.checked_mul(stride).ok_or(Error::Overflow)?)
                    .ok_or(Error::Overflow)?
            }
            stride = stride.checked_mul(d).ok_or(Error::Overflow)?;
        }
    }
    Ok(idx)
}
pub(super) fn binary(a: &CompactTensor, b: &CompactTensor, op: Binary) -> Result<EagerTensor> {
    if a.format() != b.format() {
        return Err(Error::DType(
            "compact formats must match; cast explicitly".into(),
        ));
    }
    let shape = broadcast_shape(a.shape(), b.shape())?;
    let n = Layout::checked_numel(&shape)?;
    let mut bits = reserve(n)?;
    for i in 0..n {
        let x = a
            .get_f32(broadcast_index(i, &shape, a.shape())?)
            .map_err(precision_error)?;
        let y = b
            .get_f32(broadcast_index(i, &shape, b.shape())?)
            .map_err(precision_error)?;
        let z = match op {
            Binary::Add => x + y,
            Binary::Sub => x - y,
            Binary::Mul => x * y,
            Binary::Div => x / y,
            Binary::Min => {
                if x.is_nan() || y.is_nan() {
                    f32::NAN
                } else {
                    x.min(y)
                }
            }
            Binary::Max => {
                if x.is_nan() || y.is_nan() {
                    f32::NAN
                } else {
                    x.max(y)
                }
            }
        };
        bits.push(a.format().encode_f32(z));
    }
    Ok(CompactTensor::from_bits(a.format(), &shape, bits)
        .map_err(precision_error)?
        .into())
}
/// Explicit F32 accumulation for compact input, including an empty-axis cast.
pub(super) fn sum(t: &CompactTensor, axes: &[usize], keepdim: bool) -> Result<EagerTensor> {
    if axes.is_empty() {
        return Ok(t.to_tensor(DType::F32).map_err(precision_error)?.into());
    }
    let shape = reduce_shape(t.shape(), axes, keepdim)?;
    let n = Layout::checked_numel(&shape)?;
    let mut data = reserve(n)?;
    data.resize(n, 0f32);
    let mut reduced = vec![false; t.rank()];
    for &axis in axes {
        reduced[axis] = true
    }
    for i in 0..t.numel() {
        let mut flat = i;
        let mut idx = 0usize;
        let mut stride = 1usize;
        for a in (0..t.rank()).rev() {
            let d = t.shape()[a];
            let coord = flat % d;
            flat /= d;
            if !reduced[a] {
                idx = idx
                    .checked_add(coord.checked_mul(stride).ok_or(Error::Overflow)?)
                    .ok_or(Error::Overflow)?;
                stride = stride.checked_mul(d).ok_or(Error::Overflow)?;
            }
        }
        data[idx] += t.get_f32(i).map_err(precision_error)?;
    }
    Ok(Tensor::from_f32(data, &shape)?.into())
}

pub(super) fn unary(t: &CompactTensor, op: Unary) -> Result<EagerTensor> {
    let mut bits = reserve(t.numel())?;
    for &word in t.bits() {
        let x = t.format().decode_f32(word);
        let z = match op {
            Unary::Neg => -x,
            Unary::Abs => x.abs(),
            Unary::Relu => {
                if x.is_nan() {
                    x
                } else {
                    x.max(0.)
                }
            }
            Unary::Exp => x.exp(),
            Unary::Log => x.ln(),
            Unary::Sqrt => x.sqrt(),
            Unary::Tanh => x.tanh(),
            Unary::Sigmoid => {
                if x >= 0. {
                    1. / (1. + (-x).exp())
                } else {
                    x.exp() / (1. + x.exp())
                }
            }
            Unary::Silu => {
                if x == f32::NEG_INFINITY {
                    0.
                } else {
                    x * (if x >= 0. {
                        1. / (1. + (-x).exp())
                    } else {
                        x.exp() / (1. + x.exp())
                    })
                }
            }
        };
        bits.push(t.format().encode_f32(z))
    }
    Ok(CompactTensor::from_bits(t.format(), t.shape(), bits)
        .map_err(precision_error)?
        .into())
}
/// Directly decode each row's packed lanes. Statistics use F64 accumulation
/// to avoid BF16 magnitude overflow, result is F32.
pub(super) fn normalize(
    t: &CompactTensor,
    trailing_axes: usize,
    epsilon: f32,
    rms: bool,
) -> Result<EagerTensor> {
    let split = t.rank() - trailing_axes;
    let rows = Layout::checked_numel(&t.shape()[..split])?;
    let cols = Layout::checked_numel(&t.shape()[split..])?;
    if cols == 0 {
        return Err(Error::Shape("normalization row must be nonempty".into()));
    }
    let mut values = reserve(t.numel())?;
    for row in 0..rows {
        let base = row * cols;
        let mut mean = 0.;
        let mut m2 = 0.;
        for j in 0..cols {
            let x = t.get_f64(base + j).map_err(precision_error)?;
            if !x.is_finite() {
                return Err(Error::InvalidArgument(
                    "compact norm requires finite lanes".into(),
                ));
            }
            if rms {
                m2 += x * x;
            } else {
                let delta = x - mean;
                mean += delta / (j + 1) as f64;
                m2 += delta * (x - mean);
            }
        }
        let inv = 1. / (m2 / (cols as f64) + f64::from(epsilon)).sqrt();
        for j in 0..cols {
            let x = t.get_f64(base + j).map_err(precision_error)?;
            values.push(((x - mean) * inv) as f32);
        }
    }
    Ok(Tensor::from_f32(values, t.shape())?.into())
}
