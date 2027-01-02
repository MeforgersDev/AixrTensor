use super::{bad, mismatch, DType, Result, Value};
use crate::Overflow;

fn scalar_axis(value: &Value) -> Result<i64> {
    if !(value.shape().is_empty() || value.shape() == [1]) {
        return Err(bad("expected a scalar or one-element vector"));
    }
    match value {
        Value::I32(t) => Ok(i64::from(t.to_vec()?[0])),
        Value::I64(t) => Ok(t.to_vec()?[0]),
        _ => Err(mismatch()),
    }
}

fn canonical_axis(axis: i64, rank: usize) -> Result<usize> {
    let rank = i64::try_from(rank).map_err(|_| bad("rank overflow"))?;
    let axis = if axis < 0 {
        axis.checked_add(rank).ok_or_else(|| bad("axis overflow"))?
    } else {
        axis
    };
    if axis < 0 || axis >= rank {
        return Err(bad("cumulative sum axis outside rank"));
    }
    Ok(axis as usize)
}

pub(super) fn cumulative_sum(
    input: &Value,
    axis: &Value,
    leading_axes: usize,
    exclusive: bool,
    reverse: bool,
    overflow: Overflow,
) -> Result<Value> {
    let rank = input
        .shape()
        .len()
        .checked_sub(leading_axes)
        .ok_or_else(|| bad("scan leading axes outside rank"))?;
    let axis = canonical_axis(scalar_axis(axis)?, rank)? + leading_axes;
    Ok(match input {
        Value::Float(t) => {
            Value::Float(aixr_core::ops::cumulative_sum(t, axis, exclusive, reverse)?)
        }
        Value::I32(t) => {
            Value::I32(t.cumulative_sum(axis, exclusive, reverse, overflow.native())?)
        }
        Value::I64(t) => {
            Value::I64(t.cumulative_sum(axis, exclusive, reverse, overflow.native())?)
        }
        Value::U8(t) => Value::U8(t.cumulative_sum(axis, exclusive, reverse, overflow.native())?),
        Value::Bool(_) => return Err(mismatch()),
    })
}

pub(super) fn triangular(input: &Value, k: &Value, upper: bool) -> Result<Value> {
    if input.shape().len() < 2 || k.dtype() != DType::I64 || !k.shape().is_empty() {
        return Err(bad(
            "triangular mask requires matrix and scalar I64 diagonal",
        ));
    }
    let k = scalar_axis(k)?;
    Ok(match input {
        Value::Float(t) => Value::Float(aixr_core::ops::triangular(t, k, upper)?),
        Value::I32(t) => Value::I32(t.triangular(k, upper, 0)?),
        Value::I64(t) => Value::I64(t.triangular(k, upper, 0)?),
        Value::U8(t) => Value::U8(t.triangular(k, upper, 0)?),
        Value::Bool(t) => Value::Bool(t.triangular(k, upper, false)?),
    })
}

pub(super) fn one_hot(indices: &Value, values: &Value, depth: usize, axis: usize) -> Result<Value> {
    let idx: Vec<i64> = match indices {
        Value::I32(t) => t.to_vec()?.into_iter().map(i64::from).collect(),
        Value::I64(t) => t.to_vec()?,
        Value::U8(t) => t.to_vec()?.into_iter().map(i64::from).collect(),
        _ => return Err(mismatch()),
    };
    // The static graph admission already bounded both depth and output.
    let s = indices.shape();
    let limit = usize::MAX;
    Ok(match values {
        Value::Float(t) => Value::Float(aixr_core::ops::one_hot(&idx, s, depth, axis, t, limit)?),
        Value::I32(t) => Value::I32(t.one_hot(&idx, s, depth, axis, limit)?),
        Value::I64(t) => Value::I64(t.one_hot(&idx, s, depth, axis, limit)?),
        Value::U8(t) => Value::U8(t.one_hot(&idx, s, depth, axis, limit)?),
        Value::Bool(t) => Value::Bool(t.one_hot(&idx, s, depth, axis, limit)?),
    })
}

pub(super) fn integer_range(
    start: &Value,
    limit: &Value,
    delta: &Value,
    len: usize,
) -> Result<Value> {
    let (a, b, d) = (
        scalar_axis(start)?,
        scalar_axis(limit)?,
        scalar_axis(delta)?,
    );
    let actual = aixr_core::ops::integer_range_len(a, b, d, len)?;
    if actual != len {
        return Err(bad("integer range specialized length mismatch"));
    }
    let values = aixr_core::ops::integer_range(a, b, d, len)?;
    Ok(match start {
        Value::I32(_) => Value::I32(aixr_integer::TypedTensor::from_vec(
            values
                .into_iter()
                .map(|v| i32::try_from(v).map_err(|_| bad("I32 range overflow")))
                .collect::<Result<Vec<_>>>()?,
            &[len],
        )?),
        Value::I64(_) => Value::I64(aixr_integer::TypedTensor::from_vec(values, &[len])?),
        _ => return Err(mismatch()),
    })
}

pub(super) fn float_range(
    start: &Value,
    limit: &Value,
    delta: &Value,
    len: usize,
    bits: [u64; 3],
) -> Result<Value> {
    let (Value::Float(a), Value::Float(b), Value::Float(d)) = (start, limit, delta) else {
        return Err(mismatch());
    };
    let out = match a.dtype() {
        aixr_core::DType::F32 => {
            let actual = [a.to_vec_f32()?[0], b.to_vec_f32()?[0], d.to_vec_f32()?[0]];
            if actual.map(|v| u64::from(v.to_bits())) != bits {
                return Err(bad("float range scalar guard mismatch"));
            }
            let [s, l, d] = actual;
            aixr_core::Tensor::from_f32(aixr_core::ops::f32_range(s, l, d, len)?, &[len])?
        }
        aixr_core::DType::F64 => {
            let actual = [a.to_vec_f64()?[0], b.to_vec_f64()?[0], d.to_vec_f64()?[0]];
            if actual.map(f64::to_bits) != bits {
                return Err(bad("float range scalar guard mismatch"));
            }
            let [s, l, d] = actual;
            aixr_core::Tensor::from_f64(aixr_core::ops::f64_range(s, l, d, len)?, &[len])?
        }
    };
    Ok(Value::Float(out))
}
