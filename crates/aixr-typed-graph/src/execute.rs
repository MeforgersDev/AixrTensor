use crate::{
    bad, Binary, CastMode, Compare, DType, Data, FloatScalar, Graph, IntegerBinary, IntegerReduce,
    Limits, Literal, Op, Result, TensorSet, ValidatedGraph,
};
use aixr_core::{ops, Tensor};
use aixr_integer::{
    Arithmetic, BoolOp, BoolTensor, I32Tensor, I64Tensor, Int, OverflowPolicy, Reduction,
    TypedTensor, U8Tensor,
};
use serde::Serialize;
use std::collections::BTreeMap;
#[derive(Debug, Clone)]
enum Value {
    Float(Tensor),
    I32(I32Tensor),
    I64(I64Tensor),
    U8(U8Tensor),
    Bool(BoolTensor),
}
impl Value {
    fn shape(&self) -> &[usize] {
        match self {
            Self::Float(t) => t.shape(),
            Self::I32(t) => t.shape(),
            Self::I64(t) => t.shape(),
            Self::U8(t) => t.shape(),
            Self::Bool(t) => t.shape(),
        }
    }
    fn dtype(&self) -> DType {
        match self {
            Self::Float(t) => match t.dtype() {
                aixr_core::DType::F32 => DType::F32,
                aixr_core::DType::F64 => DType::F64,
            },
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::U8(_) => DType::U8,
            Self::Bool(_) => DType::Bool,
        }
    }
    fn storage_bytes(&self) -> Result<usize> {
        Ok(match self {
            Self::Float(t) => t.storage_bytes(),
            Self::I32(t) => t.storage_bytes()?,
            Self::I64(t) => t.storage_bytes()?,
            Self::U8(t) => t.storage_bytes()?,
            Self::Bool(t) => t.storage_bytes()?,
        })
    }
    fn shares_storage(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Float(a), Self::Float(b)) => a.shares_storage(b),
            (Self::I32(a), Self::I32(b)) => a.shares_storage(b),
            (Self::I64(a), Self::I64(b)) => a.shares_storage(b),
            (Self::U8(a), Self::U8(b)) => a.shares_storage(b),
            (Self::Bool(a), Self::Bool(b)) => a.shares_storage(b),
            _ => false,
        }
    }
    fn read(shape: &[usize], d: &Data) -> Result<Self> {
        Ok(match d {
            Data::F32(v) => Self::Float(Tensor::from_f32(
                v.iter().map(|x| x.value() as f32).collect(),
                shape,
            )?),
            Data::F64(v) => Self::Float(Tensor::from_f64(
                v.iter().map(|x| x.value()).collect(),
                shape,
            )?),
            Data::I32(v) => Self::I32(I32Tensor::from_vec(v.clone(), shape)?),
            Data::I64(v) => Self::I64(I64Tensor::from_vec(v.clone(), shape)?),
            Data::U8(v) => Self::U8(U8Tensor::from_vec(v.clone(), shape)?),
            Data::Bool(v) => Self::Bool(BoolTensor::from_vec(v.clone(), shape)?),
        })
    }
    fn literal(&self) -> Result<Literal> {
        let data = match self {
            Self::Float(t) => {
                let v = t
                    .to_vec_f64()?
                    .into_iter()
                    .map(FloatScalar::from_value)
                    .collect();
                if t.dtype() == aixr_core::DType::F32 {
                    Data::F32(v)
                } else {
                    Data::F64(v)
                }
            }
            Self::I32(t) => Data::I32(t.to_vec()?),
            Self::I64(t) => Data::I64(t.to_vec()?),
            Self::U8(t) => Data::U8(t.to_vec()?),
            Self::Bool(t) => Data::Bool(t.to_vec()?),
        };
        Ok(Literal {
            shape: self.shape().to_vec(),
            data,
        })
    }
}
fn mismatch() -> crate::GraphError {
    bad("internal native dispatch dtype mismatch")
}
fn floats(a: &Value) -> Result<&Tensor> {
    if let Value::Float(t) = a {
        Ok(t)
    } else {
        Err(mismatch())
    }
}
fn bools(a: &Value) -> Result<&BoolTensor> {
    if let Value::Bool(t) = a {
        Ok(t)
    } else {
        Err(mismatch())
    }
}
fn ids(a: &Value) -> Result<&I64Tensor> {
    if let Value::I64(t) = a {
        Ok(t)
    } else {
        Err(mismatch())
    }
}
fn host_ids(ids: &I64Tensor) -> Result<Vec<usize>> {
    ids.to_vec()?
        .into_iter()
        .map(|x| usize::try_from(x).map_err(|_| bad("negative or unrepresentable index")))
        .collect()
}
fn int_binary(op: IntegerBinary) -> Arithmetic {
    match op {
        IntegerBinary::Add => Arithmetic::Add,
        IntegerBinary::Sub => Arithmetic::Sub,
        IntegerBinary::Mul => Arithmetic::Mul,
        IntegerBinary::Div => Arithmetic::Div,
        IntegerBinary::Rem => Arithmetic::Rem,
        IntegerBinary::Min => Arithmetic::Min,
        IntegerBinary::Max => Arithmetic::Max,
    }
}
fn int_reduce(op: IntegerReduce) -> Reduction {
    match op {
        IntegerReduce::Sum => Reduction::Sum,
        IntegerReduce::Product => Reduction::Product,
        IntegerReduce::Min => Reduction::Min,
        IntegerReduce::Max => Reduction::Max,
    }
}
fn compare(op: Compare) -> aixr_integer::Compare {
    match op {
        Compare::Eq => aixr_integer::Compare::Eq,
        Compare::Ne => aixr_integer::Compare::Ne,
        Compare::Lt => aixr_integer::Compare::Lt,
        Compare::Le => aixr_integer::Compare::Le,
        Compare::Gt => aixr_integer::Compare::Gt,
        Compare::Ge => aixr_integer::Compare::Ge,
    }
}
fn cast_int<T: Int>(a: &TypedTensor<T>, to: DType, mode: CastMode) -> Result<Value> {
    let policy = match mode {
        CastMode::Saturating => OverflowPolicy::Saturating,
        CastMode::Wrapping => OverflowPolicy::Wrapping,
        _ => OverflowPolicy::Checked,
    };
    Ok(match to {
        DType::I32 => Value::I32(a.cast(policy)?),
        DType::I64 => Value::I64(a.cast(policy)?),
        DType::U8 => Value::U8(a.cast(policy)?),
        DType::Bool => Value::Bool(a.truthy()?),
        DType::F32 | DType::F64 => Value::Float(a.to_float_exact(to.float()?)?),
    })
}
fn cast(a: &Value, to: DType, mode: CastMode) -> Result<Value> {
    if a.dtype() == to {
        return Ok(a.clone());
    }
    match a {
        Value::I32(a) => cast_int(a, to, mode),
        Value::I64(a) => cast_int(a, to, mode),
        Value::U8(a) => cast_int(a, to, mode),
        Value::Bool(a) => Ok(match to {
            DType::I32 => Value::I32(a.to_integer()?),
            DType::I64 => Value::I64(a.to_integer()?),
            DType::U8 => Value::U8(a.to_integer()?),
            _ => return Err(mismatch()),
        }),
        Value::Float(a) => Ok(match to {
            DType::F32 | DType::F64 => Value::Float(a.cast(to.float()?)?),
            DType::I32 => Value::I32(I32Tensor::from_float_exact(a)?),
            DType::I64 => Value::I64(I64Tensor::from_float_exact(a)?),
            DType::U8 => Value::U8(U8Tensor::from_float_exact(a)?),
            _ => return Err(mismatch()),
        }),
    }
}
fn float_mask(t: Tensor) -> Result<BoolTensor> {
    // Core comparison emits exact numeric 0/1. Explicit integer conversion
    // and truthiness preserve mask without introducing a mixed-type op.
    Ok(U8Tensor::from_float_exact(&t)?.truthy()?)
}
fn float_compare(a: &Tensor, b: &Tensor, op: Compare) -> Result<BoolTensor> {
    Ok(match op {
        Compare::Eq => float_mask(ops::equal(a, b)?)?,
        Compare::Ne => float_mask(ops::equal(a, b)?)?.not()?,
        Compare::Gt => float_mask(ops::greater(a, b)?)?,
        Compare::Lt => float_mask(ops::greater(b, a)?)?,
        Compare::Ge => {
            float_mask(ops::greater(a, b)?)?.logical(&float_mask(ops::equal(a, b)?)?, BoolOp::Or)?
        }
        Compare::Le => {
            float_mask(ops::greater(b, a)?)?.logical(&float_mask(ops::equal(a, b)?)?, BoolOp::Or)?
        }
    })
}
macro_rules! unary_int {
    ($a:expr,$name:ident,$($arg:expr),*)=>{match $a{
        Value::I32(x)=>Value::I32(x.$name($($arg),*)?),
        Value::I64(x)=>Value::I64(x.$name($($arg),*)?),
        Value::U8(x)=>Value::U8(x.$name($($arg),*)?),
        _=>return Err(mismatch())
    }};
}
macro_rules! binary_int {
    ($a:expr,$b:expr,$name:ident,$($arg:expr),*)=>{match ($a,$b){
        (Value::I32(x),Value::I32(y))=>Value::I32(x.$name(y,$($arg),*)?),
        (Value::I64(x),Value::I64(y))=>Value::I64(x.$name(y,$($arg),*)?),
        (Value::U8(x),Value::U8(y))=>Value::U8(x.$name(y,$($arg),*)?),
        _=>return Err(mismatch())
    }};
}
macro_rules! shape_op {
    ($a:expr,$name:ident,$arg:expr) => {
        match $a {
            Value::Float(x) => Value::Float(x.$name($arg)?),
            Value::I32(x) => Value::I32(x.$name($arg)?),
            Value::I64(x) => Value::I64(x.$name($arg)?),
            Value::U8(x) => Value::U8(x.$name($arg)?),
            Value::Bool(x) => Value::Bool(x.$name($arg)?),
        }
    };
}
fn join(args: &[&Value], axis: usize, stack: bool) -> Result<Value> {
    macro_rules! typed {
        ($variant:ident,$ty:ty) => {{
            let values: Vec<_> = args
                .iter()
                .map(|v| {
                    if let Value::$variant(x) = v {
                        Ok(x)
                    } else {
                        Err(mismatch())
                    }
                })
                .collect::<Result<_>>()?;
            Value::$variant(if stack {
                <$ty>::stack(&values, axis)?
            } else {
                <$ty>::concat(&values, axis)?
            })
        }};
    }
    Ok(match args[0] {
        Value::Float(_) => {
            let values = args.iter().map(|v| floats(v)).collect::<Result<Vec<_>>>()?;
            Value::Float(if stack {
                ops::stack(&values, axis)?
            } else {
                ops::concat(&values, axis)?
            })
        }
        Value::I32(_) => typed!(I32, I32Tensor),
        Value::I64(_) => typed!(I64, I64Tensor),
        Value::U8(_) => typed!(U8, U8Tensor),
        Value::Bool(_) => typed!(Bool, BoolTensor),
    })
}
fn float_gather_plan(x: &Tensor, plan: &aixr_integer::IndexPlan) -> Result<Tensor> {
    let flat = x.contiguous()?.reshape(&[x.numel()])?;
    let selected = ops::index_select(&flat, 0, &plan.flat_indices()?)?;
    Ok(selected.reshape(plan.output_shape())?)
}
fn float_scatter_plan(
    x: &Tensor,
    y: &Tensor,
    plan: &aixr_integer::IndexPlan,
    add: bool,
) -> Result<Tensor> {
    let ix = plan.flat_indices()?;
    if add {
        let xflat = x.contiguous()?.reshape(&[x.numel()])?;
        let yflat = y.contiguous()?.reshape(&[y.numel()])?;
        return Ok(ops::scatter_add(&xflat, 0, &ix, &yflat)?.reshape(x.shape())?);
    }
    Ok(match x.dtype() {
        aixr_core::DType::F32 => {
            let mut out = x.to_vec_f32()?;
            let updates = y.to_vec_f32()?;
            for (i, v) in ix.into_iter().zip(updates) {
                out[i] = v;
            }
            Tensor::from_f32(out, x.shape())?
        }
        aixr_core::DType::F64 => {
            let mut out = x.to_vec_f64()?;
            let updates = y.to_vec_f64()?;
            for (i, v) in ix.into_iter().zip(updates) {
                out[i] = v;
            }
            Tensor::from_f64(out, x.shape())?
        }
    })
}
fn gather_plan(a: &Value, p: &aixr_integer::IndexPlan) -> Result<Value> {
    Ok(match a {
        Value::Float(x) => Value::Float(float_gather_plan(x, p)?),
        Value::I32(x) => Value::I32(p.gather(x)?),
        Value::I64(x) => Value::I64(p.gather(x)?),
        Value::U8(x) => Value::U8(p.gather(x)?),
        Value::Bool(x) => Value::Bool(p.gather(x)?),
    })
}
fn scatter_plan(
    a: &Value,
    b: &Value,
    p: &aixr_integer::IndexPlan,
    overflow: Option<aixr_integer::OverflowPolicy>,
) -> Result<Value> {
    macro_rules! integral {
        ($x:ident,$y:ident,$v:ident) => {
            Value::$v(if let Some(policy) = overflow {
                p.scatter_add($x, $y, policy)?
            } else {
                p.scatter_set($x, $y)?
            })
        };
    }
    Ok(match (a, b) {
        (Value::I32(x), Value::I32(y)) => integral!(x, y, I32),
        (Value::I64(x), Value::I64(y)) => integral!(x, y, I64),
        (Value::U8(x), Value::U8(y)) => integral!(x, y, U8),
        (Value::Bool(x), Value::Bool(y)) if overflow.is_none() => Value::Bool(p.scatter_set(x, y)?),
        (Value::Float(x), Value::Float(y)) if overflow.is_none() => {
            Value::Float(float_scatter_plan(x, y, p, false)?)
        }
        _ => return Err(mismatch()),
    })
}
fn select(cond: &BoolTensor, a: &Value, b: &Value) -> Result<Value> {
    let shape = crate::validate::broadcast(
        &crate::validate::broadcast(cond.shape(), a.shape())?,
        b.shape(),
    )?;
    fn logical_broadcast(input: &[usize], output: &[usize]) -> Result<aixr_core::Layout> {
        let base = aixr_core::Layout::contiguous(input)?;
        let mut strides = vec![0; output.len()];
        let pad = output.len() - input.len();
        for (i, &extent) in input.iter().enumerate() {
            if extent == output[pad + i] {
                strides[pad + i] = base.strides()[i];
            } else if extent != 1 {
                return Err(bad("select broadcast mismatch"));
            }
        }
        Ok(aixr_core::Layout::new(
            output,
            &strides,
            0,
            aixr_core::Layout::checked_numel(input)?,
        )?)
    }
    let c = cond.to_vec()?;
    let cl = logical_broadcast(cond.shape(), &shape)?;
    let al = logical_broadcast(a.shape(), &shape)?;
    let bl = logical_broadcast(b.shape(), &shape)?;
    let count = aixr_core::Layout::checked_numel(&shape)?;
    macro_rules! choose {
        ($l:ident,$r:ident,$read:ident) => {{
            let left = $l.$read()?;
            let right = $r.$read()?;
            let mut out = Vec::new();
            out.try_reserve_exact(count)
                .map_err(|_| bad("select allocation failed"))?;
            for (cidx, (aidx, bidx)) in cl
                .logical_offsets()
                .zip(al.logical_offsets().zip(bl.logical_offsets()))
            {
                out.push(if c[cidx] { left[aidx] } else { right[bidx] });
            }
            out
        }};
    }
    Ok(match (a, b) {
        (Value::Float(x), Value::Float(y)) if x.dtype() == y.dtype() => {
            Value::Float(match x.dtype() {
                aixr_core::DType::F32 => Tensor::from_f32(choose!(x, y, to_vec_f32), &shape)?,
                aixr_core::DType::F64 => Tensor::from_f64(choose!(x, y, to_vec_f64), &shape)?,
            })
        }
        (Value::I32(x), Value::I32(y)) => {
            Value::I32(I32Tensor::from_vec(choose!(x, y, to_vec), &shape)?)
        }
        (Value::I64(x), Value::I64(y)) => {
            Value::I64(I64Tensor::from_vec(choose!(x, y, to_vec), &shape)?)
        }
        (Value::U8(x), Value::U8(y)) => {
            Value::U8(U8Tensor::from_vec(choose!(x, y, to_vec), &shape)?)
        }
        (Value::Bool(x), Value::Bool(y)) => {
            Value::Bool(BoolTensor::from_vec(choose!(x, y, to_vec), &shape)?)
        }
        _ => return Err(mismatch()),
    })
}
mod scans;

fn dispatch(op: &Op, args: &[&Value]) -> Result<Value> {
    use Op::*;
    let a = args[0];
    Ok(match *op {
        CumulativeSum {
            leading_axes,
            exclusive,
            reverse,
            overflow,
        } => scans::cumulative_sum(a, args[1], leading_axes, exclusive, reverse, overflow)?,
        Triangular { upper } => scans::triangular(a, args[1], upper)?,
        OneHot { depth, axis } => scans::one_hot(a, args[1], depth, axis)?,
        IntegerRange { len } => scans::integer_range(a, args[1], args[2], len)?,
        FloatRange { len, bits } => scans::float_range(a, args[1], args[2], len, bits)?,
        FloatBinary { op } => {
            let (a, b) = (floats(a)?, floats(args[1])?);
            Value::Float(match op {
                Binary::Add => ops::add(a, b),
                Binary::Sub => ops::sub(a, b),
                Binary::Mul => ops::mul(a, b),
                Binary::Div => ops::div(a, b),
                Binary::Min => ops::minimum(a, b),
                Binary::Max => ops::maximum(a, b),
            }?)
        }
        FloatUnary { op } => {
            let a = floats(a)?;
            Value::Float(match op {
                crate::FloatUnary::Neg => ops::neg(a),
                crate::FloatUnary::Abs => ops::abs(a),
                crate::FloatUnary::Relu => ops::relu(a),
                crate::FloatUnary::Exp => ops::exp(a),
                crate::FloatUnary::Log => ops::log(a),
                crate::FloatUnary::Sqrt => ops::sqrt(a),
                crate::FloatUnary::Sin => ops::sin(a),
                crate::FloatUnary::Cos => ops::cos(a),
                crate::FloatUnary::Tanh => ops::tanh(a),
                crate::FloatUnary::Sigmoid => ops::sigmoid(a),
                crate::FloatUnary::Softplus => ops::softplus(a),
            }?)
        }
        FloatPowI { exponent } => Value::Float(ops::powi(floats(a)?, exponent)?),
        FloatUnaryChain { ref steps } => {
            use crate::{FloatUnary as U, FloatUnaryStep as S};
            use ops::UnaryChainStep as N;
            let native = steps
                .iter()
                .map(|step| match step {
                    S::PowI { exponent } => N::PowI(*exponent),
                    S::Unary { op } => match op {
                        U::Neg => N::Neg,
                        U::Abs => N::Abs,
                        U::Exp => N::Exp,
                        U::Log => N::Log,
                        U::Sqrt => N::Sqrt,
                        U::Relu => N::Relu,
                        U::Sigmoid => N::Sigmoid,
                        U::Tanh => N::Tanh,
                        U::Sin => N::Sin,
                        U::Cos => N::Cos,
                        U::Softplus => N::Softplus,
                    },
                })
                .collect::<Vec<_>>();
            Value::Float(ops::unary_chain(floats(a)?, &native)?)
        }
        FloatAssertFinite => {
            let x = floats(a)?;
            let invalid = x.first_non_finite();
            if let Some(lane) = invalid {
                return Err(bad(format!(
                    "checked native finite guard failed at lane {lane}"
                )));
            }
            a.clone()
        }
        Select => select(bools(a)?, args[1], args[2])?,
        QuantizeLinearU8 { axis } => {
            let (Value::U8(z), Value::Float(s)) = (args[2], args[1]) else {
                return Err(mismatch());
            };
            Value::U8(crate::linear_quant::quantize(floats(a)?, s, z, axis)?)
        }
        DequantizeLinearU8 { axis } => {
            let (Value::U8(q), Value::Float(s), Value::U8(z)) = (a, args[1], args[2]) else {
                return Err(mismatch());
            };
            Value::Float(crate::linear_quant::dequantize(q, s, z, axis)?)
        }
        FloatReduce { op, axis } => {
            let a = floats(a)?;
            let axes: Vec<_> = if let Some(i) = axis {
                vec![i]
            } else {
                (0..a.rank()).collect()
            };
            Value::Float(match op {
                crate::FloatReduce::Sum => ops::sum(a, &axes, false),
                crate::FloatReduce::Mean => ops::mean(a, &axes, false),
                crate::FloatReduce::Min => ops::min(a, &axes, false),
                crate::FloatReduce::Max => ops::max(a, &axes, false),
            }?)
        }
        FloatMatmul => Value::Float(ops::matmul(floats(a)?, floats(args[1])?)?),
        IntegerMatmul { overflow } => binary_int!(a, args[1], matmul, overflow.native()),
        FloatReduceAxes {
            op,
            ref axes,
            keepdim,
        } => {
            let a = floats(a)?;
            Value::Float(match op {
                crate::FloatReduce::Sum => ops::sum(a, axes, keepdim),
                crate::FloatReduce::Mean => ops::mean(a, axes, keepdim),
                crate::FloatReduce::Min => ops::min(a, axes, keepdim),
                crate::FloatReduce::Max => ops::max(a, axes, keepdim),
            }?)
        }
        IntegerReduceAxes {
            op,
            ref axes,
            keepdim,
            overflow,
        } => unary_int!(
            a,
            reduce_axes,
            axes,
            keepdim,
            int_reduce(op),
            overflow.native()
        ),
        BoolReduceAxes {
            op,
            ref axes,
            keepdim,
        } => Value::Bool(match op {
            crate::BoolReduce::All => bools(a)?.all_axes(axes, keepdim)?,
            crate::BoolReduce::Any => bools(a)?.any_axes(axes, keepdim)?,
        }),
        Concat { axis } => join(args, axis, false)?,
        Stack { axis } => join(args, axis, true)?,
        Slice {
            axis,
            start,
            end,
            step,
        } => match a {
            Value::Float(x) => Value::Float(x.slice(axis, start, end, step)?),
            Value::I32(x) => Value::I32(x.slice(axis, start, end, step)?),
            Value::I64(x) => Value::I64(x.slice(axis, start, end, step)?),
            Value::U8(x) => Value::U8(x.slice(axis, start, end, step)?),
            Value::Bool(x) => Value::Bool(x.slice(axis, start, end, step)?),
        },
        IntegerBinary { op, overflow } => {
            binary_int!(a, args[1], arithmetic, int_binary(op), overflow.native())
        }
        IntegerUnary { op, overflow } => match op {
            crate::IntegerUnary::Neg => unary_int!(a, negate, overflow.native()),
            crate::IntegerUnary::Abs => unary_int!(a, abs, overflow.native()),
        },
        IntegerReduce { op, axis, overflow } => {
            unary_int!(a, reduce, axis, int_reduce(op), overflow.native())
        }
        Compare { op } => Value::Bool(match (a, args[1]) {
            (Value::Float(x), Value::Float(y)) => float_compare(x, y, op)?,
            (Value::I32(x), Value::I32(y)) => x.compare(y, compare(op))?,
            (Value::I64(x), Value::I64(y)) => x.compare(y, compare(op))?,
            (Value::U8(x), Value::U8(y)) => x.compare(y, compare(op))?,
            (Value::Bool(x), Value::Bool(y)) => match op {
                crate::Compare::Eq => x.logical(y, BoolOp::Xor)?.not()?,
                crate::Compare::Ne => x.logical(y, BoolOp::Xor)?,
                _ => return Err(mismatch()),
            },
            _ => return Err(mismatch()),
        }),
        Logical { op } => Value::Bool(bools(a)?.logical(
            bools(args[1])?,
            match op {
                crate::Logical::And => BoolOp::And,
                crate::Logical::Or => BoolOp::Or,
                crate::Logical::Xor => BoolOp::Xor,
            },
        )?),
        Not => Value::Bool(bools(a)?.not()?),
        BoolReduce { op, axis } => Value::Bool(match op {
            crate::BoolReduce::All => bools(a)?.all(axis)?,
            crate::BoolReduce::Any => bools(a)?.any(axis)?,
        }),
        Cast { to, mode } => cast(a, to, mode)?,
        IndexSelect { axis } | GatherAxis { axis } => {
            let plan = aixr_integer::axis_index_plan(a.shape(), axis, ids(args[1])?)?;
            gather_plan(a, &plan)?
        }
        GatherNd { batch_dims } => {
            let plan = aixr_integer::nd_index_plan(a.shape(), ids(args[1])?, batch_dims)?;
            gather_plan(a, &plan)?
        }
        IntegerScatterNdAdd {
            batch_dims,
            overflow,
        } => {
            let plan = aixr_integer::nd_index_plan(a.shape(), ids(args[1])?, batch_dims)?;
            scatter_plan(a, args[2], &plan, Some(overflow.native()))?
        }
        FloatScatterNdAdd { batch_dims } => {
            let plan = aixr_integer::nd_index_plan(a.shape(), ids(args[1])?, batch_dims)?;
            Value::Float(float_scatter_plan(
                floats(a)?,
                floats(args[2])?,
                &plan,
                true,
            )?)
        }
        ScatterNdSet { batch_dims } => {
            let plan = aixr_integer::nd_index_plan(a.shape(), ids(args[1])?, batch_dims)?;
            scatter_plan(a, args[2], &plan, None)?
        }
        Gather { axis } => {
            let ix = ids(args[1])?;
            match a {
                Value::Float(x) => Value::Float(ops::gather(x, axis, &host_ids(ix)?, ix.shape())?),
                Value::Bool(x) => Value::Bool(x.gather(axis, ix)?),
                _ => unary_int!(a, gather, axis, ix),
            }
        }
        IntegerScatterAdd { axis, overflow } => {
            let ix = ids(args[1])?;
            match (a, args[2]) {
                (Value::I32(x), Value::I32(y)) => {
                    Value::I32(x.scatter_add(axis, ix, y, overflow.native())?)
                }
                (Value::I64(x), Value::I64(y)) => {
                    Value::I64(x.scatter_add(axis, ix, y, overflow.native())?)
                }
                (Value::U8(x), Value::U8(y)) => {
                    Value::U8(x.scatter_add(axis, ix, y, overflow.native())?)
                }
                _ => return Err(mismatch()),
            }
        }
        FloatScatterAdd { axis } => Value::Float(ops::scatter_add(
            floats(a)?,
            axis,
            &host_ids(ids(args[1])?)?,
            floats(args[2])?,
        )?),
        ScatterSet { axis } => {
            let ix = ids(args[1])?;
            match (a, args[2]) {
                (Value::I32(x), Value::I32(y)) => Value::I32(x.scatter(axis, ix, y)?),
                (Value::I64(x), Value::I64(y)) => Value::I64(x.scatter(axis, ix, y)?),
                (Value::U8(x), Value::U8(y)) => Value::U8(x.scatter(axis, ix, y)?),
                (Value::Bool(x), Value::Bool(y)) => Value::Bool(x.scatter(axis, ix, y)?),
                _ => return Err(mismatch()),
            }
        }
        Reshape { ref shape } => match a {
            Value::Float(x) => Value::Float(x.contiguous()?.reshape(shape)?),
            _ => shape_op!(a, reshape, shape),
        },
        Permute { ref axes } => shape_op!(a, permute, axes),
        Broadcast { ref shape } => shape_op!(a, broadcast_to, shape),
    })
}
#[derive(Debug, Serialize)]
pub struct ExecutionReport {
    pub device: &'static str,
    pub fallback_used: bool,
    pub executed_nodes: usize,
    pub validated_logical_bytes: usize,
    /// Shape-derived preflight work, not measured runtime FLOPs.
    pub validated_scalar_work: u64,
    pub outputs: TensorSet,
}
/// Events emitted by the real native dispatcher. They count operations,
/// not scalar FLOPs: a kernel that fails after visiting some of its lanes
/// is attempted but not completed. A guard is an ordinary native node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeEvent {
    Started {
        node: String,
    },
    Completed {
        node: String,
        /// Observed payload backing; excludes temporary/internal allocator
        /// work, capacity, metadata and RSS. Aliased views charge zero.
        new_result_backing: bool,
        new_result_storage_bytes: usize,
    },
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ExecutionProgress {
    pub events: Vec<NodeEvent>,
    pub attempted_nodes: usize,
    pub completed_nodes: usize,
}

/// Unlike a successful report, a failed attempt never contains outputs.
/// Input validation, dispatch, guard and output failures retain the exact
/// operation-level progress observed at the native executor boundary.
#[derive(Debug)]
pub struct ObservedExecution {
    pub result: Result<ExecutionReport>,
    pub progress: ExecutionProgress,
}

pub fn execute_observed(g: &ValidatedGraph, external: &TensorSet) -> ObservedExecution {
    let mut progress = ExecutionProgress::default();
    let result = validate_external(g, external, None).and_then(|()| {
        let events = g
            .order
            .len()
            .checked_mul(2)
            .ok_or_else(|| bad("event count overflow"))?;
        progress
            .events
            .try_reserve_exact(events)
            .map_err(|_| bad("execution event allocation failed"))?;
        execute_checked_observed(g, external, None, &mut |event| {
            match event {
                NodeEvent::Started { .. } => progress.attempted_nodes += 1,
                NodeEvent::Completed { .. } => progress.completed_nodes += 1,
            }
            progress.events.push(event);
        })
    });
    ObservedExecution { result, progress }
}
pub fn execute(g: &Graph, external: &TensorSet, l: &Limits) -> Result<ExecutionReport> {
    execute_validated(&crate::validate(g, l)?, external)
}
pub fn execute_validated(g: &ValidatedGraph, external: &TensorSet) -> Result<ExecutionReport> {
    validate_external(g, external, None)?;
    execute_checked(g, external, None)
}
fn checkpoint(cancel: Option<&aixr_cpu_executor::CancellationToken>) -> Result<()> {
    if cancel.is_some_and(|c| c.is_cancelled()) {
        Err(bad("execution cancelled"))
    } else {
        Ok(())
    }
}
/// External validation is separate so a session can reject invalid ownership
/// before admission. Constants were validated in the immutable graph snapshot.
pub(crate) fn validate_external(
    g: &ValidatedGraph,
    external: &TensorSet,
    cancel: Option<&aixr_cpu_executor::CancellationToken>,
) -> Result<()> {
    checkpoint(cancel)?;
    for id in external.keys() {
        checkpoint(cancel)?;
        if !g
            .graph
            .inputs
            .iter()
            .any(|i| i.id == *id && i.constant.is_none())
        {
            return Err(bad(format!("unexpected input {id} or constant override")));
        }
    }
    for inp in &g.graph.inputs {
        checkpoint(cancel)?;
        if inp.constant.is_some() {
            continue;
        }
        let x = external
            .get(&inp.id)
            .ok_or_else(|| bad(format!("missing external input {}", inp.id)))?;
        let meta = &g.values[&inp.id];
        if x.shape != meta.shape {
            return Err(bad("external input shape differs"));
        }
        crate::validate::data_valid(&x.data, meta)?;
    }
    checkpoint(cancel)
}
/// Call only with externally validated immutable inputs. Native operations
/// are not interruptible internally; checkpoints guard node and output boundaries.
pub(crate) fn execute_checked(
    g: &ValidatedGraph,
    external: &TensorSet,
    cancel: Option<&aixr_cpu_executor::CancellationToken>,
) -> Result<ExecutionReport> {
    execute_checked_impl(g, external, cancel, None)
}
fn execute_checked_observed(
    g: &ValidatedGraph,
    external: &TensorSet,
    cancel: Option<&aixr_cpu_executor::CancellationToken>,
    observe: &mut dyn FnMut(NodeEvent),
) -> Result<ExecutionReport> {
    execute_checked_impl(g, external, cancel, Some(observe))
}
fn execute_checked_impl(
    g: &ValidatedGraph,
    external: &TensorSet,
    cancel: Option<&aixr_cpu_executor::CancellationToken>,
    observe: Option<&mut dyn FnMut(NodeEvent)>,
) -> Result<ExecutionReport> {
    checkpoint(cancel)?;
    let mut values = BTreeMap::new();
    for inp in &g.graph.inputs {
        checkpoint(cancel)?;
        let meta = &g.values[&inp.id];
        let data = if let Some(d) = &inp.constant {
            d
        } else {
            &external
                .get(&inp.id)
                .ok_or_else(|| bad("missing validated input"))?
                .data
        };
        values.insert(inp.id.clone(), Value::read(&meta.shape, data)?);
    }
    run_nodes(g, &mut values, cancel, observe)?;
    let mut outputs = TensorSet::new();
    for id in &g.graph.outputs {
        checkpoint(cancel)?;
        outputs.insert(id.clone(), values[id].literal()?);
    }
    checkpoint(cancel)?;
    Ok(ExecutionReport {
        device: "cpu:typed_native",
        fallback_used: false,
        executed_nodes: g.order.len(),
        validated_logical_bytes: g.total_logical_bytes(),
        validated_scalar_work: g.estimated_scalar_work(),
        outputs,
    })
}

fn run_nodes(
    g: &ValidatedGraph,
    values: &mut BTreeMap<String, Value>,
    cancel: Option<&aixr_cpu_executor::CancellationToken>,
    mut observe: Option<&mut dyn FnMut(NodeEvent)>,
) -> Result<()> {
    for &i in &g.order {
        checkpoint(cancel)?;
        let n = &g.graph.nodes[i];
        let args: Vec<_> = n.inputs.iter().map(|id| &values[id]).collect();
        if let Some(f) = observe.as_deref_mut() {
            f(NodeEvent::Started { node: n.id.clone() });
        }
        let out = dispatch(&n.op, &args).map_err(|e| bad(format!("node {}: {e}", n.id)))?;
        checkpoint(cancel)?;
        let v = &g.values[&n.id];
        if out.dtype() != v.dtype || out.shape() != v.shape {
            return Err(bad(
                "native dispatch result differs from validated metadata",
            ));
        }
        if let Some(f) = observe.as_deref_mut() {
            let new_result_backing = !args.iter().any(|a| out.shares_storage(a));
            let new_result_storage_bytes = if new_result_backing {
                out.storage_bytes()?
            } else {
                0
            };
            f(NodeEvent::Completed {
                node: n.id.clone(),
                new_result_backing,
                new_result_storage_bytes,
            });
        }
        values.insert(n.id.clone(), out);
    }
    Ok(())
}

/// Exact binary I/O for the same checked native CPU graph dispatcher.
/// JSON graph constants retain their canonical special token convention;
/// external binary feeds and outputs preserve all stored bits (including NaN
/// payloads on identity/view/copy paths). No arithmetic payload promise.
pub fn execute_binary(
    graph: &Graph,
    external: &crate::BinaryTensorSet,
    limits: &Limits,
) -> Result<crate::BinaryTensorSet> {
    let g = crate::validate(graph, limits)?;
    execute_binary_validated(&g, external, limits)
}

pub fn execute_binary_validated(
    g: &ValidatedGraph,
    external: &crate::BinaryTensorSet,
    limits: &Limits,
) -> Result<crate::BinaryTensorSet> {
    let mut values = BTreeMap::new();
    if external.len()
        != g.graph
            .inputs
            .iter()
            .filter(|i| i.constant.is_none())
            .count()
    {
        return Err(bad("unexpected/missing binary external input"));
    }
    for inp in &g.graph.inputs {
        let meta = &g.values[&inp.id];
        let value = if let Some(data) = &inp.constant {
            if external.contains_key(&inp.id) {
                return Err(bad("binary external constant override"));
            }
            Value::read(&meta.shape, data)?
        } else {
            let v = external
                .get(&inp.id)
                .ok_or_else(|| bad("missing binary input"))?;
            crate::binary::check_literal(v, limits)?;
            if v.shape != meta.shape || v.dtype != meta.dtype {
                return Err(bad("binary input shape/dtype mismatch"));
            }
            read_binary(v)?
        };
        values.insert(inp.id.clone(), value);
    }
    run_nodes(g, &mut values, None, None)?;
    g.graph
        .outputs
        .iter()
        .map(|id| Ok((id.clone(), write_binary(&values[id])?)))
        .collect()
}
fn read_binary(x: &crate::BinaryLiteral) -> Result<Value> {
    let b = &x.bytes;
    let s = &x.shape;
    Ok(match x.dtype {
        DType::F32 => Value::Float(Tensor::from_f32(
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_bits(u32::from_le_bytes(*v)))
                .collect(),
            s,
        )?),
        DType::F64 => Value::Float(Tensor::from_f64(
            b.as_chunks::<8>()
                .0
                .iter()
                .map(|v| f64::from_bits(u64::from_le_bytes(*v)))
                .collect(),
            s,
        )?),
        DType::I32 => Value::I32(I32Tensor::from_vec(
            b.as_chunks::<4>()
                .0
                .iter()
                .map(|v| i32::from_le_bytes(*v))
                .collect(),
            s,
        )?),
        DType::I64 => Value::I64(I64Tensor::from_vec(
            b.as_chunks::<8>()
                .0
                .iter()
                .map(|v| i64::from_le_bytes(*v))
                .collect(),
            s,
        )?),
        DType::U8 => Value::U8(U8Tensor::from_vec(b.clone(), s)?),
        DType::Bool => Value::Bool(BoolTensor::from_vec(
            b.iter().map(|&v| v != 0).collect(),
            s,
        )?),
    })
}
fn write_binary(x: &Value) -> Result<crate::BinaryLiteral> {
    let bytes = match x {
        Value::Float(t) if t.dtype() == aixr_core::DType::F32 => t
            .to_vec_f32()?
            .into_iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect(),
        Value::Float(t) => t
            .to_vec_f64()?
            .into_iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect(),
        Value::I32(t) => t.to_vec()?.into_iter().flat_map(i32::to_le_bytes).collect(),
        Value::I64(t) => t.to_vec()?.into_iter().flat_map(i64::to_le_bytes).collect(),
        Value::U8(t) => t.to_vec()?,
        Value::Bool(t) => t.to_vec()?.into_iter().map(u8::from).collect(),
    };
    Ok(crate::BinaryLiteral {
        shape: x.shape().to_vec(),
        dtype: x.dtype(),
        bytes,
    })
}

pub mod functional;
