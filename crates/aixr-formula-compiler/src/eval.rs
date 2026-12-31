use crate::error::reserve;
use crate::{
    BinaryOp, BoolBinaryOp, CompareOp, DomainPolicy, FormulaError, InputSpec, Node, NodeId,
    Operation, Result, UnaryOp, Value,
};

fn type_error(node: usize, message: &str) -> FormulaError {
    FormulaError::Type {
        node: Some(node),
        message: message.into(),
    }
}
pub(crate) fn domain(node: usize, message: &str) -> FormulaError {
    FormulaError::Domain {
        node,
        message: message.into(),
    }
}
pub(crate) fn checked_value(value: Value, policy: DomainPolicy, node: usize) -> Result<Value> {
    if policy == DomainPolicy::Checked && !value.finite() {
        Err(domain(node, "non-finite arithmetic result"))
    } else {
        Ok(value)
    }
}

pub(crate) fn validate_inputs(
    signature: &[InputSpec],
    inputs: &[Value],
    policy: DomainPolicy,
) -> Result<()> {
    if inputs.len() != signature.len() {
        return Err(FormulaError::Input {
            index: inputs.len(),
            message: format!("expected {} input values", signature.len()),
        });
    }
    for (i, (spec, value)) in signature.iter().zip(inputs).enumerate() {
        if value.ty() != spec.ty {
            return Err(FormulaError::Input {
                index: i,
                message: format!("expected {}, got {}", spec.ty, value.ty()),
            });
        }
        if policy == DomainPolicy::Checked && !value.finite() {
            return Err(FormulaError::Input {
                index: i,
                message: "non-finite value in checked mode".into(),
            });
        }
        if let Some(range) = spec.interval {
            if !value.as_f64().is_some_and(|x| range.contains(x)) {
                return Err(FormulaError::Input {
                    index: i,
                    message: format!(
                        "value outside declared [{},{}] interval",
                        range.lo, range.hi
                    ),
                });
            }
        }
    }
    Ok(())
}

macro_rules! native_unary {
    ($x:expr,$kind:expr,$t:ty) => {{
        let x: $t = $x;
        match $kind {
            UnaryOp::Neg => -x,
            UnaryOp::Abs => x.abs(),
            UnaryOp::Relu => {
                if x.is_nan() {
                    <$t>::NAN
                } else if x > 0. {
                    x
                } else {
                    0.
                }
            }
            UnaryOp::Exp => x.exp(),
            UnaryOp::Log => x.ln(),
            UnaryOp::Sqrt => x.sqrt(),
            UnaryOp::Sin => x.sin(),
            UnaryOp::Cos => x.cos(),
            UnaryOp::Tanh => x.tanh(),
            UnaryOp::Sigmoid => {
                if x >= 0. {
                    1. / (1. + (-x).exp())
                } else {
                    let e = x.exp();
                    e / (1. + e)
                }
            }
            UnaryOp::Softplus => {
                if x.is_nan() {
                    <$t>::NAN
                } else {
                    x.max(0.) + (-x.abs()).exp().ln_1p()
                }
            }
            UnaryOp::PowI(n) => x.powi(n),
        }
    }};
}
macro_rules! native_binary {
    ($a:expr,$b:expr,$kind:expr,$t:ty) => {{
        let a: $t = $a;
        let b: $t = $b;
        match $kind {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            BinaryOp::Div => a / b,
            BinaryOp::Min => {
                if a.is_nan() || b.is_nan() {
                    <$t>::NAN
                } else if a == 0. && b == 0. {
                    if a.is_sign_negative() || b.is_sign_negative() {
                        -0.
                    } else {
                        0.
                    }
                } else if a < b {
                    a
                } else {
                    b
                }
            }
            BinaryOp::Max => {
                if a.is_nan() || b.is_nan() {
                    <$t>::NAN
                } else if a == 0. && b == 0. {
                    if a.is_sign_negative() && b.is_sign_negative() {
                        -0.
                    } else {
                        0.
                    }
                } else if a > b {
                    a
                } else {
                    b
                }
            }
        }
    }};
}
macro_rules! native_compare {
    ($a:expr,$b:expr,$kind:expr) => {{
        match $kind {
            CompareOp::Equal => $a == $b,
            CompareOp::Less => $a < $b,
            CompareOp::LessEqual => $a <= $b,
            CompareOp::Greater => $a > $b,
            CompareOp::GreaterEqual => $a >= $b,
        }
    }};
}

pub(crate) fn unary(kind: UnaryOp, x: Value, policy: DomainPolicy, node: usize) -> Result<Value> {
    let numeric = x
        .as_f64()
        .ok_or_else(|| type_error(node, "expected floating unary input"))?;
    if policy == DomainPolicy::Checked {
        if matches!(kind, UnaryOp::Log) && numeric <= 0. {
            return Err(domain(node, "log requires a positive input"));
        }
        if matches!(kind, UnaryOp::Sqrt) && numeric < 0. {
            return Err(domain(node, "sqrt requires a nonnegative input"));
        }
        if matches!(kind,UnaryOp::PowI(n) if n<0) && numeric == 0. {
            return Err(domain(node, "negative integer power of zero"));
        }
    }
    let result = match x {
        Value::F32Bits(bits) => Value::f32(native_unary!(f32::from_bits(bits), kind, f32)),
        Value::F64Bits(bits) => Value::f64(native_unary!(f64::from_bits(bits), kind, f64)),
        Value::Bool(_) => return Err(type_error(node, "expected floating unary input")),
    };
    checked_value(result, policy, node)
}

pub(crate) fn binary(
    kind: BinaryOp,
    a: Value,
    b: Value,
    policy: DomainPolicy,
    node: usize,
) -> Result<Value> {
    if policy == DomainPolicy::Checked && kind == BinaryOp::Div && b.is_zero() {
        return Err(domain(node, "division by zero"));
    }
    let result = match (a, b) {
        (Value::F32Bits(a), Value::F32Bits(b)) => Value::f32(native_binary!(
            f32::from_bits(a),
            f32::from_bits(b),
            kind,
            f32
        )),
        (Value::F64Bits(a), Value::F64Bits(b)) => Value::f64(native_binary!(
            f64::from_bits(a),
            f64::from_bits(b),
            kind,
            f64
        )),
        _ => {
            return Err(type_error(
                node,
                "binary arithmetic operands must be identical floats",
            ))
        }
    };
    checked_value(result, policy, node)
}

fn compare(kind: CompareOp, a: Value, b: Value, node: usize) -> Result<Value> {
    let v = match (a, b) {
        (Value::F32Bits(a), Value::F32Bits(b)) => {
            native_compare!(f32::from_bits(a), f32::from_bits(b), kind)
        }
        (Value::F64Bits(a), Value::F64Bits(b)) => {
            native_compare!(f64::from_bits(a), f64::from_bits(b), kind)
        }
        (Value::Bool(a), Value::Bool(b)) if kind == CompareOp::Equal => a == b,
        _ => return Err(type_error(node, "invalid comparison types")),
    };
    Ok(Value::boolean(v))
}

pub(crate) fn cast(
    input: Value,
    to: crate::Type,
    policy: DomainPolicy,
    node: usize,
) -> Result<Value> {
    let value = input
        .as_f64()
        .ok_or_else(|| type_error(node, "casting bool is unsupported"))?;
    let result = if input.ty() == to {
        input
    } else {
        Value::number(to, value)?
    };
    checked_value(result, policy, node)
}

pub(crate) fn operation(
    op: Operation,
    inputs: &[Value],
    get: impl Fn(NodeId) -> Result<Value>,
    policy: DomainPolicy,
    node: usize,
) -> Result<Value> {
    let result = match op {
        Operation::Input(i) => *inputs.get(i).ok_or_else(|| FormulaError::Input {
            index: i,
            message: "missing input".into(),
        })?,
        Operation::Constant(x) => x,
        Operation::Unary { kind, x } => unary(kind, get(x)?, policy, node)?,
        Operation::Binary { kind, a, b } => binary(kind, get(a)?, get(b)?, policy, node)?,
        Operation::Compare { kind, a, b } => compare(kind, get(a)?, get(b)?, node)?,
        Operation::BoolBinary { kind, a, b } => {
            let a = get(a)?
                .as_bool()
                .ok_or_else(|| type_error(node, "expected bool"))?;
            let b = get(b)?
                .as_bool()
                .ok_or_else(|| type_error(node, "expected bool"))?;
            Value::boolean(match kind {
                BoolBinaryOp::And => a && b,
                BoolBinaryOp::Or => a || b,
            })
        }
        Operation::Not(x) => Value::boolean(
            !get(x)?
                .as_bool()
                .ok_or_else(|| type_error(node, "expected bool"))?,
        ),
        Operation::Select {
            condition,
            when_true,
            when_false,
        } => {
            if get(condition)?
                .as_bool()
                .ok_or_else(|| type_error(node, "expected bool condition"))?
            {
                get(when_true)?
            } else {
                get(when_false)?
            }
        }
        Operation::Cast { input, to } => cast(get(input)?, to, policy, node)?,
    };
    checked_value(result, policy, node)
}

pub(crate) fn evaluate_nodes(
    nodes: &[Node],
    inputs: &[Value],
    policy: DomainPolicy,
) -> Result<Vec<Value>> {
    let mut values = reserve(nodes.len(), "evaluation values")?;
    for (i, node) in nodes.iter().enumerate() {
        let get = |id: NodeId| {
            values
                .get(id.0)
                .copied()
                .ok_or_else(|| FormulaError::Graph {
                    node: Some(i),
                    message: "missing compiled operand".into(),
                })
        };
        let value = operation(node.op, inputs, get, policy, i)?;
        if value.ty() != node.ty {
            return Err(type_error(i, "compiled instruction produced wrong type"));
        }
        values.push(value);
    }
    Ok(values)
}
