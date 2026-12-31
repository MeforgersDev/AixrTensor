use crate::error::reserve;
use crate::{
    eval, BinaryOp, CompiledFormula, DomainPolicy, FormulaError, NodeId, Operation, Result, Type,
    UnaryOp, Value,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JvpResult {
    pub outputs: Vec<Value>,
    /// One tangent per output. Boolean outputs have None.
    pub tangents: Vec<Option<Value>>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VjpResult {
    pub outputs: Vec<Value>,
    /// One accumulated gradient per input. Boolean inputs have None.
    pub input_gradients: Vec<Option<Value>>,
}

fn seeds(
    types: impl Iterator<Item = Type>,
    supplied: &[Option<Value>],
    policy: DomainPolicy,
    name: &str,
) -> Result<Vec<Option<Value>>> {
    let types: Vec<Type> = types.collect();
    if supplied.len() != types.len() {
        return Err(FormulaError::Input {
            index: supplied.len(),
            message: format!("{name} seed count must be {}", types.len()),
        });
    }
    let mut result = reserve(types.len(), "derivative seeds")?;
    for (i, (ty, value)) in types.into_iter().zip(supplied).enumerate() {
        let value = match (ty, *value) {
            (Type::Bool, None) => None,
            (Type::Bool, Some(_)) => {
                return Err(FormulaError::Input {
                    index: i,
                    message: format!("{name} bool seed must be None"),
                })
            }
            (ty, None) => Some(Value::zero(ty)?),
            (ty, Some(v)) => {
                if ty != v.ty() {
                    return Err(FormulaError::Input {
                        index: i,
                        message: format!("{name} seed dtype mismatch"),
                    });
                }
                if policy == DomainPolicy::Checked && !v.finite() {
                    return Err(FormulaError::Input {
                        index: i,
                        message: format!("{name} seed non-finite"),
                    });
                }
                Some(v)
            }
        };
        result.push(value);
    }
    Ok(result)
}

fn num(ty: Type, v: f64) -> Result<Value> {
    Value::number(ty, v)
}
fn add(a: Value, b: Value, p: DomainPolicy, n: usize) -> Result<Value> {
    eval::binary(BinaryOp::Add, a, b, p, n)
}
fn sub(a: Value, b: Value, p: DomainPolicy, n: usize) -> Result<Value> {
    eval::binary(BinaryOp::Sub, a, b, p, n)
}
fn mul(a: Value, b: Value, p: DomainPolicy, n: usize) -> Result<Value> {
    eval::binary(BinaryOp::Mul, a, b, p, n)
}
fn div(a: Value, b: Value, p: DomainPolicy, n: usize) -> Result<Value> {
    eval::binary(BinaryOp::Div, a, b, p, n)
}
fn neg(x: Value, p: DomainPolicy, n: usize) -> Result<Value> {
    eval::unary(UnaryOp::Neg, x, p, n)
}

fn missing(node: usize) -> FormulaError {
    FormulaError::Graph {
        node: Some(node),
        message: "missing derivative for floating instruction".into(),
    }
}
fn get_tangent(values: &[Option<Value>], id: NodeId, node: usize) -> Result<Value> {
    values
        .get(id.0)
        .and_then(|v| *v)
        .ok_or_else(|| missing(node))
}

/// Local Jacobian product for a unary operation. Exact zero incoming seeds
/// contribute zero without evaluating singular inactive derivative terms.
/// At abs/relu zero use zero subgradient; comparison predicates are discrete.
/// Casts use a straight-through derivative, explicitly preserving dtype.
fn unary_term(
    kind: UnaryOp,
    x: Value,
    y: Value,
    seed: Value,
    p: DomainPolicy,
    n: usize,
) -> Result<Value> {
    let ty = x.ty();
    if seed.is_zero() {
        return Value::zero(ty);
    }
    let one = || num(ty, 1.);
    let numeric = x.as_f64().ok_or_else(|| missing(n))?;
    match kind {
        UnaryOp::Neg => neg(seed, p, n),
        UnaryOp::Exp => mul(seed, y, p, n),
        UnaryOp::Log => div(seed, x, p, n),
        UnaryOp::Sqrt => div(mul(seed, num(ty, 0.5)?, p, n)?, y, p, n),
        UnaryOp::Abs => {
            let partial = if numeric.is_nan() {
                f64::NAN
            } else if numeric > 0. {
                1.
            } else if numeric < 0. {
                -1.
            } else {
                0.
            };
            mul(seed, num(ty, partial)?, p, n)
        }
        UnaryOp::Relu => {
            let partial = if numeric.is_nan() {
                f64::NAN
            } else if numeric > 0. {
                1.
            } else {
                0.
            };
            mul(seed, num(ty, partial)?, p, n)
        }
        UnaryOp::Sin => mul(seed, eval::unary(UnaryOp::Cos, x, p, n)?, p, n),
        UnaryOp::Cos => neg(mul(seed, eval::unary(UnaryOp::Sin, x, p, n)?, p, n)?, p, n),
        UnaryOp::Tanh => {
            let square = mul(y, y, p, n)?;
            mul(seed, sub(one()?, square, p, n)?, p, n)
        }
        UnaryOp::Sigmoid => {
            let complement = sub(one()?, y, p, n)?;
            mul(seed, mul(y, complement, p, n)?, p, n)
        }
        UnaryOp::Softplus => mul(seed, eval::unary(UnaryOp::Sigmoid, x, p, n)?, p, n),
        UnaryOp::PowI(power) => {
            if power == 0 {
                return Value::zero(ty);
            }
            if power == 1 {
                return Ok(seed);
            }
            let exponent = power.checked_sub(1).ok_or(FormulaError::Overflow)?;
            let pow = eval::unary(UnaryOp::PowI(exponent), x, p, n)?;
            mul(seed, mul(num(ty, power as f64)?, pow, p, n)?, p, n)
        }
    }
}

fn binary_term(
    kind: BinaryOp,
    primals: (Value, Value, Value),
    seed: Value,
    left: bool,
    p: DomainPolicy,
    n: usize,
) -> Result<Value> {
    let (a, b, y) = primals;
    let ty = a.ty();
    if seed.is_zero() {
        return Value::zero(ty);
    }
    match (kind, left) {
        (BinaryOp::Add, _) | (BinaryOp::Sub, true) => Ok(seed),
        (BinaryOp::Sub, false) => neg(seed, p, n),
        (BinaryOp::Mul, true) => mul(seed, b, p, n),
        (BinaryOp::Mul, false) => mul(seed, a, p, n),
        (BinaryOp::Div, true) => div(seed, b, p, n),
        // y=a/b, dy/db=-y/b; avoid computing b^2.
        (BinaryOp::Div, false) => neg(mul(seed, div(y, b, p, n)?, p, n)?, p, n),
        (BinaryOp::Min, _) | (BinaryOp::Max, _) => {
            let a = a.as_f64().ok_or_else(|| missing(n))?;
            let b = b.as_f64().ok_or_else(|| missing(n))?;
            let partial = if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if a == b {
                0.5
            } else {
                let choose_left = if kind == BinaryOp::Min { a < b } else { a > b };
                if choose_left == left {
                    1.
                } else {
                    0.
                }
            };
            mul(seed, num(ty, partial)?, p, n)
        }
    }
}

fn accumulate(
    slot: &mut Option<Value>,
    contribution: Value,
    policy: DomainPolicy,
    node: usize,
) -> Result<()> {
    // An exact zero seed is inactive; keep existing accumulated signs and
    // avoid needless additions. If no contribution was recorded, the public
    // result will supply typed zero for floating inputs.
    if contribution.is_zero() {
        return Ok(());
    }
    *slot = Some(match slot {
        Some(prev) => add(*prev, contribution, policy, node)?,
        None => contribution,
    });
    Ok(())
}

impl CompiledFormula {
    /// Forward-mode Jacobian-vector product. The supplied direction list must
    /// have the input signature's length. None denotes zero for a float and
    /// is mandatory for booleans. Each tangent uses the value's native dtype.
    pub fn jvp(&self, inputs: &[Value], input_tangents: &[Option<Value>]) -> Result<JvpResult> {
        self.work(1, 3)?;
        let direction = seeds(
            self.inputs.iter().map(|i| i.ty),
            input_tangents,
            self.options.policy,
            "JVP",
        )?;
        let values = self.forward_values(inputs)?;
        let mut tangents = reserve(self.nodes.len(), "forward tangent values")?;
        let policy = self.options.policy;
        for (n, node) in self.nodes.iter().enumerate() {
            if node.ty == Type::Bool {
                tangents.push(None);
                continue;
            }
            let value = match node.op {
                Operation::Input(i) => direction[i].ok_or_else(|| missing(n))?,
                Operation::Constant(_) => Value::zero(node.ty)?,
                Operation::Unary { kind, x } => unary_term(
                    kind,
                    values[x.0],
                    values[n],
                    get_tangent(&tangents, x, n)?,
                    policy,
                    n,
                )?,
                Operation::Binary { kind, a, b } => {
                    let left = binary_term(
                        kind,
                        (values[a.0], values[b.0], values[n]),
                        get_tangent(&tangents, a, n)?,
                        true,
                        policy,
                        n,
                    )?;
                    let right = binary_term(
                        kind,
                        (values[a.0], values[b.0], values[n]),
                        get_tangent(&tangents, b, n)?,
                        false,
                        policy,
                        n,
                    )?;
                    add(left, right, policy, n)?
                }
                Operation::Select {
                    condition,
                    when_true,
                    when_false,
                } => {
                    let select = values[condition.0].as_bool().ok_or_else(|| missing(n))?;
                    get_tangent(&tangents, if select { when_true } else { when_false }, n)?
                }
                Operation::Cast { input, to } => {
                    eval::cast(get_tangent(&tangents, input, n)?, to, policy, n)?
                }
                _ => return Err(missing(n)),
            };
            tangents.push(Some(eval::checked_value(value, policy, n)?));
        }
        Ok(JvpResult {
            outputs: self.outputs.iter().map(|id| values[id.0]).collect(),
            tangents: self.outputs.iter().map(|id| tangents[id.0]).collect(),
        })
    }

    /// Reverse-mode vector-Jacobian product. Duplicate outputs and shared
    /// CSE instructions accumulate contributions. Only the selected branch
    /// of select receives a gradient; the condition is discrete. Unreachable
    /// or zero-seeded floating inputs receive typed zero; bool inputs None.
    pub fn vjp(&self, inputs: &[Value], output_cotangents: &[Option<Value>]) -> Result<VjpResult> {
        self.work(1, 4)?;
        let seeds = seeds(
            self.output_types(),
            output_cotangents,
            self.options.policy,
            "VJP",
        )?;
        let values = self.forward_values(inputs)?;
        let mut cotangents = reserve(self.nodes.len(), "reverse cotangent values")?;
        cotangents.resize(self.nodes.len(), None);
        let mut input_gradients = reserve(self.inputs.len(), "input gradients")?;
        input_gradients.resize(self.inputs.len(), None);
        let policy = self.options.policy;
        for (&id, seed) in self.outputs.iter().zip(seeds) {
            if let Some(seed) = seed {
                accumulate(&mut cotangents[id.0], seed, policy, id.0)?;
            }
        }
        for n in (0..self.nodes.len()).rev() {
            if !self.float_dependencies[n] {
                continue;
            }
            let Some(seed) = cotangents[n] else {
                continue;
            };
            if seed.is_zero() {
                continue;
            }
            let node = self.nodes[n];
            match node.op {
                Operation::Input(i) => accumulate(&mut input_gradients[i], seed, policy, n)?,
                Operation::Constant(_) => {}
                Operation::Unary { kind, x } => {
                    let term = unary_term(kind, values[x.0], values[n], seed, policy, n)?;
                    accumulate(&mut cotangents[x.0], term, policy, n)?;
                }
                Operation::Binary { kind, a, b } => {
                    if self.float_dependencies[a.0] {
                        let left = binary_term(
                            kind,
                            (values[a.0], values[b.0], values[n]),
                            seed,
                            true,
                            policy,
                            n,
                        )?;
                        accumulate(&mut cotangents[a.0], left, policy, n)?;
                    }
                    if self.float_dependencies[b.0] {
                        let right = binary_term(
                            kind,
                            (values[a.0], values[b.0], values[n]),
                            seed,
                            false,
                            policy,
                            n,
                        )?;
                        accumulate(&mut cotangents[b.0], right, policy, n)?;
                    }
                }
                Operation::Select {
                    condition,
                    when_true,
                    when_false,
                } => {
                    let chosen = if values[condition.0].as_bool().ok_or_else(|| missing(n))? {
                        when_true
                    } else {
                        when_false
                    };
                    if self.float_dependencies[chosen.0] {
                        accumulate(&mut cotangents[chosen.0], seed, policy, n)?;
                    }
                }
                Operation::Cast { input, .. } => {
                    let term = eval::cast(seed, self.nodes[input.0].ty, policy, n)?;
                    accumulate(&mut cotangents[input.0], term, policy, n)?;
                }
                // Boolean instructions never have a numerical cotangent.
                _ => return Err(missing(n)),
            }
        }
        for (i, input) in self.inputs.iter().enumerate() {
            if input.ty.is_float() && input_gradients[i].is_none() {
                input_gradients[i] = Some(Value::zero(input.ty)?);
            }
        }
        Ok(VjpResult {
            outputs: self.outputs.iter().map(|id| values[id.0]).collect(),
            input_gradients,
        })
    }
}
