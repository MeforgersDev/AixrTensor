//! Checked, F64-only second-order derivatives of pure scalar formulas.
//! Computes the gradient and Hessian-vector product of a fixed weighted
//! sum of outputs, without materializing a dense Hessian.
use aixr_formula_compiler::{
    BinaryOp, CompiledFormula, FormulaError, Operation, Type, UnaryOp, Value,
};
use std::fmt;

mod local;

#[derive(Debug)]
pub enum Error {
    Formula(FormulaError),
    Unsupported {
        node: Option<usize>,
        reason: &'static str,
    },
    Shape(&'static str),
    Limit(&'static str),
    Allocation,
    NonFinite {
        node: usize,
    },
    NonSmooth {
        node: usize,
    },
}
impl From<FormulaError> for Error {
    fn from(value: FormulaError) -> Self {
        Self::Formula(value)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Formula(e) => e.fmt(f),
            Self::Unsupported { node, reason } => {
                write!(f, "second-order unsupported at {node:?}: {reason}")
            }
            Self::Shape(s) => write!(f, "invalid vector shape: {s}"),
            Self::Limit(s) => write!(f, "second-order limit: {s}"),
            Self::Allocation => f.write_str("second-order allocation failed"),
            Self::NonFinite { node } => write!(f, "non-finite second-order arithmetic at {node}"),
            Self::NonSmooth { node } => {
                write!(f, "undefined classical second derivative at {node}")
            }
        }
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

/// Additional limits over the compiler's own primal limits. Work is estimated
/// in node/vector visits, not CPU cycles. Dense output is separately bounded.
#[derive(Debug, Clone, Copy)]
pub struct NumericLimits {
    pub max_nodes: usize,
    pub max_inputs: usize,
    pub max_outputs: usize,
    pub max_work: usize,
    pub max_dense_entries: usize,
}
impl Default for NumericLimits {
    fn default() -> Self {
        Self {
            max_nodes: 100_000,
            max_inputs: 4096,
            max_outputs: 4096,
            max_work: 10_000_000,
            max_dense_entries: 65_536,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DirectionalResult {
    pub outputs: Vec<f64>,
    /// J_F v for every output.
    pub output_tangents: Vec<f64>,
    /// Independent second directional dual, D_v^2 F for each output.
    pub output_curvatures: Vec<f64>,
    /// Gradient of L = sum_i weights[i] * outputs[i].
    pub gradient: Vec<f64>,
    /// Hessian(L) times the supplied constant direction.
    pub hvp: Vec<f64>,
    pub objective: f64,
    pub first_directional: f64,
    pub second_directional: f64,
}
#[derive(Debug, Clone)]
pub struct DenseResult {
    pub outputs: Vec<f64>,
    pub gradient: Vec<f64>,
    /// Row-major n by n matrix. No symmetry is imposed.
    pub hessian: Vec<f64>,
    pub dimension: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct Record {
    value: f64,
    tangent: f64,
    curvature: f64,
    depends: bool,
    // For each operand, partial derivative and its directional derivative.
    edges: [Option<Edge>; 2],
}
#[derive(Debug, Clone, Copy)]
struct Edge {
    id: usize,
    partial: f64,
    d_partial: f64,
}

fn slots<T: Default + Clone>(n: usize) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(n).map_err(|_| Error::Allocation)?;
    result.resize(n, T::default());
    Ok(result)
}
fn checked(x: f64, node: usize) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::NonFinite { node })
    }
}
fn dot(a: &[f64], b: &[f64], node: usize) -> Result<f64> {
    a.iter()
        .zip(b)
        .try_fold(0., |acc, (&x, &y)| checked(acc + x * y, node))
}

/// Only real-valued F64 arithmetic is supported. Comparisons, control-flow
/// select, mixed precision/casts and boolean operations are rejected. Abs,
/// ReLU, min/max are differentiable on strict smooth branches; ties and
/// zero boundaries of input-dependent nodes are conservatively rejected.
/// Nonfinite values or derivatives are errors even for an IEEE formula.
/// We compute mathematical local derivatives, not derivatives of rounding.
pub struct NumericFormula<'a> {
    formula: &'a CompiledFormula,
    limits: NumericLimits,
}
impl<'a> NumericFormula<'a> {
    pub fn new(formula: &'a CompiledFormula, limits: NumericLimits) -> Result<Self> {
        let this = Self { formula, limits };
        let (n, i, o) = this.shape();
        if n > limits.max_nodes || i > limits.max_inputs || o > limits.max_outputs {
            return Err(Error::Limit("graph size"));
        }
        if formula.inputs().iter().any(|x| x.ty != Type::F64) {
            return Err(Error::Unsupported {
                node: None,
                reason: "only real F64 inputs",
            });
        }
        for (i, node) in formula.instructions().iter().enumerate() {
            if node.ty != Type::F64
                || !matches!(
                    node.op,
                    Operation::Input(_)
                        | Operation::Constant(_)
                        | Operation::Unary { .. }
                        | Operation::Binary { .. }
                )
            {
                return Err(Error::Unsupported {
                    node: Some(i),
                    reason: "only F64 arithmetic instructions",
                });
            }
        }
        this.work(1)?;
        Ok(this)
    }
    fn shape(&self) -> (usize, usize, usize) {
        (
            self.formula.instructions().len(),
            self.formula.inputs().len(),
            self.formula.outputs().len(),
        )
    }
    fn work(&self, passes: usize) -> Result<()> {
        let (n, i, o) = self.shape();
        let per_pass = n
            .checked_mul(4)
            .and_then(|x| x.checked_add(i.checked_mul(3)?))
            .and_then(|x| x.checked_add(o.checked_mul(4)?))
            .ok_or(Error::Limit("work overflow"))?;
        if per_pass
            .checked_mul(passes)
            .ok_or(Error::Limit("work overflow"))?
            > self.limits.max_work
        {
            return Err(Error::Limit("estimated work"));
        }
        Ok(())
    }
    fn validate(&self, inputs: &[f64], direction: &[f64], weights: &[f64]) -> Result<()> {
        let (_, i, o) = self.shape();
        if inputs.len() != i || direction.len() != i || weights.len() != o {
            return Err(Error::Shape("inputs, direction or output weights"));
        }
        if inputs
            .iter()
            .chain(direction)
            .chain(weights)
            .any(|x| !x.is_finite())
        {
            return Err(Error::NonFinite { node: 0 });
        }
        Ok(())
    }
    /// Forward directional dual sweep followed by a differentiated reverse
    /// sweep. Work and scratch are O(nodes + inputs + outputs).
    pub fn directional(
        &self,
        inputs: &[f64],
        direction: &[f64],
        weights: &[f64],
    ) -> Result<DirectionalResult> {
        self.work(1)?;
        self.validate(inputs, direction, weights)?;
        let typed: Vec<_> = inputs.iter().copied().map(Value::f64).collect();
        // Reuse the compiled primal validation, declared intervals, and
        // original evaluator work bounds. The independently reconstructed
        // primal below is checked against the exact output bits.
        let primal = self.formula.evaluate(&typed)?;
        let (n, i, o) = self.shape();
        let mut records = slots::<Record>(n)?;
        for (index, node) in self.formula.instructions().iter().enumerate() {
            let r = match node.op {
                Operation::Input(id) => Record {
                    value: inputs[id],
                    tangent: direction[id],
                    depends: true,
                    ..Default::default()
                },
                Operation::Constant(v) => Record {
                    value: v.as_f64().expect("verified F64"),
                    ..Default::default()
                },
                Operation::Unary { kind, x } => unary(index, kind, x.0, records[x.0])?,
                Operation::Binary { kind, a, b } => {
                    binary(index, kind, a.0, b.0, records[a.0], records[b.0])?
                }
                _ => unreachable!("checked in constructor"),
            };
            checked(r.value, index)?;
            checked(r.tangent, index)?;
            checked(r.curvature, index)?;
            records[index] = r;
        }
        let mut adj = slots::<f64>(n)?;
        let mut d_adj = slots::<f64>(n)?;
        let mut outputs = slots::<f64>(o)?;
        let mut tangents = slots::<f64>(o)?;
        let mut curvatures = slots::<f64>(o)?;
        for (k, id) in self.formula.outputs().iter().enumerate() {
            let r = records[id.0];
            if Value::f64(r.value) != primal[k] {
                return Err(Error::Unsupported {
                    node: Some(id.0),
                    reason: "primal mismatch",
                });
            }
            outputs[k] = r.value;
            tangents[k] = r.tangent;
            curvatures[k] = r.curvature;
            adj[id.0] = checked(adj[id.0] + weights[k], id.0)?;
        }
        let mut gradient = slots::<f64>(i)?;
        let mut hvp = slots::<f64>(i)?;
        for index in (0..n).rev() {
            if let Operation::Input(id) = self.formula.instructions()[index].op {
                gradient[id] = checked(gradient[id] + adj[index], index)?;
                hvp[id] = checked(hvp[id] + d_adj[index], index)?;
            }
            // Duplicate operands are separate edges. The differentiated
            // adjoint recurrence is d(bar x) += d(bar z)*p + bar z*d(p).
            for edge in records[index].edges.into_iter().flatten() {
                let k = edge.id;
                adj[k] = checked(adj[k] + adj[index] * edge.partial, index)?;
                d_adj[k] = checked(
                    d_adj[k] + d_adj[index] * edge.partial + adj[index] * edge.d_partial,
                    index,
                )?;
            }
        }
        Ok(DirectionalResult {
            objective: dot(&outputs, weights, n)?,
            first_directional: dot(&tangents, weights, n)?,
            second_directional: dot(&hvp, direction, n)?,
            outputs,
            output_tangents: tangents,
            output_curvatures: curvatures,
            gradient,
            hvp,
        })
    }

    /// Full Hessian assembled from independent basis-direction sweeps.
    pub fn dense(&self, inputs: &[f64], weights: &[f64]) -> Result<DenseResult> {
        let (_, n, _) = self.shape();
        let entries = n
            .checked_mul(n)
            .ok_or(Error::Limit("dense shape overflow"))?;
        if entries > self.limits.max_dense_entries {
            return Err(Error::Limit("dense entries"));
        }
        self.work(n.max(1))?;
        let mut direction = slots::<f64>(n)?;
        let mut hessian = slots::<f64>(entries)?;
        let mut first = None;
        for col in 0..n.max(1) {
            if n > 0 {
                direction[col] = 1.;
            }
            let result = self.directional(inputs, &direction, weights)?;
            if n > 0 {
                for row in 0..n {
                    hessian[row * n + col] = result.hvp[row];
                }
                direction[col] = 0.;
            }
            if first.is_none() {
                first = Some(result);
            }
        }
        let first = first.expect("at least one sweep");
        Ok(DenseResult {
            outputs: first.outputs,
            gradient: first.gradient,
            hessian,
            dimension: n,
        })
    }
}

fn unary(index: usize, kind: UnaryOp, id: usize, x: Record) -> Result<Record> {
    let value = local::unary_primal(kind, x.value);
    if !x.depends {
        return Ok(Record {
            value,
            ..Default::default()
        });
    }
    let (p, dp) = local::unary_derivatives(kind, x.value, value, index)?;
    let edge = Edge {
        id,
        partial: checked(p, index)?,
        d_partial: checked(dp * x.tangent, index)?,
    };
    Ok(Record {
        value,
        tangent: p * x.tangent,
        curvature: p * x.curvature + edge.d_partial * x.tangent,
        depends: true,
        edges: [Some(edge), None],
    })
}
fn binary(
    index: usize,
    kind: BinaryOp,
    a_id: usize,
    b_id: usize,
    a: Record,
    b: Record,
) -> Result<Record> {
    let value = local::binary_primal(kind, a.value, b.value);
    if !a.depends && !b.depends {
        return Ok(Record {
            value,
            ..Default::default()
        });
    }
    let (pa, pb, dpa, dpb) = local::binary_derivatives(kind, a, b, value, index)?;
    let edge = |id, p, dp| -> Result<Edge> {
        Ok(Edge {
            id,
            partial: checked(p, index)?,
            d_partial: checked(dp, index)?,
        })
    };
    let ea = if a.depends {
        Some(edge(a_id, pa, dpa)?)
    } else {
        None
    };
    let eb = if b.depends {
        Some(edge(b_id, pb, dpb)?)
    } else {
        None
    };
    let tangent =
        ea.map_or(0., |e| e.partial * a.tangent) + eb.map_or(0., |e| e.partial * b.tangent);
    Ok(Record {
        value,
        tangent,
        curvature: ea.map_or(0., |e| e.partial * a.curvature + e.d_partial * a.tangent)
            + eb.map_or(0., |e| e.partial * b.curvature + e.d_partial * b.tangent),
        depends: true,
        edges: [ea, eb],
    })
}

pub mod experiments;
