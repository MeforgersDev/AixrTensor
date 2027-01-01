//! Checked runtime specialization of symbolic input shapes to native graph v1.
//! Symbols are bound only by concrete input axes; no ambiguous guessing or
//! speculative execution. The native static validator independently checks
//! the lowered graph, including allocation/work limits, before execution.
use aixr_graph::{
    error::{GraphError as E, Result},
    schema::{Attributes, FloatType, Graph, Input, Limits, Node, Operation, TensorSet},
    validate::{broadcast_shape, matmul_output, shape_elements, valid_id, validate_tensor_data},
};
use serde::{Deserialize, Serialize};
mod guarded;
pub use guarded::{DimExpr, GuardedArtifact, Predicate};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Dim {
    Fixed(usize),
    Symbol(String),
    Expr(DimExpr),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ReshapeDim {
    Fixed(usize),
    Symbol(String),
    Expr(DimExpr),
    CopyAxis(usize),
    Infer,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicInput {
    pub id: String,
    pub shape: Vec<Dim>,
    pub dtype: FloatType,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Constraint {
    Equal {
        left: Dim,
        right: Dim,
    },
    Broadcast {
        left: Dim,
        right: Dim,
        result: Dim,
    },
    Compare {
        left: Dim,
        predicate: Predicate,
        right: Dim,
    },
    Divisible {
        dividend: Dim,
        divisor: Dim,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicNode {
    pub id: String,
    pub op: Operation,
    pub inputs: Vec<String>,
    #[serde(default)]
    pub attrs: Attributes,
    #[serde(default)]
    pub reshape: Option<Vec<ReshapeDim>>,
    #[serde(default)]
    pub expect_shape: Option<Vec<Dim>>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DynamicGraph {
    pub version: u32,
    pub inputs: Vec<DynamicInput>,
    #[serde(default)]
    pub constraints: Vec<Constraint>,
    pub nodes: Vec<DynamicNode>,
    pub outputs: Vec<String>,
}
#[derive(Debug, Clone, Serialize)]
pub struct Binding {
    pub value: usize,
    pub input: String,
    pub axis: usize,
}
#[derive(Debug, Serialize)]
pub struct Specialized {
    pub graph: Graph,
    pub bindings: BTreeMap<String, Binding>,
    pub validation: aixr_graph::ValidatedGraph,
}

fn bad(s: impl Into<String>) -> E {
    E::Validation(s.into())
}
fn limit(s: impl Into<String>) -> E {
    E::Limit(s.into())
}
fn resolve(d: &Dim, b: &BTreeMap<String, Binding>, l: &Limits) -> Result<usize> {
    let n = match d {
        Dim::Fixed(n) => *n,
        Dim::Expr(_) => return Err(bad("unlowered symbolic dimension")),
        Dim::Symbol(s) => {
            b.get(s)
                .ok_or_else(|| bad(format!("unbound symbol {s}")))?
                .value
        }
    };
    if n > l.max_dim {
        return Err(limit("dimension exceeds specialization limit"));
    }
    Ok(n)
}
fn check_id(ids: &mut BTreeSet<String>, id: &str) -> Result<()> {
    if !valid_id(id) || !ids.insert(id.into()) {
        return Err(bad("invalid or duplicate dynamic graph identifier"));
    }
    Ok(())
}
fn checked_total(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| limit("logical elements overflow"))
}
pub fn parse(bytes: &[u8], l: &Limits) -> Result<DynamicGraph> {
    if bytes.len() > l.graph_file_bytes {
        return Err(limit("dynamic graph file bytes"));
    }
    serde_json::from_slice(bytes).map_err(|e| bad(e.to_string()))
}

fn reshape_target(
    spec: &[ReshapeDim],
    source: &[usize],
    bindings: &BTreeMap<String, Binding>,
    l: &Limits,
) -> Result<Vec<usize>> {
    if spec.len() > l.max_rank {
        return Err(limit("reshape rank limit"));
    }
    let input_count = shape_elements(source, l)?;
    let (mut infer, mut result) = (None, Vec::with_capacity(spec.len()));
    for (i, d) in spec.iter().enumerate() {
        let n = match d {
            ReshapeDim::Fixed(n) => *n,
            ReshapeDim::Expr(_) => return Err(bad("unlowered symbolic reshape")),
            ReshapeDim::Symbol(s) => resolve(&Dim::Symbol(s.clone()), bindings, l)?,
            ReshapeDim::CopyAxis(axis) => *source
                .get(*axis)
                .ok_or_else(|| bad("reshape copy axis out of bounds"))?,
            ReshapeDim::Infer => {
                if infer.replace(i).is_some() {
                    return Err(bad("reshape has multiple inferred dimensions"));
                }
                1
            }
        };
        result.push(n);
    }
    let known = shape_elements(&result, l)?;
    if let Some(i) = infer {
        if known == 0 || input_count % known != 0 {
            return Err(bad("reshape inferred size ambiguous or not divisible"));
        }
        result[i] = input_count / known;
    }
    if shape_elements(&result, l)? != input_count {
        return Err(bad("reshape changes element count"));
    }
    Ok(result)
}
fn infer_node(
    n: &DynamicNode,
    shapes: &BTreeMap<String, Vec<usize>>,
    bindings: &BTreeMap<String, Binding>,
    l: &Limits,
) -> Result<(Node, Vec<usize>)> {
    if !n.op.accepts_arity(n.inputs.len()) || n.inputs.len() > l.max_inputs {
        return Err(bad("dynamic node arity"));
    }
    let args: Vec<_> = n
        .inputs
        .iter()
        .map(|id| {
            shapes
                .get(id)
                .ok_or_else(|| bad(format!("unknown or non-topological value {id}")))
        })
        .collect::<Result<_>>()?;
    let a = args[0];
    let mut attrs = n.attrs.clone();
    if n.op != Operation::Reshape && n.reshape.is_some() {
        return Err(bad("symbolic reshape only valid on reshape node"));
    }
    use Operation::*;
    let shape = match n.op {
        Add | Sub | Mul | Div | Maximum | Minimum | Equal | Greater => broadcast_shape(a, args[1])?,
        Matmul => matmul_output(a, args[1])?.0,
        Neg | Abs | Exp | Log | Sqrt | Relu | Sigmoid | Silu | Clamp | Tanh | Softmax
        | LogSoftmax | Contiguous | Cast => a.clone(),
        Reshape => {
            if n.attrs.shape.is_some() {
                return Err(bad("reshape shape must use typed reshape field"));
            }
            let s = reshape_target(
                n.reshape
                    .as_ref()
                    .ok_or_else(|| bad("missing symbolic reshape"))?,
                a,
                bindings,
                l,
            )?;
            attrs.shape = Some(s.clone());
            s
        }
        Sum | Mean | Max | Min | LogSumExp => aixr_graph::validate::reduced_shape(
            a,
            attrs
                .axes
                .as_deref()
                .ok_or_else(|| bad("missing reduction axes"))?,
            attrs.keepdim.unwrap_or(false),
        )?,
        Concat => {
            let axis = attrs.axis.ok_or_else(|| bad("missing concat axis"))?;
            if axis >= a.len() {
                return Err(bad("concat axis out of range"));
            }
            let mut shape = a.clone();
            shape[axis] = 0;
            for x in args {
                if x.len() != a.len() || x.iter().enumerate().any(|(i, d)| i != axis && d != &a[i])
                {
                    return Err(bad("concat shape mismatch"));
                }
                shape[axis] = checked_total(shape[axis], x[axis])?;
            }
            shape
        }
        _ => {
            return Err(E::Unsupported(format!(
                "dynamic specialization of {} unsupported",
                n.op.name()
            )))
        }
    };
    shape_elements(&shape, l)?;
    if let Some(expected) = &n.expect_shape {
        if expected.len() > l.max_rank {
            return Err(limit("expected rank limit"));
        }
        let expected = expected
            .iter()
            .map(|d| resolve(d, bindings, l))
            .collect::<Result<Vec<_>>>()?;
        if expected != shape {
            return Err(bad(format!(
                "inferred shape disagrees with declaration for {}",
                n.id
            )));
        }
    }
    Ok((
        Node {
            id: n.id.clone(),
            op: n.op,
            inputs: n.inputs.clone(),
            attrs,
        },
        shape,
    ))
}

/// Bind repeated symbols to identical runtime dimensions, check declared
/// constraints, then lower every operation. All shape propagation is concrete
/// and linear in graph edges (up to bounded rank); no search/backtracking.
fn specialize_concrete(g: &DynamicGraph, inputs: &TensorSet, l: &Limits) -> Result<Specialized> {
    if g.version != 1 || g.inputs.is_empty() || g.outputs.is_empty() {
        return Err(bad("dynamic graph version or empty inputs/outputs"));
    }
    if g.inputs.len() > l.max_inputs
        || g.nodes.len() > l.max_nodes
        || g.outputs.len() > l.max_outputs
        || g.constraints.len() > l.max_nodes
    {
        return Err(limit("dynamic graph count limit"));
    }
    let (mut ids, mut bindings, mut shapes) = (
        BTreeSet::new(),
        BTreeMap::<String, Binding>::new(),
        BTreeMap::new(),
    );
    let mut graph = Graph {
        version: 1,
        inputs: vec![],
        nodes: vec![],
        outputs: g.outputs.clone(),
    };
    let mut total = 0usize;
    for i in &g.inputs {
        check_id(&mut ids, &i.id)?;
        let t = inputs
            .get(&i.id)
            .ok_or_else(|| bad(format!("missing runtime input {}", i.id)))?;
        validate_tensor_data(t, l)?;
        if i.shape.len() != t.shape.len() || i.dtype != t.dtype {
            return Err(bad("input rank or dtype mismatch"));
        }
        for (axis, (dim, &n)) in i.shape.iter().zip(&t.shape).enumerate() {
            match dim {
                Dim::Expr(_) => return Err(bad("unlowered derived input")),
                Dim::Fixed(m) if *m != n => return Err(bad("fixed input dimension mismatch")),
                Dim::Symbol(s) => {
                    if !valid_id(s) {
                        return Err(bad("invalid symbolic dimension id"));
                    }
                    if let Some(previous) = bindings.get(s) {
                        if previous.value != n {
                            return Err(bad(format!(
                                "symbol {s} mismatch: {} axis {} was {}, {} axis {} is {}",
                                previous.input, previous.axis, previous.value, i.id, axis, n
                            )));
                        }
                    } else {
                        bindings.insert(
                            s.clone(),
                            Binding {
                                value: n,
                                input: i.id.clone(),
                                axis,
                            },
                        );
                    }
                }
                _ => {}
            }
        }
        total = checked_total(total, t.data.len())?;
        if total > l.max_total_elements {
            return Err(limit("dynamic logical elements budget"));
        }
        shapes.insert(i.id.clone(), t.shape.clone());
        graph.inputs.push(Input {
            id: i.id.clone(),
            shape: t.shape.clone(),
            dtype: i.dtype,
            data: None,
        });
    }
    if inputs.len() != g.inputs.len() {
        return Err(bad("unexpected runtime input"));
    }
    for c in &g.constraints {
        match c {
            Constraint::Compare { .. } | Constraint::Divisible { .. } => {
                return Err(bad("unlowered symbolic guard"))
            }
            Constraint::Equal { left, right } => {
                if resolve(left, &bindings, l)? != resolve(right, &bindings, l)? {
                    return Err(bad("symbolic equality constraint failed"));
                }
            }
            Constraint::Broadcast {
                left,
                right,
                result,
            } => {
                let a = resolve(left, &bindings, l)?;
                let b = resolve(right, &bindings, l)?;
                let expected = resolve(result, &bindings, l)?;
                if broadcast_shape(&[a], &[b])? != [expected] {
                    return Err(bad("symbolic broadcast constraint failed"));
                }
            }
        }
    }
    for n in &g.nodes {
        check_id(&mut ids, &n.id)?;
        let (node, shape) = infer_node(n, &shapes, &bindings, l)?;
        total = checked_total(total, shape_elements(&shape, l)?)?;
        if total > l.max_total_elements {
            return Err(limit("specialized graph total elements budget"));
        }
        shapes.insert(n.id.clone(), shape);
        graph.nodes.push(node);
    }
    let validation = aixr_graph::validate(&graph, l)?;
    for (id, shape) in shapes {
        if validation.values.get(&id).map(|m| &m.shape) != Some(&shape) {
            return Err(bad(format!("native shape validation disagrees for {id}")));
        }
    }
    Ok(Specialized {
        graph,
        bindings,
        validation,
    })
}
pub fn specialize(g: &DynamicGraph, inputs: &TensorSet, l: &Limits) -> Result<Specialized> {
    GuardedArtifact::compile(g, l)?.specialize(inputs)
}
pub fn run(g: &DynamicGraph, inputs: &TensorSet, l: &Limits) -> Result<aixr_graph::RunReport> {
    GuardedArtifact::compile(g, l)?.run(inputs)
}
