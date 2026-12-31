use crate::{
    error::{GraphError as E, Result},
    schema::*,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[path = "validate_advanced.rs"]
mod advanced;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ValueInfo {
    pub shape: Vec<usize>,
    pub dtype: FloatType,
    pub elements: usize,
    pub strides: Vec<usize>,
    pub contiguous: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ValidatedGraph {
    /// Node indices in deterministic topological order.
    pub node_order: Vec<usize>,
    pub values: BTreeMap<String, ValueInfo>,
    pub total_logical_elements: usize,
    pub estimated_scalar_work: u64,
}

fn bad(message: impl Into<String>) -> E {
    E::Validation(message.into())
}
fn limit(message: impl Into<String>) -> E {
    E::Limit(message.into())
}

pub fn shape_elements(shape: &[usize], limits: &Limits) -> Result<usize> {
    if shape.len() > limits.max_rank {
        return Err(limit("rank exceeds limit"));
    }
    if shape.iter().any(|&d| d > limits.max_dim) {
        return Err(limit("dimension exceeds limit"));
    }
    // A zero dimension makes the logical element count zero, independent of
    // the order of other dimensions. Actual core layout must also be valid.
    if shape.contains(&0) {
        return Ok(0);
    }
    let n = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| limit("shape product overflow"))?;
    if n > limits.max_elements {
        return Err(limit("tensor element count exceeds limit"));
    }
    Ok(n)
}

pub fn valid_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 128
        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
        && bytes
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'-' | b'.'))
}

pub fn validate_tensor_data(data: &TensorData, limits: &Limits) -> Result<()> {
    let n = shape_elements(&data.shape, limits)?;
    validate_values(&data.data, data.dtype, n)
}

fn validate_values(data: &[Scalar], dtype: FloatType, elements: usize) -> Result<()> {
    if data.len() != elements {
        return Err(bad(format!(
            "tensor expected {elements} elements, got {}",
            data.len()
        )));
    }
    for value in data {
        let n = value.value();
        if n.is_finite() && dtype == FloatType::F32 && !(n as f32).is_finite() {
            return Err(bad(
                "finite input is outside f32 range; encode infinity explicitly if intended",
            ));
        }
    }
    Ok(())
}

pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![1; n];
    for i in 0..n {
        let x = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
        let y = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
        out[n - 1 - i] = if x == y {
            x
        } else if x == 1 {
            y
        } else if y == 1 {
            x
        } else {
            return Err(bad(format!("cannot broadcast {a:?} and {b:?}")));
        };
    }
    Ok(out)
}

pub fn reduction_axes(rank: usize, axes: &[usize]) -> Result<BTreeSet<usize>> {
    let mut unique = BTreeSet::new();
    for &axis in axes {
        if axis >= rank {
            return Err(bad(format!("axis {axis} out of rank {rank}")));
        }
        if !unique.insert(axis) {
            return Err(bad(format!("duplicate reduction axis {axis}")));
        }
    }
    Ok(unique)
}

pub fn reduced_shape(shape: &[usize], axes: &[usize], keepdim: bool) -> Result<Vec<usize>> {
    let axes = reduction_axes(shape.len(), axes)?;
    Ok(shape
        .iter()
        .enumerate()
        .filter_map(|(i, d)| {
            if axes.contains(&i) {
                keepdim.then_some(1)
            } else {
                Some(*d)
            }
        })
        .collect())
}

/// NumPy-style matrix product: vectors are temporarily promoted then squeezed,
/// batch dimensions broadcast, the contraction dimension must match.
pub fn matmul_output(a: &[usize], b: &[usize]) -> Result<(Vec<usize>, usize)> {
    if a.is_empty() || b.is_empty() {
        return Err(bad("matmul requires rank >= 1"));
    }
    let av = a.len() == 1;
    let bv = b.len() == 1;
    let k = a[a.len() - 1];
    let bk = if bv { b[0] } else { b[b.len() - 2] };
    if k != bk {
        return Err(bad(format!("matmul contraction mismatch {k} != {bk}")));
    }
    let a_batch = if av { &[][..] } else { &a[..a.len() - 2] };
    let b_batch = if bv { &[][..] } else { &b[..b.len() - 2] };
    let mut out = broadcast_shape(a_batch, b_batch)?;
    if !av {
        out.push(a[a.len() - 2]);
    }
    if !bv {
        out.push(b[b.len() - 1]);
    }
    Ok((out, k))
}

fn dense_strides(shape: &[usize], elements: usize) -> Result<Vec<usize>> {
    let mut strides = vec![0; shape.len()];
    let mut product = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = product;
        product = match product.checked_mul(shape[i]) {
            Some(v) => v,
            None if elements == 0 => return Ok(vec![0; shape.len()]),
            None => return Err(limit("stride overflow")),
        };
    }
    Ok(strides)
}

fn is_contiguous(shape: &[usize], strides: &[usize], elements: usize) -> bool {
    if elements == 0 {
        return true;
    }
    let mut expected = 1usize;
    for (&d, &s) in shape.iter().zip(strides).rev() {
        if d > 1 && s != expected {
            return false;
        }
        expected *= d;
    }
    true
}

fn field_rules(node: &Node, required: &[&str], optional: &[&str]) -> Result<()> {
    let present = node.attrs.present();
    for field in &present {
        if !required.contains(field) && !optional.contains(field) {
            return Err(bad(format!(
                "node {}: {} does not accept attribute {field}",
                node.id,
                node.op.name()
            )));
        }
    }
    for field in required {
        if !present.contains(field) {
            return Err(bad(format!("node {}: missing attribute {field}", node.id)));
        }
    }
    Ok(())
}

fn infer(node: &Node, args: &[&ValueInfo], limits: &Limits) -> Result<(ValueInfo, u64)> {
    use Operation::*;
    let a = args[0];
    let attrs = &node.attrs;
    let mut dtype = a.dtype;
    let mut contraction = None;
    let mut view_strides = None;
    let mut explicit_work = None;
    let shape = match node.op {
        Add | Sub | Mul | Div | Maximum | Minimum | Equal | Greater => {
            field_rules(node, &[], &[])?;
            dtype = FloatType::promote(a.dtype, args[1].dtype);
            broadcast_shape(&a.shape, &args[1].shape)?
        }
        Matmul => {
            field_rules(node, &[], &[])?;
            dtype = FloatType::promote(a.dtype, args[1].dtype);
            let (shape, k) = matmul_output(&a.shape, &args[1].shape)?;
            contraction = Some(k);
            shape
        }
        Neg | Abs | Exp | Log | Sqrt | Relu | Sigmoid | Tanh | Silu | Contiguous => {
            field_rules(node, &[], &[])?;
            a.shape.clone()
        }
        Sum | Mean | Max | Min | LogSumExp => {
            field_rules(node, &["axes"], &["keepdim"])?;
            let axes = attrs.axes.as_ref().ok_or_else(|| bad("missing axes"))?;
            let out = reduced_shape(&a.shape, axes, attrs.keepdim.unwrap_or(false))?;
            let selected: Vec<_> = axes.iter().map(|&axis| a.shape[axis]).collect();
            advanced::checked_product(&selected, "reduction lane")?;
            if matches!(node.op, Max | Min)
                && !out.contains(&0)
                && axes.iter().any(|&i| a.shape.get(i) == Some(&0))
            {
                return Err(bad("max/min over an empty axis is undefined"));
            }
            out
        }
        Softmax | LogSoftmax => {
            field_rules(node, &["axis"], &[])?;
            let axis = attrs.axis.ok_or_else(|| bad("missing axis"))?;
            if axis >= a.shape.len() {
                return Err(bad("softmax axis out of bounds"));
            }
            a.shape.clone()
        }
        Reshape => {
            field_rules(node, &["shape"], &[])?;
            let out = attrs.shape.clone().ok_or_else(|| bad("missing shape"))?;
            if shape_elements(&out, limits)? != a.elements {
                return Err(bad("reshape changes element count"));
            }
            if !a.contiguous {
                return Err(bad(
                    "reshape requires contiguous storage; insert contiguous op",
                ));
            }
            out
        }
        Permute => {
            field_rules(node, &["axes"], &[])?;
            let axes = attrs.axes.as_ref().ok_or_else(|| bad("missing axes"))?;
            if axes.len() != a.shape.len()
                || reduction_axes(a.shape.len(), axes)?.len() != a.shape.len()
            {
                return Err(bad("permute axes must be a full permutation"));
            }
            view_strides = Some(axes.iter().map(|&d| a.strides[d]).collect());
            axes.iter().map(|&d| a.shape[d]).collect()
        }
        Transpose => {
            field_rules(node, &["axes"], &[])?;
            let axes = attrs.axes.as_ref().ok_or_else(|| bad("missing axes"))?;
            if axes.len() != 2 || axes.iter().any(|&i| i >= a.shape.len()) {
                return Err(bad("transpose requires two in-bounds axes"));
            }
            let mut out = a.shape.clone();
            out.swap(axes[0], axes[1]);
            let mut strides = a.strides.clone();
            strides.swap(axes[0], axes[1]);
            view_strides = Some(strides);
            out
        }
        BroadcastTo => {
            field_rules(node, &["shape"], &[])?;
            let out = attrs.shape.clone().ok_or_else(|| bad("missing shape"))?;
            if broadcast_shape(&a.shape, &out)? != out {
                return Err(bad("cannot broadcast to requested shape"));
            }
            let pad = out.len() - a.shape.len();
            let mut strides = vec![0; out.len()];
            for (i, &dim) in a.shape.iter().enumerate() {
                if dim == out[pad + i] {
                    strides[pad + i] = a.strides[i];
                }
            }
            view_strides = Some(strides);
            out
        }
        Slice => {
            field_rules(node, &["axis", "start", "end"], &["step"])?;
            let axis = attrs.axis.ok_or_else(|| bad("missing axis"))?;
            let start = attrs.start.ok_or_else(|| bad("missing start"))?;
            let end = attrs.end.ok_or_else(|| bad("missing end"))?;
            let step = attrs.step.unwrap_or(1);
            if axis >= a.shape.len() || start > end || end > a.shape[axis] || step == 0 {
                return Err(bad("invalid slice bounds or step"));
            }
            let len = end - start;
            let mut out = a.shape.clone();
            out[axis] = len / step + usize::from(len % step != 0);
            let mut strides = a.strides.clone();
            strides[axis] = match strides[axis].checked_mul(step) {
                Some(v) => v,
                None if out[axis] <= 1 || out.contains(&0) => 0,
                None => return Err(limit("slice stride overflow")),
            };
            view_strides = Some(strides);
            out
        }
        Cast => {
            field_rules(node, &["dtype"], &[])?;
            dtype = attrs.dtype.ok_or_else(|| bad("missing dtype"))?;
            if dtype == a.dtype {
                view_strides = Some(a.strides.clone());
            }
            a.shape.clone()
        }
        Clamp | Concat | Stack | IndexSelect | Gather | ScatterAdd | LayerNorm | RmsNorm
        | Conv2d | MaxPool2d | AvgPool2d | Attention => {
            let (s, d, w) = advanced::infer(node, args, limits)?;
            dtype = d;
            explicit_work = Some(w);
            s
        }
    };
    let elements = shape_elements(&shape, limits)?;
    let output_work =
        u64::try_from(elements).map_err(|_| limit("element count conversion overflow"))?;
    let input_work =
        u64::try_from(a.elements).map_err(|_| limit("element count conversion overflow"))?;
    let work = if let Some(w) = explicit_work {
        w
    } else if let Some(k) = contraction {
        // Scalar multiplications and additions are conservatively counted.
        output_work
            .checked_mul(u64::try_from(k).map_err(|_| limit("contraction conversion"))?)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| limit("matmul work overflow"))?
    } else {
        match node.op {
            Sum | Mean | Max | Min | LogSumExp | Softmax | LogSoftmax => input_work
                .checked_mul(4)
                .ok_or_else(|| limit("work overflow"))?
                .max(output_work),
            _ => input_work.max(output_work),
        }
    };
    if matches!(node.op, Sum | Mean | Max | Min | LogSumExp)
        && attrs.axes.as_deref() == Some(&[][..])
        && a.contiguous
    {
        view_strides = Some(a.strides.clone());
    }
    if node.op == Contiguous && a.contiguous {
        view_strides = Some(a.strides.clone());
    }
    let strides = match view_strides {
        Some(s) => s,
        None => dense_strides(&shape, elements)?,
    };
    let contiguous = is_contiguous(&shape, &strides, elements);
    Ok((
        ValueInfo {
            shape,
            dtype,
            elements,
            strides,
            contiguous,
        },
        work,
    ))
}

pub fn validate(graph: &Graph, limits: &Limits) -> Result<ValidatedGraph> {
    if graph.version != 1 {
        return Err(E::Unsupported(format!(
            "graph schema version {}",
            graph.version
        )));
    }
    if graph.inputs.len() > limits.max_inputs
        || graph.nodes.len() > limits.max_nodes
        || graph.outputs.len() > limits.max_outputs
    {
        return Err(limit("graph declaration count exceeds limit"));
    }
    if graph.outputs.is_empty() {
        return Err(bad("graph must declare at least one output"));
    }
    let mut ids = BTreeSet::new();
    let mut values = BTreeMap::new();
    let mut total = 0usize;
    for input in &graph.inputs {
        if !valid_id(&input.id) || !ids.insert(input.id.clone()) {
            return Err(bad(format!("invalid or duplicate id {}", input.id)));
        }
        let elements = shape_elements(&input.shape, limits)?;
        if let Some(data) = &input.data {
            validate_values(data, input.dtype, elements)?;
        }
        total = total
            .checked_add(elements)
            .ok_or_else(|| limit("total elements overflow"))?;
        values.insert(
            input.id.clone(),
            ValueInfo {
                shape: input.shape.clone(),
                dtype: input.dtype,
                elements,
                strides: dense_strides(&input.shape, elements)?,
                contiguous: true,
            },
        );
    }
    let mut indices = BTreeMap::new();
    for (i, node) in graph.nodes.iter().enumerate() {
        if !valid_id(&node.id) || !ids.insert(node.id.clone()) {
            return Err(bad(format!("invalid or duplicate id {}", node.id)));
        }
        if node.inputs.len() > limits.max_inputs {
            return Err(limit(format!("node {} has too many input edges", node.id)));
        }
        if !node.op.accepts_arity(node.inputs.len()) {
            return Err(bad(format!(
                "node {} requires valid input arity (minimum {}), got {}",
                node.id,
                node.op.arity(),
                node.inputs.len()
            )));
        }
        indices.insert(node.id.clone(), i);
    }
    let mut unique_outputs = BTreeSet::new();
    for id in &graph.outputs {
        if !ids.contains(id) {
            return Err(bad(format!("unknown output {id}")));
        }
        if !unique_outputs.insert(id) {
            return Err(bad(format!("duplicate output {id}")));
        }
    }

    // Kahn sort. Multiple edges referencing the same node are counted
    // independently (e.g. add(x,x)). Ready indices are ordered by declaration.
    let mut indegree = vec![0usize; graph.nodes.len()];
    let mut outgoing = vec![Vec::new(); graph.nodes.len()];
    for (i, node) in graph.nodes.iter().enumerate() {
        for id in &node.inputs {
            if let Some(&j) = indices.get(id) {
                indegree[i] += 1;
                outgoing[j].push(i);
            } else if !values.contains_key(id) {
                return Err(bad(format!("node {}: missing input {id}", node.id)));
            }
        }
    }
    let mut ready = BTreeSet::new();
    for (i, &d) in indegree.iter().enumerate() {
        if d == 0 {
            ready.insert(i);
        }
    }
    let mut order = Vec::with_capacity(graph.nodes.len());
    while let Some(i) = ready.pop_first() {
        order.push(i);
        for &j in &outgoing[i] {
            indegree[j] -= 1;
            if indegree[j] == 0 {
                ready.insert(j);
            }
        }
    }
    if order.len() != graph.nodes.len() {
        return Err(bad("cycle in graph"));
    }

    let mut work = 0u64;
    if total > limits.max_total_elements {
        return Err(limit("input element budget exceeded"));
    }
    for &i in &order {
        let node = &graph.nodes[i];
        let args: Vec<_> = node
            .inputs
            .iter()
            .map(|id| {
                values
                    .get(id)
                    .ok_or_else(|| bad(format!("internal ordering: missing {id}")))
            })
            .collect::<Result<_>>()?;
        let (info, node_work) = infer(node, &args, limits).map_err(|e| match e {
            E::Validation(s) => bad(format!("node {}: {s}", node.id)),
            E::Limit(s) => limit(format!("node {}: {s}", node.id)),
            other => other,
        })?;
        total = total
            .checked_add(info.elements)
            .ok_or_else(|| limit("total elements overflow"))?;
        if total > limits.max_total_elements {
            return Err(limit("graph logical element budget exceeded"));
        }
        work = work
            .checked_add(node_work)
            .ok_or_else(|| limit("work overflow"))?;
        if work > limits.max_scalar_work {
            return Err(limit("graph estimated scalar work budget exceeded"));
        }
        values.insert(node.id.clone(), info);
    }
    Ok(ValidatedGraph {
        node_order: order,
        values,
        total_logical_elements: total,
        estimated_scalar_work: work,
    })
}
