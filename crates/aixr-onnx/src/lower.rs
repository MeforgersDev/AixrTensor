//! Typed semantic lowering to the native graph. Shape inference here handles
//! ONNX-specific attributes and checks same-type constraints; the final
//! native validator independently checks the entire lowered program.
use crate::{
    invalid,
    proto::{Attr, Data, Model, Operator, Spec},
    Result,
};
use aixr_graph::{
    schema::{Attributes, FloatType, Input, Node, Operation, Scalar},
    validate::{broadcast_shape, matmul_output, reduced_shape, shape_elements},
    Graph, Limits,
};
use std::collections::{BTreeMap, BTreeSet};

fn axis(value: i64, rank: usize) -> Result<usize> {
    let rank = i64::try_from(rank).map_err(|_| invalid("rank overflow"))?;
    let index = if value < 0 {
        value
            .checked_add(rank)
            .ok_or_else(|| invalid("axis overflow"))?
    } else {
        value
    };
    if !(0..rank).contains(&index) {
        return Err(invalid("axis out of bounds"));
    }
    Ok(index as usize)
}
fn take_int(attrs: &mut BTreeMap<String, Attr>, name: &str, default: Option<i64>) -> Result<i64> {
    match attrs.remove(name) {
        Some(Attr::Int(i)) => Ok(i),
        None => default.ok_or_else(|| invalid(format!("missing attribute {name}"))),
        _ => Err(invalid(format!("attribute {name} must be INT"))),
    }
}
fn flag(attrs: &mut BTreeMap<String, Attr>, name: &str, default: bool) -> Result<bool> {
    match take_int(attrs, name, Some(i64::from(default)))? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(invalid(format!("{name} must be 0 or 1"))),
    }
}
fn static_axes(input: &[usize], axes: &[i64], noop_empty: bool) -> Result<Vec<usize>> {
    if axes.is_empty() && !noop_empty {
        return Ok((0..input.len()).collect());
    }
    let mut resolved = Vec::with_capacity(axes.len());
    let mut seen = BTreeSet::new();
    for &d in axes {
        let d = axis(d, input.len())?;
        if !seen.insert(d) {
            return Err(invalid("duplicate reduction axis"));
        }
        resolved.push(d);
    }
    Ok(resolved)
}
fn clip_bound(
    name: Option<&String>,
    dtype: FloatType,
    scalars: &BTreeMap<String, (FloatType, f64)>,
    default: f64,
) -> Result<f64> {
    let Some(name) = name.filter(|s| !s.is_empty()) else {
        return Ok(default);
    };
    let &(ty, v) = scalars
        .get(name)
        .ok_or_else(|| invalid("Clip requires constant scalar FLOAT/DOUBLE bounds"))?;
    if ty != dtype || v.is_nan() {
        return Err(invalid("Clip bound dtype mismatch or NaN"));
    }
    Ok(v)
}
fn reshape(input: &[usize], target: &[i64], limits: &Limits) -> Result<Vec<usize>> {
    let count = shape_elements(input, limits)?;
    let mut out = Vec::with_capacity(target.len());
    let mut infer = None;
    for (i, &d) in target.iter().enumerate() {
        match d {
            -1 => {
                if infer.replace(i).is_some() {
                    return Err(invalid("Reshape has multiple inferred dimensions"));
                }
                out.push(1);
            }
            0 => out.push(
                *input
                    .get(i)
                    .ok_or_else(|| invalid("Reshape zero dimension has no input axis"))?,
            ),
            d if d > 0 => {
                out.push(usize::try_from(d).map_err(|_| invalid("Reshape dimension overflow"))?)
            }
            _ => return Err(invalid("Reshape negative dimension other than -1")),
        }
    }
    let known = shape_elements(&out, limits)?;
    if let Some(i) = infer {
        if known == 0 || count % known != 0 {
            return Err(invalid(
                "Reshape inferred dimension ambiguous or not divisible",
            ));
        }
        out[i] = count / known;
    }
    if shape_elements(&out, limits)? != count {
        return Err(invalid("Reshape element count mismatch"));
    }
    Ok(out)
}
fn compare_spec(spec: &Spec, other: &Spec, id: &str) -> Result<()> {
    if spec != other {
        return Err(invalid(format!(
            "ONNX value declaration disagrees with inferred shape/dtype: {id}"
        )));
    }
    Ok(())
}
fn convert(
    mut node: Operator,
    specs: &BTreeMap<String, Spec>,
    constants: &BTreeMap<String, Vec<i64>>,
    float_scalars: &BTreeMap<String, (FloatType, f64)>,
    used_constants: &mut BTreeSet<String>,
    limits: &Limits,
    composite_sum: bool,
) -> Result<(Node, Spec)> {
    use Operation::*;
    let op = match node.op.as_str() {
        "Add" => Add,
        "Sub" => Sub,
        "Mul" => Mul,
        "Div" => Div,
        "MatMul" => Matmul,
        "Relu" => Relu,
        "Sigmoid" => Sigmoid,
        "Tanh" => Tanh,
        "Neg" => Neg,
        "Abs" => Abs,
        "Exp" => Exp,
        "Log" => Log,
        "Sqrt" => Sqrt,
        "Softmax" => Softmax,
        "LogSoftmax" => LogSoftmax,
        "Reshape" => Reshape,
        "Transpose" => Permute,
        "Identity" => Contiguous,
        "Cast" => Cast,
        "Concat" => Concat,
        "ReduceSum" => Sum,
        "ReduceMean" if composite_sum => Sum,
        "ReduceMean" => Mean,
        "ReduceMax" => Max,
        "ReduceMin" => Min,
        "ReduceLogSumExp" => LogSumExp,
        // Variadic ONNX extrema: this bounded importer handles the exact
        // binary subset only, matching the native core op contract.
        "Max" => Maximum,
        "Min" => Minimum,
        "Clip" => Clamp,
        _ => {
            return Err(invalid(format!(
                "unsupported opset-13 operator {}",
                node.op
            )))
        }
    };
    let count = node.inputs.len();
    if !(if op == Reshape {
        count == 2
    } else if op == Sum && !composite_sum {
        (1..=2).contains(&count)
    } else if op == Clamp {
        (1..=3).contains(&count)
    } else {
        op.accepts_arity(count)
    }) {
        return Err(invalid(format!("incorrect arity for {}", node.op)));
    }
    let mut attrs = Attributes::default();
    let reshape_target = if op == Reshape {
        let id = node.inputs.pop().unwrap();
        let data = constants
            .get(&id)
            .ok_or_else(|| invalid("Reshape requires fixed INT64 initializer"))?;
        used_constants.insert(id);
        Some(data)
    } else {
        None
    };
    // ReduceSum changed at opset 13 (optional INT64 tensor input). The other
    // reduction operators still take the axes attribute until opset 18.
    let sum_axes = if op == Sum && !composite_sum && count == 2 {
        let id = node.inputs.pop().unwrap();
        if id.is_empty() {
            Some(&[][..])
        } else {
            let data = constants.get(&id).ok_or_else(|| {
                invalid("ReduceSum axes require fixed rank-one INT64 initializer")
            })?;
            used_constants.insert(id);
            Some(data.as_slice())
        }
    } else {
        None
    };
    let clip_min_max = if op == Clamp {
        let optional = node.inputs.split_off(1);
        Some(optional)
    } else {
        None
    };
    let values: Vec<_> = node
        .inputs
        .iter()
        .map(|id| {
            specs
                .get(id)
                .ok_or_else(|| invalid(format!("unknown or non-topological float input {id}")))
        })
        .collect::<Result<_>>()?;
    let a = values[0];
    let mut dtype = a.dtype;
    if values.iter().any(|v| v.dtype != dtype) {
        return Err(invalid(
            "ONNX operands must have matching dtypes; implicit promotion unsupported",
        ));
    }
    let shape = match op {
        Add | Sub | Mul | Div | Maximum | Minimum => broadcast_shape(&a.shape, &values[1].shape)?,
        Matmul => matmul_output(&a.shape, &values[1].shape)?.0,
        Softmax | LogSoftmax => {
            attrs.axis = Some(axis(
                take_int(&mut node.attrs, "axis", Some(-1))?,
                a.shape.len(),
            )?);
            a.shape.clone()
        }
        Sum | Mean | Max | Min | LogSumExp => {
            let keepdim = flag(&mut node.attrs, "keepdims", true)?;
            let noop = if op == Sum && !composite_sum {
                flag(&mut node.attrs, "noop_with_empty_axes", false)?
            } else {
                false
            };
            let attribute_axes = if op == Sum && !composite_sum {
                // Old ReduceSum axes attributes must not be accepted as
                // opset-13 inputs; leave them for the unsupported-attrs check.
                Vec::new()
            } else {
                match node.attrs.remove("axes") {
                    None => Vec::new(),
                    Some(Attr::Ints(v)) => v,
                    _ => return Err(invalid("reduction axes attribute must be INTS")),
                }
            };
            let axes = static_axes(
                &a.shape,
                if op == Sum && !composite_sum {
                    sum_axes.unwrap_or(&[])
                } else {
                    &attribute_axes
                },
                noop,
            )?;
            let out = reduced_shape(&a.shape, &axes, keepdim)?;
            // Mean over empty lanes is undefined. ONNX extrema have defined
            // identities; the outer lowering materializes a bounded constant
            // for those lanes instead of invoking the native strict extrema.
            if op == Mean && !out.contains(&0) && axes.iter().any(|&d| a.shape[d] == 0) {
                return Err(invalid(
                    "empty reduction lane is unsupported for ReduceMean",
                ));
            }
            attrs.axes = Some(axes);
            attrs.keepdim = Some(keepdim);
            out
        }
        Clamp => {
            let bounds = clip_min_max.expect("Clip min/max list");
            let max = match dtype {
                FloatType::F32 => f64::from(f32::MAX),
                FloatType::F64 => f64::MAX,
            };
            // ONNX defaults to the dtype's lowest/highest finite values.
            let lo = clip_bound(bounds.first(), dtype, float_scalars, -max)?;
            let hi = clip_bound(bounds.get(1), dtype, float_scalars, max)?;
            // ONNX specifies behavior for reversed bounds; the native clamp
            // doesn't. A strict importer rejects that subset.
            if lo > hi {
                return Err(invalid("reversed Clip bounds unsupported"));
            }
            attrs.lo = Some(Scalar::from_value(lo));
            attrs.hi = Some(Scalar::from_value(hi));
            a.shape.clone()
        }
        Reshape => {
            let s = reshape(&a.shape, reshape_target.unwrap(), limits)?;
            attrs.shape = Some(s.clone());
            s
        }
        Permute => {
            let rank = a.shape.len();
            let p = match node.attrs.remove("perm") {
                None => (0..rank).rev().collect::<Vec<_>>(),
                Some(Attr::Ints(p)) => {
                    if p.len() != rank {
                        return Err(invalid("Transpose perm must have full rank"));
                    }
                    p.into_iter()
                        .map(|i| {
                            usize::try_from(i).map_err(|_| invalid("negative transpose index"))
                        })
                        .collect::<Result<_>>()?
                }
                _ => return Err(invalid("Transpose perm must be INTS")),
            };
            if p.iter().any(|&i| i >= rank) || p.iter().collect::<BTreeSet<_>>().len() != rank {
                return Err(invalid("invalid transpose permutation"));
            }
            let shape = p.iter().map(|&i| a.shape[i]).collect();
            attrs.axes = Some(p);
            shape
        }
        Cast => {
            dtype = match take_int(&mut node.attrs, "to", None)? {
                1 => FloatType::F32,
                11 => FloatType::F64,
                _ => return Err(invalid("Cast supports only FLOAT and DOUBLE")),
            };
            attrs.dtype = Some(dtype);
            a.shape.clone()
        }
        Concat => {
            let rank = a.shape.len();
            let d = axis(take_int(&mut node.attrs, "axis", None)?, rank)?;
            attrs.axis = Some(d);
            let mut shape = a.shape.clone();
            shape[d] = 0;
            for val in &values {
                if val.shape.len() != rank
                    || val
                        .shape
                        .iter()
                        .enumerate()
                        .any(|(i, &v)| i != d && v != shape[i])
                {
                    return Err(invalid("Concat non-axis shapes mismatch"));
                }
                shape[d] = shape[d]
                    .checked_add(val.shape[d])
                    .ok_or_else(|| invalid("Concat axis overflow"))?;
            }
            shape
        }
        _ => a.shape.clone(),
    };
    if !node.attrs.is_empty() {
        return Err(invalid(format!(
            "unsupported attribute(s) for {}: {:?}",
            node.op,
            node.attrs.keys()
        )));
    }
    shape_elements(&shape, limits)?;
    Ok((
        Node {
            id: node.output,
            op,
            inputs: node.inputs,
            attrs,
        },
        Spec { shape, dtype },
    ))
}
// Native variadic ONNX elementwise ops are ordered left folds. Synthetic
// identifiers reserve the complete source namespace (also future nodes), so
// lowering cannot resolve a forward reference or shadow user declarations.
fn fresh_id(reserved: &mut BTreeSet<String>, serial: &mut usize) -> Result<String> {
    loop {
        let id = format!("_onnx_lowered_{}", *serial);
        *serial = serial
            .checked_add(1)
            .ok_or_else(|| invalid("synthetic id overflow"))?;
        if reserved.insert(id.clone()) {
            return Ok(id);
        }
    }
}
fn operator(op: &str, inputs: Vec<String>, output: String) -> Operator {
    Operator {
        op: op.into(),
        inputs,
        output,
        attrs: BTreeMap::new(),
    }
}
fn expand_variadic(
    node: Operator,
    reserved: &mut BTreeSet<String>,
    serial: &mut usize,
) -> Result<Vec<Operator>> {
    if node.inputs.is_empty() || !node.attrs.is_empty() {
        return Err(invalid(
            "variadic extrema require nonempty inputs and no attributes",
        ));
    }
    if node.inputs.len() == 1 {
        return Ok(vec![operator("Identity", node.inputs, node.output)]);
    }
    let mut result = Vec::with_capacity(node.inputs.len() - 1);
    let mut inputs = node.inputs.into_iter().peekable();
    let mut left = inputs.next().unwrap();
    while let Some(right) = inputs.next() {
        let output = if inputs.peek().is_some() {
            fresh_id(reserved, serial)?
        } else {
            node.output.clone()
        };
        result.push(operator(&node.op, vec![left, right], output.clone()));
        left = output;
    }
    Ok(result)
}
fn expand_dynamic_clip(
    node: Operator,
    specs: &mut BTreeMap<String, Spec>,
    float_scalars: &mut BTreeMap<String, (FloatType, f64)>,
    reserved: &mut BTreeSet<String>,
    serial: &mut usize,
    graph: &mut Graph,
    limits: &Limits,
) -> Result<Vec<Operator>> {
    if !(1..=3).contains(&node.inputs.len()) || !node.attrs.is_empty() {
        return Err(invalid("incorrect Clip arity or attributes"));
    }
    let input = &node.inputs[0];
    let dtype = specs
        .get(input)
        .ok_or_else(|| invalid("unknown Clip input"))?
        .dtype;
    let max = match dtype {
        FloatType::F32 => f64::from(f32::MAX),
        FloatType::F64 => f64::MAX,
    };
    let mut bounds = Vec::with_capacity(2);
    for (index, default) in [(1, -max), (2, max)] {
        if let Some(id) = node.inputs.get(index).filter(|s| !s.is_empty()) {
            let spec = specs.get(id).ok_or_else(|| invalid("unknown Clip bound"))?;
            if !spec.shape.is_empty() || spec.dtype != dtype {
                return Err(invalid("Clip requires same-type scalar bounds"));
            }
            if float_scalars.get(id).is_some_and(|(_, v)| v.is_nan()) {
                return Err(invalid("NaN Clip initializer unsupported"));
            }
            bounds.push(id.clone());
        } else {
            if graph.inputs.len() >= limits.max_inputs {
                return Err(invalid("synthetic Clip default exceeds input budget"));
            }
            let id = fresh_id(reserved, serial)?;
            let spec = Spec {
                shape: vec![],
                dtype,
            };
            specs.insert(id.clone(), spec);
            float_scalars.insert(id.clone(), (dtype, default));
            graph.inputs.push(Input {
                id: id.clone(),
                shape: vec![],
                dtype,
                data: Some(vec![Scalar::from_value(default)]),
            });
            bounds.push(id);
        }
    }
    let middle = fresh_id(reserved, serial)?;
    // ONNX Clip is min(max(input, lower), upper). This also defines
    // reversed finite bounds; no data-dependent control flow is needed.
    Ok(vec![
        operator(
            "Max",
            vec![input.clone(), bounds[0].clone()],
            middle.clone(),
        ),
        operator("Min", vec![middle, bounds[1].clone()], node.output),
    ])
}
/// Opset-13 composite reductions admit one input, axes/keepdims attributes.
/// Return the synthetic reduction identifier separately so only our internal
/// node may use the old attribute form of native sum.
fn expand_composite(
    node: Operator,
    reserved: &mut BTreeSet<String>,
    serial: &mut usize,
) -> Result<(Vec<Operator>, String)> {
    if node.inputs.len() != 1 {
        return Err(invalid("incorrect composite reduction arity"));
    }
    let kind = &node.op;
    let input = node.inputs[0].clone();
    let mut result = Vec::new();
    let transformed = if kind == "ReduceLogSum" {
        input
    } else {
        let id = fresh_id(reserved, serial)?;
        if kind == "ReduceL1" {
            result.push(operator("Abs", vec![input], id.clone()));
        } else {
            result.push(operator("Mul", vec![input.clone(), input], id.clone()));
        }
        id
    };
    let finish = match kind.as_str() {
        "ReduceL2" => Some("Sqrt"),
        "ReduceLogSum" => Some("Log"),
        _ => None,
    };
    let sum_id = if finish.is_some() {
        fresh_id(reserved, serial)?
    } else {
        node.output.clone()
    };
    result.push(Operator {
        op: "ReduceMean".into(),
        inputs: vec![transformed],
        output: sum_id.clone(),
        attrs: node.attrs,
    });
    if let Some(op) = finish {
        result.push(operator(op, vec![sum_id.clone()], node.output));
    }
    Ok((result, sum_id))
}

pub(crate) fn lower(model: Model, limits: &Limits) -> Result<Graph> {
    let mut reserved: BTreeSet<String> = model
        .inputs
        .iter()
        .chain(&model.outputs)
        .chain(&model.intermediates)
        .map(|x| x.name.clone())
        .chain(model.initializers.iter().map(|x| x.name.clone()))
        .chain(
            model
                .nodes
                .iter()
                .flat_map(|n| std::iter::once(n.output.clone()).chain(n.inputs.iter().cloned())),
        )
        .collect();
    let mut serial = 0;
    let mut graph = Graph {
        version: 1,
        inputs: Vec::new(),
        nodes: Vec::new(),
        outputs: Vec::new(),
    };
    let mut specs = BTreeMap::new();
    let mut constants = BTreeMap::new();
    let mut float_scalars = BTreeMap::new();
    let mut used_constants = BTreeSet::new();
    let mut ids = BTreeSet::new();
    for input in model.inputs {
        if !ids.insert(input.name.clone()) {
            return Err(invalid("duplicate graph input"));
        }
        graph.inputs.push(Input {
            id: input.name.clone(),
            shape: input.spec.shape.clone(),
            dtype: input.spec.dtype,
            data: None,
        });
        specs.insert(input.name, input.spec);
    }
    for init in model.initializers {
        // Initializers appearing in graph.input are overridable in ONNX.
        // Treating them as immutable constants would alter the model contract.
        if !ids.insert(init.name.clone()) {
            return Err(invalid("duplicate or overridable initializer unsupported"));
        }
        match init.data {
            Data::Float(spec, values) => {
                if spec.shape.is_empty() {
                    float_scalars.insert(init.name.clone(), (spec.dtype, values[0]));
                }
                graph.inputs.push(Input {
                    id: init.name.clone(),
                    shape: spec.shape.clone(),
                    dtype: spec.dtype,
                    data: Some(values.into_iter().map(Scalar::from_value).collect()),
                });
                specs.insert(init.name, spec);
            }
            Data::Shape(data) => {
                constants.insert(init.name, data);
            }
        }
    }
    if ids.len() > limits.max_inputs {
        return Err(invalid(
            "combined input and initializer count exceeds limit",
        ));
    }
    let mut total = 0usize;
    for spec in specs.values() {
        total = total
            .checked_add(shape_elements(&spec.shape, limits)?)
            .ok_or_else(|| invalid("logical element count overflow"))?;
    }
    for node in model.nodes {
        if !ids.insert(node.output.clone()) {
            return Err(invalid("duplicate ONNX value definition"));
        }
        let dynamic_clip = node.op == "Clip"
            && (node
                .inputs
                .iter()
                .skip(1)
                .any(|id| !id.is_empty() && !float_scalars.contains_key(id))
                || node
                    .inputs
                    .get(1)
                    .and_then(|id| float_scalars.get(id))
                    .zip(node.inputs.get(2).and_then(|id| float_scalars.get(id)))
                    .is_some_and(|((_, lo), (_, hi))| lo > hi));
        let old_inputs = graph.inputs.len();
        let mut composite_sum_id = None;
        let expanded = if dynamic_clip {
            expand_dynamic_clip(
                node,
                &mut specs,
                &mut float_scalars,
                &mut reserved,
                &mut serial,
                &mut graph,
                limits,
            )?
        } else if matches!(
            node.op.as_str(),
            "ReduceL1" | "ReduceL2" | "ReduceSumSquare" | "ReduceLogSum"
        ) {
            let (ops, sum_id) = expand_composite(node, &mut reserved, &mut serial)?;
            composite_sum_id = Some(sum_id);
            ops
        } else if matches!(node.op.as_str(), "Max" | "Min") {
            expand_variadic(node, &mut reserved, &mut serial)?
        } else {
            vec![node]
        };
        if graph
            .inputs
            .len()
            .checked_add(constants.len())
            .is_none_or(|n| n > limits.max_inputs)
        {
            return Err(invalid("expanded combined inputs exceed limit"));
        }
        total = total
            .checked_add(graph.inputs.len() - old_inputs)
            .ok_or_else(|| invalid("logical element count overflow"))?;
        if graph
            .nodes
            .len()
            .checked_add(expanded.len())
            .is_none_or(|n| n > limits.max_nodes)
        {
            return Err(invalid("expanded ONNX nodes exceed limit"));
        }
        for op in expanded {
            let composite_sum = composite_sum_id.as_ref() == Some(&op.output);
            let (mut native, spec) = convert(
                op,
                &specs,
                &constants,
                &float_scalars,
                &mut used_constants,
                limits,
                composite_sum,
            )?;
            total = total
                .checked_add(shape_elements(&spec.shape, limits)?)
                .ok_or_else(|| invalid("logical element count overflow"))?;
            if total > limits.max_total_elements {
                return Err(invalid("logical element budget exceeded"));
            }
            let empty_extrema = matches!(native.op, Operation::Max | Operation::Min)
                && !spec.shape.contains(&0)
                && native.attrs.axes.as_ref().is_some_and(|axes| {
                    let source = &specs[&native.inputs[0]].shape;
                    axes.iter().any(|&d| source[d] == 0)
                });
            if empty_extrema {
                if graph
                    .inputs
                    .len()
                    .checked_add(constants.len())
                    .is_none_or(|n| n >= limits.max_inputs)
                {
                    return Err(invalid("empty extrema identity exceeds graph input budget"));
                }
                let value = if native.op == Operation::Min {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                let scalar = fresh_id(&mut reserved, &mut serial)?;
                total = total
                    .checked_add(1)
                    .ok_or_else(|| invalid("logical element count overflow"))?;
                if total > limits.max_total_elements {
                    return Err(invalid("empty extrema identity logical budget exceeded"));
                }
                specs.insert(
                    scalar.clone(),
                    Spec {
                        shape: vec![],
                        dtype: spec.dtype,
                    },
                );
                graph.inputs.push(Input {
                    id: scalar.clone(),
                    shape: vec![],
                    dtype: spec.dtype,
                    data: Some(vec![Scalar::from_value(value)]),
                });
                native.op = Operation::BroadcastTo;
                native.inputs = vec![scalar];
                native.attrs = Attributes {
                    shape: Some(spec.shape.clone()),
                    ..Default::default()
                };
            }
            specs.insert(native.id.clone(), spec);
            graph.nodes.push(native);
        }
    }
    if used_constants.len() != constants.len() {
        return Err(invalid("unused or unsupported INT64 initializer"));
    }
    let mut declarations = BTreeSet::new();
    for v in model.intermediates {
        if !declarations.insert(v.name.clone()) {
            return Err(invalid("duplicate intermediate ValueInfo"));
        }
        compare_spec(
            specs
                .get(&v.name)
                .ok_or_else(|| invalid("unknown intermediate ValueInfo"))?,
            &v.spec,
            &v.name,
        )?;
    }
    let mut outputs = BTreeSet::new();
    for v in model.outputs {
        if !outputs.insert(v.name.clone()) {
            return Err(invalid("duplicate graph output"));
        }
        compare_spec(
            specs
                .get(&v.name)
                .ok_or_else(|| invalid("unknown graph output"))?,
            &v.spec,
            &v.name,
        )?;
        graph.outputs.push(v.name);
    }
    let validated = aixr_graph::validate(&graph, limits)?;
    for (id, spec) in &specs {
        let v = validated
            .values
            .get(id)
            .ok_or_else(|| invalid("lowered value missing"))?;
        if v.shape != spec.shape || v.dtype != spec.dtype {
            return Err(invalid(
                "native shape inference disagrees with ONNX lowering",
            ));
        }
    }
    Ok(graph)
}
