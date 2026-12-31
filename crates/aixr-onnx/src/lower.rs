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
    validate::{broadcast_shape, matmul_output, shape_elements},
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
    used_constants: &mut BTreeSet<String>,
    limits: &Limits,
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
        Add | Sub | Mul | Div => broadcast_shape(&a.shape, &values[1].shape)?,
        Matmul => matmul_output(&a.shape, &values[1].shape)?.0,
        Softmax | LogSoftmax => {
            attrs.axis = Some(axis(
                take_int(&mut node.attrs, "axis", Some(-1))?,
                a.shape.len(),
            )?);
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
pub(crate) fn lower(model: Model, limits: &Limits) -> Result<Graph> {
    let mut graph = Graph {
        version: 1,
        inputs: Vec::new(),
        nodes: Vec::new(),
        outputs: Vec::new(),
    };
    let mut specs = BTreeMap::new();
    let mut constants = BTreeMap::new();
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
        let (node, spec) = convert(node, &specs, &constants, &mut used_constants, limits)?;
        total = total
            .checked_add(shape_elements(&spec.shape, limits)?)
            .ok_or_else(|| invalid("logical element count overflow"))?;
        if total > limits.max_total_elements {
            return Err(invalid("logical element budget exceeded"));
        }
        specs.insert(node.id.clone(), spec);
        graph.nodes.push(node);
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
