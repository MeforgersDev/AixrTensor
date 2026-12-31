use crate::{
    error::{GraphError as E, Result},
    schema::*,
    validate::{validate, validate_tensor_data, ValidatedGraph, ValueInfo},
};
use aixr_core::{ops, DType, Tensor};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

#[derive(Debug, Serialize)]
pub struct NodeTrace {
    pub id: String,
    pub operation: &'static str,
    pub backend: &'static str,
    pub device: String,
    pub output: ValueInfo,
    pub timing_scope: &'static str,
    pub elapsed_ns: u128,
}

#[derive(Debug, Serialize)]
pub struct VulkanAdapterReport {
    pub name: String,
    pub kind: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub uuid: String,
    pub api_version: u32,
    pub driver_version: u32,
    pub physical_gpu: bool,
}
#[derive(Debug, Serialize)]
pub struct VulkanReport {
    pub adapter: VulkanAdapterReport,
    pub dispatches: u64,
    pub tensor_upload_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub download_bytes: u64,
    pub submissions: u64,
    pub host_submit_wait_ns: u64,
}
#[derive(Debug, Serialize)]
pub struct RunReport {
    pub schema_version: u32,
    pub device: String,
    pub fallback_used: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vulkan: Option<VulkanReport>,
    pub validation: ValidatedGraph,
    pub outputs: TensorSet,
    pub trace: Vec<NodeTrace>,
    pub elapsed_ns: u128,
}

/// Resolve declarations exactly once. Inline and external definitions cannot
/// compete silently; undeclared external values and metadata mismatches fail.
pub fn resolve_inputs(graph: &Graph, external: &TensorSet, limits: &Limits) -> Result<TensorSet> {
    let known: BTreeSet<_> = graph.inputs.iter().map(|i| i.id.as_str()).collect();
    for key in external.keys() {
        if !known.contains(key.as_str()) {
            return Err(E::Validation(format!("undeclared external input {key}")));
        }
    }
    let mut resolved = TensorSet::new();
    for input in &graph.inputs {
        let data = match (&input.data, external.get(&input.id)) {
            (Some(_), Some(_)) => {
                return Err(E::Validation(format!(
                    "both inline and external values supplied for {}",
                    input.id
                )))
            }
            (Some(data), None) => TensorData {
                shape: input.shape.clone(),
                dtype: input.dtype,
                data: data.clone(),
            },
            (None, Some(data)) => {
                if data.shape != input.shape || data.dtype != input.dtype {
                    return Err(E::Validation(format!(
                        "external metadata mismatch for {}",
                        input.id
                    )));
                }
                data.clone()
            }
            (None, None) => {
                return Err(E::Validation(format!(
                    "missing external input {}",
                    input.id
                )))
            }
        };
        validate_tensor_data(&data, limits)?;
        resolved.insert(input.id.clone(), data);
    }
    Ok(resolved)
}

fn tensor_from_data(data: &TensorData) -> aixr_core::Result<Tensor> {
    match data.dtype {
        FloatType::F32 => Tensor::from_f32(
            data.data.iter().map(|n| n.value() as f32).collect(),
            &data.shape,
        ),
        FloatType::F64 => {
            Tensor::from_f64(data.data.iter().map(|n| n.value()).collect(), &data.shape)
        }
    }
}

fn data_from_tensor(tensor: &Tensor) -> Result<TensorData> {
    let dtype = match tensor.dtype() {
        DType::F32 => FloatType::F32,
        DType::F64 => FloatType::F64,
        #[allow(unreachable_patterns)]
        _ => {
            return Err(E::Unsupported(
                "graph output is not an F32 or F64 tensor".into(),
            ))
        }
    };
    let data = tensor
        .to_vec_f64()
        .map_err(|err| E::Execution {
            node: "readback".into(),
            detail: err.to_string(),
        })?
        .into_iter()
        .map(Scalar::from_value)
        .collect();
    Ok(TensorData {
        shape: tensor.shape().to_vec(),
        dtype,
        data,
    })
}

fn execute_node(node: &Node, args: &[&Tensor]) -> Result<Tensor> {
    use Operation::*;
    let a = args[0];
    let attr = &node.attrs;
    let missing = |name: &str| {
        E::Validation(format!(
            "node {} missing prevalidated attribute {name}",
            node.id
        ))
    };
    // No unchecked attribute reads from JSON. Validation determines arity and
    // allowed attributes before this step is reachable.
    let result = match node.op {
        Add => ops::add(a, args[1]),
        Sub => ops::sub(a, args[1]),
        Mul => ops::mul(a, args[1]),
        Div => ops::div(a, args[1]),
        Matmul => ops::matmul(a, args[1]),
        Neg => ops::neg(a),
        Abs => ops::abs(a),
        Exp => ops::exp(a),
        Log => ops::log(a),
        Sqrt => ops::sqrt(a),
        Relu => ops::relu(a),
        Sigmoid => ops::sigmoid(a),
        Tanh => ops::tanh(a),
        Sum => ops::sum(
            a,
            attr.axes.as_deref().ok_or_else(|| missing("axes"))?,
            attr.keepdim.unwrap_or(false),
        ),
        Mean => ops::mean(
            a,
            attr.axes.as_deref().ok_or_else(|| missing("axes"))?,
            attr.keepdim.unwrap_or(false),
        ),
        Max => ops::max(
            a,
            attr.axes.as_deref().ok_or_else(|| missing("axes"))?,
            attr.keepdim.unwrap_or(false),
        ),
        Min => ops::min(
            a,
            attr.axes.as_deref().ok_or_else(|| missing("axes"))?,
            attr.keepdim.unwrap_or(false),
        ),
        Softmax => ops::softmax(a, attr.axis.ok_or_else(|| missing("axis"))?),
        Reshape => a.reshape(attr.shape.as_deref().ok_or_else(|| missing("shape"))?),
        Permute => a.permute(attr.axes.as_deref().ok_or_else(|| missing("axes"))?),
        Transpose => {
            let axes = attr.axes.as_deref().ok_or_else(|| missing("axes"))?;
            a.transpose(axes[0], axes[1])
        }
        BroadcastTo => a.broadcast_to(attr.shape.as_deref().ok_or_else(|| missing("shape"))?),
        Slice => a.slice(
            attr.axis.ok_or_else(|| missing("axis"))?,
            attr.start.ok_or_else(|| missing("start"))?,
            attr.end.ok_or_else(|| missing("end"))?,
            attr.step.unwrap_or(1),
        ),
        Contiguous => a.contiguous(),
        Cast => a.cast(attr.dtype.ok_or_else(|| missing("dtype"))?.core()),
    };
    result.map_err(|err| E::Execution {
        node: node.id.clone(),
        detail: err.to_string(),
    })
}

/// Run every declared node using real aixr-core CPU operations.
/// Input lifetimes are counted per edge; a value is released immediately after
/// its last consumer unless it was requested as an output. Views retain their
/// underlying storage through the core storage ownership contract.
pub fn execute(graph: &Graph, external: &TensorSet, limits: &Limits) -> Result<RunReport> {
    let validation = validate(graph, limits)?;
    let resolved = resolve_inputs(graph, external, limits)?;
    let started = Instant::now();
    let outputs: BTreeSet<&str> = graph.outputs.iter().map(String::as_str).collect();
    let mut pending: BTreeMap<String, usize> = BTreeMap::new();
    for node in &graph.nodes {
        for id in &node.inputs {
            *pending.entry(id.clone()).or_default() += 1;
        }
    }
    let mut tensors: BTreeMap<String, Tensor> = BTreeMap::new();
    for (id, data) in resolved {
        let tensor = tensor_from_data(&data).map_err(|err| E::Execution {
            node: id.clone(),
            detail: err.to_string(),
        })?;
        if pending.contains_key(&id) || outputs.contains(id.as_str()) {
            tensors.insert(id, tensor);
        }
    }
    let mut trace = Vec::with_capacity(graph.nodes.len());
    for &i in &validation.node_order {
        let node = &graph.nodes[i];
        let args: Vec<_> = node
            .inputs
            .iter()
            .map(|id| {
                tensors.get(id).ok_or_else(|| E::Execution {
                    node: node.id.clone(),
                    detail: format!("missing in-flight tensor {id}"),
                })
            })
            .collect::<Result<_>>()?;
        let timer = Instant::now();
        let tensor = execute_node(node, &args)?;
        let elapsed_ns = timer.elapsed().as_nanos();
        let expected = validation
            .values
            .get(&node.id)
            .ok_or_else(|| E::Validation("inferred output not found".into()))?;
        if tensor.shape() != expected.shape.as_slice()
            || tensor.dtype() != expected.dtype.core()
            || tensor.numel() != expected.elements
            || tensor.is_contiguous() != expected.contiguous
        {
            return Err(E::Execution {
                node: node.id.clone(),
                detail: "kernel output metadata disagrees with graph inference".into(),
            });
        }
        trace.push(NodeTrace {
            id: node.id.clone(),
            operation: node.op.name(),
            backend: "aixr-core native CPU",
            device: "cpu".into(),
            output: expected.clone(),
            timing_scope: "host_wall_cpu_operator",
            elapsed_ns,
        });
        if pending.contains_key(&node.id) || outputs.contains(node.id.as_str()) {
            tensors.insert(node.id.clone(), tensor);
        }
        for id in &node.inputs {
            if let Some(uses) = pending.get_mut(id) {
                *uses = uses
                    .checked_sub(1)
                    .ok_or_else(|| E::Validation("liveness counter underflow".into()))?;
                if *uses == 0 {
                    pending.remove(id);
                    if !outputs.contains(id.as_str()) {
                        tensors.remove(id);
                    }
                }
            } else {
                return Err(E::Validation("missing liveness counter".into()));
            }
        }
    }
    let mut result = TensorSet::new();
    for id in &graph.outputs {
        let value = tensors.get(id).ok_or_else(|| E::Execution {
            node: id.clone(),
            detail: "missing requested output".into(),
        })?;
        result.insert(id.clone(), data_from_tensor(value)?);
    }
    Ok(RunReport {
        schema_version: 1,
        device: "cpu".into(),
        fallback_used: false,
        vulkan: None,
        validation,
        outputs: result,
        trace,
        elapsed_ns: started.elapsed().as_nanos(),
    })
}
