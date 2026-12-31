//! Optional native Vulkan graph execution. No CPU computation or CPU fallback:
//! all supported graph nodes dispatch the real Vulkan backend. Host reads occur
//! only when uploading declared inputs and downloading requested outputs.
use crate::{
    error::{GraphError as E, Result},
    execute::{resolve_inputs, NodeTrace, RunReport, VulkanAdapterReport, VulkanReport},
    schema::{FloatType, Graph, Limits, Operation, Scalar, TensorData, TensorSet},
    validate::{validate, ValidatedGraph},
};
use aixr_vulkan::{
    AdapterPolicy, BinaryOp, DeviceInfo, GpuBuffer, RowReduction, UnaryOp, VulkanBackend,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    time::Instant,
};

#[derive(Debug, Copy, Clone)]
enum Command {
    Binary(BinaryOp),
    Unary(UnaryOp),
    Matmul {
        rows: usize,
        inner: usize,
        cols: usize,
    },
    Bias {
        matrix: usize,
        bias: usize,
        rows: usize,
        cols: usize,
    },
    Reduce {
        rows: usize,
        cols: usize,
        op: RowReduction,
    },
    Softmax {
        rows: usize,
        cols: usize,
        logarithmic: bool,
    },
    Norm {
        rows: usize,
        cols: usize,
        epsilon: f32,
        rms: bool,
    },
}

fn unsupported(node: &str, reason: &str) -> E {
    E::Unsupported(format!("Vulkan node {node}: {reason}"))
}

fn dims_product(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |count, &n| count.checked_mul(n))
        .ok_or_else(|| E::Limit("Vulkan row shape overflow".into()))
}

/// Preflight all graph operations before touching a device or uploading data.
/// This first Vulkan subset is contiguous F32, rank-2 matmul, same-shaped
/// binary operations, a true matrix + rank-1 bias shader, and unary ops.
fn commands(graph: &Graph, plan: &ValidatedGraph) -> Result<Vec<Command>> {
    if plan
        .values
        .values()
        .any(|value| value.dtype != FloatType::F32)
    {
        return Err(E::Unsupported(
            "Vulkan graph execution supports only F32 values".into(),
        ));
    }
    if plan.values.values().any(|value| !value.contiguous) {
        return Err(E::Unsupported(
            "Vulkan graph execution requires contiguous values".into(),
        ));
    }
    let mut result = Vec::with_capacity(plan.node_order.len());
    for &i in &plan.node_order {
        let node = &graph.nodes[i];
        let meta = |arg: usize| {
            plan.values
                .get(&node.inputs[arg])
                .ok_or_else(|| E::Validation("missing Vulkan input metadata".into()))
        };
        let a = meta(0)?;
        let command = match node.op {
            Operation::Matmul => {
                let b = meta(1)?;
                if a.shape.len() != 2 || b.shape.len() != 2 {
                    return Err(unsupported(&node.id, "matmul requires two rank-2 inputs"));
                }
                Command::Matmul {
                    rows: a.shape[0],
                    inner: a.shape[1],
                    cols: b.shape[1],
                }
            }
            Operation::Add | Operation::Sub | Operation::Mul | Operation::Div => {
                let b = meta(1)?;
                if a.shape == b.shape {
                    Command::Binary(match node.op {
                        Operation::Add => BinaryOp::Add,
                        Operation::Sub => BinaryOp::Sub,
                        Operation::Mul => BinaryOp::Mul,
                        _ => BinaryOp::Div,
                    })
                } else if node.op == Operation::Add
                    && a.shape.len() == 2
                    && b.shape.len() == 1
                    && a.shape[1] == b.shape[0]
                {
                    Command::Bias {
                        matrix: 0,
                        bias: 1,
                        rows: a.shape[0],
                        cols: a.shape[1],
                    }
                } else if node.op == Operation::Add
                    && b.shape.len() == 2
                    && a.shape.len() == 1
                    && b.shape[1] == a.shape[0]
                {
                    Command::Bias {
                        matrix: 1,
                        bias: 0,
                        rows: b.shape[0],
                        cols: b.shape[1],
                    }
                } else {
                    return Err(unsupported(
                        &node.id,
                        "only equal shapes or row broadcast Add bias supported",
                    ));
                }
            }
            Operation::Neg => Command::Unary(UnaryOp::Neg),
            Operation::Abs => Command::Unary(UnaryOp::Abs),
            Operation::Relu => Command::Unary(UnaryOp::Relu),
            Operation::Exp => Command::Unary(UnaryOp::Exp),
            Operation::Log => Command::Unary(UnaryOp::Log),
            Operation::Sqrt => Command::Unary(UnaryOp::Sqrt),
            Operation::Tanh => Command::Unary(UnaryOp::Tanh),
            Operation::Sigmoid => Command::Unary(UnaryOp::Sigmoid),
            Operation::Sum | Operation::Mean | Operation::Max | Operation::Min => {
                let rank = a.shape.len();
                if rank == 0 || node.attrs.axes.as_deref() != Some(&[rank - 1][..]) {
                    return Err(unsupported(
                        &node.id,
                        "Vulkan reductions support exactly the last axis",
                    ));
                }
                Command::Reduce {
                    rows: dims_product(&a.shape[..rank - 1])?,
                    cols: a.shape[rank - 1],
                    op: match node.op {
                        Operation::Sum => RowReduction::Sum,
                        Operation::Mean => RowReduction::Mean,
                        Operation::Max => RowReduction::Max,
                        _ => RowReduction::Min,
                    },
                }
            }
            Operation::Softmax | Operation::LogSoftmax => {
                let rank = a.shape.len();
                if rank == 0 || node.attrs.axis != Some(rank - 1) {
                    return Err(unsupported(
                        &node.id,
                        "Vulkan softmax supports only the last axis",
                    ));
                }
                Command::Softmax {
                    rows: dims_product(&a.shape[..rank - 1])?,
                    cols: a.shape[rank - 1],
                    logarithmic: node.op == Operation::LogSoftmax,
                }
            }
            Operation::LayerNorm | Operation::RmsNorm => {
                if node.inputs.len() != 1 {
                    return Err(unsupported(
                        &node.id,
                        "Vulkan normalization currently supports no affine scale or bias",
                    ));
                }
                let axes = node
                    .attrs
                    .trailing_axes
                    .ok_or_else(|| unsupported(&node.id, "missing norm trailing_axes"))?;
                let cut = a.shape.len() - axes;
                let epsilon = node
                    .attrs
                    .epsilon
                    .ok_or_else(|| unsupported(&node.id, "missing norm epsilon"))?
                    as f32;
                if !epsilon.is_normal() || epsilon <= 0.0 {
                    return Err(unsupported(
                        &node.id,
                        "Vulkan norm requires a positive normal F32 epsilon",
                    ));
                }
                Command::Norm {
                    rows: dims_product(&a.shape[..cut])?,
                    cols: dims_product(&a.shape[cut..])?,
                    epsilon,
                    rms: node.op == Operation::RmsNorm,
                }
            }
            other => return Err(unsupported(&node.id, other.name())),
        };
        result.push(command);
    }
    Ok(result)
}

pub fn adapter_report(info: &DeviceInfo) -> VulkanAdapterReport {
    VulkanAdapterReport {
        name: info.name.clone(),
        kind: format!("{:?}", info.kind),
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        uuid: info.uuid.iter().map(|b| format!("{b:02x}")).collect(),
        api_version: info.api_version,
        driver_version: info.driver_version,
        physical_gpu: info.kind.is_physical_gpu(),
    }
}

pub fn execute_vulkan(
    graph: &Graph,
    external: &TensorSet,
    limits: &Limits,
    adapter_index: usize,
    allow_software: bool,
) -> Result<RunReport> {
    let validation = validate(graph, limits)?;
    let commands = commands(graph, &validation)?;
    let resolved = resolve_inputs(graph, external, limits)?;
    let device = format!("vulkan:{adapter_index}");
    let start = Instant::now();
    let policy = if allow_software {
        AdapterPolicy::AnyVulkan
    } else {
        AdapterPolicy::PhysicalGpuOnly
    };
    let backend = VulkanBackend::new(adapter_index, policy).map_err(|e| E::Execution {
        node: "device initialization".into(),
        detail: e.to_string(),
    })?;
    let keep: BTreeSet<_> = graph.outputs.iter().map(String::as_str).collect();
    let mut pending: BTreeMap<String, usize> = BTreeMap::new();
    for node in &graph.nodes {
        for id in &node.inputs {
            *pending.entry(id.clone()).or_default() += 1;
        }
    }
    let mut buffers: BTreeMap<String, GpuBuffer> = BTreeMap::new();
    for (id, tensor) in resolved {
        if pending.contains_key(&id) || keep.contains(id.as_str()) {
            let values: Vec<f32> = tensor.data.iter().map(|s| s.value() as f32).collect();
            let buffer = backend.upload(&values).map_err(|e| E::Execution {
                node: id.clone(),
                detail: e.to_string(),
            })?;
            buffers.insert(id, buffer);
        }
    }
    let mut trace = Vec::with_capacity(commands.len());
    for (&index, command) in validation.node_order.iter().zip(commands) {
        let node = &graph.nodes[index];
        let args: Vec<_> = node
            .inputs
            .iter()
            .map(|id| {
                buffers.get(id).ok_or_else(|| E::Execution {
                    node: node.id.clone(),
                    detail: format!("missing resident buffer {id}"),
                })
            })
            .collect::<Result<_>>()?;
        let timer = Instant::now();
        let value = match command {
            Command::Binary(op) => backend.binary_buffers(op, args[0], args[1]),
            Command::Unary(op) => backend.unary_buffer(op, args[0]),
            Command::Matmul { rows, inner, cols } => {
                backend.matmul_buffers(args[0], args[1], rows, inner, cols)
            }
            Command::Bias {
                matrix,
                bias,
                rows,
                cols,
            } => backend.add_bias_buffers(args[matrix], args[bias], rows, cols),
            Command::Reduce { rows, cols, op } => {
                backend.reduce_rows_buffer(args[0], rows, cols, op)
            }
            Command::Softmax {
                rows,
                cols,
                logarithmic,
            } => {
                if logarithmic {
                    backend.log_softmax_rows_buffer(args[0], rows, cols)
                } else {
                    backend.softmax_rows_buffer(args[0], rows, cols)
                }
            }
            Command::Norm {
                rows,
                cols,
                epsilon,
                rms,
            } => {
                if rms {
                    backend.rms_norm_rows_buffer(args[0], rows, cols, epsilon)
                } else {
                    backend.layer_norm_rows_buffer(args[0], rows, cols, epsilon)
                }
            }
        }
        .map_err(|e| E::Execution {
            node: node.id.clone(),
            detail: e.to_string(),
        })?;
        let elapsed_ns = timer.elapsed().as_nanos();
        let expected = validation
            .values
            .get(&node.id)
            .ok_or_else(|| E::Validation("missing Vulkan expected shape".into()))?;
        if value.len() != expected.elements {
            return Err(E::Execution {
                node: node.id.clone(),
                detail: "buffer element count mismatch".into(),
            });
        }
        trace.push(NodeTrace {
            id: node.id.clone(),
            operation: node.op.name(),
            backend: "aixr-vulkan native Vulkan",
            device: device.clone(),
            output: expected.clone(),
            elapsed_ns,
            timing_scope: "host_wall_synchronous_vulkan_operator_including_fence_not_gpu_timestamp",
        });
        if pending.contains_key(&node.id) || keep.contains(node.id.as_str()) {
            buffers.insert(node.id.clone(), value);
        }
        for id in &node.inputs {
            let n = pending
                .get_mut(id)
                .ok_or_else(|| E::Validation("missing Vulkan liveness counter".into()))?;
            *n = n
                .checked_sub(1)
                .ok_or_else(|| E::Validation("Vulkan liveness underflow".into()))?;
            if *n == 0 {
                pending.remove(id);
                if !keep.contains(id.as_str()) {
                    buffers.remove(id);
                }
            }
        }
    }
    let mut outputs = TensorSet::new();
    for id in &graph.outputs {
        let buffer = buffers.get(id).ok_or_else(|| E::Execution {
            node: id.clone(),
            detail: "missing requested Vulkan output".into(),
        })?;
        let values = backend.download(buffer).map_err(|e| E::Execution {
            node: id.clone(),
            detail: e.to_string(),
        })?;
        let shape = validation
            .values
            .get(id)
            .ok_or_else(|| E::Validation("missing output shape".into()))?
            .shape
            .clone();
        outputs.insert(
            id.clone(),
            TensorData {
                shape,
                dtype: FloatType::F32,
                data: values
                    .into_iter()
                    .map(|v| Scalar::from_value(f64::from(v)))
                    .collect(),
            },
        );
    }
    let stats = backend.stats();
    Ok(RunReport {
        schema_version: 1,
        device,
        fallback_used: false,
        vulkan: Some(VulkanReport {
            adapter: adapter_report(backend.info()),
            dispatches: stats.dispatches,
            tensor_upload_bytes: stats.tensor_upload_bytes,
            parameter_upload_bytes: stats.parameter_upload_bytes,
            download_bytes: stats.download_bytes,
            submissions: stats.submissions,
            host_submit_wait_ns: stats.host_submit_wait_ns,
        }),
        validation,
        outputs,
        trace,
        elapsed_ns: start.elapsed().as_nanos(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{Attributes, Input, Node};
    fn test_graph() -> Graph {
        Graph {
            version: 1,
            inputs: vec![
                Input {
                    id: "A".into(),
                    shape: vec![2, 3],
                    dtype: FloatType::F32,
                    data: None,
                },
                Input {
                    id: "B".into(),
                    shape: vec![3, 2],
                    dtype: FloatType::F32,
                    data: None,
                },
                Input {
                    id: "bias".into(),
                    shape: vec![2],
                    dtype: FloatType::F32,
                    data: None,
                },
            ],
            nodes: vec![
                Node {
                    id: "C".into(),
                    op: Operation::Matmul,
                    inputs: vec!["A".into(), "B".into()],
                    attrs: Attributes::default(),
                },
                Node {
                    id: "D".into(),
                    op: Operation::Add,
                    inputs: vec!["C".into(), "bias".into()],
                    attrs: Attributes::default(),
                },
                Node {
                    id: "E".into(),
                    op: Operation::Relu,
                    inputs: vec!["D".into()],
                    attrs: Attributes::default(),
                },
            ],
            outputs: vec!["E".into()],
        }
    }
    #[test]
    fn preflight_selects_matmul_real_bias_and_relu() {
        let g = test_graph();
        let p = validate(&g, &Limits::default()).unwrap();
        let c = commands(&g, &p).unwrap();
        assert!(matches!(
            c[0],
            Command::Matmul {
                rows: 2,
                inner: 3,
                cols: 2
            }
        ));
        assert!(matches!(
            c[1],
            Command::Bias {
                matrix: 0,
                bias: 1,
                rows: 2,
                cols: 2
            }
        ));
        assert!(matches!(c[2], Command::Unary(UnaryOp::Relu)));
    }
    #[test]
    fn unsupported_graph_shape_and_dtype_rejected_before_upload() {
        let mut g = test_graph();
        g.inputs[0].dtype = FloatType::F64;
        // Device index intentionally invalid; unsupported graph must fail before
        // device creation or missing external-input resolution.
        let err = execute_vulkan(&g, &TensorSet::new(), &Limits::default(), usize::MAX, false)
            .unwrap_err();
        assert!(matches!(err, E::Unsupported(_)));
        let mut g = test_graph();
        g.nodes[1].op = Operation::Mul;
        let err = execute_vulkan(&g, &TensorSet::new(), &Limits::default(), usize::MAX, false)
            .unwrap_err();
        assert!(matches!(err, E::Unsupported(_)));
    }
}
