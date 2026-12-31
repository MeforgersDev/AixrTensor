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
    AdapterPolicy, AttentionMask, AttentionMaskLayout, AttentionOptions, AttentionShape, BinaryOp,
    DeviceInfo, GpuBuffer, RowReduction, UnaryOp, VulkanBackend,
};
#[path = "vulkan_session.rs"]
mod session;
use session::JobHooks;
pub use session::{
    CacheReport, CancellationToken, JobStatus, SessionJob, SessionSelector, SessionState,
    SessionStatistics, StatsSnapshot, VulkanGraphSession,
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
    BatchedMatmul {
        batches: usize,
        rows: usize,
        inner: usize,
        cols: usize,
    },
    Attention {
        shape: AttentionShape,
        causal: bool,
        scale: Option<f32>,
        mask_layout: Option<AttentionMaskLayout>,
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

fn check_shader_dimensions(node: &str, dims: &[usize]) -> Result<()> {
    if dims.iter().any(|&d| u32::try_from(d).is_err()) {
        return Err(unsupported(node, "shader dimensions exceed u32 indexing"));
    }
    Ok(())
}

// The native graph estimates one score evaluation per query and key. The
// streaming Vulkan shader repeats score work for each extra 64-value tile.
// Account for that additional algorithmic work, not machine instruction count.
fn attention_extra_work(s: AttentionShape) -> Result<u64> {
    let tiles = s.value_width.div_ceil(64).saturating_sub(1);
    let dot_work = s
        .head_width
        .checked_mul(2)
        .and_then(|d| d.checked_add(16))
        .ok_or_else(|| E::Limit("Vulkan attention work overflow".into()))?;
    if tiles == 0 || s.batches == 0 || s.query_rows == 0 || s.key_rows == 0 {
        return Ok(0);
    }
    [s.batches, s.query_rows, s.key_rows, tiles, dot_work]
        .into_iter()
        .try_fold(1u64, |work, d| {
            work.checked_mul(d as u64)
                .ok_or_else(|| E::Limit("Vulkan attention work overflow".into()))
        })
}

/// Preflight all graph operations before touching a device or uploading data.
/// Vulkan subset requires contiguous F32. Batched matmul and attention strictly
/// require matching leading dimensions and attention mask layouts.
fn commands(graph: &Graph, plan: &ValidatedGraph, limits: &Limits) -> Result<Vec<Command>> {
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
    let mut estimated_work = plan.estimated_scalar_work;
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
                let rank = a.shape.len();
                if rank < 2 || b.shape.len() != rank || a.shape[..rank - 2] != b.shape[..rank - 2] {
                    return Err(unsupported(&node.id, "matmul supports rank >= 2 and exactly matching leading dimensions (no vectors or batch broadcasting)"));
                }
                let (rows, inner, cols) = (a.shape[rank - 2], a.shape[rank - 1], b.shape[rank - 1]);
                if rank == 2 {
                    Command::Matmul { rows, inner, cols }
                } else {
                    let batches = dims_product(&a.shape[..rank - 2])?;
                    check_shader_dimensions(&node.id, &[batches, rows, inner, cols])?;
                    Command::BatchedMatmul {
                        batches,
                        rows,
                        inner,
                        cols,
                    }
                }
            }
            Operation::Attention => {
                let k = meta(1)?;
                let v = meta(2)?;
                let rank = a.shape.len();
                if rank < 2
                    || k.shape.len() != rank
                    || v.shape.len() != rank
                    || a.shape[..rank - 2] != k.shape[..rank - 2]
                    || a.shape[..rank - 2] != v.shape[..rank - 2]
                {
                    return Err(unsupported(&node.id, "attention requires identical leading batch/head dimensions (no batch broadcasting)"));
                }
                let leading = &a.shape[..rank - 2];
                let shape = AttentionShape {
                    batches: dims_product(leading)?,
                    query_rows: a.shape[rank - 2],
                    key_rows: k.shape[rank - 2],
                    head_width: a.shape[rank - 1],
                    value_width: v.shape[rank - 1],
                };
                check_shader_dimensions(
                    &node.id,
                    &[
                        shape.batches,
                        shape.query_rows,
                        shape.key_rows,
                        shape.head_width,
                        shape.value_width,
                    ],
                )?;
                let scale = node.attrs.scale.map(|s| s as f32);
                if scale.is_some_and(|s| !s.is_finite() || s < 0.0 || (s != 0.0 && !s.is_normal()))
                {
                    return Err(unsupported(
                        &node.id,
                        "attention scale must be zero or positive normal F32",
                    ));
                }
                let mask_layout = if let Some(mask) = &node.attrs.mask {
                    let shared = [shape.query_rows, shape.key_rows];
                    let mut full = leading.to_vec();
                    full.extend(shared);
                    if mask.shape == shared {
                        Some(AttentionMaskLayout::Shared)
                    } else if mask.shape == full {
                        Some(AttentionMaskLayout::PerBatch)
                    } else {
                        return Err(unsupported(&node.id, "attention mask must be exact [query,key] or full batch dimensions + [query,key]"));
                    }
                } else {
                    None
                };
                estimated_work = estimated_work
                    .checked_add(attention_extra_work(shape)?)
                    .ok_or_else(|| E::Limit("Vulkan work overflow".into()))?;
                if estimated_work > limits.max_scalar_work {
                    return Err(E::Limit(
                        "Vulkan attention value-tile score recomputation exceeds work budget"
                            .into(),
                    ));
                }
                Command::Attention {
                    shape,
                    causal: node.attrs.causal.unwrap_or(false),
                    scale,
                    mask_layout,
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
    execute_vulkan_inner(graph, external, limits, adapter_index, allow_software, None)
}

/// Strict execution with adapter identity atomically checked on the physical
/// handle used for logical-device creation. A reordered adapter fails closed.
pub fn execute_vulkan_expected(
    graph: &Graph,
    external: &TensorSet,
    limits: &Limits,
    adapter_index: usize,
    allow_software: bool,
    expected_uuid: [u8; 16],
) -> Result<RunReport> {
    execute_vulkan_inner(
        graph,
        external,
        limits,
        adapter_index,
        allow_software,
        Some(expected_uuid),
    )
}

struct Prepared {
    validation: ValidatedGraph,
    commands: Vec<Command>,
    resolved: TensorSet,
}
fn prepare(graph: &Graph, external: &TensorSet, limits: &Limits) -> Result<Prepared> {
    let validation = validate(graph, limits)?;
    let commands = commands(graph, &validation, limits)?;
    let resolved = resolve_inputs(graph, external, limits)?;
    Ok(Prepared {
        validation,
        commands,
        resolved,
    })
}

fn execute_vulkan_inner(
    graph: &Graph,
    external: &TensorSet,
    limits: &Limits,
    adapter_index: usize,
    allow_software: bool,
    expected_uuid: Option<[u8; 16]>,
) -> Result<RunReport> {
    let prepared = prepare(graph, external, limits)?;
    let device = format!("vulkan:{adapter_index}");
    let start = Instant::now();
    let policy = if allow_software {
        AdapterPolicy::AnyVulkan
    } else {
        AdapterPolicy::PhysicalGpuOnly
    };
    let backend = match expected_uuid {
        Some(uuid) => VulkanBackend::new_expected_uuid(adapter_index, uuid, policy),
        None => VulkanBackend::new(adapter_index, policy),
    }
    .map_err(|e| match e {
        aixr_vulkan::Error::InvalidAdapterUuid
        | aixr_vulkan::Error::AdapterUuidNotFound(_)
        | aixr_vulkan::Error::AmbiguousAdapterUuid(_)
        | aixr_vulkan::Error::AdapterUuidMismatch { .. } => E::AdapterIdentity(e.to_string()),
        _ => E::Execution {
            node: "device initialization".into(),
            detail: e.to_string(),
        },
    })?;
    execute_prepared(
        graph,
        prepared,
        &backend,
        device,
        start,
        &mut JobHooks::none(),
    )
}

fn execute_prepared(
    graph: &Graph,
    prepared: Prepared,
    backend: &VulkanBackend,
    device: String,
    start: Instant,
    hooks: &mut JobHooks<'_>,
) -> Result<RunReport> {
    let before = StatsSnapshot::from(backend.stats());
    let Prepared {
        validation,
        commands,
        resolved,
    } = prepared;
    let inline: BTreeSet<_> = graph
        .inputs
        .iter()
        .filter(|i| i.data.is_some())
        .map(|i| i.id.as_str())
        .collect();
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
            hooks.check_cancel()?;
            let buffer = hooks.upload(backend, &id, &values, inline.contains(id.as_str()))?;
            buffers.insert(id, buffer);
        }
    }
    let mut trace = Vec::with_capacity(commands.len());
    let mut mask_upload_bytes = 0u64;
    for (&index, command) in validation.node_order.iter().zip(commands) {
        hooks.check_cancel()?;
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
            Command::BatchedMatmul {
                batches,
                rows,
                inner,
                cols,
            } => backend.batched_matmul_buffers(args[0], args[1], batches, rows, inner, cols),
            Command::Attention {
                shape,
                causal,
                scale,
                mask_layout,
            } => {
                let mask = if mask_layout.is_some() {
                    let spec = node
                        .attrs
                        .mask
                        .as_ref()
                        .ok_or_else(|| E::Validation("missing Vulkan attention mask".into()))?;
                    let before = backend.stats().tensor_upload_bytes;
                    let resident =
                        backend
                            .upload_attention_mask(&spec.values)
                            .map_err(|e| E::Execution {
                                node: node.id.clone(),
                                detail: e.to_string(),
                            })?;
                    let after = backend.stats().tensor_upload_bytes;
                    mask_upload_bytes = mask_upload_bytes
                        .checked_add(after.checked_sub(before).ok_or_else(|| {
                            E::Validation("Vulkan upload counter underflow".into())
                        })?)
                        .ok_or_else(|| E::Limit("Vulkan mask transfer counter overflow".into()))?;
                    Some(resident)
                } else {
                    None
                };
                let mask = mask
                    .as_ref()
                    .zip(mask_layout)
                    .map(|(buffer, layout)| AttentionMask { buffer, layout });
                backend.scaled_dot_product_attention_buffers(
                    args[0],
                    args[1],
                    args[2],
                    shape,
                    AttentionOptions {
                        causal,
                        scale,
                        mask,
                    },
                )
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
        hooks.check_cancel()?;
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
    hooks.check_cancel()?;
    let stats = StatsSnapshot::from(backend.stats()).checked_delta(before)?;
    Ok(RunReport {
        schema_version: 1,
        device,
        fallback_used: false,
        vulkan: Some(VulkanReport {
            adapter: adapter_report(backend.info()),
            dispatches: stats.dispatches,
            tensor_upload_bytes: stats.tensor_upload_bytes,
            mask_upload_bytes,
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
        let c = commands(&g, &p, &Limits::default()).unwrap();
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

#[cfg(test)]
mod batched_attention_tests {
    use super::*;
    use crate::schema::{AttentionMaskSpec, Attributes, Input, Node};

    fn input(id: &str, shape: Vec<usize>) -> Input {
        Input {
            id: id.into(),
            shape,
            dtype: FloatType::F32,
            data: None,
        }
    }
    fn attention_graph(q: Vec<usize>, k: Vec<usize>, v: Vec<usize>, attrs: Attributes) -> Graph {
        Graph {
            version: 1,
            inputs: vec![input("Q", q), input("K", k), input("V", v)],
            nodes: vec![Node {
                id: "O".into(),
                op: Operation::Attention,
                inputs: vec!["Q".into(), "K".into(), "V".into()],
                attrs,
            }],
            outputs: vec!["O".into()],
        }
    }
    fn reject_before_device(g: &Graph) {
        let l = Limits::default();
        validate(g, &l).expect("CPU schema must support case");
        let err = execute_vulkan(g, &TensorSet::new(), &l, usize::MAX, false).unwrap_err();
        assert!(matches!(err, E::Unsupported(_)), "{err}");
    }

    #[test]
    fn batch_and_mask_preflight_select_exact_kernel_layouts() {
        let l = Limits::default();
        let g: Graph =
            serde_json::from_str(include_str!("../fixtures/batched_attention.axt.json")).unwrap();
        let plan = validate(&g, &l).unwrap();
        let c = commands(&g, &plan, &l).unwrap();
        assert!(matches!(
            c[0],
            Command::BatchedMatmul {
                batches: 4,
                rows: 2,
                inner: 2,
                cols: 2
            }
        ));
        assert!(matches!(
            c[1],
            Command::Attention {
                shape: AttentionShape {
                    batches: 4,
                    query_rows: 2,
                    key_rows: 3,
                    head_width: 2,
                    value_width: 2
                },
                causal: true,
                scale: None,
                mask_layout: None
            }
        ));
        assert!(matches!(
            c[2],
            Command::Attention {
                mask_layout: Some(AttentionMaskLayout::Shared),
                scale: Some(0.0),
                ..
            }
        ));
        assert!(matches!(
            c[3],
            Command::Attention {
                mask_layout: Some(AttentionMaskLayout::PerBatch),
                scale: Some(1.0),
                ..
            }
        ));
    }
    #[test]
    fn strict_gpu_rejects_native_cpu_batch_broadcast_and_vectors() {
        for (a, b) in [
            (vec![2, 2, 3], vec![1, 3, 2]),
            (vec![2, 3], vec![2, 3, 2]),
            (vec![3], vec![3, 2]),
        ] {
            let g = Graph {
                version: 1,
                inputs: vec![input("A", a), input("B", b)],
                nodes: vec![Node {
                    id: "O".into(),
                    op: Operation::Matmul,
                    inputs: vec!["A".into(), "B".into()],
                    attrs: Attributes::default(),
                }],
                outputs: vec!["O".into()],
            };
            reject_before_device(&g);
        }
        let g = attention_graph(
            vec![2, 2, 3],
            vec![1, 4, 3],
            vec![2, 4, 5],
            Attributes::default(),
        );
        reject_before_device(&g);
    }
    #[test]
    fn strict_gpu_rejects_partial_mask_broadcast_and_subnormal_scale() {
        for mask_shape in [vec![1, 2, 4], vec![2, 1, 4], vec![4]] {
            let len = mask_shape.iter().product();
            let attrs = Attributes {
                mask: Some(AttentionMaskSpec {
                    shape: mask_shape,
                    values: vec![true; len],
                }),
                ..Attributes::default()
            };
            reject_before_device(&attention_graph(
                vec![2, 2, 3],
                vec![2, 4, 3],
                vec![2, 4, 5],
                attrs,
            ));
        }
        let attrs = Attributes {
            scale: Some(f64::from(f32::from_bits(1))),
            ..Attributes::default()
        };
        reject_before_device(&attention_graph(
            vec![2, 2, 3],
            vec![2, 4, 3],
            vec![2, 4, 5],
            attrs,
        ));
    }
    #[test]
    fn tiled_score_recomputation_increases_preflight_work_budget() {
        let g = attention_graph(vec![2, 2], vec![3, 2], vec![3, 129], Attributes::default());
        let unlimited = Limits::default();
        let p = validate(&g, &unlimited).unwrap();
        // 2 extra tiles x 2 queries x 3 keys x (2*2+16)
        assert_eq!(
            attention_extra_work(AttentionShape {
                batches: 1,
                query_rows: 2,
                key_rows: 3,
                head_width: 2,
                value_width: 129
            })
            .unwrap(),
            240
        );
        let l = Limits {
            max_scalar_work: p.estimated_scalar_work + 239,
            ..unlimited
        };
        assert!(matches!(commands(&g, &p, &l), Err(E::Limit(_))));
    }
}
