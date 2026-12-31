//! Strict resident typed Vulkan graph. The optional GPU path never calls
//! the CPU graph executor. Shape and dtype admission precede all uploads.
use crate::{
    bad, Compare, DType, Data, Graph, IntegerBinary, Limits, Literal, Logical, Op, Overflow,
    Result, TensorSet, ValidatedGraph,
};
use aixr_vulkan::{
    GpuTypedTensor, TypedArithmetic, TypedCompare, TypedDType, TypedHostData, TypedLogical,
    TypedOverflow, TypedReduction, TypedReductionLimits, TypedUnary, TypedValues, VulkanBackend,
};
use serde::Serialize;
use std::collections::BTreeMap;

/// Cumulative session-counter deltas measured around this graph call.
/// Callers requiring isolated per-graph accounting must give the graph
/// an exclusive session (no concurrent work through backend clones).
#[derive(Debug, Serialize)]
pub struct TypedVulkanStats {
    pub dispatches: u64,
    pub tensor_upload_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub download_bytes: u64,
    pub validation_download_bytes: u64,
    pub submissions: u64,
}
impl TypedVulkanStats {
    fn delta(before: aixr_vulkan::ExecutionStats, after: aixr_vulkan::ExecutionStats) -> Self {
        Self {
            dispatches: after.dispatches.saturating_sub(before.dispatches),
            tensor_upload_bytes: after
                .tensor_upload_bytes
                .saturating_sub(before.tensor_upload_bytes),
            parameter_upload_bytes: after
                .parameter_upload_bytes
                .saturating_sub(before.parameter_upload_bytes),
            download_bytes: after.download_bytes.saturating_sub(before.download_bytes),
            validation_download_bytes: after
                .validation_download_bytes
                .saturating_sub(before.validation_download_bytes),
            submissions: after.submissions.saturating_sub(before.submissions),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct TypedVulkanReport {
    pub device: &'static str,
    pub adapter_name: String,
    pub adapter_kind: String,
    pub adapter_uuid: [u8; 16],
    pub fallback_used: bool,
    pub executed_nodes: usize,
    pub validated_logical_bytes: usize,
    pub validated_scalar_work: u64,
    /// Conservative sum of resident word payloads for every graph value;
    /// includes alias/empty values' minimum backing, not a physical peak.
    /// Vulkan's allocation ledger independently enforces actual device budgets.
    pub admitted_resident_word_bytes: u64,
    pub stats: TypedVulkanStats,
    pub outputs: TensorSet,
}

fn dtype(dt: DType) -> Result<TypedDType> {
    match dt {
        DType::I32 => Ok(TypedDType::I32),
        DType::U8 => Ok(TypedDType::U8),
        DType::Bool => Ok(TypedDType::Bool),
        _ => Err(bad(format!(
            "typed Vulkan does not support {dt:?}; no CPU fallback"
        ))),
    }
}
fn arithmetic(op: IntegerBinary) -> TypedArithmetic {
    match op {
        IntegerBinary::Add => TypedArithmetic::Add,
        IntegerBinary::Sub => TypedArithmetic::Sub,
        IntegerBinary::Mul => TypedArithmetic::Mul,
        IntegerBinary::Div => TypedArithmetic::Div,
        IntegerBinary::Rem => TypedArithmetic::Rem,
        IntegerBinary::Min => TypedArithmetic::Min,
        IntegerBinary::Max => TypedArithmetic::Max,
    }
}
fn overflow(p: Overflow) -> TypedOverflow {
    match p {
        Overflow::Checked => TypedOverflow::Checked,
        Overflow::Saturating => TypedOverflow::Saturating,
        Overflow::Wrapping => TypedOverflow::Wrapping,
    }
}
fn compare(op: Compare) -> TypedCompare {
    match op {
        Compare::Eq => TypedCompare::Eq,
        Compare::Ne => TypedCompare::Ne,
        Compare::Lt => TypedCompare::Lt,
        Compare::Le => TypedCompare::Le,
        Compare::Gt => TypedCompare::Gt,
        Compare::Ge => TypedCompare::Ge,
    }
}
fn logical(op: Logical) -> TypedLogical {
    match op {
        Logical::And => TypedLogical::And,
        Logical::Or => TypedLogical::Or,
        Logical::Xor => TypedLogical::Xor,
    }
}
fn vk<T>(r: aixr_vulkan::Result<T>) -> Result<T> {
    r.map_err(|e| bad(e.to_string()))
}

struct ReductionRequest {
    axes: Vec<usize>,
    keepdim: bool,
    op: TypedReduction,
    policy: TypedOverflow,
}
fn integer_reduce(op: crate::IntegerReduce) -> TypedReduction {
    match op {
        crate::IntegerReduce::Sum => TypedReduction::Sum,
        crate::IntegerReduce::Product => TypedReduction::Product,
        crate::IntegerReduce::Min => TypedReduction::Min,
        crate::IntegerReduce::Max => TypedReduction::Max,
    }
}
fn bool_reduce(op: crate::BoolReduce) -> TypedReduction {
    match op {
        crate::BoolReduce::All => TypedReduction::All,
        crate::BoolReduce::Any => TypedReduction::Any,
    }
}
fn explicit_axes(axis: Option<usize>, rank: usize) -> Vec<usize> {
    match axis {
        Some(a) => vec![a],
        None => (0..rank).collect(),
    }
}
fn reduction_request(op: &Op, rank: usize) -> Option<ReductionRequest> {
    Some(match *op {
        Op::IntegerReduce {
            op,
            axis,
            overflow: ov,
        } => ReductionRequest {
            axes: explicit_axes(axis, rank),
            keepdim: false,
            op: integer_reduce(op),
            policy: overflow(ov),
        },
        Op::IntegerReduceAxes {
            op,
            ref axes,
            keepdim,
            overflow: ov,
        } => ReductionRequest {
            axes: axes.clone(),
            keepdim,
            op: integer_reduce(op),
            policy: overflow(ov),
        },
        Op::BoolReduce { op, axis } => ReductionRequest {
            axes: explicit_axes(axis, rank),
            keepdim: false,
            op: bool_reduce(op),
            policy: TypedOverflow::Wrapping,
        },
        Op::BoolReduceAxes {
            op,
            ref axes,
            keepdim,
        } => ReductionRequest {
            axes: axes.clone(),
            keepdim,
            op: bool_reduce(op),
            policy: TypedOverflow::Wrapping,
        },
        _ => return None,
    })
}

fn admit(g: &ValidatedGraph, gpu: &VulkanBackend, max_resident_bytes: u64) -> Result<u64> {
    // Fail unsupported operations even if they are dead or empty. Do not
    // run any supported prefix or silently send unsupported nodes to CPU.
    for &i in g.order() {
        let node = &g.graph.nodes[i];
        if !matches!(
            node.op,
            Op::IntegerBinary { .. }
                | Op::IntegerUnary { .. }
                | Op::Compare { .. }
                | Op::Logical { .. }
                | Op::Not
                | Op::Reshape { .. }
                | Op::Broadcast { .. }
                | Op::IntegerReduce { .. }
                | Op::IntegerReduceAxes { .. }
                | Op::BoolReduce { .. }
                | Op::BoolReduceAxes { .. }
        ) {
            return Err(bad(format!(
                "node {}: operation unsupported by strict typed Vulkan; no CPU fallback",
                node.id
            )));
        }
        let input = &g.values[&node.inputs[0]];
        if let Some(request) = reduction_request(&node.op, input.shape.len()) {
            let (shape, _terms) = vk(gpu.validate_typed_reduction(
                &input.shape,
                dtype(input.dtype)?,
                &request.axes,
                request.keepdim,
                request.op,
                TypedReductionLimits::default(),
            ))
            .map_err(|e| bad(format!("node {} reduction preflight: {e}", node.id)))?;
            if shape != g.values[&node.id].shape {
                return Err(bad(
                    "typed Vulkan reduction preflight disagrees with graph metadata",
                ));
            }
        }
    }
    let mut total = 0u64;
    for (id, value) in g.values() {
        dtype(value.dtype).map_err(|e| bad(format!("value {id}: {e}")))?;
        let count = vk(gpu.validate_typed_shape(&value.shape))
            .map_err(|e| bad(format!("value {id}: {e}")))?;
        if count != value.elements {
            return Err(bad(
                "validated element count disagrees with typed GPU preflight",
            ));
        }
        // Every empty tensor may still have a minimum descriptor backing.
        let bytes = u64::try_from(count.max(1))
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| bad("typed Vulkan resident word estimate overflow"))?;
        total = total
            .checked_add(bytes)
            .ok_or_else(|| bad("typed Vulkan cumulative resident word estimate overflow"))?;
        if total > max_resident_bytes {
            return Err(bad("typed Vulkan resident word admission limit exceeded"));
        }
    }
    Ok(total)
}

fn upload(gpu: &VulkanBackend, d: &Data, shape: &[usize]) -> Result<GpuTypedTensor> {
    let host = match d {
        Data::I32(v) => TypedHostData::I32(v),
        Data::U8(v) => TypedHostData::U8(v),
        Data::Bool(v) => TypedHostData::Bool(v),
        _ => return Err(bad("unsupported typed Vulkan data")),
    };
    vk(gpu.upload_typed(host, shape))
}

fn dispatch(gpu: &VulkanBackend, op: &Op, args: &[&GpuTypedTensor]) -> Result<GpuTypedTensor> {
    let a = args[0];
    if let Some(request) = reduction_request(op, a.shape().len()) {
        return vk(gpu.typed_reduce_axes(
            a,
            &request.axes,
            request.keepdim,
            request.op,
            request.policy,
            TypedReductionLimits::default(),
        ));
    }
    let r = match *op {
        Op::IntegerBinary { op, overflow: ov } => {
            gpu.typed_arithmetic(arithmetic(op), overflow(ov), a, args[1])
        }
        Op::IntegerUnary { op, overflow: ov } => gpu.typed_unary(
            match op {
                crate::IntegerUnary::Neg => TypedUnary::Neg,
                crate::IntegerUnary::Abs => TypedUnary::Abs,
            },
            overflow(ov),
            a,
        ),
        Op::Compare { op } => gpu.typed_compare(compare(op), a, args[1]),
        Op::Logical { op } => gpu.typed_logical(logical(op), a, args[1]),
        Op::Not => gpu.typed_not(a),
        Op::Reshape { ref shape } => gpu.typed_reshape(a, shape),
        Op::Broadcast { ref shape } => gpu.typed_broadcast(a, shape),
        _ => return Err(bad("unsupported native typed Vulkan dispatch")),
    };
    vk(r)
}

pub fn execute_vulkan(
    g: &Graph,
    inputs: &TensorSet,
    limits: &Limits,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
) -> Result<TypedVulkanReport> {
    let g = crate::validate(g, limits)?;
    execute_vulkan_validated(&g, inputs, gpu, max_resident_bytes)
}

/// Execute an already validated graph using the explicitly selected real
/// Vulkan context. Supported values stay resident until their last graph
/// consumer. Only graph outputs and 4-byte checked arithmetic status words
/// are downloaded. I64 and all unsupported ops are rejected before upload.
pub fn execute_vulkan_validated(
    g: &ValidatedGraph,
    inputs: &TensorSet,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
) -> Result<TypedVulkanReport> {
    crate::execute::validate_external(g, inputs, None)?;
    let admitted = admit(g, gpu, max_resident_bytes)?;
    let before = gpu.stats();
    // Remaining use count includes output materialization. This metadata
    // map permits deterministic last-consumer retirement. Reshape aliases
    // retain their original storage lease independently of the whole value.
    let mut uses = BTreeMap::new();
    for node in &g.graph.nodes {
        for id in &node.inputs {
            *uses.entry(id.as_str()).or_insert(0usize) += 1;
        }
    }
    for id in &g.graph.outputs {
        *uses.entry(id.as_str()).or_insert(0usize) += 1;
    }
    let mut values = BTreeMap::<&str, GpuTypedTensor>::new();
    for inp in &g.graph.inputs {
        let data = if let Some(d) = &inp.constant {
            d
        } else {
            &inputs[&inp.id].data
        };
        // Unused inputs are validated, not transferred. All nodes (even
        // dead nodes) are still executed exactly once in validated order.
        if uses.get(inp.id.as_str()).copied().unwrap_or(0) != 0 {
            values.insert(&inp.id, upload(gpu, data, &inp.shape)?);
        }
    }
    for &i in g.order() {
        let node = &g.graph.nodes[i];
        let args: Vec<_> = node.inputs.iter().map(|id| &values[id.as_str()]).collect();
        let result =
            dispatch(gpu, &node.op, &args).map_err(|e| bad(format!("node {}: {e}", node.id)))?;
        let meta = &g.values[&node.id];
        if result.shape() != meta.shape || result.dtype() != dtype(meta.dtype)? {
            return Err(bad("typed Vulkan output disagrees with validated graph"));
        }
        for id in &node.inputs {
            let remaining = uses
                .get_mut(id.as_str())
                .ok_or_else(|| bad("missing use count"))?;
            *remaining = remaining
                .checked_sub(1)
                .ok_or_else(|| bad("use count underflow"))?;
            if *remaining == 0 {
                values.remove(id.as_str());
            }
        }
        if uses.get(node.id.as_str()).copied().unwrap_or(0) != 0 {
            values.insert(&node.id, result);
        }
    }
    let mut outputs = TensorSet::new();
    for id in &g.graph.outputs {
        let result = &values[id.as_str()];
        let data = match vk(gpu.download_typed(result))? {
            TypedValues::I32(v) => Data::I32(v),
            TypedValues::U8(v) => Data::U8(v),
            TypedValues::Bool(v) => Data::Bool(v),
        };
        outputs.insert(
            id.clone(),
            Literal {
                shape: result.shape().to_vec(),
                data,
            },
        );
    }
    let after = gpu.stats();
    Ok(TypedVulkanReport {
        device: "vulkan:typed_native",
        adapter_name: gpu.info().name.clone(),
        adapter_kind: format!("{:?}", gpu.info().kind),
        adapter_uuid: gpu.info().uuid,
        fallback_used: false,
        executed_nodes: g.order().len(),
        validated_logical_bytes: g.total_logical_bytes(),
        validated_scalar_work: g.estimated_scalar_work(),
        admitted_resident_word_bytes: admitted,
        stats: TypedVulkanStats::delta(before, after),
        outputs,
    })
}
