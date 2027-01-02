//! Strict resident typed Vulkan graph. The optional GPU path never calls
//! the CPU graph executor. Shape and dtype admission precede all uploads.
use crate::{
    bad, CastMode, Compare, DType, Data, Graph, IntegerBinary, Limits, Literal, Logical, Op,
    Overflow, Result, TensorSet, ValidatedGraph,
};
use aixr_vulkan::{
    BinaryOp, GpuTypedTensor, RowReduction, TypedArithmetic, TypedCompare, TypedDType,
    TypedHostData, TypedLogical, TypedOverflow, TypedReduction, TypedReductionLimits, TypedScatter,
    TypedUnary, TypedValues, UnaryOp, VulkanBackend,
};
use serde::Serialize;
use std::collections::BTreeMap;
mod fusion;
pub use fusion::FusionReport;

/// Cumulative session-counter deltas measured around this graph call.
/// Callers requiring isolated per-graph accounting must give the graph
/// an exclusive session (no concurrent work through backend clones).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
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
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native_fence: Option<crate::TypedFenceEvidence>,
    pub outputs: TensorSet,
}

fn dtype(dt: DType) -> Result<TypedDType> {
    match dt {
        DType::I32 => Ok(TypedDType::I32),
        DType::I64 => Ok(TypedDType::I64),
        DType::U8 => Ok(TypedDType::U8),
        DType::Bool => Ok(TypedDType::Bool),
        DType::F32 => Ok(TypedDType::F32),
        DType::F64 => Ok(TypedDType::F64),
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

fn f32_binary(op: crate::Binary) -> BinaryOp {
    match op {
        crate::Binary::Add => BinaryOp::Add,
        crate::Binary::Sub => BinaryOp::Sub,
        crate::Binary::Mul => BinaryOp::Mul,
        crate::Binary::Div => BinaryOp::Div,
        crate::Binary::Min => BinaryOp::Minimum,
        crate::Binary::Max => BinaryOp::Maximum,
    }
}
fn f32_unary(op: crate::FloatUnary) -> Result<UnaryOp> {
    use crate::FloatUnary::*;
    Ok(match op {
        Neg => UnaryOp::Neg,
        Abs => UnaryOp::Abs,
        Relu => UnaryOp::Relu,
        Exp => UnaryOp::Exp,
        Log => UnaryOp::Log,
        Sqrt => UnaryOp::Sqrt,
        Tanh => UnaryOp::Tanh,
        Sigmoid => UnaryOp::Sigmoid,
        _ => return Err(bad("unsupported native F32 unary rule")),
    })
}
fn f32_reduce(op: crate::FloatReduce) -> RowReduction {
    match op {
        crate::FloatReduce::Sum => RowReduction::Sum,
        crate::FloatReduce::Mean => RowReduction::Mean,
        crate::FloatReduce::Min => RowReduction::Min,
        crate::FloatReduce::Max => RowReduction::Max,
    }
}
fn float_reduction(op: &Op, rank: usize) -> Option<(Vec<usize>, bool, RowReduction)> {
    match op {
        Op::FloatReduce { op, axis } => Some((
            axis.map(|a| vec![a]).unwrap_or_else(|| (0..rank).collect()),
            false,
            f32_reduce(*op),
        )),
        Op::FloatReduceAxes { op, axes, keepdim } => {
            Some((axes.clone(), *keepdim, f32_reduce(*op)))
        }
        _ => None,
    }
}

pub fn validate_vulkan(
    g: &ValidatedGraph,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
) -> Result<u64> {
    let mut bridge_extra = 0u64;
    // Fail unsupported operations even if they are dead or empty. Do not
    // run any supported prefix or silently send unsupported nodes to CPU.
    for &i in g.order() {
        let node = &g.graph.nodes[i];
        if !matches!(
            node.op,
            Op::IntegerBinary { .. }
                | Op::FloatBinary { .. }
                | Op::FloatUnary { .. }
                | Op::FloatReduce { .. }
                | Op::FloatReduceAxes { .. }
                | Op::FloatMatmul
                | Op::IntegerMatmul { .. }
                | Op::Cast { .. }
                | Op::Permute { .. }
                | Op::Slice { .. }
                | Op::Gather { .. }
                | Op::GatherAxis { .. }
                | Op::IndexSelect { .. }
                | Op::GatherNd { .. }
                | Op::IntegerScatterAdd { .. }
                | Op::ScatterSet { .. }
                | Op::IntegerScatterNdAdd { .. }
                | Op::ScatterNdSet { .. }
                | Op::IntegerUnary { .. }
                | Op::Compare { .. }
                | Op::Select
                | Op::Triangular { .. }
                | Op::OneHot { .. }
                | Op::IntegerRange { .. }
                | Op::FloatRange { .. }
                | Op::CumulativeSum { .. }
                | Op::Concat { .. }
                | Op::Stack { .. }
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
        let native_float = input.dtype.is_float()
            && matches!(
                node.op,
                Op::FloatBinary { .. }
                    | Op::FloatUnary { .. }
                    | Op::FloatReduce { .. }
                    | Op::FloatReduceAxes { .. }
                    | Op::FloatMatmul
            );
        if input.dtype.is_float()
            && !native_float
            && !matches!(
                node.op,
                Op::Cast { .. }
                    | Op::Reshape { .. }
                    | Op::Broadcast { .. }
                    | Op::Permute { .. }
                    | Op::Slice { .. }
                    | Op::Gather { .. }
                    | Op::GatherAxis { .. }
                    | Op::IndexSelect { .. }
                    | Op::GatherNd { .. }
                    | Op::Compare { .. }
                    | Op::Triangular { .. }
                    | Op::CumulativeSum { .. }
                    | Op::FloatRange { .. }
                    | Op::Concat { .. }
                    | Op::Stack { .. }
            )
        {
            return Err(bad(format!(
                "node {}: floating typed operation unsupported; no CPU fallback",
                node.id
            )));
        }
        if let Some((axes, keepdim, op)) = float_reduction(&node.op, input.shape.len()) {
            let shape = if input.dtype == DType::F64 {
                vk(gpu.validate_typed_f64_reduction(
                    &input.shape,
                    &axes,
                    keepdim,
                    op,
                    TypedReductionLimits::default(),
                ))?
            } else {
                vk(gpu.validate_typed_f32_reduction(
                    &input.shape,
                    &axes,
                    keepdim,
                    op,
                    TypedReductionLimits::default(),
                ))?
            };
            if shape != g.values[&node.id].shape {
                return Err(bad("native F32 reduction preflight metadata mismatch"));
            }
            // Native permutation materializes one extra lease when the
            // reduced axes are not already a contiguous trailing suffix.
            let mut sorted = axes.clone();
            sorted.sort_unstable();
            if input.dtype == DType::F32
                && !sorted
                    .iter()
                    .copied()
                    .eq(input.shape.len() - sorted.len()..input.shape.len())
            {
                bridge_extra = bridge_extra
                    .checked_add(vk(
                        TypedDType::F32.resident_bytes_for(input.elements.max(1))
                    )?)
                    .ok_or_else(|| bad("F32 bridge resident estimate overflow"))?;
            }
        }
        let layout_shape = match &node.op {
            Op::FloatBinary { op } => {
                let rhs = &g.values[&node.inputs[1]];
                if input.dtype == DType::F64 {
                    Some(vk(gpu.validate_typed_f64_binary(
                        &input.shape,
                        &rhs.shape,
                        f32_binary(*op),
                    ))?)
                } else {
                    let shape = vk(gpu.validate_typed_f32_binary(
                        &input.shape,
                        &rhs.shape,
                        f32_binary(*op),
                    ))?;
                    let bytes =
                        vk(TypedDType::F32.resident_bytes_for(g.values[&node.id].elements.max(1)))?;
                    for source in [input, rhs] {
                        if source.shape != shape {
                            bridge_extra = bridge_extra
                                .checked_add(bytes)
                                .ok_or_else(|| bad("F32 bridge resident estimate overflow"))?;
                        }
                    }
                    Some(shape)
                }
            }
            Op::FloatUnary { op } => {
                let op = f32_unary(*op)?;
                if input.dtype == DType::F64 {
                    vk(gpu.validate_typed_f64_unary(&input.shape, op))?;
                } else {
                    vk(gpu.validate_typed_f32_unary(&input.shape))?;
                }
                Some(input.shape.clone())
            }
            Op::Compare { .. } if input.dtype.is_float() => {
                let rhs = &g.values[&node.inputs[1]];
                Some(vk(gpu.validate_typed_float_compare(
                    &input.shape,
                    &rhs.shape,
                    dtype(input.dtype)?,
                ))?)
            }
            Op::FloatRange { len, bits } => {
                if *len == 0 {
                    bridge_extra = bridge_extra
                        .checked_add(4)
                        .ok_or_else(|| bad("empty range validation budget overflow"))?;
                }
                Some(vk(gpu.validate_typed_float_range(
                    &input.shape,
                    dtype(input.dtype)?,
                    *len,
                    *bits,
                ))?)
            }
            Op::IntegerRange { len } => {
                if *len == 0 {
                    bridge_extra = bridge_extra
                        .checked_add(4)
                        .ok_or_else(|| bad("empty range validation budget overflow"))?;
                }
                Some(vk(gpu.validate_typed_integer_range(
                    &input.shape,
                    dtype(input.dtype)?,
                    *len,
                ))?)
            }
            Op::OneHot { depth, axis } => {
                let payload = &g.values[&node.inputs[1]];
                Some(vk(gpu.validate_typed_one_hot(
                    &input.shape,
                    dtype(input.dtype)?,
                    &payload.shape,
                    dtype(payload.dtype)?,
                    *depth,
                    *axis,
                ))?)
            }
            Op::Triangular { .. } => {
                let diagonal = &g.values[&node.inputs[1]];
                Some(vk(gpu.validate_typed_triangular(
                    &input.shape,
                    &diagonal.shape,
                    dtype(diagonal.dtype)?,
                    dtype(input.dtype)?,
                ))?)
            }
            Op::CumulativeSum { leading_axes, .. } => {
                if input.elements == 0 {
                    bridge_extra = bridge_extra
                        .checked_add(4)
                        .ok_or_else(|| bad("empty scan validation budget overflow"))?;
                }
                let axis = &g.values[&node.inputs[1]];
                Some(vk(gpu.validate_typed_cumulative_sum(
                    &input.shape,
                    &axis.shape,
                    dtype(axis.dtype)?,
                    dtype(input.dtype)?,
                    *leading_axes,
                ))?)
            }
            Op::Select => {
                let x = &g.values[&node.inputs[1]];
                let y = &g.values[&node.inputs[2]];
                Some(vk(gpu.validate_typed_select(
                    &input.shape,
                    &x.shape,
                    &y.shape,
                    dtype(x.dtype)?,
                ))?)
            }
            Op::Concat { axis } | Op::Stack { axis } => {
                let stack = matches!(node.op, Op::Stack { .. });
                let dt = dtype(input.dtype)?;
                let with_axis = |shape: &[usize]| {
                    let mut s = shape.to_vec();
                    if stack {
                        s.insert(*axis, 1);
                    }
                    s
                };
                let mut shape = with_axis(&input.shape);
                for (i, id) in node.inputs.iter().enumerate().skip(1) {
                    let b = with_axis(&g.values[id].shape);
                    shape = vk(gpu.validate_typed_concat(&shape, &b, *axis, dt))?;
                    if i + 1 < node.inputs.len() {
                        let n = vk(gpu.validate_typed_shape_dtype(&shape, dt))?;
                        bridge_extra = bridge_extra
                            .checked_add(vk(dt.resident_bytes_for(n.max(1)))?)
                            .ok_or_else(|| bad("join intermediate budget overflow"))?;
                    }
                }
                Some(shape)
            }
            Op::Permute { axes } => Some(vk(gpu.validate_typed_permute(
                &input.shape,
                axes,
                dtype(input.dtype)?,
            ))?),
            Op::Slice {
                axis,
                start,
                end,
                step,
            } => Some(vk(gpu.validate_typed_slice(
                &input.shape,
                *axis,
                *start,
                *end,
                *step,
                dtype(input.dtype)?,
            ))?),
            Op::Gather { axis } | Op::GatherAxis { axis } | Op::IndexSelect { axis } => {
                let ids = &g.values[&node.inputs[1]];
                let limit = TypedReductionLimits::default();
                if matches!(node.op, Op::Gather { .. }) {
                    Some(vk(gpu.validate_typed_gather(
                        &input.shape,
                        &ids.shape,
                        *axis,
                        dtype(input.dtype)?,
                        limit,
                    ))?)
                } else {
                    Some(vk(gpu.validate_typed_gather_axis(
                        &input.shape,
                        &ids.shape,
                        *axis,
                        dtype(input.dtype)?,
                        limit,
                    ))?)
                }
            }
            Op::GatherNd { batch_dims } => {
                let ids = &g.values[&node.inputs[1]];
                Some(vk(gpu.validate_typed_gather_nd(
                    &input.shape,
                    &ids.shape,
                    *batch_dims,
                    dtype(input.dtype)?,
                    TypedReductionLimits::default(),
                ))?)
            }
            Op::IntegerScatterAdd { axis, overflow: ov } => {
                let ids = &g.values[&node.inputs[1]];
                let updates = &g.values[&node.inputs[2]];
                Some(vk(gpu.validate_typed_scatter(
                    &input.shape,
                    &ids.shape,
                    &updates.shape,
                    *axis,
                    dtype(input.dtype)?,
                    TypedScatter::Add(overflow(*ov)),
                    TypedReductionLimits::default(),
                ))?)
            }
            Op::ScatterSet { axis } => {
                let ids = &g.values[&node.inputs[1]];
                let updates = &g.values[&node.inputs[2]];
                Some(vk(gpu.validate_typed_scatter(
                    &input.shape,
                    &ids.shape,
                    &updates.shape,
                    *axis,
                    dtype(input.dtype)?,
                    TypedScatter::Set,
                    TypedReductionLimits::default(),
                ))?)
            }
            Op::IntegerScatterNdAdd {
                batch_dims,
                overflow: ov,
            } => {
                let ids = &g.values[&node.inputs[1]];
                let updates = &g.values[&node.inputs[2]];
                Some(vk(gpu.validate_typed_scatter_nd(
                    &input.shape,
                    &ids.shape,
                    &updates.shape,
                    *batch_dims,
                    dtype(input.dtype)?,
                    TypedScatter::Add(overflow(*ov)),
                    TypedReductionLimits::default(),
                ))?)
            }
            Op::ScatterNdSet { batch_dims } => {
                let ids = &g.values[&node.inputs[1]];
                let updates = &g.values[&node.inputs[2]];
                Some(vk(gpu.validate_typed_scatter_nd(
                    &input.shape,
                    &ids.shape,
                    &updates.shape,
                    *batch_dims,
                    dtype(input.dtype)?,
                    TypedScatter::Set,
                    TypedReductionLimits::default(),
                ))?)
            }
            _ => None,
        };
        if layout_shape
            .as_ref()
            .is_some_and(|shape| *shape != g.values[&node.id].shape)
        {
            return Err(bad("typed layout preflight disagrees with validated graph"));
        }
        if let Op::FloatMatmul = node.op {
            let rhs = &g.values[&node.inputs[1]];
            let (shape, temp) = if input.dtype == DType::F64 {
                (
                    vk(gpu.validate_typed_f64_matmul(
                        &input.shape,
                        &rhs.shape,
                        TypedReductionLimits::default(),
                    ))?,
                    0,
                )
            } else {
                vk(gpu.validate_typed_f32_matmul(
                    &input.shape,
                    &rhs.shape,
                    TypedReductionLimits::default(),
                ))?
            };
            if shape != g.values[&node.id].shape {
                return Err(bad("native F32 matmul preflight metadata mismatch"));
            }
            bridge_extra = bridge_extra
                .checked_add(temp)
                .ok_or_else(|| bad("F32 bridge resident estimate overflow"))?;
        }
        if let Op::IntegerMatmul { .. } = node.op {
            let rhs = &g.values[&node.inputs[1]];
            let (shape, _terms) = vk(gpu.validate_typed_matmul(
                &input.shape,
                &rhs.shape,
                dtype(input.dtype)?,
                TypedReductionLimits::default(),
            ))
            .map_err(|e| bad(format!("node {} matmul preflight: {e}", node.id)))?;
            if shape != g.values[&node.id].shape {
                return Err(bad("typed matmul preflight disagrees with graph metadata"));
            }
        }
        if let Op::Cast { to, mode } = node.op {
            let from = dtype(input.dtype)?;
            let target = dtype(to)?;
            if (from.is_float() || target.is_float()) && from != target && !gpu.info().shader_int64
            {
                return Err(bad(
                    "native IEEE cast requires advertised shaderInt64; no CPU fallback",
                ));
            }
            if !cast_supported(from, target, mode) {
                return Err(bad(format!(
                    "node {}: unsupported typed Vulkan cast policy/dtype; no CPU fallback",
                    node.id
                )));
            }
        }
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
    let mut total = bridge_extra;
    for (id, value) in g.values() {
        let dt = dtype(value.dtype).map_err(|e| bad(format!("value {id}: {e}")))?;
        let count = vk(gpu.validate_typed_shape_dtype(&value.shape, dt))
            .map_err(|e| bad(format!("value {id}: {e}")))?;
        if count != value.elements {
            return Err(bad(
                "validated element count disagrees with typed GPU preflight",
            ));
        }
        // Every empty tensor may still have a minimum descriptor backing.
        let bytes = vk(dt.resident_bytes_for(count.max(1)))?;
        total = total
            .checked_add(bytes)
            .ok_or_else(|| bad("typed Vulkan cumulative resident word estimate overflow"))?;
        if total > max_resident_bytes {
            return Err(bad("typed Vulkan resident word admission limit exceeded"));
        }
    }
    Ok(total)
}

pub(crate) fn upload(gpu: &VulkanBackend, d: &Data, shape: &[usize]) -> Result<GpuTypedTensor> {
    let host = match d {
        Data::I32(v) => TypedHostData::I32(v),
        Data::I64(v) => TypedHostData::I64(v),
        Data::U8(v) => TypedHostData::U8(v),
        Data::Bool(v) => TypedHostData::Bool(v),
        Data::F32(v) => {
            let bits: Vec<u32> = v.iter().map(|x| (x.value() as f32).to_bits()).collect();
            return vk(gpu.upload_typed(TypedHostData::F32Bits(&bits), shape));
        }
        Data::F64(v) => {
            let bits: Vec<u64> = v.iter().map(|x| x.value().to_bits()).collect();
            return vk(gpu.upload_typed(TypedHostData::F64Bits(&bits), shape));
        }
    };
    vk(gpu.upload_typed(host, shape))
}

fn cast_supported(from: TypedDType, to: TypedDType, mode: CastMode) -> bool {
    match mode {
        CastMode::Exact => {
            from == to
                || (from == TypedDType::Bool && to.is_integer())
                || (from.is_integer() && to.is_float())
                || (from.is_float() && to.is_integer())
        }
        CastMode::Truthy => from.is_integer() && to == TypedDType::Bool,
        CastMode::Checked | CastMode::Saturating | CastMode::Wrapping => {
            from.is_integer() && to.is_integer()
        }
        CastMode::RoundFloat => from.is_float() && to.is_float(),
    }
}
fn cast(
    gpu: &VulkanBackend,
    from: &GpuTypedTensor,
    to: DType,
    mode: CastMode,
) -> Result<GpuTypedTensor> {
    let target = dtype(to)?;
    if !cast_supported(from.dtype(), target, mode) {
        return Err(bad("unsupported strict typed Vulkan cast"));
    }
    match mode {
        CastMode::Exact if target == from.dtype() => vk(gpu.typed_reshape(from, from.shape())),
        CastMode::Truthy => vk(gpu.typed_truthy(from)),
        CastMode::Exact if from.dtype().is_float() || target.is_float() => {
            vk(gpu.typed_cast_float(from, target, false))
        }
        CastMode::Exact | CastMode::Checked => {
            vk(gpu.typed_cast_integer(from, target, TypedOverflow::Checked))
        }
        CastMode::Saturating => vk(gpu.typed_cast_integer(from, target, TypedOverflow::Saturating)),
        CastMode::Wrapping => vk(gpu.typed_cast_integer(from, target, TypedOverflow::Wrapping)),
        CastMode::RoundFloat => vk(gpu.typed_cast_float(from, target, true)),
    }
}
pub(crate) fn dispatch(
    gpu: &VulkanBackend,
    op: &Op,
    args: &[&GpuTypedTensor],
) -> Result<GpuTypedTensor> {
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
    if let Some((axes, keepdim, op)) = float_reduction(op, a.shape().len()) {
        return if a.dtype() == TypedDType::F64 {
            vk(gpu.typed_f64_reduce(a, &axes, keepdim, op, TypedReductionLimits::default()))
        } else {
            vk(gpu.typed_f32_reduce(a, &axes, keepdim, op, TypedReductionLimits::default()))
        };
    }
    let r = match *op {
        Op::FloatBinary { op } => {
            if a.dtype() == TypedDType::F64 {
                gpu.typed_f64_binary(f32_binary(op), a, args[1])
            } else {
                gpu.typed_f32_binary(f32_binary(op), a, args[1])
            }
        }
        Op::FloatUnary { op } => {
            if a.dtype() == TypedDType::F64 {
                gpu.typed_f64_unary(f32_unary(op)?, a)
            } else {
                gpu.typed_f32_unary(f32_unary(op)?, a)
            }
        }
        Op::FloatMatmul => {
            if a.dtype() == TypedDType::F64 {
                gpu.typed_f64_matmul(a, args[1], TypedReductionLimits::default())
            } else {
                gpu.typed_f32_matmul(a, args[1], TypedReductionLimits::default())
            }
        }
        Op::IntegerMatmul { overflow: ov } => {
            gpu.typed_matmul(a, args[1], overflow(ov), TypedReductionLimits::default())
        }
        Op::Cast { to, mode } => return cast(gpu, a, to, mode),
        Op::Permute { ref axes } => gpu.typed_permute(a, axes),
        Op::Gather { axis } => gpu.typed_gather(a, args[1], axis, TypedReductionLimits::default()),
        Op::GatherAxis { axis } | Op::IndexSelect { axis } => {
            gpu.typed_gather_axis(a, args[1], axis, TypedReductionLimits::default())
        }
        Op::GatherNd { batch_dims } => {
            gpu.typed_gather_nd(a, args[1], batch_dims, TypedReductionLimits::default())
        }
        Op::IntegerScatterAdd { axis, overflow: ov } => gpu.typed_scatter(
            a,
            args[1],
            args[2],
            axis,
            TypedScatter::Add(overflow(ov)),
            TypedReductionLimits::default(),
        ),
        Op::ScatterSet { axis } => gpu.typed_scatter(
            a,
            args[1],
            args[2],
            axis,
            TypedScatter::Set,
            TypedReductionLimits::default(),
        ),
        Op::IntegerScatterNdAdd {
            batch_dims,
            overflow: ov,
        } => gpu.typed_scatter_nd(
            a,
            args[1],
            args[2],
            batch_dims,
            TypedScatter::Add(overflow(ov)),
            TypedReductionLimits::default(),
        ),
        Op::ScatterNdSet { batch_dims } => gpu.typed_scatter_nd(
            a,
            args[1],
            args[2],
            batch_dims,
            TypedScatter::Set,
            TypedReductionLimits::default(),
        ),
        Op::Slice {
            axis,
            start,
            end,
            step,
        } => gpu.typed_slice(a, axis, start, end, step),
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
        Op::Triangular { upper } => gpu.typed_triangular(a, args[1], upper),
        Op::OneHot { depth, axis } => gpu.typed_one_hot(a, args[1], depth, axis),
        Op::IntegerRange { len } => gpu.typed_integer_range(a, args[1], args[2], len),
        Op::FloatRange { len, bits } => gpu.typed_float_range(a, args[1], args[2], len, bits),
        Op::CumulativeSum {
            leading_axes,
            exclusive,
            reverse,
            overflow: ov,
        } => gpu.typed_cumulative_sum(a, args[1], leading_axes, exclusive, reverse, overflow(ov)),
        Op::Select => gpu.typed_select(a, args[1], args[2]),
        Op::Concat { axis } | Op::Stack { axis } => {
            let stack = matches!(op, Op::Stack { .. });
            let mut values = args.iter().map(|t| {
                if stack {
                    let mut shape = t.shape().to_vec();
                    shape.insert(axis, 1);
                    vk(gpu.typed_reshape(t, &shape))
                } else {
                    Ok((*t).clone())
                }
            });
            let mut accum = values
                .next()
                .ok_or_else(|| bad("join requires an input"))??;
            for t in values {
                accum = vk(gpu.typed_concat_pair(&accum, &t?, axis))?;
            }
            return Ok(accum);
        }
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
/// are downloaded. I64 requires advertised shaderInt64. Unsupported ops are rejected before upload.
pub fn execute_vulkan_validated(
    g: &ValidatedGraph,
    inputs: &TensorSet,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
) -> Result<TypedVulkanReport> {
    execute_vulkan_cancelled(
        g,
        inputs,
        gpu,
        max_resident_bytes,
        &crate::CancellationToken::new(),
    )
}

/// Cooperative cancellation between completed Vulkan operations; no active command is interrupted.
pub fn execute_vulkan_cancelled(
    g: &ValidatedGraph,
    inputs: &TensorSet,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
    cancel: &crate::CancellationToken,
) -> Result<TypedVulkanReport> {
    execute_vulkan_internal(g, inputs, gpu, max_resident_bytes, cancel, false)
        .map(|(report, _)| report)
}

/// Strict device graph with compile-time pointwise region fusion. Unsupported
/// fusion patterns retain their normal native operation path; no CPU fallback.
pub fn execute_vulkan_fused_validated(
    g: &ValidatedGraph,
    inputs: &TensorSet,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
    cancel: &crate::CancellationToken,
) -> Result<(TypedVulkanReport, FusionReport)> {
    execute_vulkan_internal(g, inputs, gpu, max_resident_bytes, cancel, true)
}

fn execute_vulkan_internal(
    g: &ValidatedGraph,
    inputs: &TensorSet,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
    cancel: &crate::CancellationToken,
    fuse: bool,
) -> Result<(TypedVulkanReport, FusionReport)> {
    let checkpoint = || {
        if cancel.is_cancelled() {
            Err(bad("typed Vulkan job cancelled"))
        } else {
            Ok(())
        }
    };
    crate::execute::validate_external(g, inputs, Some(cancel))?;
    checkpoint()?;
    let admitted = validate_vulkan(g, gpu, max_resident_bytes)?;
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
    let regions = if fuse {
        fusion::compile(g, gpu, &uses)?
    } else {
        Vec::new()
    };
    let mut fusion_report = FusionReport::default();
    let mut region_iter = regions.iter().peekable();
    let mut values = BTreeMap::<&str, GpuTypedTensor>::new();
    for inp in &g.graph.inputs {
        checkpoint()?;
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
    let order = g.order();
    let mut pos = 0;
    while pos < order.len() {
        checkpoint()?;
        let (end, result) = if let Some(region) = region_iter.peek().filter(|r| r.start == pos) {
            let args = region
                .inputs
                .iter()
                .map(|id| &values[*id])
                .collect::<Vec<_>>();
            let result = vk(gpu.typed_f32_fused(&args, &region.ops))?;
            fusion_report.fused_groups += 1;
            fusion_report.fused_nodes += region.end - pos;
            let end = region.end;
            region_iter.next();
            (end, result)
        } else {
            let node = &g.graph.nodes[order[pos]];
            let args = node
                .inputs
                .iter()
                .map(|id| &values[id.as_str()])
                .collect::<Vec<_>>();
            let result = dispatch(gpu, &node.op, &args)
                .map_err(|e| bad(format!("node {}: {e}", node.id)))?;
            fusion_report.ordinary_nodes += 1;
            (pos + 1, result)
        };
        let node = &g.graph.nodes[order[end - 1]];
        let meta = &g.values[&node.id];
        if result.shape() != meta.shape || result.dtype() != dtype(meta.dtype)? {
            return Err(bad("typed Vulkan output disagrees with validated graph"));
        }
        for &i in &order[pos..end] {
            for id in &g.graph.nodes[i].inputs {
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
        }
        if uses.get(node.id.as_str()).copied().unwrap_or(0) != 0 {
            values.insert(&node.id, result);
        }
        pos = end;
    }
    let mut outputs = TensorSet::new();
    for id in &g.graph.outputs {
        checkpoint()?;
        let result = &values[id.as_str()];
        let data = match vk(gpu.download_typed(result))? {
            TypedValues::I32(v) => Data::I32(v),
            TypedValues::I64(v) => Data::I64(v),
            TypedValues::U8(v) => Data::U8(v),
            TypedValues::Bool(v) => Data::Bool(v),
            TypedValues::F32Bits(v) => Data::F32(
                v.into_iter()
                    .map(|b| crate::FloatScalar::from_value(f32::from_bits(b) as f64))
                    .collect(),
            ),
            TypedValues::F64Bits(v) => Data::F64(
                v.into_iter()
                    .map(|b| crate::FloatScalar::from_value(f64::from_bits(b)))
                    .collect(),
            ),
            TypedValues::U64(_)
            | TypedValues::I8(_)
            | TypedValues::I16(_)
            | TypedValues::U16(_)
            | TypedValues::U32(_) => {
                return Err(bad(
                    "native extended integer is not a typed graph schema dtype",
                ))
            }
        };
        outputs.insert(
            id.clone(),
            Literal {
                shape: result.shape().to_vec(),
                data,
            },
        );
    }
    checkpoint()?;
    let after = gpu.stats();
    Ok((
        TypedVulkanReport {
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
            native_fence: None,
            outputs,
        },
        fusion_report,
    ))
}

/// Resident-valued result of a validated graph segment. External tensors
/// retain their native device leases; no input/output tensor bytes are
/// transferred except uploads of graph-declared constants.
pub struct ResidentVulkanReport {
    pub outputs: BTreeMap<String, GpuTypedTensor>,
    pub admitted_resident_word_bytes: u64,
    pub executed_nodes: usize,
    pub stats: TypedVulkanStats,
}
/// Execute a concrete validated graph over existing Vulkan buffers. This
/// entry is intended for composing dynamically shaped graph segments.
/// Unsupported operations fail preflight; foreign-device tensors, dtype
/// and shape mismatches are rejected before dispatch. The only readbacks
/// are native checked-arithmetic status words; outputs remain resident.
pub fn execute_vulkan_resident(
    g: &ValidatedGraph,
    inputs: &BTreeMap<String, GpuTypedTensor>,
    gpu: &VulkanBackend,
    max_resident_bytes: u64,
    cancel: &crate::CancellationToken,
) -> Result<ResidentVulkanReport> {
    let checkpoint = || {
        if cancel.is_cancelled() {
            Err(bad("resident Vulkan segment cancelled"))
        } else {
            Ok(())
        }
    };
    checkpoint()?;
    let admitted = validate_vulkan(g, gpu, max_resident_bytes)?;
    if inputs.len()
        != g.graph
            .inputs
            .iter()
            .filter(|i| i.constant.is_none())
            .count()
    {
        return Err(bad("resident segment input count"));
    }
    let mut uses = BTreeMap::<&str, usize>::new();
    for n in &g.graph.nodes {
        for id in &n.inputs {
            *uses.entry(id).or_insert(0) += 1;
        }
    }
    for id in &g.graph.outputs {
        *uses.entry(id).or_insert(0) += 1;
    }
    let mut values = BTreeMap::<&str, GpuTypedTensor>::new();
    // Validate every external buffer, even unused ones. Reshape to its
    // identical shape proves ownership and native geometry; it only aliases.
    for i in &g.graph.inputs {
        if i.constant.is_some() {
            if inputs.contains_key(&i.id) {
                return Err(bad("resident constant override"));
            }
            continue;
        }
        let t = inputs
            .get(&i.id)
            .ok_or_else(|| bad("resident missing input"))?;
        if t.shape() != i.shape || t.dtype() != dtype(i.dtype)? {
            return Err(bad("resident input metadata mismatch"));
        }
        let checked = vk(gpu.typed_reshape(t, t.shape()))?;
        if uses.get(i.id.as_str()).copied().unwrap_or(0) != 0 {
            values.insert(&i.id, checked);
        }
    }
    let before = gpu.stats();
    for i in &g.graph.inputs {
        checkpoint()?;
        if let Some(d) = &i.constant {
            if uses.get(i.id.as_str()).copied().unwrap_or(0) != 0 {
                values.insert(&i.id, upload(gpu, d, &i.shape)?);
            }
        }
    }
    for &index in g.order() {
        checkpoint()?;
        let n = &g.graph.nodes[index];
        let args = n
            .inputs
            .iter()
            .map(|id| {
                values
                    .get(id.as_str())
                    .ok_or_else(|| bad("resident missing argument"))
            })
            .collect::<Result<Vec<_>>>()?;
        let out =
            dispatch(gpu, &n.op, &args).map_err(|e| bad(format!("resident node {}: {e}", n.id)))?;
        let meta = &g.values[&n.id];
        if out.shape() != meta.shape || out.dtype() != dtype(meta.dtype)? {
            return Err(bad("resident output metadata mismatch"));
        }
        for id in &n.inputs {
            let rem = uses
                .get_mut(id.as_str())
                .ok_or_else(|| bad("resident missing use count"))?;
            *rem = rem
                .checked_sub(1)
                .ok_or_else(|| bad("resident use count underflow"))?;
            if *rem == 0 {
                values.remove(id.as_str());
            }
        }
        if uses.get(n.id.as_str()).copied().unwrap_or(0) != 0 {
            values.insert(&n.id, out);
        }
    }
    checkpoint()?;
    let outputs = g
        .graph
        .outputs
        .iter()
        .map(|id| {
            Ok((
                id.clone(),
                values
                    .remove(id.as_str())
                    .ok_or_else(|| bad("resident missing output"))?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    Ok(ResidentVulkanReport {
        outputs,
        admitted_resident_word_bytes: admitted,
        executed_nodes: g.order().len(),
        stats: TypedVulkanStats::delta(before, gpu.stats()),
    })
}

/// Exact binary upload preserving float payloads. No JSON conversion.
pub fn upload_vulkan_binary(
    gpu: &VulkanBackend,
    value: &crate::BinaryLiteral,
    limits: &Limits,
) -> Result<GpuTypedTensor> {
    crate::binary::check_literal(value, limits)?;
    if value.bytes.len() > limits.max_logical_bytes {
        return Err(bad("resident binary input byte budget"));
    }
    let b = &value.bytes;
    let shape = &value.shape;
    let output = match value.dtype {
        DType::F32 => gpu.upload_typed(
            TypedHostData::F32Bits(
                &b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| u32::from_le_bytes(*x))
                    .collect::<Vec<_>>(),
            ),
            shape,
        ),
        DType::F64 => gpu.upload_typed(
            TypedHostData::F64Bits(
                &b.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|x| u64::from_le_bytes(*x))
                    .collect::<Vec<_>>(),
            ),
            shape,
        ),
        DType::I32 => gpu.upload_typed(
            TypedHostData::I32(
                &b.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|x| i32::from_le_bytes(*x))
                    .collect::<Vec<_>>(),
            ),
            shape,
        ),
        DType::I64 => gpu.upload_typed(
            TypedHostData::I64(
                &b.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|x| i64::from_le_bytes(*x))
                    .collect::<Vec<_>>(),
            ),
            shape,
        ),
        DType::U8 => gpu.upload_typed(TypedHostData::U8(b), shape),
        DType::Bool => gpu.upload_typed(
            TypedHostData::Bool(&b.iter().map(|&v| v != 0).collect::<Vec<_>>()),
            shape,
        ),
    };
    vk(output)
}
/// Explicit exact binary boundary. The caller decides when to download.
pub fn download_vulkan_binary(
    gpu: &VulkanBackend,
    value: &GpuTypedTensor,
    limits: &Limits,
) -> Result<crate::BinaryLiteral> {
    let dt = match value.dtype() {
        TypedDType::F32 => DType::F32,
        TypedDType::F64 => DType::F64,
        TypedDType::I32 => DType::I32,
        TypedDType::I64 => DType::I64,
        TypedDType::U8 => DType::U8,
        TypedDType::Bool => DType::Bool,
        _ => return Err(bad("resident dtype outside typed graph schema")),
    };
    if value.shape().iter().any(|&d| d > limits.max_elements) {
        return Err(bad("resident binary output axis budget"));
    }
    let info = crate::native_value_info(value.shape().to_vec(), dt, limits)?;
    if info.logical_bytes > limits.max_logical_bytes {
        return Err(bad("resident binary output byte budget"));
    }
    let bytes = match vk(gpu.download_typed(value))? {
        TypedValues::F32Bits(v) => v.into_iter().flat_map(u32::to_le_bytes).collect(),
        TypedValues::F64Bits(v) => v.into_iter().flat_map(u64::to_le_bytes).collect(),
        TypedValues::I32(v) => v.into_iter().flat_map(i32::to_le_bytes).collect(),
        TypedValues::I64(v) => v.into_iter().flat_map(i64::to_le_bytes).collect(),
        TypedValues::U8(v) => v,
        TypedValues::Bool(v) => v.into_iter().map(u8::from).collect(),
        _ => return Err(bad("resident binary download dtype")),
    };
    let result = crate::BinaryLiteral {
        shape: value.shape().to_vec(),
        dtype: dt,
        bytes,
    };
    crate::binary::check_literal(&result, limits)?;
    Ok(result)
}
