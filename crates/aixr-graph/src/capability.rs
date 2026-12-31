//! Native graph operator capability registry. A declaration is not a device
//! qualification; actual graph preflight validates shapes, dtypes, attributes
//! and lowering work. No device is opened by these APIs.
use crate::{
    schema::{Graph, Limits, Operation},
    validate, Result,
};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Support {
    /// Native execution through a backend operator.
    Native,
    /// Native backend operations after checked, explicit graph lowering.
    Lowered,
    /// Unsupported in the strict graph contract; never fallback.
    Unsupported,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    Elementwise,
    Matrix,
    Reduction,
    Normalization,
    Indexing,
    View,
    Spatial,
    Attention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct OperatorCapability {
    pub operation: Operation,
    pub family: Family,
    pub minimum_inputs: usize,
    /// None indicates bounded variadic arity under graph limits.
    pub maximum_inputs: Option<usize>,
    pub cpu: Support,
    pub vulkan: Support,
    pub cpu_dtypes: &'static [&'static str],
    pub vulkan_dtypes: &'static [&'static str],
    pub vulkan_constraints: &'static str,
}
const CPU: &[&str] = &["f32", "f64"];
const GPU: &[&str] = &["f32"];
const NONE: &[&str] = &[];

/// This exhaustively matched table is shared by strict Vulkan lowering and
/// the machine-readable catalog. A supported row still needs actual shape
/// preflight and hardware/resource admission before dispatch.
pub fn operation_capability(op: Operation) -> OperatorCapability {
    use Family::*;
    use Operation::*;
    use Support::*;
    let (family,vulkan,constraints)=match op {
        Add | Sub | Mul | Div => (Elementwise,Lowered,
            "equal shape native; row Add bias fast path; other validated F32 broadcasts use resident integer-remap gather"),
        Maximum | Minimum | Equal | Greater | Clamp | Silu => (Elementwise,Unsupported,
            "no strict graph kernel registered"),
        Neg | Abs | Exp | Log | Sqrt | Relu | Sigmoid | Tanh => (Elementwise,Native,
            "native F32 logical contiguous elementwise buffer"),
        Matmul => (Matrix,Native,
            "rank >= 2, equal leading batch dimensions; no vector matmul or batch broadcasting"),
        Sum | Mean | Max | Min => (Reduction,Native,
            "exactly last axis; native row reduction; core validation of empty reductions"),
        LogSumExp => (Reduction,Unsupported,"no strict Vulkan graph logsumexp kernel"),
        Softmax | LogSoftmax => (Reduction,Native,"exactly last axis"),
        LayerNorm | RmsNorm => (Normalization,Native,
            "no affine scale or bias; positive normal F32 epsilon; normalized trailing axes"),
        Concat | Stack => (Indexing,Lowered,
            "logical contiguous F32; ordered pairwise resident concat; checked cumulative work"),
        IndexSelect | Gather | ScatterAdd => (Indexing,Native,
            "checked u32 indices, device bounds scan, deterministic scatter order; matching orthogonal shapes; scatter work bounded"),
        Reshape | Contiguous | Cast => (View,Lowered,
            "logical contiguous resident representation; valid reshape and F32 identity cast; alias immutable buffer"),
        Permute | Transpose | BroadcastTo => (View,Lowered,
            "rank-two transpose specialized; general valid permutation/broadcast materializes via resident gather; bounded u32 map"),
        Slice => (View,Native,"checked positive-step slice materializes logical F32 result"),
        Conv2d | MaxPool2d | AvgPool2d => (Spatial,Unsupported,"no strict Vulkan graph spatial kernel"),
        Operation::Attention => (Family::Attention,Native,
            "identical leading batch/head dimensions; shared or full exact mask; nonnegative finite normal scale or zero; work budget"),
    };
    let maximum_inputs = match op {
        Concat | Stack => None,
        LayerNorm | Conv2d => Some(3),
        RmsNorm => Some(2),
        _ => Some(op.arity()),
    };
    OperatorCapability {
        operation: op,
        family,
        minimum_inputs: op.arity(),
        maximum_inputs,
        cpu: Native,
        vulkan,
        cpu_dtypes: CPU,
        vulkan_dtypes: if vulkan == Unsupported { NONE } else { GPU },
        vulkan_constraints: constraints,
    }
}

/// Exact schema operations at this revision; no foreign framework promise.
pub const OPERATIONS: &[Operation] = &[
    Operation::Add,
    Operation::Sub,
    Operation::Mul,
    Operation::Div,
    Operation::Maximum,
    Operation::Minimum,
    Operation::Equal,
    Operation::Greater,
    Operation::Matmul,
    Operation::Neg,
    Operation::Abs,
    Operation::Exp,
    Operation::Log,
    Operation::Sqrt,
    Operation::Relu,
    Operation::Sigmoid,
    Operation::Silu,
    Operation::Clamp,
    Operation::Tanh,
    Operation::Sum,
    Operation::Mean,
    Operation::Max,
    Operation::Min,
    Operation::Softmax,
    Operation::LogSoftmax,
    Operation::LogSumExp,
    Operation::Concat,
    Operation::Stack,
    Operation::IndexSelect,
    Operation::Gather,
    Operation::ScatterAdd,
    Operation::LayerNorm,
    Operation::RmsNorm,
    Operation::Conv2d,
    Operation::MaxPool2d,
    Operation::AvgPool2d,
    Operation::Attention,
    Operation::Reshape,
    Operation::Permute,
    Operation::Transpose,
    Operation::BroadcastTo,
    Operation::Slice,
    Operation::Contiguous,
    Operation::Cast,
];

#[derive(Debug, Serialize)]
pub struct Catalog {
    pub schema_version: u32,
    pub vulkan_feature_built: bool,
    pub device_qualification: &'static str,
    pub operators: Vec<OperatorCapability>,
}
pub fn catalog() -> Catalog {
    Catalog{
        schema_version:1,
        vulkan_feature_built:cfg!(feature="vulkan"),
        device_qualification:"catalog is source/implementation scope only; hardware and actual dispatch require separate tests",
        operators:OPERATIONS.iter().copied().map(operation_capability).collect(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    Cpu,
    Vulkan,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Admission {
    Validated,
    Unsupported,
    FeatureUnavailable,
}
#[derive(Debug, Serialize)]
pub struct GraphPreflight {
    pub backend: Backend,
    pub admission: Admission,
    pub first_rejection: Option<String>,
    pub operator_count: usize,
    pub graph_logical_elements: usize,
    pub graph_estimated_scalar_work: u64,
    pub opens_device: bool,
    pub fallback_allowed: bool,
    pub caveat: &'static str,
}
/// Reject malformed graphs identically to execution; shape-valid but
/// unsupported strict graphs return a structured rejection with no device IO.
pub fn inspect_backend(graph: &Graph, limits: &Limits, backend: Backend) -> Result<GraphPreflight> {
    let plan = validate(graph, limits)?;
    let mut result=GraphPreflight{
        backend,admission:Admission::Validated,first_rejection:None,operator_count:graph.nodes.len(),
        graph_logical_elements:plan.total_logical_elements,graph_estimated_scalar_work:plan.estimated_scalar_work,
        opens_device:false,fallback_allowed:false,
        caveat:"static validated lowering only; input values, adapter limits, memory admission and actual execution are separate",
    };
    if backend == Backend::Vulkan {
        #[cfg(feature = "vulkan")]
        match crate::vulkan::preflight(graph, limits) {
            Ok(_) => {}
            Err(e @ (crate::GraphError::Unsupported(_) | crate::GraphError::Limit(_))) => {
                result.admission = Admission::Unsupported;
                result.first_rejection = Some(e.to_string());
            }
            Err(e) => return Err(e),
        }
        #[cfg(not(feature = "vulkan"))]
        {
            result.admission = Admission::FeatureUnavailable;
            result.first_rejection = Some("Vulkan feature not built".into());
        }
    }
    Ok(result)
}
