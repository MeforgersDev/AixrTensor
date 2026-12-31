use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct Limits {
    pub graph_file_bytes: usize,
    pub input_file_bytes: usize,
    pub header_bytes: usize,
    pub max_inputs: usize,
    pub max_nodes: usize,
    pub max_outputs: usize,
    pub max_rank: usize,
    pub max_dim: usize,
    pub max_elements: usize,
    /// Conservative cumulative logical elements across declared graph values.
    /// Does not claim to be an exact allocator/peak-memory measurement.
    pub max_total_elements: usize,
    /// Upper bound on scalar work estimated from shapes, before dispatch.
    pub max_scalar_work: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            graph_file_bytes: 4 * 1024 * 1024,
            input_file_bytes: 64 * 1024 * 1024,
            header_bytes: 1024 * 1024,
            max_inputs: 256,
            max_nodes: 4096,
            max_outputs: 256,
            max_rank: 8,
            max_dim: 1_048_576,
            max_elements: 4_194_304,
            max_total_elements: 16_777_216,
            max_scalar_work: 1_000_000_000,
        }
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FloatType {
    F32,
    F64,
}

impl FloatType {
    pub fn core(self) -> aixr_core::DType {
        match self {
            Self::F32 => aixr_core::DType::F32,
            Self::F64 => aixr_core::DType::F64,
        }
    }
    pub fn byte_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }
    pub fn promote(a: Self, b: Self) -> Self {
        if a == Self::F64 || b == Self::F64 {
            Self::F64
        } else {
            Self::F32
        }
    }
    pub fn round(self, value: f64) -> f64 {
        if self == Self::F32 {
            f64::from(value as f32)
        } else {
            value
        }
    }
}

/// Explicit representation for IEEE non-finite values. JSON numeric literals
/// cannot carry NaN or infinity; using strings avoids silently converting them
/// to JSON null or losing the non-finite category.
#[derive(Debug, Copy, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Scalar {
    Number(f64),
    NonFinite(NonFinite),
}

#[derive(Debug, Copy, Clone, Serialize, Deserialize)]
pub enum NonFinite {
    #[serde(rename = "nan")]
    Nan,
    #[serde(rename = "+inf")]
    PositiveInfinity,
    #[serde(rename = "-inf")]
    NegativeInfinity,
}

impl Scalar {
    pub fn value(self) -> f64 {
        match self {
            Self::Number(n) => n,
            Self::NonFinite(NonFinite::Nan) => f64::NAN,
            Self::NonFinite(NonFinite::PositiveInfinity) => f64::INFINITY,
            Self::NonFinite(NonFinite::NegativeInfinity) => f64::NEG_INFINITY,
        }
    }
    pub fn from_value(n: f64) -> Self {
        if n.is_nan() {
            Self::NonFinite(NonFinite::Nan)
        } else if n == f64::INFINITY {
            Self::NonFinite(NonFinite::PositiveInfinity)
        } else if n == f64::NEG_INFINITY {
            Self::NonFinite(NonFinite::NegativeInfinity)
        } else {
            Self::Number(n)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorData {
    pub shape: Vec<usize>,
    pub dtype: FloatType,
    pub data: Vec<Scalar>,
}
pub type TensorSet = BTreeMap<String, TensorData>;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub id: String,
    pub shape: Vec<usize>,
    pub dtype: FloatType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<Vec<Scalar>>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
    Equal,
    Greater,
    Matmul,
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Relu,
    Sigmoid,
    Silu,
    Clamp,
    Tanh,
    Sum,
    Mean,
    Max,
    Min,
    Softmax,
    LogSoftmax,
    #[serde(rename = "logsumexp", alias = "log_sum_exp")]
    LogSumExp,
    Concat,
    Stack,
    IndexSelect,
    Gather,
    ScatterAdd,
    LayerNorm,
    RmsNorm,
    Conv2d,
    MaxPool2d,
    AvgPool2d,
    Attention,
    Reshape,
    Permute,
    Transpose,
    BroadcastTo,
    Slice,
    Contiguous,
    Cast,
}
impl Operation {
    /// Minimum input arity. Use accepts_arity for variadic or optional inputs.
    pub fn arity(self) -> usize {
        match self {
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Matmul
            | Self::Maximum
            | Self::Minimum
            | Self::Equal
            | Self::Greater
            | Self::ScatterAdd
            | Self::Conv2d => 2,
            Self::Attention => 3,
            _ => 1,
        }
    }
    pub fn accepts_arity(self, count: usize) -> bool {
        match self {
            Self::Concat | Self::Stack => count >= 1,
            Self::LayerNorm => (1..=3).contains(&count),
            Self::RmsNorm => (1..=2).contains(&count),
            Self::Conv2d => (2..=3).contains(&count),
            _ => count == self.arity(),
        }
    }
    pub fn name(self) -> &'static str {
        use Operation::*;
        match self {
            Add => "add",
            Sub => "sub",
            Mul => "mul",
            Div => "div",
            Maximum => "maximum",
            Minimum => "minimum",
            Equal => "equal",
            Greater => "greater",
            Matmul => "matmul",
            Neg => "neg",
            Abs => "abs",
            Exp => "exp",
            Log => "log",
            Sqrt => "sqrt",
            Relu => "relu",
            Sigmoid => "sigmoid",
            Silu => "silu",
            Clamp => "clamp",
            Tanh => "tanh",
            Sum => "sum",
            Mean => "mean",
            Max => "max",
            Min => "min",
            Softmax => "softmax",
            LogSoftmax => "log_softmax",
            LogSumExp => "logsumexp",
            Concat => "concat",
            Stack => "stack",
            IndexSelect => "index_select",
            Gather => "gather",
            ScatterAdd => "scatter_add",
            LayerNorm => "layer_norm",
            RmsNorm => "rms_norm",
            Conv2d => "conv2d",
            MaxPool2d => "max_pool2d",
            AvgPool2d => "avg_pool2d",
            Attention => "attention",
            Reshape => "reshape",
            Permute => "permute",
            Transpose => "transpose",
            BroadcastTo => "broadcast_to",
            Slice => "slice",
            Contiguous => "contiguous",
            Cast => "cast",
        }
    }
}

/// Allowed attributes depend on the operation; all unused fields are rejected.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attributes {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axis: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axes: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keepdim: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<FloatType>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub start: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub end: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lo: Option<Scalar>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hi: Option<Scalar>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indices: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_shape: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trailing_axes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epsilon: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stride: Option<[usize; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dilation: Option<[usize; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding: Option<[[usize; 2]; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub groups: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<[usize; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count_include_pad: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub causal: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask: Option<AttentionMaskSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttentionMaskSpec {
    pub shape: Vec<usize>,
    pub values: Vec<bool>,
}

impl Attributes {
    pub fn present(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        if self.axis.is_some() {
            names.push("axis");
        }
        if self.axes.is_some() {
            names.push("axes");
        }
        if self.keepdim.is_some() {
            names.push("keepdim");
        }
        if self.shape.is_some() {
            names.push("shape");
        }
        if self.dtype.is_some() {
            names.push("dtype");
        }
        if self.start.is_some() {
            names.push("start");
        }
        if self.end.is_some() {
            names.push("end");
        }
        if self.step.is_some() {
            names.push("step");
        }
        if self.lo.is_some() {
            names.push("lo");
        }
        if self.hi.is_some() {
            names.push("hi");
        }
        if self.indices.is_some() {
            names.push("indices");
        }
        if self.index_shape.is_some() {
            names.push("index_shape");
        }
        if self.trailing_axes.is_some() {
            names.push("trailing_axes");
        }
        if self.epsilon.is_some() {
            names.push("epsilon");
        }
        if self.stride.is_some() {
            names.push("stride");
        }
        if self.dilation.is_some() {
            names.push("dilation");
        }
        if self.padding.is_some() {
            names.push("padding");
        }
        if self.groups.is_some() {
            names.push("groups");
        }
        if self.kernel.is_some() {
            names.push("kernel");
        }
        if self.count_include_pad.is_some() {
            names.push("count_include_pad");
        }
        if self.causal.is_some() {
            names.push("causal");
        }
        if self.scale.is_some() {
            names.push("scale");
        }
        if self.mask.is_some() {
            names.push("mask");
        }
        names
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub id: String,
    pub op: Operation,
    pub inputs: Vec<String>,
    #[serde(default)]
    pub attrs: Attributes,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Graph {
    pub version: u32,
    pub inputs: Vec<Input>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<String>,
}
