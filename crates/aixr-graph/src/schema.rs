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
    Matmul,
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Relu,
    Sigmoid,
    Tanh,
    Sum,
    Mean,
    Max,
    Min,
    Softmax,
    Reshape,
    Permute,
    Transpose,
    BroadcastTo,
    Slice,
    Contiguous,
    Cast,
}
impl Operation {
    pub fn arity(self) -> usize {
        match self {
            Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Matmul => 2,
            _ => 1,
        }
    }
    pub fn name(self) -> &'static str {
        use Operation::*;
        match self {
            Add => "add",
            Sub => "sub",
            Mul => "mul",
            Div => "div",
            Matmul => "matmul",
            Neg => "neg",
            Abs => "abs",
            Exp => "exp",
            Log => "log",
            Sqrt => "sqrt",
            Relu => "relu",
            Sigmoid => "sigmoid",
            Tanh => "tanh",
            Sum => "sum",
            Mean => "mean",
            Max => "max",
            Min => "min",
            Softmax => "softmax",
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
