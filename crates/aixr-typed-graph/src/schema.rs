use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DType {
    F32,
    F64,
    I32,
    I64,
    U8,
    Bool,
}
impl DType {
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }
    pub fn is_integer(self) -> bool {
        matches!(self, Self::I32 | Self::I64 | Self::U8)
    }
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::U8 | Self::Bool => 1,
        }
    }
    pub(crate) fn float(self) -> crate::Result<aixr_core::DType> {
        match self {
            Self::F32 => Ok(aixr_core::DType::F32),
            Self::F64 => Ok(aixr_core::DType::F64),
            _ => Err(crate::bad("not a floating dtype")),
        }
    }
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FloatScalar {
    Number(f64),
    Special(SpecialFloat),
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum SpecialFloat {
    #[serde(rename = "nan")]
    Nan,
    #[serde(rename = "+inf")]
    PositiveInfinity,
    #[serde(rename = "-inf")]
    NegativeInfinity,
}
impl FloatScalar {
    pub fn value(self) -> f64 {
        match self {
            Self::Number(x) => x,
            Self::Special(SpecialFloat::Nan) => f64::NAN,
            Self::Special(SpecialFloat::PositiveInfinity) => f64::INFINITY,
            Self::Special(SpecialFloat::NegativeInfinity) => f64::NEG_INFINITY,
        }
    }
    pub fn from_value(x: f64) -> Self {
        if x.is_nan() {
            Self::Special(SpecialFloat::Nan)
        } else if x == f64::INFINITY {
            Self::Special(SpecialFloat::PositiveInfinity)
        } else if x == f64::NEG_INFINITY {
            Self::Special(SpecialFloat::NegativeInfinity)
        } else {
            Self::Number(x)
        }
    }
}
/// Separate typed JSON arrays preserve every signed i64 bit; floats use
/// explicit special tokens rather than silently serializing NaN/Inf as null.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(
    tag = "dtype",
    content = "values",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum Data {
    F32(Vec<FloatScalar>),
    F64(Vec<FloatScalar>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    Bool(Vec<bool>),
}
impl Data {
    pub fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
            Self::I32(_) => DType::I32,
            Self::I64(_) => DType::I64,
            Self::U8(_) => DType::U8,
            Self::Bool(_) => DType::Bool,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) | Self::F64(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Literal {
    pub shape: Vec<usize>,
    pub data: Data,
}
pub type TensorSet = BTreeMap<String, Literal>;
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub id: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
    #[serde(default)]
    pub constant: Option<Data>,
}
macro_rules! names{($name:ident{$($v:ident),+})=>{
    #[derive(Debug,Clone,Copy,PartialEq,Eq,Serialize,Deserialize)]
    #[serde(rename_all="snake_case")]
    pub enum $name{$($v),+}
};}
names!(Binary {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max
});
names!(IntegerBinary {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Min,
    Max
});
names!(FloatUnary {
    Neg,
    Abs,
    Relu,
    Exp,
    Log,
    Sqrt,
    Sin,
    Cos,
    Tanh,
    Sigmoid,
    Softplus
});
/// One instruction of an ordered native unary chain. Operations match
/// the ordinary typed graph kernels, including the exponent attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "step", rename_all = "snake_case", deny_unknown_fields)]
pub enum FloatUnaryStep {
    Unary { op: FloatUnary },
    PowI { exponent: i32 },
}
names!(IntegerUnary { Neg, Abs });
names!(IntegerReduce {
    Sum,
    Product,
    Min,
    Max
});
names!(FloatReduce {
    Sum,
    Mean,
    Min,
    Max
});
names!(Compare {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge
});
names!(Logical { And, Or, Xor });
names!(BoolReduce { All, Any });
names!(Overflow {
    Checked,
    Saturating,
    Wrapping
});
names!(CastMode {
    Exact,
    RoundFloat,
    Truthy,
    Checked,
    Saturating,
    Wrapping
});
impl Overflow {
    pub(crate) fn native(self) -> aixr_integer::OverflowPolicy {
        match self {
            Self::Checked => aixr_integer::OverflowPolicy::Checked,
            Self::Saturating => aixr_integer::OverflowPolicy::Saturating,
            Self::Wrapping => aixr_integer::OverflowPolicy::Wrapping,
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Op {
    FloatBinary {
        op: Binary,
    },
    FloatUnary {
        op: FloatUnary,
    },
    FloatPowI {
        exponent: i32,
    },
    FloatUnaryChain {
        steps: Vec<FloatUnaryStep>,
    },
    FloatAssertFinite,
    /// Explicit affine U8 quantization. Scale dtype equals floating input
    /// dtype; zero-point is U8. Scalar parameters when axis is None,
    /// rank-one per-axis parameters otherwise. Round-to-nearest ties-even.
    QuantizeLinearU8 {
        axis: Option<usize>,
    },
    /// Exact integer subtraction before multiplying by scale at its dtype.
    DequantizeLinearU8 {
        axis: Option<usize>,
    },
    Select,
    /// Dynamic scalar axis (I32/I64), prefix sums in logical element order.
    CumulativeSum {
        /// Leading mapped dimensions excluded from dynamic axis numbering.
        #[serde(default)]
        leading_axes: usize,
        exclusive: bool,
        reverse: bool,
        overflow: Overflow,
    },
    /// Dynamic I64 scalar diagonal offset; zero excluded elements.
    Triangular {
        upper: bool,
    },
    OneHot {
        depth: usize,
        axis: usize,
    },
    /// Value-specialized integer range; runtime scalar values must reproduce len.
    IntegerRange {
        len: usize,
    },
    /// Float scalar bits are shape guards, not substituted tensor inputs.
    FloatRange {
        len: usize,
        bits: [u64; 3],
    },
    FloatReduce {
        op: FloatReduce,
        axis: Option<usize>,
    },
    FloatMatmul,
    IntegerMatmul {
        overflow: Overflow,
    },
    FloatReduceAxes {
        op: FloatReduce,
        axes: Vec<usize>,
        keepdim: bool,
    },
    IntegerReduceAxes {
        op: IntegerReduce,
        axes: Vec<usize>,
        keepdim: bool,
        overflow: Overflow,
    },
    BoolReduceAxes {
        op: BoolReduce,
        axes: Vec<usize>,
        keepdim: bool,
    },
    Concat {
        axis: usize,
    },
    Stack {
        axis: usize,
    },
    Slice {
        axis: usize,
        start: usize,
        end: usize,
        step: usize,
    },
    IntegerBinary {
        op: IntegerBinary,
        overflow: Overflow,
    },
    IntegerUnary {
        op: IntegerUnary,
        overflow: Overflow,
    },
    IntegerReduce {
        op: IntegerReduce,
        axis: Option<usize>,
        overflow: Overflow,
    },
    Compare {
        op: Compare,
    },
    Logical {
        op: Logical,
    },
    Not,
    BoolReduce {
        op: BoolReduce,
        axis: Option<usize>,
    },
    Cast {
        to: DType,
        mode: CastMode,
    },
    IndexSelect {
        axis: usize,
    },
    GatherAxis {
        axis: usize,
    },
    GatherNd {
        batch_dims: usize,
    },
    IntegerScatterNdAdd {
        batch_dims: usize,
        overflow: Overflow,
    },
    FloatScatterNdAdd {
        batch_dims: usize,
    },
    ScatterNdSet {
        batch_dims: usize,
    },
    Gather {
        axis: usize,
    },
    IntegerScatterAdd {
        axis: usize,
        overflow: Overflow,
    },
    FloatScatterAdd {
        axis: usize,
    },
    ScatterSet {
        axis: usize,
    },
    Reshape {
        shape: Vec<usize>,
    },
    Permute {
        axes: Vec<usize>,
    },
    Broadcast {
        shape: Vec<usize>,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node {
    pub id: String,
    pub inputs: Vec<String>,
    pub op: Op,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Graph {
    pub version: u32,
    pub inputs: Vec<Input>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<String>,
}
#[derive(Debug, Clone)]
pub struct Limits {
    pub max_inputs: usize,
    pub max_nodes: usize,
    pub max_outputs: usize,
    pub max_edges: usize,
    pub max_rank: usize,
    pub max_elements: usize,
    pub max_logical_bytes: usize,
    /// Cumulative shape-derived scalar work, including graph I/O materialization.
    /// Conservative admission units, not measured FLOPs or CPU time.
    pub max_scalar_work: u64,
    pub max_id_bytes: usize,
    pub max_file_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_inputs: 1024,
            max_nodes: 4096,
            max_outputs: 1024,
            max_edges: 16384,
            max_rank: 16,
            max_elements: 16_777_216,
            max_logical_bytes: 512 * 1024 * 1024,
            max_scalar_work: 1_000_000_000,
            max_id_bytes: 128,
            max_file_bytes: 64 * 1024 * 1024,
        }
    }
}
