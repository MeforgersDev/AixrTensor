use crate::error::{limit, reserve};
use crate::{FormulaError, Interval, Result, Type, Value};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_inputs: usize,
    pub max_nodes: usize,
    pub max_outputs: usize,
    pub max_name_bytes: usize,
    pub max_source_bytes: usize,
    pub max_tokens: usize,
    pub max_parse_depth: usize,
    pub max_batch_rows: usize,
    pub max_work: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_inputs: 4096,
            max_nodes: 100_000,
            max_outputs: 4096,
            max_name_bytes: 128,
            max_source_bytes: 1024 * 1024,
            max_tokens: 200_000,
            max_parse_depth: 128,
            max_batch_rows: 1_000_000,
            max_work: 100_000_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct InputSpec {
    pub name: String,
    pub ty: Type,
    pub interval: Option<Interval>,
}
impl InputSpec {
    pub fn new(name: impl Into<String>, ty: Type) -> Self {
        Self {
            name: name.into(),
            ty,
            interval: None,
        }
    }
    pub fn bounded(mut self, interval: Interval) -> Self {
        self.interval = Some(interval);
        self
    }
}

/// Explicit topological index scoped to one FormulaSpec. Raw IDs are accepted
/// for interchange, but the verifier rejects forward, missing and cyclic edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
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
    Softplus,
    PowI(i32),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompareOp {
    Equal,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoolBinaryOp {
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Operation {
    Input(usize),
    Constant(Value),
    Unary {
        kind: UnaryOp,
        x: NodeId,
    },
    Binary {
        kind: BinaryOp,
        a: NodeId,
        b: NodeId,
    },
    Compare {
        kind: CompareOp,
        a: NodeId,
        b: NodeId,
    },
    BoolBinary {
        kind: BoolBinaryOp,
        a: NodeId,
        b: NodeId,
    },
    Not(NodeId),
    Select {
        condition: NodeId,
        when_true: NodeId,
        when_false: NodeId,
    },
    Cast {
        input: NodeId,
        to: Type,
    },
}
impl Operation {
    pub fn operands(self) -> [Option<NodeId>; 3] {
        match self {
            Self::Input(_) | Self::Constant(_) => [None, None, None],
            Self::Unary { x, .. } | Self::Not(x) | Self::Cast { input: x, .. } => {
                [Some(x), None, None]
            }
            Self::Binary { a, b, .. }
            | Self::Compare { a, b, .. }
            | Self::BoolBinary { a, b, .. } => [Some(a), Some(b), None],
            Self::Select {
                condition,
                when_true,
                when_false,
            } => [Some(condition), Some(when_true), Some(when_false)],
        }
    }
    pub(crate) fn remap(self, mut f: impl FnMut(NodeId) -> Result<NodeId>) -> Result<Self> {
        Ok(match self {
            Self::Input(_) | Self::Constant(_) => self,
            Self::Unary { kind, x } => Self::Unary { kind, x: f(x)? },
            Self::Binary { kind, a, b } => Self::Binary {
                kind,
                a: f(a)?,
                b: f(b)?,
            },
            Self::Compare { kind, a, b } => Self::Compare {
                kind,
                a: f(a)?,
                b: f(b)?,
            },
            Self::BoolBinary { kind, a, b } => Self::BoolBinary {
                kind,
                a: f(a)?,
                b: f(b)?,
            },
            Self::Not(x) => Self::Not(f(x)?),
            Self::Select {
                condition,
                when_true,
                when_false,
            } => Self::Select {
                condition: f(condition)?,
                when_true: f(when_true)?,
                when_false: f(when_false)?,
            },
            Self::Cast { input, to } => Self::Cast {
                input: f(input)?,
                to,
            },
        })
    }
    pub(crate) fn infer(
        self,
        inputs: &[InputSpec],
        value_type: impl Fn(NodeId) -> Result<Type>,
        node: usize,
    ) -> Result<Type> {
        let err = |message: &str| FormulaError::Type {
            node: Some(node),
            message: message.into(),
        };
        Ok(match self {
            Self::Input(index) => {
                inputs
                    .get(index)
                    .ok_or_else(|| FormulaError::Graph {
                        node: Some(node),
                        message: "input index outside signature".into(),
                    })?
                    .ty
            }
            Self::Constant(value) => value.ty(),
            Self::Unary { kind, x } => {
                let ty = value_type(x)?;
                if !ty.is_float() {
                    return Err(err("unary arithmetic requires floating operand"));
                }
                if let UnaryOp::PowI(n) = kind {
                    if !(-1024..=1024).contains(&n) {
                        return Err(err("powi exponent outside supported [-1024,1024]"));
                    }
                }
                ty
            }
            Self::Binary { a, b, .. } => {
                let a = value_type(a)?;
                let b = value_type(b)?;
                if a != b || !a.is_float() {
                    return Err(err(
                        "binary arithmetic requires identical floating types; cast explicitly",
                    ));
                }
                a
            }
            Self::Compare { kind, a, b } => {
                let a = value_type(a)?;
                let b = value_type(b)?;
                if a != b || (a == Type::Bool && kind != CompareOp::Equal) {
                    return Err(err(
                        "comparison requires equal float types or bool equality",
                    ));
                }
                Type::Bool
            }
            Self::BoolBinary { a, b, .. } => {
                if value_type(a)? != Type::Bool || value_type(b)? != Type::Bool {
                    return Err(err("boolean operation requires bool operands"));
                }
                Type::Bool
            }
            Self::Not(x) => {
                if value_type(x)? != Type::Bool {
                    return Err(err("logical not requires bool"));
                }
                Type::Bool
            }
            Self::Select {
                condition,
                when_true,
                when_false,
            } => {
                if value_type(condition)? != Type::Bool {
                    return Err(err("select condition must be bool"));
                }
                let a = value_type(when_true)?;
                let b = value_type(when_false)?;
                if a != b {
                    return Err(err("select branches must have identical types"));
                }
                a
            }
            Self::Cast { input, to } => {
                if !value_type(input)?.is_float() || !to.is_float() {
                    return Err(err("cast supports floating types only"));
                }
                to
            }
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Node {
    pub ty: Type,
    pub op: Operation,
}
#[derive(Debug, Clone, PartialEq)]
pub struct FormulaSpec {
    pub inputs: Vec<InputSpec>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<NodeId>,
}
impl FormulaSpec {
    pub fn verify(&self, limits: Limits) -> Result<()> {
        validate_inputs(&self.inputs, limits)?;
        limit("nodes", self.nodes.len(), limits.max_nodes)?;
        limit("outputs", self.outputs.len(), limits.max_outputs)?;
        if self.outputs.is_empty() {
            return Err(FormulaError::Graph {
                node: None,
                message: "formula requires at least one output".into(),
            });
        }
        for (i, node) in self.nodes.iter().enumerate() {
            for id in node.op.operands().into_iter().flatten() {
                if id.0 >= i {
                    return Err(FormulaError::Graph {
                        node: Some(i),
                        message: format!("non-topological or missing operand {}", id.0),
                    });
                }
            }
            let ty = node
                .op
                .infer(&self.inputs, |id| Ok(self.nodes[id.0].ty), i)?;
            if ty != node.ty {
                return Err(FormulaError::Type {
                    node: Some(i),
                    message: format!("declared {} differs from inferred {ty}", node.ty),
                });
            }
        }
        for output in &self.outputs {
            if output.0 >= self.nodes.len() {
                return Err(FormulaError::Graph {
                    node: None,
                    message: format!("missing output {}", output.0),
                });
            }
        }
        Ok(())
    }
}

pub(crate) fn identifier(value: &str) -> bool {
    let mut bytes = value.bytes();
    bytes
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
        && bytes.all(|c| c.is_ascii_alphanumeric() || c == b'_')
}
pub(crate) fn validate_inputs(inputs: &[InputSpec], limits: Limits) -> Result<()> {
    limit("inputs", inputs.len(), limits.max_inputs)?;
    let mut names = HashSet::new();
    names
        .try_reserve(inputs.len())
        .map_err(|_| FormulaError::Allocation("input names"))?;
    for (i, input) in inputs.iter().enumerate() {
        limit("input name bytes", input.name.len(), limits.max_name_bytes)?;
        if !identifier(&input.name)
            || matches!(input.name.as_str(), "true" | "false")
            || !names.insert(input.name.as_str())
        {
            return Err(FormulaError::Input {
                index: i,
                message: "invalid or duplicate input name".into(),
            });
        }
        if input.interval.is_some() && !input.ty.is_float() {
            return Err(FormulaError::Input {
                index: i,
                message: "bool inputs cannot have numeric intervals".into(),
            });
        }
        if let Some(range) = input.interval {
            range.validate()?;
        }
    }
    Ok(())
}

/// Checked append-only ergonomic construction of a raw typed IR.
#[derive(Debug)]
pub struct FormulaBuilder {
    spec: FormulaSpec,
    limits: Limits,
}
impl FormulaBuilder {
    pub fn new(inputs: Vec<InputSpec>, limits: Limits) -> Result<Self> {
        validate_inputs(&inputs, limits)?;
        limit("nodes", inputs.len(), limits.max_nodes)?;
        let mut nodes = reserve(inputs.len(), "initial IR inputs")?;
        for (i, input) in inputs.iter().enumerate() {
            nodes.push(Node {
                ty: input.ty,
                op: Operation::Input(i),
            });
        }
        Ok(Self {
            spec: FormulaSpec {
                inputs,
                nodes,
                outputs: Vec::new(),
            },
            limits,
        })
    }
    pub fn input(&self, name: &str) -> Result<NodeId> {
        self.spec
            .inputs
            .iter()
            .position(|x| x.name == name)
            .map(NodeId)
            .ok_or_else(|| FormulaError::Graph {
                node: None,
                message: format!("unknown input {name}"),
            })
    }
    pub fn input_at(&self, index: usize) -> Result<NodeId> {
        if index >= self.spec.inputs.len() {
            Err(FormulaError::Graph {
                node: None,
                message: "input outside signature".into(),
            })
        } else {
            Ok(NodeId(index))
        }
    }
    pub fn node_type(&self, id: NodeId) -> Result<Type> {
        self.spec
            .nodes
            .get(id.0)
            .map(|n| n.ty)
            .ok_or_else(|| FormulaError::Graph {
                node: Some(id.0),
                message: "missing node".into(),
            })
    }
    pub fn push(&mut self, op: Operation) -> Result<NodeId> {
        let index = self.spec.nodes.len();
        limit(
            "nodes",
            index.checked_add(1).ok_or(FormulaError::Overflow)?,
            self.limits.max_nodes,
        )?;
        let ty = op.infer(&self.spec.inputs, |id| self.node_type(id), index)?;
        self.spec
            .nodes
            .try_reserve(1)
            .map_err(|_| FormulaError::Allocation("IR node"))?;
        self.spec.nodes.push(Node { ty, op });
        Ok(NodeId(index))
    }
    pub fn constant(&mut self, value: Value) -> Result<NodeId> {
        self.push(Operation::Constant(value))
    }
    pub fn unary(&mut self, kind: UnaryOp, x: NodeId) -> Result<NodeId> {
        self.push(Operation::Unary { kind, x })
    }
    pub fn binary(&mut self, kind: BinaryOp, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.push(Operation::Binary { kind, a, b })
    }
    pub fn compare(&mut self, kind: CompareOp, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.push(Operation::Compare { kind, a, b })
    }
    pub fn bool_binary(&mut self, kind: BoolBinaryOp, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.push(Operation::BoolBinary { kind, a, b })
    }
    pub fn not(&mut self, x: NodeId) -> Result<NodeId> {
        self.push(Operation::Not(x))
    }
    pub fn select(
        &mut self,
        condition: NodeId,
        when_true: NodeId,
        when_false: NodeId,
    ) -> Result<NodeId> {
        self.push(Operation::Select {
            condition,
            when_true,
            when_false,
        })
    }
    pub fn cast(&mut self, input: NodeId, to: Type) -> Result<NodeId> {
        self.push(Operation::Cast { input, to })
    }
    pub fn finish(mut self, outputs: Vec<NodeId>) -> Result<FormulaSpec> {
        self.spec.outputs = outputs;
        self.spec.verify(self.limits)?;
        Ok(self.spec)
    }
}
