//! Native typed scalar/pointwise formula IR and checked compiler.
//!
//! Only pure deterministic operations are represented. CSE preserves exact
//! operand ordering, typed constant bits, and floating evaluation order.
//! Reachability is output-driven; select is eager over both branch inputs,
//! not a control-flow short circuit. Domain checks are explicit and the
//! derivative engine handles first-order JVP/VJP without external frameworks.

mod compiler;
mod derivative;
mod error;
mod eval;
mod ir;
mod parser;
mod range;
mod tensor;
mod value;

pub use compiler::{CompilationStats, CompileOptions, CompiledFormula, DomainGuard};
pub use derivative::{JvpResult, VjpResult};
pub use error::{FormulaError, Result};
pub use ir::{
    BinaryOp, BoolBinaryOp, CompareOp, FormulaBuilder, FormulaSpec, InputSpec, Limits, Node,
    NodeId, Operation, UnaryOp,
};
pub use parser::parse_formula;
pub use range::Interval;
pub use value::{DomainPolicy, Type, Value};

mod graph;
pub use aixr_runtime::typed_graph as graph_tensor;
pub use graph::{
    DerivativeGraphExecution, DerivativeGraphPlan, DerivativeGraphSession, DerivativeMode,
    FormulaGraphAttempt, FormulaGraphExecution, FormulaGraphPlan, FormulaGraphSession,
};
