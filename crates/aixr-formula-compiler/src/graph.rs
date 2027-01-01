//! Lower checked formula SSA into a real typed native graph and reusable Runtime
//! session. The graph handles tensor arithmetic; the adapter enforces the
//! scalar formula domain contract with native per-instruction finite guards.
//! No scalar re-evaluation, artificial traces or implicit fallback.
use crate::error::{limit, reserve};
use crate::{
    BinaryOp, BoolBinaryOp, CompareOp, CompiledFormula, DomainPolicy, FormulaError, InputSpec,
    NodeId, Operation, Result, Type, UnaryOp, Value,
};
use aixr_core::Layout;
use aixr_runtime::{typed_graph as tg, Runtime, SessionId, TypedJobId};
use std::collections::BTreeSet;
use std::time::Duration;

fn graph_error(message: impl ToString) -> FormulaError {
    let message = message.to_string();
    // Runtime preserves graph execution diagnostics as strings. The guard
    // IDs are generated here, never sourced from user identifiers.
    if let Some((_, detail)) = message.split_once("node guard_") {
        if let Some((node, lane)) =
            detail.split_once(": checked native finite guard failed at lane ")
        {
            if let (Ok(node), Ok(lane)) = (node.parse::<usize>(), lane.parse::<usize>()) {
                return FormulaError::Domain {
                    node,
                    message: format!("non-finite checked native intermediate at row {lane}"),
                };
            }
        }
    }
    FormulaError::Graph {
        node: None,
        message,
    }
}
fn dtype(ty: Type) -> tg::DType {
    match ty {
        Type::F32 => tg::DType::F32,
        Type::F64 => tg::DType::F64,
        Type::Bool => tg::DType::Bool,
    }
}
fn literal(v: Value) -> tg::Data {
    match v {
        Value::F32Bits(x) => {
            tg::Data::F32(vec![tg::FloatScalar::Number(f64::from(f32::from_bits(x)))])
        }
        Value::F64Bits(x) => tg::Data::F64(vec![tg::FloatScalar::Number(f64::from_bits(x))]),
        Value::Bool(x) => tg::Data::Bool(vec![x]),
    }
}
fn input_id(i: usize) -> String {
    format!("input_{i}")
}
fn node_id(i: usize) -> String {
    format!("v_{i}")
}

/// Each live floating instruction is checked by a native guard before
/// dependent work, without extra observation outputs. Checked-domain errors hidden
/// by later operations must not turn into successful formula outputs.
#[derive(Debug)]
pub struct FormulaGraphPlan {
    graph: tg::Graph,
    validated: tg::ValidatedGraph,
    limits: tg::Limits,
    shape: Vec<usize>,
    input_shapes: Vec<Vec<usize>>,
    rows: usize,
    signature: Vec<InputSpec>,
    guard_count: usize,
    primal_ids: Vec<String>,
    result_ids: Vec<String>,
    output_types: Vec<Type>,
    result_copy_bytes: usize,
    logical_admission_bytes: usize,
}
#[derive(Debug)]
pub struct FormulaGraphExecution {
    /// Formula output order, including repeated expressions. No intermediate
    /// observation payloads are materialized as outputs.
    pub outputs: Vec<tg::Literal>,
    pub device: &'static str,
    pub fallback_used: bool,
    pub executed_nodes: usize,
    pub validated_scalar_work: u64,
    pub validated_logical_bytes: usize,
    /// Conservative bytes in the returned formula output copy.
    pub result_copy_bytes: usize,
    /// Conservative native graph + feeds + requested outputs + result
    /// copies; not allocator footprint or RSS.
    pub logical_admission_bytes: usize,
    /// Real native worker identity for a Runtime job; absent for direct CPU.
    pub worker_thread: Option<String>,
    pub job_sequence: Option<u64>,
}

/// A native execution attempt; failed checked operations return no partial
/// output values. Progress is emitted by the same dispatcher as execute().
#[derive(Debug)]
pub struct FormulaGraphAttempt {
    pub result: Result<FormulaGraphExecution>,
    pub progress: tg::ExecutionProgress,
}

struct Builder {
    graph: tg::Graph,
    limits: tg::Limits,
}
impl Builder {
    fn new(limits: &tg::Limits, expected: usize) -> Result<Self> {
        Ok(Self {
            graph: tg::Graph {
                version: 1,
                inputs: reserve(expected.min(limits.max_inputs), "typed graph inputs")?,
                nodes: reserve(expected.min(limits.max_nodes), "typed graph nodes")?,
                outputs: Vec::new(),
            },
            limits: limits.clone(),
        })
    }
    fn input(&mut self, x: tg::Input) -> Result<()> {
        limit(
            "lowered graph inputs",
            self.graph
                .inputs
                .len()
                .checked_add(1)
                .ok_or(FormulaError::Overflow)?,
            self.limits.max_inputs,
        )?;
        self.graph
            .inputs
            .try_reserve(1)
            .map_err(|_| FormulaError::Allocation("graph input"))?;
        self.graph.inputs.push(x);
        Ok(())
    }
    fn node(&mut self, id: String, inputs: Vec<String>, op: tg::Op) -> Result<String> {
        limit(
            "lowered graph nodes",
            self.graph
                .nodes
                .len()
                .checked_add(1)
                .ok_or(FormulaError::Overflow)?,
            self.limits.max_nodes,
        )?;
        self.graph
            .nodes
            .try_reserve(1)
            .map_err(|_| FormulaError::Allocation("graph node"))?;
        self.graph.nodes.push(tg::Node {
            id: id.clone(),
            inputs,
            op,
        });
        Ok(id)
    }
}
impl CompiledFormula {
    /// Specialize the compiled formula for one exact pointwise shape.
    ///
    /// Checked policy only. Native graph finite guards run immediately after each
    /// live float instruction, before dependent work. No intermediate observation
    /// outputs are copied. This catches eager-domain errors even when a later comparison or
    /// arithmetic masks them. Declared input intervals also apply to unused
    /// inputs. The compiler's optimized SSA is lowered, not reparsed.
    ///
    pub fn lower_typed_graph(
        &self,
        shape: &[usize],
        limits: &tg::Limits,
    ) -> Result<FormulaGraphPlan> {
        limit("graph rank", shape.len(), limits.max_rank)?;
        limit("graph inputs", self.inputs.len(), limits.max_inputs)?;
        let input_shapes = vec![shape.to_vec(); self.inputs.len()];
        self.lower_broadcast_graph(shape, &input_shapes, limits)
    }

    /// Explicitly specialize one schema input shape per formula input. Each
    /// shape must right-align and broadcast to the declared output shape.
    /// The native graph performs expansion, with no scalar evaluator fallback.
    /// Every provided source element remains subject to declared intervals,
    /// even if a zero output axis means that the source is not selected.
    pub fn lower_broadcast_graph(
        &self,
        shape: &[usize],
        input_shapes: &[Vec<usize>],
        limits: &tg::Limits,
    ) -> Result<FormulaGraphPlan> {
        if input_shapes.len() != self.inputs.len() {
            return Err(graph_error("broadcast input shape count mismatch"));
        }
        if self.options.policy != DomainPolicy::Checked {
            return Err(graph_error("typed graph bridge requires Checked policy; cannot guarantee IEEE NaN bit payload identity"));
        }
        limit("graph rank", shape.len(), limits.max_rank)?;
        let rows = Layout::checked_numel(shape)?;
        self.work(rows, 1)?;
        limit("graph elements", rows, limits.max_elements)?;
        let mut builder = Builder::new(limits, self.nodes.len())?;
        limit("graph inputs", self.inputs.len(), limits.max_inputs)?;
        for (i, spec) in self.inputs.iter().enumerate() {
            let src = &input_shapes[i];
            limit("graph input rank", src.len(), limits.max_rank)?;
            if src.len() > shape.len()
                || src
                    .iter()
                    .rev()
                    .zip(shape.iter().rev())
                    .any(|(s, d)| *s != 1 && s != d)
            {
                return Err(FormulaError::Input {
                    index: i,
                    message: "input cannot broadcast to declared result shape".into(),
                });
            }
            limit(
                "graph input elements",
                Layout::checked_numel(src)?,
                limits.max_elements,
            )?;
            builder.input(tg::Input {
                id: input_id(i),
                dtype: dtype(spec.ty),
                shape: src.clone(),
                constant: None,
            })?;
        }
        let mut values = reserve::<String>(self.nodes.len(), "graph value mapping")?;
        let mut guard_count = 0usize;
        for (i, n) in self.nodes.iter().enumerate() {
            // Verified and optimized formula SSA is topological.
            let name = node_id(i);
            let get = |id: NodeId| values[id.0].clone();
            let mut value = match n.op {
                Operation::Input(index) => {
                    if input_shapes[index] == shape {
                        input_id(index)
                    } else {
                        builder.node(
                            name,
                            vec![input_id(index)],
                            tg::Op::Broadcast {
                                shape: shape.to_vec(),
                            },
                        )?
                    }
                }
                Operation::Constant(v) => {
                    let constant_id = format!("const_{i}");
                    builder.input(tg::Input {
                        id: constant_id.clone(),
                        dtype: dtype(v.ty()),
                        shape: vec![],
                        constant: Some(literal(v)),
                    })?;
                    if shape.is_empty() {
                        constant_id
                    } else {
                        builder.node(
                            name,
                            vec![constant_id],
                            tg::Op::Broadcast {
                                shape: shape.to_vec(),
                            },
                        )?
                    }
                }
                Operation::Unary {
                    kind: UnaryOp::PowI(exponent),
                    x,
                } => builder.node(name, vec![get(x)], tg::Op::FloatPowI { exponent })?,
                Operation::Unary { kind, x } => {
                    let op = match kind {
                        UnaryOp::Neg => tg::FloatUnary::Neg,
                        UnaryOp::Abs => tg::FloatUnary::Abs,
                        UnaryOp::Relu => tg::FloatUnary::Relu,
                        UnaryOp::Exp => tg::FloatUnary::Exp,
                        UnaryOp::Log => tg::FloatUnary::Log,
                        UnaryOp::Sqrt => tg::FloatUnary::Sqrt,
                        UnaryOp::Sin => tg::FloatUnary::Sin,
                        UnaryOp::Cos => tg::FloatUnary::Cos,
                        UnaryOp::Tanh => tg::FloatUnary::Tanh,
                        UnaryOp::Sigmoid => tg::FloatUnary::Sigmoid,
                        UnaryOp::Softplus => tg::FloatUnary::Softplus,
                        UnaryOp::PowI(_) => unreachable!("separate native lowering"),
                    };
                    builder.node(name, vec![get(x)], tg::Op::FloatUnary { op })?
                }
                Operation::Binary { kind, a, b } => {
                    let op = match kind {
                        BinaryOp::Add => tg::Binary::Add,
                        BinaryOp::Sub => tg::Binary::Sub,
                        BinaryOp::Mul => tg::Binary::Mul,
                        BinaryOp::Div => tg::Binary::Div,
                        BinaryOp::Min => tg::Binary::Min,
                        BinaryOp::Max => tg::Binary::Max,
                    };
                    builder.node(name, vec![get(a), get(b)], tg::Op::FloatBinary { op })?
                }
                Operation::Compare { kind, a, b } => {
                    let op = match kind {
                        CompareOp::Equal => tg::Compare::Eq,
                        CompareOp::Less => tg::Compare::Lt,
                        CompareOp::LessEqual => tg::Compare::Le,
                        CompareOp::Greater => tg::Compare::Gt,
                        CompareOp::GreaterEqual => tg::Compare::Ge,
                    };
                    builder.node(name, vec![get(a), get(b)], tg::Op::Compare { op })?
                }
                Operation::BoolBinary { kind, a, b } => {
                    let op = match kind {
                        BoolBinaryOp::And => tg::Logical::And,
                        BoolBinaryOp::Or => tg::Logical::Or,
                    };
                    builder.node(name, vec![get(a), get(b)], tg::Op::Logical { op })?
                }
                Operation::Not(x) => builder.node(name, vec![get(x)], tg::Op::Not)?,
                Operation::Cast { input, to } => builder.node(
                    name,
                    vec![get(input)],
                    tg::Op::Cast {
                        to: dtype(to),
                        mode: tg::CastMode::RoundFloat,
                    },
                )?,
                Operation::Select {
                    condition,
                    when_true,
                    when_false,
                } => builder.node(
                    name,
                    vec![get(condition), get(when_true), get(when_false)],
                    tg::Op::Select,
                )?,
            };
            if n.ty.is_float() {
                value =
                    builder.node(format!("guard_{i}"), vec![value], tg::Op::FloatAssertFinite)?;
                guard_count = guard_count.checked_add(1).ok_or(FormulaError::Overflow)?;
            }
            values.push(value);
        }
        let result_ids: Vec<_> = self.outputs.iter().map(|id| values[id.0].clone()).collect();
        let output_types: Vec<_> = self.output_types().collect();
        // Ordered first occurrence: only requested outputs.
        // Duplicate formula outputs are reconstructed later.
        let mut seen = BTreeSet::new();
        for name in &result_ids {
            if seen.insert(name.clone()) {
                limit(
                    "checked graph outputs",
                    builder
                        .graph
                        .outputs
                        .len()
                        .checked_add(1)
                        .ok_or(FormulaError::Overflow)?,
                    limits.max_outputs,
                )?;
                builder.graph.outputs.push(name.clone());
            }
        }
        let validated = tg::validate(&builder.graph, limits).map_err(graph_error)?;
        // Check all lowered values individually against the checked formula
        // shapes/types. Intermediate constant scalar and select gates have
        // separately validated graph metadata, not formula mapping entries.
        for (i, name) in values.iter().enumerate() {
            let info = validated
                .values()
                .get(name)
                .ok_or_else(|| graph_error("formula mapping missing from verified graph"))?;
            if info.shape != shape || info.dtype != dtype(self.nodes[i].ty) {
                return Err(graph_error("formula mapping shape or type mismatch"));
            }
        }
        // Admission covers output reconstruction, including repeated formula
        // result ports. Graph's own admission separately charges native graph
        // work and owned output payloads. This is logical, not RSS.
        let result_copy_bytes = output_types.iter().try_fold(0usize, |sum, &ty| {
            let bytes = rows
                .checked_mul(dtype(ty).bytes())
                .ok_or(FormulaError::Overflow)?;
            sum.checked_add(bytes).ok_or(FormulaError::Overflow)
        })?;
        // The direct graph path also materializes literal outputs and
        // retains the original external feed payload. Count both explicitly,
        // as the native Runtime session does for its own reservation. This
        // additionally charges the formula's possibly repeated result copies.
        let feed_bytes = builder
            .graph
            .inputs
            .iter()
            .filter(|i| i.constant.is_none())
            .try_fold(0usize, |n, i| {
                n.checked_add(validated.values()[&i.id].logical_bytes)
                    .ok_or(FormulaError::Overflow)
            })?;
        let output_bytes = builder.graph.outputs.iter().try_fold(0usize, |n, id| {
            n.checked_add(validated.values()[id].logical_bytes)
                .ok_or(FormulaError::Overflow)
        })?;
        let logical_admission_bytes = validated
            .total_logical_bytes()
            .checked_add(feed_bytes)
            .and_then(|n| n.checked_add(output_bytes))
            .and_then(|n| n.checked_add(result_copy_bytes))
            .ok_or(FormulaError::Overflow)?;
        limit(
            "graph + inputs + outputs + formula result copy bytes",
            logical_admission_bytes,
            limits.max_logical_bytes,
        )?;
        Ok(FormulaGraphPlan {
            graph: builder.graph,
            validated,
            limits: limits.clone(),
            shape: shape.to_vec(),
            input_shapes: input_shapes.to_vec(),
            rows,
            signature: self.inputs.clone(),
            guard_count,
            primal_ids: values,
            result_ids,
            output_types,
            result_copy_bytes,
            logical_admission_bytes,
        })
    }
}
impl FormulaGraphPlan {
    /// Read-only inspectable graph including checked per-instruction guard nodes.
    /// Execute via plan/session to preserve the formula's checked contract.
    pub fn graph(&self) -> &tg::Graph {
        &self.graph
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn output_types(&self) -> &[Type] {
        &self.output_types
    }
    /// Number of native float guards (legacy method name retained for callers).
    /// No intermediate observation outputs are returned.
    pub fn observation_count(&self) -> usize {
        self.guard_count
    }
    pub fn estimated_scalar_work(&self) -> u64 {
        self.validated.estimated_scalar_work()
    }
    pub fn logical_graph_bytes(&self) -> usize {
        self.validated.total_logical_bytes()
    }
    pub fn result_copy_bytes(&self) -> usize {
        self.result_copy_bytes
    }
    pub fn logical_admission_bytes(&self) -> usize {
        self.logical_admission_bytes
    }

    /// Reduce a caller-supplied expanded pointwise cotangent to the original
    /// input shape (the exact linear adjoint of the plan's broadcasting).
    ///
    /// This executes an independently validated native graph reduction and
    /// reshape at the declared input dtype. It does not differentiate the
    /// pointwise formula; obtaining its expanded cotangent remains a separate
    /// contract. No CPU scalar formula evaluator participates.
    pub fn reduce_broadcast_cotangent(
        &self,
        input_index: usize,
        expanded: tg::Literal,
    ) -> Result<tg::Literal> {
        let spec = self
            .signature
            .get(input_index)
            .ok_or_else(|| FormulaError::Input {
                index: input_index,
                message: "broadcast cotangent input index out of range".into(),
            })?;
        if !spec.ty.is_float()
            || expanded.shape != self.shape
            || expanded.data.dtype() != dtype(spec.ty)
            || expanded.data.len() != self.rows
        {
            return Err(FormulaError::Input {
                index: input_index,
                message: "broadcast cotangent shape or dtype mismatch".into(),
            });
        }
        let target = &self.input_shapes[input_index];
        let pad = self.shape.len() - target.len();
        let axes = (0..self.shape.len())
            .filter(|&i| i < pad || (target[i - pad] == 1 && self.shape[i] != 1))
            .collect::<Vec<_>>();
        let mut builder = Builder::new(&self.limits, 3)?;
        let id = "cotangent".to_owned();
        builder.input(tg::Input {
            id: id.clone(),
            shape: self.shape.clone(),
            dtype: dtype(spec.ty),
            constant: None,
        })?;
        let guarded = builder.node(
            "grad_input_check".into(),
            vec![id.clone()],
            tg::Op::FloatAssertFinite,
        )?;
        let reduced = if axes.is_empty() {
            guarded
        } else {
            builder.node(
                "grad_reduce".into(),
                vec![guarded],
                tg::Op::FloatReduceAxes {
                    op: tg::FloatReduce::Sum,
                    axes,
                    keepdim: true,
                },
            )?
        };
        let reshaped = builder.node(
            "grad_reshape".into(),
            vec![reduced],
            tg::Op::Reshape {
                shape: target.clone(),
            },
        )?;
        let result = builder.node(
            "grad_output_check".into(),
            vec![reshaped],
            tg::Op::FloatAssertFinite,
        )?;
        builder.graph.outputs.push(result.clone());
        let verified = tg::validate(&builder.graph, &self.limits).map_err(graph_error)?;
        let feed_bytes = self
            .rows
            .checked_mul(dtype(spec.ty).bytes())
            .ok_or(FormulaError::Overflow)?;
        let returned_bytes = verified.values()[&result].logical_bytes;
        let admission = verified
            .total_logical_bytes()
            .checked_add(feed_bytes)
            .and_then(|n| n.checked_add(returned_bytes))
            .ok_or(FormulaError::Overflow)?;
        limit(
            "broadcast cotangent logical bytes",
            admission,
            self.limits.max_logical_bytes,
        )?;
        let mut report = tg::execute_validated(&verified, &[(id, expanded)].into_iter().collect())
            .map_err(graph_error)?;
        if report.device != "cpu:typed_native"
            || report.fallback_used
            || report.executed_nodes != builder.graph.nodes.len()
        {
            return Err(graph_error(
                "broadcast cotangent execution contract mismatch",
            ));
        }
        report
            .outputs
            .remove(&result)
            .ok_or_else(|| graph_error("broadcast cotangent result missing"))
    }

    fn feeds(&self, inputs: Vec<tg::Literal>) -> Result<tg::TensorSet> {
        if inputs.len() != self.signature.len() {
            return Err(FormulaError::Input {
                index: inputs.len(),
                message: format!("expected {} tensor inputs", self.signature.len()),
            });
        }
        let mut feeds = tg::TensorSet::new();
        for (i, (spec, x)) in self.signature.iter().zip(inputs).enumerate() {
            let input_err = |message: &str| FormulaError::Input {
                index: i,
                message: message.into(),
            };
            if x.shape != self.input_shapes[i]
                || x.data.dtype() != dtype(spec.ty)
                || x.data.len() != Layout::checked_numel(&self.input_shapes[i])?
            {
                return Err(input_err("typed input shape, dtype or count mismatch"));
            }
            if let tg::Data::F32(v) | tg::Data::F64(v) = &x.data {
                for y in v {
                    let a = y.value();
                    // Validate the actual native input (F32 conversion) and
                    // retain the graph schema's requirement that raw numeric
                    // literals cannot encode infinities/NaNs by Number.
                    let a = if spec.ty == Type::F32 {
                        f64::from(a as f32)
                    } else {
                        a
                    };
                    if !a.is_finite() {
                        return Err(input_err("non-finite value in checked mode"));
                    }
                    if spec.interval.is_some_and(|r| !r.contains(a)) {
                        return Err(input_err("value outside declared interval"));
                    }
                }
            }
            feeds.insert(input_id(i), x);
        }
        Ok(feeds)
    }
    fn finish(
        &self,
        mut report: tg::ExecutionReport,
        worker_thread: Option<String>,
        job_sequence: Option<u64>,
    ) -> Result<FormulaGraphExecution> {
        if report.device != "cpu:typed_native"
            || report.fallback_used
            || report.executed_nodes != self.graph.nodes.len()
            || report.validated_scalar_work != self.validated.estimated_scalar_work()
            || report.validated_logical_bytes != self.validated.total_logical_bytes()
        {
            return Err(graph_error(
                "typed execution report does not match native verified plan",
            ));
        }
        let mut outputs = reserve(self.result_ids.len(), "formula outputs")?;
        // Move unique result values instead of duplicating all graph outputs.
        // Repeated formula outputs must remain separately owned by the caller.
        let mut last = std::collections::BTreeMap::new();
        for (i, name) in self.result_ids.iter().enumerate() {
            last.insert(name.as_str(), i);
        }
        for (i, (name, ty)) in self.result_ids.iter().zip(&self.output_types).enumerate() {
            let x = if last[name.as_str()] == i {
                report.outputs.remove(name)
            } else {
                report.outputs.get(name).cloned()
            }
            .ok_or_else(|| graph_error("missing result port"))?;
            if x.shape != self.shape || x.data.dtype() != dtype(*ty) || x.data.len() != self.rows {
                return Err(graph_error("invalid formula result metadata"));
            }
            outputs.push(x);
        }
        Ok(FormulaGraphExecution {
            outputs,
            device: report.device,
            fallback_used: report.fallback_used,
            executed_nodes: report.executed_nodes,
            validated_scalar_work: report.validated_scalar_work,
            validated_logical_bytes: report.validated_logical_bytes,
            result_copy_bytes: self.result_copy_bytes,
            logical_admission_bytes: self.logical_admission_bytes,
            worker_thread,
            job_sequence,
        })
    }
    /// Actual direct CPU graph execution; no scalar formula evaluator is called.
    pub fn execute(&self, inputs: Vec<tg::Literal>) -> Result<FormulaGraphExecution> {
        let feeds = self.feeds(inputs)?;
        let report = tg::execute_validated(&self.validated, &feeds).map_err(graph_error)?;
        self.finish(report, None, None)
    }
    /// Observe the actual native checked dispatcher, retaining operation-level
    /// progress even when a domain guard stops the graph without outputs.
    pub fn execute_observed(&self, inputs: Vec<tg::Literal>) -> FormulaGraphAttempt {
        let feeds = match self.feeds(inputs) {
            Ok(feeds) => feeds,
            Err(error) => {
                return FormulaGraphAttempt {
                    result: Err(error),
                    progress: tg::ExecutionProgress::default(),
                }
            }
        };
        let attempt = tg::execute_observed(&self.validated, &feeds);
        FormulaGraphAttempt {
            result: attempt
                .result
                .map_err(graph_error)
                .and_then(|report| self.finish(report, None, None)),
            progress: attempt.progress,
        }
    }
    /// Open a persistent native Runtime session. Actual common dispatcher
    /// performs graph execution; its limits additionally account owned feeds
    /// and returned graph outputs. Session is closed on drop.
    pub fn open<'a>(
        &'a self,
        runtime: &'a Runtime,
        config: tg::SessionConfig,
    ) -> Result<FormulaGraphSession<'a>> {
        let session = runtime
            .open_typed_session(runtime.cpu_device(), &self.graph, &self.limits, config)
            .map_err(graph_error)?;
        Ok(FormulaGraphSession {
            plan: self,
            runtime,
            session: Some(session),
        })
    }
}

/// Reusable native Runtime session, scoped to one immutable typed graph plan.
/// Jobs can be submitted in batches and collected out of order, preserving
/// existing native Runtime ownership/cancellation semantics.
pub struct FormulaGraphSession<'a> {
    plan: &'a FormulaGraphPlan,
    runtime: &'a Runtime,
    session: Option<SessionId>,
}
impl FormulaGraphSession<'_> {
    fn id(&self) -> SessionId {
        self.session.expect("live formula session")
    }
    pub fn submit(&self, inputs: Vec<tg::Literal>) -> Result<TypedJobId> {
        let feeds = self.plan.feeds(inputs)?;
        self.runtime
            .submit_typed_job(self.id(), feeds)
            .map_err(graph_error)
    }
    /// Timeout does not consume or cancel the job; caller may collect again,
    /// cancel or close. Terminal job is released even on checked domain error.
    pub fn collect(&self, job: TypedJobId, timeout: Duration) -> Result<FormulaGraphExecution> {
        self.runtime
            .wait_typed_job(self.id(), job, timeout)
            .map_err(graph_error)?;
        let result = self.runtime.take_typed_result(self.id(), job);
        let released = self.runtime.release_typed_job(self.id(), job);
        let result = result.map_err(graph_error)?;
        released.map_err(graph_error)?;
        self.plan.finish(
            result.report.execution,
            Some(result.report.worker_thread),
            Some(job.sequence()),
        )
    }
    pub fn cancel(&self, job: TypedJobId) -> Result<()> {
        self.runtime
            .cancel_typed_job(self.id(), job)
            .map_err(graph_error)
    }
    pub fn release(&self, job: TypedJobId) -> Result<()> {
        self.runtime
            .release_typed_job(self.id(), job)
            .map_err(graph_error)
    }
    /// Synchronous compatibility entry point on the same dispatcher; dispatch
    /// pause before call rejects immediately. Concurrent pause may hold queued
    /// work until resume/cancel/close, as in Runtime's native synchronous API.
    pub fn execute(&self, inputs: Vec<tg::Literal>) -> Result<FormulaGraphExecution> {
        let feeds = self.plan.feeds(inputs)?;
        let job = self
            .runtime
            .reserve_typed_job(self.id())
            .map_err(graph_error)?;
        let result = match self.runtime.execute_typed_job(self.id(), job, feeds) {
            Ok(x) => x,
            Err(e) => {
                // On admission error Runtime may leave a reserved handle;
                // on terminal failures the handle is already consumed.
                let _ = self.runtime.release_typed_job(self.id(), job);
                return Err(graph_error(e));
            }
        };
        self.plan.finish(
            result.report.execution,
            Some(result.report.worker_thread),
            Some(job.sequence()),
        )
    }
    pub fn close(mut self) -> Result<()> {
        let id = self.id();
        self.runtime.close_session(id).map_err(graph_error)?;
        self.session = None;
        Ok(())
    }
}
impl Drop for FormulaGraphSession<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.session.take() {
            let _ = self.runtime.close_session(id);
        }
    }
}

mod derivative_native;
pub use derivative_native::{
    DerivativeGraphExecution, DerivativeGraphPlan, DerivativeGraphSession, DerivativeMode,
};
