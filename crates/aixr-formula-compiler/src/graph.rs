//! Lower checked formula SSA into a real typed native graph and reusable Runtime
//! session. The graph handles tensor arithmetic; the adapter enforces the
//! scalar formula's domain contract with explicit checked observation outputs.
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
    FormulaError::Graph {
        node: None,
        message: message.to_string(),
    }
}
fn unsupported(i: usize, op: Operation) -> FormulaError {
    FormulaError::Graph {
        node: Some(i),
        message: format!("typed native graph has no exact lowering for {op:?}"),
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

/// Typed graph outputs include additional observation ports for every live
/// floating instruction. This is deliberate: checked-domain errors hidden
/// by later operations must not turn into successful formula outputs.
#[derive(Debug)]
pub struct FormulaGraphPlan {
    graph: tg::Graph,
    validated: tg::ValidatedGraph,
    limits: tg::Limits,
    shape: Vec<usize>,
    rows: usize,
    signature: Vec<InputSpec>,
    observations: Vec<(NodeId, String, Type)>,
    result_ids: Vec<String>,
    output_types: Vec<Type>,
    result_copy_bytes: usize,
    logical_admission_bytes: usize,
}
#[derive(Debug)]
pub struct FormulaGraphExecution {
    /// Formula output order, including repeated expressions. Other graph
    /// observation values are dropped after domain validation.
    pub outputs: Vec<tg::Literal>,
    pub device: &'static str,
    pub fallback_used: bool,
    pub executed_nodes: usize,
    pub validated_scalar_work: u64,
    pub validated_logical_bytes: usize,
    /// Conservative bytes in the returned formula output copy.
    pub result_copy_bytes: usize,
    /// Conservative native graph + feeds + observation outputs + result
    /// copies; not allocator footprint or RSS.
    pub logical_admission_bytes: usize,
    /// Real native worker identity for a Runtime job; absent for direct CPU.
    pub worker_thread: Option<String>,
    pub job_sequence: Option<u64>,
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
    /// Checked policy only. The typed graph uses IEEE kernels, so the adapter
    /// retains all live floating values and rejects nonfinite intermediates;
    /// this catches eager-domain errors even when a later comparison or
    /// arithmetic masks them. Declared input intervals also apply to unused
    /// inputs. The compiler's optimized SSA is lowered, not reparsed.
    ///
    /// Native graph does not yet implement float select, powi and several
    /// transcendental opcodes; they fail at specialization unless folded away
    /// by the existing formula compiler. Bool select is lowered to exact
    /// logical gates. No alternate evaluator is silently invoked.
    pub fn lower_typed_graph(
        &self,
        shape: &[usize],
        limits: &tg::Limits,
    ) -> Result<FormulaGraphPlan> {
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
            builder.input(tg::Input {
                id: input_id(i),
                dtype: dtype(spec.ty),
                shape: shape.to_vec(),
                constant: None,
            })?;
        }
        let mut values = reserve::<String>(self.nodes.len(), "graph value mapping")?;
        let mut observations = reserve(self.nodes.len(), "checked graph observations")?;
        for (i, n) in self.nodes.iter().enumerate() {
            // Verified and optimized formula SSA is topological.
            let name = node_id(i);
            let get = |id: NodeId| values[id.0].clone();
            let value = match n.op {
                Operation::Input(index) => input_id(index),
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
                Operation::Unary { kind, x } => {
                    let op = match kind {
                        UnaryOp::Neg => tg::FloatUnary::Neg,
                        UnaryOp::Abs => tg::FloatUnary::Abs,
                        UnaryOp::Relu => tg::FloatUnary::Relu,
                        UnaryOp::Exp => tg::FloatUnary::Exp,
                        UnaryOp::Log => tg::FloatUnary::Log,
                        UnaryOp::Sqrt => tg::FloatUnary::Sqrt,
                        _ => return Err(unsupported(i, n.op)),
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
                } if n.ty == Type::Bool => {
                    let cond = get(condition);
                    let not =
                        builder.node(format!("{name}_not"), vec![cond.clone()], tg::Op::Not)?;
                    let left = builder.node(
                        format!("{name}_left"),
                        vec![cond, get(when_true)],
                        tg::Op::Logical {
                            op: tg::Logical::And,
                        },
                    )?;
                    let right = builder.node(
                        format!("{name}_right"),
                        vec![not, get(when_false)],
                        tg::Op::Logical {
                            op: tg::Logical::And,
                        },
                    )?;
                    builder.node(
                        name,
                        vec![left, right],
                        tg::Op::Logical {
                            op: tg::Logical::Or,
                        },
                    )?
                }
                _ => return Err(unsupported(i, n.op)),
            };
            if n.ty.is_float() {
                observations.push((NodeId(i), value.clone(), n.ty));
            }
            values.push(value);
        }
        let result_ids: Vec<_> = self.outputs.iter().map(|id| values[id.0].clone()).collect();
        let output_types: Vec<_> = self.output_types().collect();
        // Ordered first occurrence: requested outputs followed by numeric
        // observations. Duplicate formula outputs are reconstructed later.
        let mut seen = BTreeSet::new();
        for name in result_ids
            .iter()
            .chain(observations.iter().map(|(_, s, _)| s))
        {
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
        // work and owned observation payloads. This is logical, not RSS.
        let result_copy_bytes = output_types.iter().try_fold(0usize, |sum, &ty| {
            let bytes = rows
                .checked_mul(dtype(ty).bytes())
                .ok_or(FormulaError::Overflow)?;
            sum.checked_add(bytes).ok_or(FormulaError::Overflow)
        })?;
        // The direct graph path also materializes literal observations and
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
        let observation_bytes = builder.graph.outputs.iter().try_fold(0usize, |n, id| {
            n.checked_add(validated.values()[id].logical_bytes)
                .ok_or(FormulaError::Overflow)
        })?;
        let logical_admission_bytes = validated
            .total_logical_bytes()
            .checked_add(feed_bytes)
            .and_then(|n| n.checked_add(observation_bytes))
            .and_then(|n| n.checked_add(result_copy_bytes))
            .ok_or(FormulaError::Overflow)?;
        limit(
            "graph + inputs + observations + formula result copy bytes",
            logical_admission_bytes,
            limits.max_logical_bytes,
        )?;
        Ok(FormulaGraphPlan {
            graph: builder.graph,
            validated,
            limits: limits.clone(),
            shape: shape.to_vec(),
            rows,
            signature: self.inputs.clone(),
            observations,
            result_ids,
            output_types,
            result_copy_bytes,
            logical_admission_bytes,
        })
    }
}
impl FormulaGraphPlan {
    /// Read-only inspectable graph including checked observation outputs.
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
    pub fn observation_count(&self) -> usize {
        self.observations.len()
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
            if x.shape != self.shape
                || x.data.dtype() != dtype(spec.ty)
                || x.data.len() != self.rows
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
        for &(id, ref name, ty) in &self.observations {
            let x = report
                .outputs
                .get(name)
                .ok_or_else(|| graph_error("missing checked observation"))?;
            if x.shape != self.shape || x.data.dtype() != dtype(ty) || x.data.len() != self.rows {
                return Err(graph_error("invalid checked observation metadata"));
            }
            let v = match &x.data {
                tg::Data::F32(v) | tg::Data::F64(v) => v,
                _ => return Err(graph_error("nonfloat observation")),
            };
            if let Some(row) = v.iter().position(|x| !x.value().is_finite()) {
                // With finite operands, supported log/sqrt/div/cast and
                // arithmetic domain violations necessarily produce Inf/NaN.
                // Never release any successful formula output on violation.
                return Err(FormulaError::Domain {
                    node: id.0,
                    message: format!("non-finite checked native intermediate at row {row}"),
                });
            }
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
    /// Open a persistent native Runtime session. Actual common dispatcher
    /// performs graph execution; its limits additionally account owned feeds
    /// and returned graph observations. Session is closed on drop.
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
