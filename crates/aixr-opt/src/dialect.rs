//! Transactional typed region legalization for the native CPU graph dispatcher.
//! Source regions have exact static signatures. A conversion target maps
//! region/call/loop boundary types independently of leaf-kernel storage types.
//! Only mathematically lossless integer widenings are admitted by this version.
use crate::{
    typed::{effect, Effect},
    OptError, Result,
};
use aixr_typed_graph as t;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::atomic::{AtomicBool, Ordering},
};
fn bad(s: impl Into<String>) -> OptError {
    OptError::Invariant(s.into())
}
fn unsupported(s: impl Into<String>) -> OptError {
    OptError::Unsupported(s.into())
}
fn native<T>(r: t::Result<T>) -> Result<T> {
    r.map_err(|e| bad(e.to_string()))
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or(OptError::ArithmeticOverflow("regional work"))
}
fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or(OptError::ArithmeticOverflow("regional work"))
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueType {
    pub shape: Vec<usize>,
    pub dtype: t::DType,
}
impl From<&t::ValueInfo> for ValueType {
    fn from(v: &t::ValueInfo) -> Self {
        Self {
            shape: v.shape.clone(),
            dtype: v.dtype,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Argument {
    pub id: String,
    pub ty: ValueType,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RegionOp {
    /// Source native graph with ordered nonconstant argument bindings and
    /// ordered result bindings. Leaf contains real checked native operations.
    Compute {
        graph: t::Graph,
        args: Vec<String>,
        results: Vec<String>,
    },
    Call {
        callee: String,
        args: Vec<String>,
        results: Vec<String>,
    },
    If {
        condition: String,
        then_region: String,
        else_region: String,
        args: Vec<String>,
        results: Vec<String>,
    },
    /// Fixed bounded trip count; each body invocation takes and yields exactly
    /// the carried tuple. A zero trip loop cannot evaluate the body.
    Loop {
        iterations: u32,
        body: String,
        args: Vec<String>,
        results: Vec<String>,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Region {
    pub args: Vec<Argument>,
    pub ops: Vec<RegionOp>,
    pub yields: Vec<String>,
    pub result_types: Vec<ValueType>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Module {
    pub regions: BTreeMap<String, Region>,
    pub entries: Vec<String>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntegerBoundary {
    Preserve,
    WideI64,
    U8ToI32,
    U8ToI64,
    I32ToI64,
}
#[derive(Clone, Debug)]
pub struct ConversionTarget {
    pub integer_boundary: IntegerBoundary,
    /// Explicit denied native opcode kinds. Boundary bridging casts are
    /// native opcodes too and obey this legality check.
    pub forbidden_native_ops: BTreeSet<String>,
    pub allow_source_materialization: bool,
    /// Try full source bridging first, then a proven direct widening.
    pub prefer_source_materialization: bool,
    pub allow_call: bool,
    pub allow_if: bool,
    pub allow_loop: bool,
}
impl Default for ConversionTarget {
    fn default() -> Self {
        Self {
            integer_boundary: IntegerBoundary::WideI64,
            forbidden_native_ops: BTreeSet::new(),
            allow_source_materialization: true,
            prefer_source_materialization: false,
            allow_call: true,
            allow_if: true,
            allow_loop: true,
        }
    }
}
impl ConversionTarget {
    fn map(&self, v: &ValueType) -> ValueType {
        let dtype = match (self.integer_boundary, v.dtype) {
            (IntegerBoundary::WideI64, t::DType::I32 | t::DType::U8)
            | (IntegerBoundary::U8ToI64, t::DType::U8)
            | (IntegerBoundary::I32ToI64, t::DType::I32) => t::DType::I64,
            (IntegerBoundary::U8ToI32, t::DType::U8) => t::DType::I32,
            _ => v.dtype,
        };
        ValueType {
            shape: v.shape.clone(),
            dtype,
        }
    }
    fn validate_graph(&self, g: &t::Graph) -> Result<()> {
        for n in &g.nodes {
            let encoded = serde_json::to_value(&n.op).map_err(|e| bad(e.to_string()))?;
            let kind = encoded
                .get("kind")
                .and_then(|s| s.as_str())
                .ok_or_else(|| bad("native opcode kind"))?;
            if self.forbidden_native_ops.contains(kind) {
                return Err(unsupported(format!("target rejects native opcode {kind}")));
            }
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct DialectLimits {
    pub native: t::Limits,
    pub max_regions: usize,
    pub max_region_ops: usize,
    pub max_total_ops: usize,
    pub max_depth: usize,
    pub max_trip_count: u32,
    pub max_expanded_work: u64,
    pub max_expanded_invocations: u64,
    pub max_expanded_payload_bytes: u64,
    pub max_module_bytes: usize,
    pub max_pattern_attempts: usize,
}
impl Default for DialectLimits {
    fn default() -> Self {
        Self {
            native: Default::default(),
            max_regions: 64,
            max_region_ops: 512,
            max_total_ops: 4096,
            max_depth: 16,
            max_trip_count: 1024,
            max_expanded_work: 100_000_000,
            max_expanded_invocations: 100_000,
            max_expanded_payload_bytes: 512 << 20,
            max_module_bytes: 16 << 20,
            max_pattern_attempts: 8192,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Pattern {
    WideNative,
    SourceMaterialization,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PatternEvent {
    pub region: String,
    pub instruction: usize,
    pub pattern: Pattern,
    pub accepted: bool,
    pub reason: String,
    /// Candidate-local generated IDs; failed attempts never reserve these in
    /// the committed IR or affect the accepted candidate's naming.
    pub generated_ids: Vec<String>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SignatureRecord {
    pub region: String,
    pub original_args: Vec<ValueType>,
    pub converted_args: Vec<ValueType>,
    pub original_results: Vec<ValueType>,
    pub converted_results: Vec<ValueType>,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct LegalizationReport {
    pub signatures: Vec<SignatureRecord>,
    pub attempts: Vec<PatternEvent>,
    pub source_effect_order: Vec<String>,
    pub committed_effect_order: Vec<String>,
    pub materialization_casts: usize,
    pub worst_case_native_work: u64,
    pub worst_case_invocations: u64,
    pub worst_case_payload_bytes: u64,
}
#[derive(Clone, Copy, Debug, Default)]
struct Cost {
    work: u64,
    invocations: u64,
    bytes: u64,
}
impl Cost {
    fn plus(self, o: Self) -> Result<Self> {
        Ok(Self {
            work: add(self.work, o.work)?,
            invocations: add(self.invocations, o.invocations)?,
            bytes: add(self.bytes, o.bytes)?,
        })
    }
    fn times(self, n: u64) -> Result<Self> {
        Ok(Self {
            work: mul(self.work, n)?,
            invocations: mul(self.invocations, n)?,
            bytes: mul(self.bytes, n)?,
        })
    }
    fn max(self, o: Self) -> Self {
        Self {
            work: self.work.max(o.work),
            invocations: self.invocations.max(o.invocations),
            bytes: self.bytes.max(o.bytes),
        }
    }
    fn check(self, l: &DialectLimits) -> Result<Self> {
        if self.work > l.max_expanded_work
            || self.invocations > l.max_expanded_invocations
            || self.bytes > l.max_expanded_payload_bytes
        {
            Err(unsupported("regional expanded invocation/work/payload cap"))
        } else {
            Ok(self)
        }
    }
}
struct Kernel {
    graph: t::Graph,
    validated: t::ValidatedGraph,
}
impl Kernel {
    fn new(graph: t::Graph, l: &DialectLimits, target: &ConversionTarget) -> Result<Self> {
        target.validate_graph(&graph)?;
        let validated = native(t::validate(&graph, &l.native))?;
        Ok(Self { graph, validated })
    }
    fn cost(&self) -> Cost {
        Cost {
            work: self.validated.estimated_scalar_work(),
            invocations: 1,
            bytes: self.validated.total_logical_bytes() as u64,
        }
    }
    fn run(
        &self,
        args: &[t::BinaryLiteral],
        limits: &DialectLimits,
    ) -> Result<Vec<t::BinaryLiteral>> {
        let inputs = self
            .graph
            .inputs
            .iter()
            .filter(|i| i.constant.is_none())
            .map(|i| &i.id)
            .collect::<Vec<_>>();
        if inputs.len() != args.len() {
            return Err(bad("native leaf argument arity"));
        }
        let feed = inputs
            .into_iter()
            .zip(args)
            .map(|(id, arg)| (id.clone(), arg.clone()))
            .collect();
        let mut out = native(t::execute_binary_validated(
            &self.validated,
            &feed,
            &limits.native,
        ))?;
        self.graph
            .outputs
            .iter()
            .map(|id| out.remove(id).ok_or_else(|| bad("missing native result")))
            .collect()
    }
}
enum PlannedOp {
    Compute {
        kernel: Box<Kernel>,
        args: Vec<String>,
        results: Vec<String>,
    },
    Call {
        callee: String,
        args: Vec<String>,
        results: Vec<String>,
    },
    If {
        condition: String,
        then_region: String,
        else_region: String,
        args: Vec<String>,
        results: Vec<String>,
    },
    Loop {
        iterations: u32,
        body: String,
        args: Vec<String>,
        results: Vec<String>,
    },
}
struct PlannedRegion {
    args: Vec<Argument>,
    result_types: Vec<ValueType>,
    ops: Vec<PlannedOp>,
    yields: Vec<String>,
    cost: Cost,
    depth: usize,
}
struct Boundary {
    inputs: Vec<Option<Kernel>>,
    outputs: Vec<Option<Kernel>>,
    source_args: Vec<Argument>,
    source_results: Vec<ValueType>,
}
pub struct LegalModule {
    regions: BTreeMap<String, PlannedRegion>,
    entries: BTreeMap<String, Boundary>,
    limits: DialectLimits,
    report: LegalizationReport,
}
#[derive(Default, Debug)]
pub struct ExecutionTrace {
    pub native_invocations: u64,
    pub native_work: u64,
    pub logical_payload_bytes: u64,
    pub calls: u64,
    pub branch_decisions: Vec<bool>,
    pub loop_iterations: u64,
}
pub struct Execution {
    pub outputs: Vec<t::BinaryLiteral>,
    pub trace: ExecutionTrace,
}
fn value_bytes(v: &ValueType, l: &DialectLimits) -> Result<u64> {
    if v.shape.len() > l.native.max_rank || v.shape.iter().any(|x| *x > l.native.max_elements) {
        return Err(bad("region type rank/extent"));
    }
    let count = aixr_core::Layout::checked_numel(&v.shape).map_err(|e| bad(e.to_string()))?;
    if count > l.native.max_elements {
        return Err(bad("region element limit"));
    }
    mul(count as u64, v.dtype.bytes() as u64)
}
fn valid_name(s: &str, l: &DialectLimits) -> Result<()> {
    if s.is_empty() || s.len() > l.native.max_id_bytes || s.contains('\0') {
        return Err(bad("invalid regional name"));
    }
    Ok(())
}
fn types(env: &BTreeMap<String, ValueType>, args: &[String]) -> Result<Vec<ValueType>> {
    args.iter()
        .map(|id| {
            env.get(id)
                .cloned()
                .ok_or_else(|| bad(format!("unknown use {id}")))
        })
        .collect()
}
fn define(
    env: &mut BTreeMap<String, ValueType>,
    ids: &[String],
    tys: &[ValueType],
    l: &DialectLimits,
) -> Result<()> {
    if ids.len() != tys.len() {
        return Err(bad("result arity"));
    }
    for (id, ty) in ids.iter().zip(tys) {
        valid_name(id, l)?;
        value_bytes(ty, l)?;
        if env.insert(id.clone(), ty.clone()).is_some() {
            return Err(bad(format!("duplicate definition {id}")));
        }
    }
    Ok(())
}
fn source_inputs(g: &t::Graph) -> Vec<ValueType> {
    g.inputs
        .iter()
        .filter(|i| i.constant.is_none())
        .map(|i| ValueType {
            shape: i.shape.clone(),
            dtype: i.dtype,
        })
        .collect()
}
fn cast_node(id: String, input: String, to: t::DType) -> t::Node {
    t::Node {
        id,
        inputs: vec![input],
        op: t::Op::Cast {
            to,
            mode: t::CastMode::Checked,
        },
    }
}
fn adapter(
    from: &ValueType,
    to: &ValueType,
    target: &ConversionTarget,
    l: &DialectLimits,
) -> Result<Option<Kernel>> {
    if from == to {
        return Ok(None);
    }
    if !target.allow_source_materialization
        || from.shape != to.shape
        || !matches!(
            (from.dtype, to.dtype),
            (t::DType::I32 | t::DType::U8, t::DType::I64)
                | (t::DType::I64, t::DType::I32 | t::DType::U8)
                | (t::DType::I32, t::DType::U8)
                | (t::DType::U8, t::DType::I32)
        )
    {
        return Err(unsupported("no legal boundary materialization"));
    }
    Ok(Some(Kernel::new(
        t::Graph {
            version: 1,
            inputs: vec![t::Input {
                id: "source".into(),
                shape: from.shape.clone(),
                dtype: from.dtype,
                constant: None,
            }],
            nodes: vec![cast_node("converted".into(), "source".into(), to.dtype)],
            outputs: vec!["converted".into()],
        },
        l,
        target,
    )?))
}
struct Candidate {
    graph: t::Graph,
    generated: Vec<String>,
    used: BTreeSet<String>,
    casts: usize,
}
impl Candidate {
    fn new(g: &t::Graph) -> Self {
        Self {
            graph: g.clone(),
            generated: vec![],
            used: g
                .inputs
                .iter()
                .map(|i| i.id.clone())
                .chain(g.nodes.iter().map(|n| n.id.clone()))
                .collect(),
            casts: 0,
        }
    }
    fn fresh(&mut self) -> String {
        let mut n = self.generated.len();
        loop {
            let id = format!("__dialect_cast_{n}");
            if self.used.insert(id.clone()) {
                self.generated.push(id.clone());
                return id;
            }
            n += 1;
        }
    }
}
fn widening_safe(op: &t::Op) -> bool {
    use t::{IntegerBinary, Op};
    matches!(
        op,
        Op::IntegerBinary {
            op: IntegerBinary::Min | IntegerBinary::Max,
            ..
        } | Op::Compare { .. }
            | Op::Select
            | Op::Broadcast { .. }
            | Op::Permute { .. }
            | Op::Reshape { .. }
            | Op::Concat { .. }
            | Op::Stack { .. }
            | Op::Slice { .. }
    )
}
fn wide_candidate(
    c: &mut Candidate,
    original: &t::ValidatedGraph,
    target: &ConversionTarget,
    l: &DialectLimits,
) -> Result<()> {
    // Direct structural conversion only when every changed operation commutes
    // with widening. Overflow-sensitive arithmetic is never widened silently.
    for i in &mut c.graph.inputs {
        let source = ValueType {
            shape: i.shape.clone(),
            dtype: i.dtype,
        };
        let ty = target.map(&source);
        if ty.dtype != source.dtype {
            if let Some(data) = &i.constant {
                i.constant = Some(match (data, ty.dtype) {
                    (t::Data::I32(v), t::DType::I64) => {
                        t::Data::I64(v.iter().map(|&x| i64::from(x)).collect())
                    }
                    (t::Data::U8(v), t::DType::I64) => {
                        t::Data::I64(v.iter().map(|&x| i64::from(x)).collect())
                    }
                    (t::Data::U8(v), t::DType::I32) => {
                        t::Data::I32(v.iter().map(|&x| i32::from(x)).collect())
                    }
                    _ => return Err(unsupported("constant widening")),
                });
            }
            i.dtype = ty.dtype;
        }
    }
    for n in &c.graph.nodes {
        let changed = n.inputs.iter().chain(std::iter::once(&n.id)).any(|id| {
            let source = ValueType::from(&original.values()[id]);
            target.map(&source) != source
        });
        if changed && !widening_safe(&n.op) {
            return Err(unsupported(format!(
                "operation {} is not proven widening-safe",
                n.id
            )));
        }
    }
    let v = native(t::validate(&c.graph, &l.native))?;
    for (id, source) in original.values() {
        if ValueType::from(
            v.values()
                .get(id)
                .ok_or_else(|| bad("wide candidate lost SSA value"))?,
        ) != target.map(&ValueType::from(source))
        {
            return Err(unsupported(format!(
                "direct candidate inferred wrong type at {id}"
            )));
        }
    }
    Ok(())
}
fn bridge_candidate(
    c: &mut Candidate,
    original: &t::ValidatedGraph,
    target: &ConversionTarget,
) -> Result<()> {
    if !target.allow_source_materialization {
        return Err(unsupported("source materialization prohibited"));
    }
    let mut remap = BTreeMap::new();
    let mut prefix = Vec::new();
    // Fresh IDs are reserved only on this candidate clone; a late rejection
    // rolls them back, along with all modified bindings, effects and signatures.
    for idx in 0..c.graph.inputs.len() {
        let inp = c.graph.inputs[idx].clone();
        if inp.constant.is_some() {
            continue;
        }
        let source = ValueType {
            shape: inp.shape.clone(),
            dtype: inp.dtype,
        };
        let ty = target.map(&source);
        if ty.dtype != source.dtype {
            let id = c.fresh();
            prefix.push(cast_node(id.clone(), inp.id.clone(), source.dtype));
            c.casts += 1;
            remap.insert(inp.id, id);
            c.graph.inputs[idx].dtype = ty.dtype;
        }
    }
    for node in &mut c.graph.nodes {
        for input in &mut node.inputs {
            if let Some(id) = remap.get(input) {
                *input = id.clone();
            }
        }
    }
    prefix.append(&mut c.graph.nodes);
    c.graph.nodes = prefix;
    for idx in 0..c.graph.outputs.len() {
        let output = c.graph.outputs[idx].clone();
        let source = ValueType::from(&original.values()[&output]);
        let ty = target.map(&source);
        let mapped = remap.get(&output).cloned().unwrap_or(output);
        if ty.dtype != source.dtype {
            let id = c.fresh();
            c.graph.nodes.push(cast_node(id.clone(), mapped, ty.dtype));
            c.casts += 1;
            c.graph.outputs[idx] = id;
        } else {
            c.graph.outputs[idx] = mapped;
        }
    }
    Ok(())
}
struct Compiler<'a> {
    module: &'a Module,
    target: &'a ConversionTarget,
    limits: &'a DialectLimits,
    regions: BTreeMap<String, PlannedRegion>,
    active: BTreeSet<String>,
    report: LegalizationReport,
}
impl Compiler<'_> {
    fn leaf(
        &mut self,
        region: &str,
        instruction: usize,
        g: &t::Graph,
        original: &t::ValidatedGraph,
    ) -> Result<Kernel> {
        let intended = g
            .outputs
            .iter()
            .map(|id| self.target.map(&ValueType::from(&original.values()[id])))
            .collect::<Vec<_>>();
        let mut failures = Vec::new();
        let order = if self.target.prefer_source_materialization {
            [Pattern::SourceMaterialization, Pattern::WideNative]
        } else {
            [Pattern::WideNative, Pattern::SourceMaterialization]
        };
        for pattern in order {
            if self.report.attempts.len() >= self.limits.max_pattern_attempts {
                return Err(unsupported("pattern attempt cap"));
            }
            let mut c = Candidate::new(g);
            let attempt = (|| {
                match pattern {
                    Pattern::WideNative => {
                        wide_candidate(&mut c, original, self.target, self.limits)?
                    }
                    Pattern::SourceMaterialization => {
                        bridge_candidate(&mut c, original, self.target)?
                    }
                }
                let k = Kernel::new(c.graph.clone(), self.limits, self.target)?;
                let outputs = k
                    .graph
                    .outputs
                    .iter()
                    .map(|id| ValueType::from(&k.validated.values()[id]))
                    .collect::<Vec<_>>();
                if outputs != intended {
                    return Err(unsupported("target result signature mismatch"));
                }
                Ok(k)
            })();
            match attempt {
                Ok(k) => {
                    self.report.attempts.push(PatternEvent {
                        region: region.into(),
                        instruction,
                        pattern,
                        accepted: true,
                        reason: "verified native graph and exact converted signature".into(),
                        generated_ids: c.generated,
                    });
                    self.report.materialization_casts += c.casts;
                    return Ok(k);
                }
                Err(e) => {
                    let reason = e.to_string();
                    failures.push(reason.clone());
                    self.report.attempts.push(PatternEvent {
                        region: region.into(),
                        instruction,
                        pattern,
                        accepted: false,
                        reason,
                        generated_ids: c.generated,
                    });
                }
            }
        }
        Err(unsupported(format!(
            "no legal pattern for {region}:{instruction}: {}",
            failures.join("; ")
        )))
    }
    fn region(&mut self, name: &str, depth: usize) -> Result<()> {
        if depth > self.limits.max_depth {
            return Err(unsupported("region depth cap"));
        }
        if let Some(r) = self.regions.get(name) {
            if depth + r.depth > self.limits.max_depth + 1 {
                return Err(unsupported("region expanded depth cap"));
            }
            return Ok(());
        }
        if !self.active.insert(name.into()) {
            return Err(unsupported(format!("recursive region cycle {name}")));
        }
        let source = self
            .module
            .regions
            .get(name)
            .ok_or_else(|| bad(format!("unknown region {name}")))?
            .clone();
        if source.ops.len() > self.limits.max_region_ops
            || source.args.len() > self.limits.native.max_inputs
            || source.yields.len() > self.limits.native.max_outputs
        {
            return Err(unsupported("region signature/op limits"));
        }
        let mut env = BTreeMap::new();
        let mut planned = Vec::new();
        let mut cost = Cost::default();
        let mut child_depth = 0;
        let ids = source.args.iter().map(|a| a.id.clone()).collect::<Vec<_>>();
        let arg_types = source.args.iter().map(|a| a.ty.clone()).collect::<Vec<_>>();
        define(&mut env, &ids, &arg_types, self.limits)?;
        for (instruction, op) in source.ops.iter().enumerate() {
            let (results, result_types, step_cost, step) = match op {
                RegionOp::Compute {
                    graph,
                    args,
                    results,
                } => {
                    if types(&env, args)? != source_inputs(graph) {
                        return Err(bad(format!(
                            "{name}:{instruction} source leaf argument signature"
                        )));
                    }
                    let original = native(t::validate(graph, &self.limits.native))?;
                    let result_types = graph
                        .outputs
                        .iter()
                        .map(|id| ValueType::from(&original.values()[id]))
                        .collect::<Vec<_>>();
                    let kernel = self.leaf(name, instruction, graph, &original)?;
                    // Exact original observable effect sequence, including checked
                    // operations. Cast materializations have no domain failure
                    // for the compiler-proven source-range boundary values.
                    let effects = original
                        .order()
                        .iter()
                        .map(|&i| &graph.nodes[i])
                        .filter(|n| effect(&n.op) != Effect::TotalImmutable)
                        .map(|n| format!("{name}:{instruction}:{}", n.id))
                        .collect::<Vec<_>>();
                    let committed_effects = kernel
                        .validated
                        .order()
                        .iter()
                        .map(|&i| &kernel.graph.nodes[i])
                        .filter(|n| {
                            original.values().contains_key(&n.id)
                                && effect(&n.op) != Effect::TotalImmutable
                        })
                        .map(|n| format!("{name}:{instruction}:{}", n.id))
                        .collect::<Vec<_>>();
                    if effects != committed_effects {
                        return Err(unsupported("observable native effect order changed"));
                    }
                    self.report.source_effect_order.extend(effects);
                    self.report.committed_effect_order.extend(committed_effects);
                    let kcost = kernel.cost();
                    (
                        results,
                        result_types,
                        kcost,
                        PlannedOp::Compute {
                            kernel: Box::new(kernel),
                            args: args.clone(),
                            results: results.clone(),
                        },
                    )
                }
                RegionOp::Call {
                    callee,
                    args,
                    results,
                } => {
                    if !self.target.allow_call {
                        return Err(unsupported("target forbids call"));
                    }
                    self.region(callee, depth + 1)?;
                    self.check_call(callee, &types(&env, args)?)?;
                    let r = &self.regions[callee];
                    child_depth = child_depth.max(r.depth);
                    (
                        results,
                        self.module.regions[callee].result_types.clone(),
                        r.cost,
                        PlannedOp::Call {
                            callee: callee.clone(),
                            args: args.clone(),
                            results: results.clone(),
                        },
                    )
                }
                RegionOp::If {
                    condition,
                    then_region,
                    else_region,
                    args,
                    results,
                } => {
                    if !self.target.allow_if {
                        return Err(unsupported("target forbids if"));
                    }
                    if env.get(condition)
                        != Some(&ValueType {
                            shape: vec![],
                            dtype: t::DType::Bool,
                        })
                    {
                        return Err(bad("if condition must be scalar bool"));
                    }
                    self.region(then_region, depth + 1)?;
                    self.region(else_region, depth + 1)?;
                    let a = types(&env, args)?;
                    self.check_call(then_region, &a)?;
                    self.check_call(else_region, &a)?;
                    let r = &self.regions[then_region];
                    let e = &self.regions[else_region];
                    child_depth = child_depth.max(r.depth).max(e.depth);
                    let results_ty = self.module.regions[then_region].result_types.clone();
                    if results_ty != self.module.regions[else_region].result_types {
                        return Err(bad("if source result signature mismatch"));
                    }
                    (
                        results,
                        results_ty,
                        r.cost.max(e.cost),
                        PlannedOp::If {
                            condition: condition.clone(),
                            then_region: then_region.clone(),
                            else_region: else_region.clone(),
                            args: args.clone(),
                            results: results.clone(),
                        },
                    )
                }
                RegionOp::Loop {
                    iterations,
                    body,
                    args,
                    results,
                } => {
                    if !self.target.allow_loop || *iterations > self.limits.max_trip_count {
                        return Err(unsupported("target loop or trip cap"));
                    }
                    self.region(body, depth + 1)?;
                    let a = types(&env, args)?;
                    self.check_call(body, &a)?;
                    if self.module.regions[body].result_types != a {
                        return Err(bad("loop carried source signature mismatch"));
                    }
                    let r = &self.regions[body];
                    child_depth = child_depth.max(r.depth);
                    (
                        results,
                        a,
                        r.cost.times(u64::from(*iterations))?,
                        PlannedOp::Loop {
                            iterations: *iterations,
                            body: body.clone(),
                            args: args.clone(),
                            results: results.clone(),
                        },
                    )
                }
            };
            define(&mut env, results, &result_types, self.limits)?;
            cost = cost.plus(step_cost)?.check(self.limits)?;
            planned.push(step);
        }
        if types(&env, &source.yields)? != source.result_types {
            return Err(bad(format!("region {name} source yield signature")));
        }
        let args = source
            .args
            .iter()
            .map(|a| Argument {
                id: a.id.clone(),
                ty: self.target.map(&a.ty),
            })
            .collect::<Vec<_>>();
        let result_types = source
            .result_types
            .iter()
            .map(|v| self.target.map(v))
            .collect::<Vec<_>>();
        let own_bytes = env.values().try_fold(0u64, |total, v| {
            add(total, value_bytes(&self.target.map(v), self.limits)?)
        })?;
        cost = cost
            .plus(Cost {
                work: 0,
                invocations: 1,
                bytes: own_bytes,
            })?
            .check(self.limits)?;
        self.report.signatures.push(SignatureRecord {
            region: name.into(),
            original_args: arg_types,
            converted_args: args.iter().map(|a| a.ty.clone()).collect(),
            original_results: source.result_types,
            converted_results: result_types.clone(),
        });
        self.regions.insert(
            name.into(),
            PlannedRegion {
                args,
                result_types,
                ops: planned,
                yields: source.yields,
                cost,
                depth: child_depth + 1,
            },
        );
        self.active.remove(name);
        Ok(())
    }
    fn check_call(&self, callee: &str, args: &[ValueType]) -> Result<()> {
        let source = self
            .module
            .regions
            .get(callee)
            .ok_or_else(|| bad("unknown callee"))?;
        if source.args.iter().map(|a| &a.ty).ne(args.iter()) {
            return Err(bad(format!("source call signature mismatch {callee}")));
        }
        let target = &self.regions[callee];
        if target
            .args
            .iter()
            .map(|a| a.ty.clone())
            .ne(args.iter().map(|v| self.target.map(v)))
        {
            return Err(bad("converted call signature mismatch"));
        }
        Ok(())
    }
}
/// Bounded JSON entry point; validated typed graphs remain the native leaf
/// interface. The serializer is used only for IR input/canonical diagnostics.
pub fn parse_module(bytes: &[u8], limits: &DialectLimits) -> Result<Module> {
    if bytes.len() > limits.max_module_bytes {
        return Err(unsupported("region module file cap"));
    }
    serde_json::from_slice(bytes).map_err(|e| bad(e.to_string()))
}
/// Compile without mutating source or exposing partially accepted candidates.
/// No executor is produced until every region, including unreachable regions,
/// satisfies target legality and all entry boundary adapters verify.
pub fn legalize(
    module: &Module,
    target: &ConversionTarget,
    limits: &DialectLimits,
) -> Result<LegalModule> {
    if module.regions.is_empty()
        || module.regions.len() > limits.max_regions
        || module.entries.is_empty()
        || module.entries.iter().collect::<BTreeSet<_>>().len() != module.entries.len()
        || !(1..=64).contains(&limits.max_depth)
        || serde_json::to_vec(module)
            .map_err(|e| bad(e.to_string()))?
            .len()
            > limits.max_module_bytes
    {
        return Err(unsupported("regional module limits"));
    }
    let count = module
        .regions
        .values()
        .try_fold(0u64, |n, r| add(n, r.ops.len() as u64))?;
    if count > limits.max_total_ops as u64 {
        return Err(unsupported("regional source op cap"));
    }
    let mut compiler = Compiler {
        module,
        target,
        limits,
        regions: BTreeMap::new(),
        active: BTreeSet::new(),
        report: LegalizationReport::default(),
    };
    for name in module.regions.keys() {
        valid_name(name, limits)?;
        compiler.region(name, 1)?;
    }
    let mut entries = BTreeMap::new();
    let mut worst = Cost::default();
    for name in &module.entries {
        let source = module
            .regions
            .get(name)
            .ok_or_else(|| bad("unknown entry"))?;
        let region = &compiler.regions[name];
        let inputs = source
            .args
            .iter()
            .zip(&region.args)
            .map(|(s, t)| adapter(&s.ty, &t.ty, target, limits))
            .collect::<Result<Vec<_>>>()?;
        let outputs = region
            .result_types
            .iter()
            .zip(&source.result_types)
            .map(|(s, t)| adapter(s, t, target, limits))
            .collect::<Result<Vec<_>>>()?;
        let cost = inputs
            .iter()
            .chain(&outputs)
            .flatten()
            .try_fold(region.cost, |cost, k| cost.plus(k.cost()))?
            .check(limits)?;
        compiler.report.materialization_casts += inputs.iter().chain(&outputs).flatten().count();
        worst = worst.max(cost);
        entries.insert(
            name.clone(),
            Boundary {
                inputs,
                outputs,
                source_args: source.args.clone(),
                source_results: source.result_types.clone(),
            },
        );
    }
    compiler.report.worst_case_native_work = worst.work;
    compiler.report.worst_case_invocations = worst.invocations;
    compiler.report.worst_case_payload_bytes = worst.bytes;
    Ok(LegalModule {
        regions: compiler.regions,
        entries,
        limits: limits.clone(),
        report: compiler.report,
    })
}
fn lookup(
    env: &BTreeMap<String, t::BinaryLiteral>,
    args: &[String],
) -> Result<Vec<t::BinaryLiteral>> {
    args.iter()
        .map(|id| {
            env.get(id)
                .cloned()
                .ok_or_else(|| bad("runtime unknown binding"))
        })
        .collect()
}
fn check_value(v: &t::BinaryLiteral, ty: &ValueType, l: &DialectLimits) -> Result<()> {
    if v.shape != ty.shape
        || v.dtype != ty.dtype
        || v.bytes.len() as u64 != value_bytes(ty, l)?
        || ty.dtype == t::DType::Bool && v.bytes.iter().any(|x| *x > 1)
    {
        return Err(bad("runtime regional value signature"));
    }
    Ok(())
}
fn cancelled(flag: &AtomicBool) -> Result<()> {
    if flag.load(Ordering::Acquire) {
        Err(bad("regional execution cancelled"))
    } else {
        Ok(())
    }
}
impl LegalModule {
    pub fn report(&self) -> &LegalizationReport {
        &self.report
    }
    /// Deterministic serialized target graph fragments, useful for compiler
    /// diagnostics and inspection. No hidden source execution fallback.
    pub fn native_graphs(&self) -> BTreeMap<String, &t::Graph> {
        let mut result = BTreeMap::new();
        for (name, r) in &self.regions {
            for (i, op) in r.ops.iter().enumerate() {
                if let PlannedOp::Compute { kernel, .. } = op {
                    result.insert(format!("{name}:{i}"), &kernel.graph);
                }
            }
        }
        result
    }
    fn run_kernel(
        &self,
        k: &Kernel,
        args: &[t::BinaryLiteral],
        trace: &mut ExecutionTrace,
        flag: &AtomicBool,
    ) -> Result<Vec<t::BinaryLiteral>> {
        cancelled(flag)?;
        let cost = k.cost();
        trace.native_invocations = add(trace.native_invocations, cost.invocations)?;
        trace.native_work = add(trace.native_work, cost.work)?;
        trace.logical_payload_bytes = add(trace.logical_payload_bytes, cost.bytes)?;
        let out = k.run(args, &self.limits)?;
        cancelled(flag)?;
        Ok(out)
    }
    fn run_region(
        &self,
        name: &str,
        args: Vec<t::BinaryLiteral>,
        trace: &mut ExecutionTrace,
        flag: &AtomicBool,
    ) -> Result<Vec<t::BinaryLiteral>> {
        cancelled(flag)?;
        let r = self
            .regions
            .get(name)
            .ok_or_else(|| bad("uncompiled region"))?;
        trace.calls = add(trace.calls, 1)?;
        if args.len() != r.args.len() {
            return Err(bad("runtime regional arity"));
        }
        let mut env = BTreeMap::new();
        for (a, value) in r.args.iter().zip(args) {
            check_value(&value, &a.ty, &self.limits)?;
            env.insert(a.id.clone(), value);
        }
        for op in &r.ops {
            cancelled(flag)?;
            let (results, out) = match op {
                PlannedOp::Compute {
                    kernel,
                    args,
                    results,
                } => (
                    results,
                    self.run_kernel(kernel, &lookup(&env, args)?, trace, flag)?,
                ),
                PlannedOp::Call {
                    callee,
                    args,
                    results,
                } => (
                    results,
                    self.run_region(callee, lookup(&env, args)?, trace, flag)?,
                ),
                PlannedOp::If {
                    condition,
                    then_region,
                    else_region,
                    args,
                    results,
                } => {
                    let c = env
                        .get(condition)
                        .ok_or_else(|| bad("missing runtime condition"))?;
                    let selected = match c.bytes.as_slice() {
                        [0] => false,
                        [1] => true,
                        _ => return Err(bad("invalid scalar condition")),
                    };
                    trace.branch_decisions.push(selected);
                    (
                        results,
                        self.run_region(
                            if selected { then_region } else { else_region },
                            lookup(&env, args)?,
                            trace,
                            flag,
                        )?,
                    )
                }
                PlannedOp::Loop {
                    iterations,
                    body,
                    args,
                    results,
                } => {
                    let mut carry = lookup(&env, args)?;
                    for _ in 0..*iterations {
                        cancelled(flag)?;
                        trace.loop_iterations = add(trace.loop_iterations, 1)?;
                        carry = self.run_region(body, carry, trace, flag)?;
                    }
                    (results, carry)
                }
            };
            if results.len() != out.len() {
                return Err(bad("runtime result arity"));
            }
            for (id, v) in results.iter().zip(out) {
                if env.insert(id.clone(), v).is_some() {
                    return Err(bad("runtime duplicate SSA"));
                }
            }
        }
        let out = lookup(&env, &r.yields)?;
        for (v, t) in out.iter().zip(&r.result_types) {
            check_value(v, t, &self.limits)?;
        }
        Ok(out)
    }
    pub fn execute(
        &self,
        entry: &str,
        args: Vec<t::BinaryLiteral>,
        flag: &AtomicBool,
    ) -> Result<Execution> {
        cancelled(flag)?;
        let b = self
            .entries
            .get(entry)
            .ok_or_else(|| bad("unknown public entry"))?;
        if args.len() != b.source_args.len() {
            return Err(bad("public entry arity"));
        }
        let mut trace = ExecutionTrace::default();
        let mut converted = Vec::new();
        for ((v, a), k) in args.into_iter().zip(&b.source_args).zip(&b.inputs) {
            check_value(&v, &a.ty, &self.limits)?;
            converted.push(match k {
                Some(k) => self
                    .run_kernel(k, &[v], &mut trace, flag)?
                    .pop()
                    .ok_or_else(|| bad("missing input adapter output"))?,
                None => v,
            });
        }
        let result = self.run_region(entry, converted, &mut trace, flag)?;
        let mut outputs = Vec::new();
        for ((v, ty), k) in result.into_iter().zip(&b.source_results).zip(&b.outputs) {
            let value = match k {
                Some(k) => self
                    .run_kernel(k, &[v], &mut trace, flag)?
                    .pop()
                    .ok_or_else(|| bad("missing output adapter result"))?,
                None => v,
            };
            check_value(&value, ty, &self.limits)?;
            outputs.push(value);
        }
        cancelled(flag)?;
        if trace.native_work > self.report.worst_case_native_work
            || add(trace.native_invocations, trace.calls)? > self.report.worst_case_invocations
            || trace.logical_payload_bytes > self.report.worst_case_payload_bytes
        {
            return Err(bad("regional run exceeded compiler admission"));
        }
        Ok(Execution { outputs, trace })
    }
}
