//! CPU-provider-specific optimization for the immutable six-dtype graph.
//!
//! Unlike the older floating graph optimizer, removal of a dead checked
//! operation could remove a visible domain or indexing error. Thus possible
//! failure, unknown opcode, and explicit guard/quantization nodes are
//! observational roots. Canonical ordering comes from the native verifier;
//! no reordering of checked failures or floating operands is performed.
use crate::typed_fusion::{fuse_unary_chains, UnaryFusionLimits, UnaryFusionReport};
use crate::{OptError, Result};
use aixr_typed_graph as tg;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TypedOptimizationOptions {
    pub structural_cse: bool,
    pub dead_node_pruning: bool,
    pub constant_folding: bool,
    /// Explicit CPU-only native fusion; disabled unless requested.
    pub unary_fusion: Option<UnaryFusionLimits>,
    pub max_fold_nodes: usize,
    pub max_fold_input_bytes: usize,
    pub max_fold_output_bytes: usize,
    pub max_fold_work: u64,
}
impl Default for TypedOptimizationOptions {
    fn default() -> Self {
        Self {
            structural_cse: true,
            dead_node_pruning: true,
            constant_folding: true,
            unary_fusion: None,
            max_fold_nodes: 128,
            max_fold_input_bytes: 1024 * 1024,
            max_fold_output_bytes: 1024 * 1024,
            max_fold_work: 10_000_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Effect {
    /// No data-dependent error in the supported CPU semantics; may still
    /// fail due to environmental resources like allocation failure.
    TotalImmutable,
    /// May fail on data/domain. Never erase its execution just because its
    /// result is not requested or another result later masks the failure.
    MayReject,
    /// Preserve as a unit boundary, even if input values are constants.
    QuantizationBoundary,
}

pub fn effect(op: &tg::Op) -> Effect {
    use tg::{CastMode, IntegerBinary, Op, Overflow};
    match op {
        // Explicit allowlist. New variants remain conservative until their
        // provider semantics are independently proved/tested.
        Op::FloatBinary { .. }
        | Op::FloatUnary { .. }
        | Op::FloatPowI { .. }
        | Op::FloatUnaryChain { .. }
        | Op::Select
        | Op::Compare { .. }
        | Op::Logical { .. }
        | Op::Not
        | Op::Broadcast { .. }
        | Op::Permute { .. } => Effect::TotalImmutable,
        Op::IntegerBinary {
            op: IntegerBinary::Add | IntegerBinary::Sub | IntegerBinary::Mul,
            overflow: Overflow::Saturating | Overflow::Wrapping,
        }
        | Op::IntegerBinary {
            op: IntegerBinary::Min | IntegerBinary::Max,
            ..
        }
        | Op::IntegerUnary {
            overflow: Overflow::Saturating | Overflow::Wrapping,
            ..
        }
        | Op::Cast {
            mode:
                CastMode::RoundFloat | CastMode::Truthy | CastMode::Saturating | CastMode::Wrapping,
            ..
        } => Effect::TotalImmutable,
        Op::QuantizeLinearU8 { .. } | Op::DequantizeLinearU8 { .. } => Effect::QuantizationBoundary,
        _ => Effect::MayReject,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TypedFoldRecord {
    pub id: String,
    pub output_bytes: usize,
    pub charged_work: u64,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TypedFoldSkip {
    pub id: String,
    pub reason: String,
}
#[derive(Debug, Clone, Serialize)]
pub struct TypedOptimizationReport {
    pub provider: &'static str,
    pub original_nodes: usize,
    pub executable_nodes: usize,
    pub cse_aliases: BTreeMap<String, String>,
    pub named_duplicates: Vec<String>,
    pub retained_effects: Vec<String>,
    pub pruned_nodes: Vec<String>,
    pub folds: Vec<TypedFoldRecord>,
    pub fold_skips: Vec<TypedFoldSkip>,
    pub fold_input_bytes: usize,
    pub fold_output_bytes: usize,
    pub fold_work: u64,
    pub unary_fusion: UnaryFusionReport,
    pub original_logical_bytes: usize,
    pub optimized_logical_bytes: usize,
    pub original_estimated_work: u64,
    pub optimized_estimated_work: u64,
}

#[derive(Debug)]
pub struct TypedOptimizedGraph {
    graph: tg::Graph,
    validation: tg::ValidatedGraph,
    report: TypedOptimizationReport,
}
impl TypedOptimizedGraph {
    pub fn graph(&self) -> &tg::Graph {
        &self.graph
    }
    pub fn validated(&self) -> &tg::ValidatedGraph {
        &self.validation
    }
    pub fn report(&self) -> &TypedOptimizationReport {
        &self.report
    }
    pub fn execute(&self, external: &tg::TensorSet) -> tg::Result<tg::ExecutionReport> {
        tg::execute_validated(&self.validation, external)
    }
    pub fn execute_binary(
        &self,
        external: &tg::BinaryTensorSet,
        limits: &tg::Limits,
    ) -> tg::Result<tg::BinaryTensorSet> {
        tg::execute_binary_validated(&self.validation, external, limits)
    }
    /// The cached plan always retains its own immutable snapshot of the
    /// graph, including constants. It accepts independent feeds per run.
    pub fn execute_observed(&self, external: &tg::TensorSet) -> tg::ObservedExecution {
        tg::execute_observed(&self.validation, external)
    }
}

fn err(e: impl ToString) -> OptError {
    OptError::Invariant(e.to_string())
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TypedCseKey {
    opcode: Vec<u8>,
    arguments: Vec<String>,
    shape: Vec<usize>,
    dtype: u8,
}
fn dtype_code(d: tg::DType) -> u8 {
    match d {
        tg::DType::F32 => 1,
        tg::DType::F64 => 2,
        tg::DType::I32 => 3,
        tg::DType::I64 => 4,
        tg::DType::U8 => 5,
        tg::DType::Bool => 6,
    }
}
fn cse_key(node: &tg::Node, info: &tg::ValueInfo) -> Result<TypedCseKey> {
    // Op is a closed serde tagged enum; all attributes are integral or enum
    // values, and the identity contains every attribute incl. overflow
    // and axis order. Input identities remain ordered; no commutation.
    Ok(TypedCseKey {
        opcode: serde_json::to_vec(&node.op).map_err(err)?,
        arguments: node.inputs.clone(),
        shape: info.shape.clone(),
        dtype: dtype_code(info.dtype),
    })
}

fn reachable(nodes: &[tg::Node], roots: impl IntoIterator<Item = String>) -> BTreeSet<String> {
    // Caller provides the verified topological order. Mark every producer
    // in one reverse pass, so repeated edges do not grow recursion.
    let mut live: BTreeSet<String> = roots.into_iter().collect();
    for n in nodes.iter().rev() {
        if live.contains(&n.id) {
            live.extend(n.inputs.iter().cloned());
        }
    }
    live
}

fn finite(d: &tg::Data) -> bool {
    match d {
        tg::Data::F32(v) => v.iter().all(|s| (s.value() as f32).is_finite()),
        tg::Data::F64(v) => v.iter().all(|s| s.value().is_finite()),
        _ => true,
    }
}

fn exact_data(lit: &tg::BinaryLiteral) -> Option<tg::Data> {
    use tg::{DType, Data, FloatScalar};
    // Binary results are authoritative. JSON special values cannot encode
    // arbitrary NaN payloads, so leave every non-finite computed
    // intermediate executable, even for deterministic operations.
    Some(match lit.dtype {
        DType::F32 => {
            let v = lit
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| f32::from_le_bytes(*x))
                .collect::<Vec<_>>();
            if v.iter().any(|x| !x.is_finite()) {
                return None;
            }
            Data::F32(
                v.into_iter()
                    .map(|x| FloatScalar::Number(f64::from(x)))
                    .collect(),
            )
        }
        DType::F64 => {
            let v = lit
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|x| f64::from_le_bytes(*x))
                .collect::<Vec<_>>();
            if v.iter().any(|x| !x.is_finite()) {
                return None;
            }
            Data::F64(v.into_iter().map(FloatScalar::Number).collect())
        }
        DType::I32 => Data::I32(
            lit.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|x| i32::from_le_bytes(*x))
                .collect(),
        ),
        DType::I64 => Data::I64(
            lit.bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|x| i64::from_le_bytes(*x))
                .collect(),
        ),
        DType::U8 => Data::U8(lit.bytes.clone()),
        DType::Bool => Data::Bool(lit.bytes.iter().map(|&x| x != 0).collect()),
    })
}

#[derive(Default)]
struct FoldBudget {
    attempts: usize,
    input_bytes: usize,
    output_bytes: usize,
    work: u64,
}
struct FoldContext<'a> {
    limits: &'a tg::Limits,
    options: &'a TypedOptimizationOptions,
    original: &'a tg::ValidatedGraph,
}
enum FoldDecision {
    NotApplicable,
    Retain(&'static str),
    Fold(tg::Input, TypedFoldRecord),
}
fn fold(
    node: &tg::Node,
    declarations: &[tg::Input],
    constants: &BTreeMap<String, usize>,
    ctx: &FoldContext<'_>,
    budget: &mut FoldBudget,
) -> Result<FoldDecision> {
    if !node.inputs.iter().all(|id| constants.contains_key(id)) {
        return Ok(FoldDecision::NotApplicable);
    }
    // Even a successful compile-time evaluation must not erase explicit
    // checked domain/quantization boundaries: retain their real runtime
    // validation and original storage/scales/code bytes.
    if effect(&node.op) != Effect::TotalImmutable {
        return Ok(FoldDecision::Retain(
            "operation not proven total for CPU provider",
        ));
    }
    // Keep storage/view semantics. Materializing a view ahead of a later
    // checked slice could turn stride overflow into an apparently successful
    // operation. Likewise a same-dtype Cast aliases its original layout.
    if matches!(node.op, tg::Op::Broadcast { .. } | tg::Op::Permute { .. })
        || matches!(node.op, tg::Op::Cast {to, ..} if to == ctx.original.values()[&node.inputs[0]].dtype)
    {
        return Ok(FoldDecision::Retain("view or identity layout retained"));
    }

    if declarations.len() >= ctx.limits.max_inputs || budget.attempts >= ctx.options.max_fold_nodes
    {
        return Ok(FoldDecision::Retain("fold node/input budget"));
    }
    let mut payload = 0usize;
    let mut args = Vec::new();
    let unique: BTreeSet<_> = node.inputs.iter().collect();
    for id in unique {
        let decl = &declarations[constants[id]];
        if !finite(decl.constant.as_ref().expect("constant table invariant")) {
            return Ok(FoldDecision::Retain("nonfinite literal payload not folded"));
        }
        payload = payload
            .checked_add(ctx.original.values()[id].logical_bytes)
            .ok_or(OptError::ArithmeticOverflow("typed fold input"))?;
        args.push(decl);
    }
    let expected = &ctx.original.values()[&node.id];
    let cumulative_inputs = budget
        .input_bytes
        .checked_add(payload)
        .ok_or(OptError::ArithmeticOverflow("typed fold input sum"))?;
    let cumulative_outputs = budget
        .output_bytes
        .checked_add(expected.logical_bytes)
        .ok_or(OptError::ArithmeticOverflow("typed fold output sum"))?;
    if cumulative_inputs > ctx.options.max_fold_input_bytes
        || cumulative_outputs > ctx.options.max_fold_output_bytes
    {
        return Ok(FoldDecision::Retain("cumulative fold byte budget"));
    }
    let mini = tg::Graph {
        version: 1,
        inputs: args.into_iter().cloned().collect(),
        nodes: vec![node.clone()],
        outputs: vec![node.id.clone()],
    };
    let verified = match tg::validate(&mini, ctx.limits) {
        Ok(v) => v,
        Err(_) => {
            return Ok(FoldDecision::Retain(
                "fold graph rejected under original limits",
            ))
        }
    };
    let work = verified.estimated_scalar_work();
    let next_work = budget
        .work
        .checked_add(work)
        .ok_or(OptError::ArithmeticOverflow("typed fold work"))?;
    if next_work > ctx.options.max_fold_work {
        return Ok(FoldDecision::Retain("fold work budget"));
    }
    budget.attempts += 1;
    budget.work = next_work;
    budget.input_bytes = cumulative_inputs;
    budget.output_bytes = cumulative_outputs;
    // Charge even unsuccessful attempts so malformed data cannot force
    // arbitrary compile-time native computation.
    let mut output =
        match tg::execute_binary_validated(&verified, &tg::BinaryTensorSet::new(), ctx.limits) {
            Ok(out) => out,
            Err(_) => {
                return Ok(FoldDecision::Retain(
                    "native fold failed; original operation retained",
                ))
            }
        };
    let v = output
        .remove(&node.id)
        .ok_or_else(|| err("fold output absent"))?;
    if v.shape != expected.shape
        || v.dtype != expected.dtype
        || v.bytes.len() != expected.logical_bytes
    {
        return Err(err("fold output changed shape/dtype/bytes"));
    }
    let Some(data) = exact_data(&v) else {
        return Ok(FoldDecision::Retain(
            "nonfinite computed payload retained at runtime",
        ));
    };
    // Independently verify the new JSON constant encodes exactly the
    // computed native bits, including signed zeros and integer widths.
    let inp = tg::Input {
        id: node.id.clone(),
        shape: v.shape.clone(),
        dtype: v.dtype,
        constant: Some(data),
    };
    let replay = tg::Graph {
        version: 1,
        inputs: vec![inp.clone()],
        nodes: vec![],
        outputs: vec![node.id.clone()],
    };
    let replay_verified = tg::validate(&replay, ctx.limits).map_err(err)?;
    let replay_work = replay_verified.estimated_scalar_work();
    let final_work = budget
        .work
        .checked_add(replay_work)
        .ok_or(OptError::ArithmeticOverflow("typed fold replay work"))?;
    let replay_input_bytes = budget
        .input_bytes
        .checked_add(expected.logical_bytes)
        .ok_or(OptError::ArithmeticOverflow("typed fold replay input"))?;
    let replay_output_bytes = budget
        .output_bytes
        .checked_add(expected.logical_bytes)
        .ok_or(OptError::ArithmeticOverflow("typed fold replay output"))?;
    if final_work > ctx.options.max_fold_work
        || replay_input_bytes > ctx.options.max_fold_input_bytes
        || replay_output_bytes > ctx.options.max_fold_output_bytes
    {
        return Ok(FoldDecision::Retain(
            "exact constant replay exceeds fold budget",
        ));
    }
    budget.work = final_work;
    budget.input_bytes = replay_input_bytes;
    budget.output_bytes = replay_output_bytes;
    let exact =
        tg::execute_binary_validated(&replay_verified, &tg::BinaryTensorSet::new(), ctx.limits)
            .map_err(err)?;
    if exact.get(&node.id) != Some(&v) {
        return Ok(FoldDecision::Retain(
            "constant serialization changes exact native bits",
        ));
    }
    let record = TypedFoldRecord {
        id: node.id.clone(),
        output_bytes: v.bytes.len(),
        charged_work: work
            .checked_add(replay_work)
            .ok_or(OptError::ArithmeticOverflow("typed fold record work"))?,
    };
    Ok(FoldDecision::Fold(inp, record))
}

/// Compile exclusively for the native CPU provider. The entire source graph
/// is validated first; no other provider is called for constant evaluation.
/// Outputs retain original names, dtypes, order and exact logical shapes.
pub fn optimize_typed(
    graph: &tg::Graph,
    limits: &tg::Limits,
    options: &TypedOptimizationOptions,
) -> Result<TypedOptimizedGraph> {
    let original = tg::validate(graph, limits).map_err(err)?;
    let order: Vec<_> = original
        .order()
        .iter()
        .map(|&i| graph.nodes[i].clone())
        .collect();
    let requested: BTreeSet<_> = graph.outputs.iter().cloned().collect();
    let original_inputs: BTreeSet<_> = graph.inputs.iter().map(|i| i.id.clone()).collect();
    let effects: Vec<_> = order
        .iter()
        .filter(|n| effect(&n.op) != Effect::TotalImmutable)
        .map(|n| n.id.clone())
        .collect();
    let live = reachable(
        &order,
        graph.outputs.iter().cloned().chain(effects.iter().cloned()),
    );
    let mut inputs = graph.inputs.clone();
    let mut constants = BTreeMap::<String, usize>::new();
    for (i, input) in inputs.iter().enumerate() {
        if input.constant.is_some() {
            constants.insert(input.id.clone(), i);
        }
    }
    let mut nodes = Vec::new();
    let mut keys = BTreeMap::<TypedCseKey, String>::new();
    let mut aliases = BTreeMap::<String, String>::new();
    let mut pruned = Vec::new();
    let mut duplicates = Vec::new();
    let mut folds = Vec::new();
    let mut skips = Vec::new();
    let mut budget = FoldBudget::default();
    let ctx = FoldContext {
        limits,
        options,
        original: &original,
    };
    for mut n in order {
        if options.dead_node_pruning && !live.contains(&n.id) {
            pruned.push(n.id);
            continue;
        }
        for id in &mut n.inputs {
            if let Some(alias) = aliases.get(id) {
                *id = alias.clone();
            }
        }
        let key = if options.structural_cse && effect(&n.op) == Effect::TotalImmutable {
            Some(cse_key(&n, &original.values()[&n.id])?)
        } else {
            None
        };
        if let Some(representative) = key.as_ref().and_then(|k| keys.get(k)) {
            if requested.contains(&n.id) {
                // No output alias opcode in the schema. Keep exact public
                // output ID instead of redirecting or silently renaming.
                duplicates.push(n.id.clone());
            } else {
                aliases.insert(n.id, representative.clone());
                continue;
            }
        }
        if let Some(k) = key {
            keys.entry(k).or_insert_with(|| n.id.clone());
        }
        if options.constant_folding {
            match fold(&n, &inputs, &constants, &ctx, &mut budget)? {
                FoldDecision::NotApplicable => (),
                FoldDecision::Retain(reason) => skips.push(TypedFoldSkip {
                    id: n.id.clone(),
                    reason: reason.into(),
                }),
                FoldDecision::Fold(input, record) => {
                    constants.insert(input.id.clone(), inputs.len());
                    inputs.push(input);
                    folds.push(record);
                    continue;
                }
            }
        }
        nodes.push(n);
    }
    if options.dead_node_pruning {
        let live = reachable(
            &nodes,
            graph.outputs.iter().cloned().chain(effects.iter().cloned()),
        );
        nodes.retain(|n| {
            if live.contains(&n.id) {
                true
            } else {
                pruned.push(n.id.clone());
                false
            }
        });
        inputs.retain(|i| original_inputs.contains(&i.id) || live.contains(&i.id));
    }
    let optimized = tg::Graph {
        version: graph.version,
        inputs,
        nodes,
        outputs: graph.outputs.clone(),
    };
    let (optimized, unary_fusion) = if let Some(policy) = options.unary_fusion {
        fuse_unary_chains(&optimized, limits, policy)?
    } else {
        (optimized, UnaryFusionReport::default())
    };
    let verified = tg::validate(&optimized, limits).map_err(err)?;
    for (id, value) in verified.values() {
        if original.values().get(id) != Some(value) {
            return Err(err(format!("metadata changed for {id}")));
        }
    }
    for id in &graph.outputs {
        if original.values().get(id) != verified.values().get(id) {
            return Err(err("output metadata changed"));
        }
    }
    // Preserve relative order of rejection/quantization roots after all
    // structural rewrites and native topological revalidation.
    let ordered_effects = verified
        .order()
        .iter()
        .map(|&i| &optimized.nodes[i])
        .filter(|n| effect(&n.op) != Effect::TotalImmutable)
        .map(|n| n.id.clone())
        .collect::<Vec<_>>();
    if ordered_effects != effects {
        return Err(err("optimization reordered observable checks"));
    }
    let report = TypedOptimizationReport {
        provider: "cpu:typed_native",
        original_nodes: graph.nodes.len(),
        executable_nodes: optimized.nodes.len(),
        cse_aliases: aliases,
        named_duplicates: duplicates,
        retained_effects: effects,
        pruned_nodes: pruned,
        folds,
        fold_skips: skips,
        fold_input_bytes: budget.input_bytes,
        fold_output_bytes: budget.output_bytes,
        fold_work: budget.work,
        unary_fusion,
        original_logical_bytes: original.total_logical_bytes(),
        optimized_logical_bytes: verified.total_logical_bytes(),
        original_estimated_work: original.estimated_scalar_work(),
        optimized_estimated_work: verified.estimated_scalar_work(),
    };
    Ok(TypedOptimizedGraph {
        graph: optimized,
        validation: verified,
        report,
    })
}
