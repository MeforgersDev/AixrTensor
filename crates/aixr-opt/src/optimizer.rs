use crate::{
    fold::{try_fold, ConstantLookup, FoldAttempt, FoldBudget},
    liveness::{analyze_validated, LivenessReport},
    topology::{canonical_order, reachable_values},
    OptError, Result,
};
use aixr_graph::{
    schema::{Attributes, FloatType, Graph, Limits, Node, Operation, TensorSet},
    validate::{validate, ValidatedGraph, ValueInfo},
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize)]
pub struct OptimizationOptions {
    pub dead_node_pruning: bool,
    pub structural_cse: bool,
    pub constant_folding: bool,
    /// Maximum logical elements for an individual folded result.
    pub max_fold_elements: usize,
    /// Maximum sum of unique argument elements copied into one evaluator.
    pub max_fold_input_elements: usize,
    /// Total output payload across attempted successful constant folds.
    pub max_folded_bytes: usize,
    pub max_fold_node_work: u64,
    /// Charged estimated scalar work includes attempted failed evaluations.
    pub max_fold_total_work: u64,
}

impl Default for OptimizationOptions {
    fn default() -> Self {
        Self {
            dead_node_pruning: true,
            structural_cse: true,
            constant_folding: true,
            max_fold_elements: 65_536,
            max_fold_input_elements: 262_144,
            max_folded_bytes: 4 * 1024 * 1024,
            max_fold_node_work: 1_000_000,
            max_fold_total_work: 2_000_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FoldEvent {
    pub node_id: String,
    pub elements: usize,
    pub payload_bytes: usize,
    pub estimated_scalar_work: u64,
    pub retained_in_graph: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FoldSkip {
    pub node_id: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct OptimizationReport {
    pub schema_version: u32,
    pub original_nodes: usize,
    pub optimized_nodes: usize,
    pub original_inputs: usize,
    pub optimized_inputs: usize,
    /// Nodes eliminated because the requested outputs do not depend on them.
    pub pruned_dead_nodes: Vec<String>,
    /// Duplicate id -> surviving equivalent value id. Named outputs are
    /// never aliased away. Some reps may later become dead.
    pub cse_aliases: BTreeMap<String, String>,
    pub retained_named_cse_duplicates: Vec<String>,
    pub folds: Vec<FoldEvent>,
    pub fold_skips: Vec<FoldSkip>,
    pub removed_unused_folded_constants: Vec<String>,
    pub charged_folding_work: u64,
    pub original_estimated_scalar_work: u64,
    pub optimized_estimated_scalar_work: u64,
    pub original_liveness: LivenessReport,
    pub optimized_liveness: LivenessReport,
    pub options: OptimizationOptions,
    pub semantics: &'static str,
}

#[derive(Debug, Clone)]
pub struct OptimizedGraph {
    pub graph: Graph,
    pub validation: ValidatedGraph,
    pub report: OptimizationReport,
}

impl OptimizedGraph {
    /// Execute the optimized typed graph through the ordinary native CPU
    /// path. External input declarations and requested output names remain
    /// identical to the original contract.
    pub fn execute(&self, external: &TensorSet, limits: &Limits) -> Result<aixr_graph::RunReport> {
        Ok(aixr_graph::execute(&self.graph, external, limits)?)
    }
}

/// Exact typed structural key. Optional attributes retain their presence
/// bits, so omitted and explicit defaults need not be treated as identical.
/// No operand reordering, no algebraic simplification, no approximate
/// floating-point equality.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct AttrKey {
    axis: Option<usize>,
    axes: Option<Vec<usize>>,
    keepdim: Option<bool>,
    shape: Option<Vec<usize>>,
    dtype: Option<u8>,
    start: Option<usize>,
    end: Option<usize>,
    step: Option<usize>,
    lo_bits: Option<u64>,
    hi_bits: Option<u64>,
}

fn type_key(dtype: FloatType) -> u8 {
    match dtype {
        FloatType::F32 => 0,
        FloatType::F64 => 1,
    }
}

impl AttrKey {
    fn exact(attrs: &Attributes) -> Option<Self> {
        // Refuse CSE if a future schema introduces additional attributes not
        // represented by this key, instead of silently ignoring them.
        if attrs.present().iter().any(|field| {
            !matches!(
                *field,
                "axis"
                    | "axes"
                    | "keepdim"
                    | "shape"
                    | "dtype"
                    | "start"
                    | "end"
                    | "step"
                    | "lo"
                    | "hi"
            )
        }) {
            return None;
        }
        Some(Self {
            axis: attrs.axis,
            axes: attrs.axes.clone(),
            keepdim: attrs.keepdim,
            shape: attrs.shape.clone(),
            dtype: attrs.dtype.map(type_key),
            start: attrs.start,
            end: attrs.end,
            step: attrs.step,
            lo_bits: attrs.lo.map(|s| s.value().to_bits()),
            hi_bits: attrs.hi.map(|s| s.value().to_bits()),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CseKey {
    operation: &'static str,
    inputs: Vec<String>,
    attrs: AttrKey,
    output_shape: Vec<usize>,
    output_dtype: u8,
    output_strides: Vec<usize>,
    output_elements: usize,
    output_contiguous: bool,
}

// The current AXT v1 allowlist consists of deterministic, functional
// operations on immutable tensor data. Future op variants are not assumed
// pure merely because they happen to be present in a schema.
fn safe_cse(op: Operation) -> bool {
    use Operation::*;
    matches!(
        op,
        Add | Sub
            | Mul
            | Div
            | Matmul
            | Maximum
            | Minimum
            | Equal
            | Greater
            | Silu
            | Clamp
            | LogSoftmax
            | LogSumExp
            | Concat
            | Stack
            | Neg
            | Abs
            | Exp
            | Log
            | Sqrt
            | Relu
            | Sigmoid
            | Tanh
            | Sum
            | Mean
            | Max
            | Min
            | Softmax
            | Reshape
            | Permute
            | Transpose
            | BroadcastTo
            | Slice
            | Contiguous
            | Cast
    )
}

impl CseKey {
    fn for_node(node: &Node, info: &ValueInfo) -> Option<Self> {
        if !safe_cse(node.op) {
            return None;
        }
        Some(Self {
            operation: node.op.name(),
            inputs: node.inputs.clone(),
            attrs: AttrKey::exact(&node.attrs)?,
            output_shape: info.shape.clone(),
            output_dtype: type_key(info.dtype),
            output_strides: info.strides.clone(),
            output_elements: info.elements,
            output_contiguous: info.contiguous,
        })
    }
}

const SEMANTICS: &str = "Validated functional graph outputs; original input declarations and ordered named outputs are retained. Dead pure nodes may not execute. Structural CSE preserves operand order, exact attributes and layout/dtype metadata. Bounded folding executes native CPU arithmetic and retains view/nonfinite results at runtime; no FP reassociation, no GPU or measured-memory claim.";

pub fn optimize(
    graph: &Graph,
    limits: &Limits,
    options: &OptimizationOptions,
) -> Result<OptimizedGraph> {
    // Do not hide invalid shapes, duplicate identifiers, unsupported
    // attributes or resource limits by pruning a malformed dead node.
    let original = validate(graph, limits)?;
    let original_liveness = analyze_validated(graph, &original)?;
    let order = canonical_order(graph)?;
    let original_input_ids: BTreeSet<_> =
        graph.inputs.iter().map(|input| input.id.clone()).collect();
    let requested_outputs: BTreeSet<_> = graph.outputs.iter().cloned().collect();
    let reachable = reachable_values(&graph.nodes, &graph.outputs);

    let mut inputs = graph.inputs.clone();
    let mut nodes = Vec::new();
    let mut constants: BTreeMap<String, usize> = graph
        .inputs
        .iter()
        .enumerate()
        .filter(|(_, input)| input.data.is_some())
        .map(|(index, input)| (input.id.clone(), index))
        .collect();
    let mut seen = BTreeMap::<CseKey, String>::new();
    let mut aliases = BTreeMap::<String, String>::new();
    let mut dead = Vec::new();
    let mut named_duplicates = Vec::new();
    let mut folds = Vec::new();
    let mut skips = Vec::new();
    let mut budget = FoldBudget::default();

    for index in order {
        let original_node = &graph.nodes[index];
        if options.dead_node_pruning && !reachable.contains(&original_node.id) {
            dead.push(original_node.id.clone());
            continue;
        }
        let mut node = original_node.clone();
        for input in &mut node.inputs {
            // Every representative was processed first and remains a direct
            // canonical value id, not an alias chain.
            if let Some(replacement) = aliases.get(input) {
                *input = replacement.clone();
            }
        }
        let expected = original.values.get(&node.id).ok_or_else(|| {
            OptError::Invariant(format!("validated node value missing: {}", node.id))
        })?;
        let key = options
            .structural_cse
            .then(|| CseKey::for_node(&node, expected))
            .flatten();
        if let Some(existing) = key.as_ref().and_then(|key| seen.get(key)) {
            if !requested_outputs.contains(&node.id) {
                aliases.insert(node.id.clone(), existing.clone());
                continue;
            }
            // The schema has no output alias label separate from the value
            // ID. Retain the producer rather than silently renaming output.
            named_duplicates.push(node.id.clone());
        }
        if let Some(key) = key {
            seen.entry(key).or_insert_with(|| node.id.clone());
        }

        if options.constant_folding {
            match try_fold(
                &node,
                &ConstantLookup {
                    declarations: &inputs,
                    indices: &constants,
                },
                expected,
                limits,
                options,
                &mut budget,
            )? {
                FoldAttempt::Folded { input, event } => {
                    constants.insert(input.id.clone(), inputs.len());
                    inputs.push(input);
                    folds.push(event);
                    continue;
                }
                FoldAttempt::Skipped(skip) => skips.push(skip),
                FoldAttempt::NotApplicable => {}
            }
        }
        nodes.push(node);
    }

    // Folding the last operation in a constant subtree can make previously
    // folded inputs obsolete. Only synthetic constants are removable; keep
    // every original input declaration even if no live node consumes it.
    let mut removed_unused_constants = Vec::new();
    if options.dead_node_pruning {
        let live = reachable_values(&nodes, &graph.outputs);
        nodes.retain(|node| {
            if live.contains(&node.id) {
                true
            } else {
                dead.push(node.id.clone());
                false
            }
        });
        inputs.retain(|input| {
            if original_input_ids.contains(&input.id) || live.contains(&input.id) {
                true
            } else {
                removed_unused_constants.push(input.id.clone());
                false
            }
        });
        let kept: BTreeSet<_> = inputs.iter().map(|input| &input.id).collect();
        for folded in &mut folds {
            folded.retained_in_graph = kept.contains(&folded.node_id);
        }
    }
    let mut optimized = Graph {
        version: graph.version,
        inputs,
        nodes,
        outputs: graph.outputs.clone(),
    };
    // Validate before and after canonical ordering (typed graphs can include
    // forward references; consumers are preserved by ID, not list position).
    validate(&optimized, limits)?;
    let canonical = canonical_order(&optimized)?
        .into_iter()
        .map(|index| optimized.nodes[index].clone())
        .collect();
    optimized.nodes = canonical;
    let validation = validate(&optimized, limits)?;

    // Preserve every surviving value's complete verifier metadata; this
    // catches both subtle view/layout regressions and dtype changes.
    for (id, new_info) in &validation.values {
        if original.values.get(id) != Some(new_info) {
            return Err(OptError::Invariant(format!(
                "optimized metadata differs for surviving value {id}"
            )));
        }
    }
    for output in &graph.outputs {
        if original.values.get(output) != validation.values.get(output) {
            return Err(OptError::Invariant(format!(
                "output metadata changed for {output}"
            )));
        }
    }
    let optimized_liveness = analyze_validated(&optimized, &validation)?;
    dead.sort();
    dead.dedup();
    let report = OptimizationReport {
        schema_version: 1,
        original_nodes: graph.nodes.len(),
        optimized_nodes: optimized.nodes.len(),
        original_inputs: graph.inputs.len(),
        optimized_inputs: optimized.inputs.len(),
        pruned_dead_nodes: dead,
        cse_aliases: aliases,
        retained_named_cse_duplicates: named_duplicates,
        folds,
        fold_skips: skips,
        removed_unused_folded_constants: removed_unused_constants,
        charged_folding_work: budget.charged_work,
        original_estimated_scalar_work: original.estimated_scalar_work,
        optimized_estimated_scalar_work: validation.estimated_scalar_work,
        original_liveness,
        optimized_liveness,
        options: options.clone(),
        semantics: SEMANTICS,
    };
    Ok(OptimizedGraph {
        graph: optimized,
        validation,
        report,
    })
}
