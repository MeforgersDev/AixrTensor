//! Versioned pass sequencing over the verified functional AXT graph.
//! Each stage uses the native optimizer and independently revalidates the
//! graph, external input contract, named output metadata and work budget.
use crate::{optimize, OptError, OptimizationOptions, OptimizationReport, Result};
use aixr_graph::{
    schema::{Graph, Limits, TensorSet},
    validate::{validate, ValidatedGraph},
};
use serde::Serialize;
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Pass {
    Prune,
    StructuralCse,
    ConstantFold,
    Combined,
}
#[derive(Debug, Clone)]
pub struct PipelineOptions {
    pub passes: Vec<Pass>,
    /// Hard cap on complete rounds; zero, duplicate and empty pass lists
    /// are rejected. The pipeline always reports whether it converged.
    pub max_rounds: usize,
    pub max_pass_runs: usize,
    pub max_total_folding_work: u64,
    pub max_total_folded_bytes: usize,
    pub per_pass: OptimizationOptions,
}
impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            passes: vec![Pass::Combined],
            max_rounds: 4,
            max_pass_runs: 32,
            max_total_folding_work: 2_000_000,
            max_total_folded_bytes: 4 * 1024 * 1024,
            per_pass: OptimizationOptions::default(),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stop {
    Converged,
    RoundLimit,
    PassLimit,
}
#[derive(Debug, Clone, Serialize)]
pub struct Stage {
    pub round: usize,
    pub pass: Pass,
    pub graph_changed: bool,
    pub report: OptimizationReport,
}
#[derive(Debug, Clone, Serialize)]
pub struct PipelineReport {
    pub schema_version: u32,
    pub stages: Vec<Stage>,
    pub stop: Stop,
    pub charged_folding_work: u64,
    pub folded_payload_bytes: usize,
    pub initial_scalar_work: u64,
    pub final_scalar_work: u64,
}
#[derive(Debug, Clone)]
pub struct PipelineResult {
    pub graph: Graph,
    pub validation: ValidatedGraph,
    pub report: PipelineReport,
}
impl PipelineResult {
    pub fn execute(&self, external: &TensorSet, limits: &Limits) -> Result<aixr_graph::RunReport> {
        Ok(aixr_graph::execute(&self.graph, external, limits)?)
    }
}
fn invariant(s: &str) -> OptError {
    OptError::Invariant(s.into())
}
fn verify_contract(
    original: &Graph,
    current: &Graph,
    base: &ValidatedGraph,
    now: &ValidatedGraph,
) -> Result<()> {
    // Original input order, data and descriptors remain intact. Native
    // optimizer itself proves every surviving value's exact layout.
    if current.version != original.version
        || current.outputs != original.outputs
        || current.inputs.len() < original.inputs.len()
    {
        return Err(invariant("pipeline changed graph IO contract"));
    }
    for (a, b) in original.inputs.iter().zip(&current.inputs) {
        if a.id != b.id || a.shape != b.shape || a.dtype != b.dtype {
            return Err(invariant("pipeline changed original input descriptor"));
        }
        let unchanged = match (&a.data, &b.data) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b)
                        .all(|(x, y)| x.value().to_bits() == y.value().to_bits())
            }
            _ => false,
        };
        if !unchanged {
            return Err(invariant("pipeline changed original initializer bits"));
        }
    }
    if current
        .inputs
        .iter()
        .skip(original.inputs.len())
        .any(|i| i.data.is_none())
    {
        return Err(invariant("pipeline introduced new external input"));
    }
    for output in &original.outputs {
        if base.values.get(output) != now.values.get(output) {
            return Err(invariant("pipeline changed output metadata"));
        }
    }
    Ok(())
}
pub fn optimize_pipeline(
    graph: &Graph,
    limits: &Limits,
    config: &PipelineOptions,
) -> Result<PipelineResult> {
    if config.passes.is_empty()
        || config.passes.len() > 4
        || config.max_rounds == 0
        || config.max_rounds > 128
        || config.max_pass_runs == 0
        || config.max_pass_runs > 512
    {
        return Err(OptError::Unsupported(
            "invalid bounded pass pipeline".into(),
        ));
    }
    let unique: BTreeSet<_> = config.passes.iter().map(|p| *p as u8).collect();
    if unique.len() != config.passes.len() {
        return Err(OptError::Unsupported("duplicate pipeline pass".into()));
    }
    let base = validate(graph, limits)?;
    let mut current = graph.clone();
    let mut current_validation = base.clone();
    let mut stages = Vec::new();
    let mut used_work = 0u64;
    let mut used_bytes = 0usize;
    let mut stop = Stop::RoundLimit;
    'rounds: for round in 1..=config.max_rounds {
        let mut changed = false;
        for pass in &config.passes {
            if stages.len() >= config.max_pass_runs {
                stop = Stop::PassLimit;
                break 'rounds;
            }
            let mut opt = config.per_pass.clone();
            opt.dead_node_pruning = matches!(pass, Pass::Prune | Pass::Combined);
            opt.structural_cse = matches!(pass, Pass::StructuralCse | Pass::Combined);
            opt.constant_folding = matches!(pass, Pass::ConstantFold | Pass::Combined);
            opt.max_fold_total_work = opt.max_fold_total_work.min(
                config
                    .max_total_folding_work
                    .checked_sub(used_work)
                    .ok_or_else(|| invariant("fold work exceeded cap"))?,
            );
            opt.max_folded_bytes = opt.max_folded_bytes.min(
                config
                    .max_total_folded_bytes
                    .checked_sub(used_bytes)
                    .ok_or_else(|| invariant("fold payload exceeded cap"))?,
            );
            let next = optimize(&current, limits, &opt)?;
            // optimize never adds operations; a changed count or order
            // captures every possible rewrite (CSE always removes its alias
            // producer, folding always removes at least one node).
            let graph_changed = current.nodes.len() != next.graph.nodes.len()
                || current.inputs.len() != next.graph.inputs.len()
                || current
                    .nodes
                    .iter()
                    .zip(&next.graph.nodes)
                    .any(|(a, b)| a.id != b.id || a.inputs != b.inputs);
            used_work = used_work
                .checked_add(next.report.charged_folding_work)
                .ok_or_else(|| invariant("fold work overflow"))?;
            for event in &next.report.folds {
                used_bytes = used_bytes
                    .checked_add(event.payload_bytes)
                    .ok_or_else(|| invariant("fold payload overflow"))?;
            }
            if used_work > config.max_total_folding_work
                || used_bytes > config.max_total_folded_bytes
            {
                return Err(invariant("pass pipeline exceeded global folding budget"));
            }
            current_validation = validate(&next.graph, limits)?;
            verify_contract(graph, &next.graph, &base, &current_validation)?;
            changed |= graph_changed;
            stages.push(Stage {
                round,
                pass: *pass,
                graph_changed,
                report: next.report,
            });
            current = next.graph;
        }
        if !changed {
            stop = Stop::Converged;
            break;
        }
    }
    let report = PipelineReport {
        schema_version: 1,
        stages,
        stop,
        charged_folding_work: used_work,
        folded_payload_bytes: used_bytes,
        initial_scalar_work: base.estimated_scalar_work,
        final_scalar_work: current_validation.estimated_scalar_work,
    };
    Ok(PipelineResult {
        graph: current,
        validation: current_validation,
        report,
    })
}
