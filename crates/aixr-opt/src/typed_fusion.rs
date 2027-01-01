//! Single-use native CPU unary-chain planner. No operation is commuted or
//! approximated. Guard/cast/mixed dtype and fan-out boundaries stay at
//! their original positions; the fused instruction is a real typed kernel.
use crate::{OptError, Result};
use aixr_typed_graph as t;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct UnaryFusionLimits {
    pub max_steps: usize,
    pub max_regions: usize,
    pub max_region_output_bytes: usize,
}
impl Default for UnaryFusionLimits {
    fn default() -> Self {
        Self {
            max_steps: 16,
            max_regions: 64,
            max_region_output_bytes: 16 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FusedRegion {
    pub output: String,
    pub input: String,
    /// Producer-to-consumer operation IDs, including the surviving sink.
    pub members: Vec<String>,
    pub steps: usize,
    pub dtype: t::DType,
    pub shape: Vec<usize>,
    /// Verified logical backing bytes per materialized unary output.
    /// Actual storage observations come from execute_observed, not this.
    pub output_logical_bytes: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DeclineReason {
    InputBoundary,
    ObservableGuard,
    UnsupportedPredecessor,
    NamedOutput,
    Fanout,
    StepLimit,
    RegionLimit,
    OutputBudget,
    AlreadyPlanned,
    NoPredecessor,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FusionDecline {
    pub at: String,
    pub upstream: String,
    pub reason: DeclineReason,
}
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct UnaryFusionReport {
    pub regions: Vec<FusedRegion>,
    pub declines: Vec<FusionDecline>,
    pub removed_dispatches: usize,
}
fn err(e: impl ToString) -> OptError {
    OptError::Invariant(e.to_string())
}

fn steps(op: &t::Op) -> Option<Vec<t::FloatUnaryStep>> {
    Some(match op {
        t::Op::FloatUnary { op } => vec![t::FloatUnaryStep::Unary { op: *op }],
        t::Op::FloatPowI { exponent } => vec![t::FloatUnaryStep::PowI {
            exponent: *exponent,
        }],
        t::Op::FloatUnaryChain { steps } => steps.clone(),
        _ => return None,
    })
}
fn decline(report: &mut UnaryFusionReport, at: &str, upstream: &str, reason: DeclineReason) {
    report.declines.push(FusionDecline {
        at: at.to_owned(),
        upstream: upstream.to_owned(),
        reason,
    });
}

/// Return a new validated-shape-compatible graph, with guarded single-use
/// unary chains expressed as a native kernel. Every checked operation stays
/// by name, and the final graph is revalidated before return.
pub fn fuse_unary_chains(
    source: &t::Graph,
    limits: &t::Limits,
    policy: UnaryFusionLimits,
) -> Result<(t::Graph, UnaryFusionReport)> {
    if !(2..=aixr_core::ops::MAX_UNARY_CHAIN_STEPS).contains(&policy.max_steps)
        || policy.max_regions == 0
        || policy.max_region_output_bytes == 0
    {
        return Err(OptError::Unsupported(
            "invalid native unary fusion limits".into(),
        ));
    }
    let validation = t::validate(source, limits).map_err(err)?;
    let order = validation
        .order()
        .iter()
        .map(|&i| source.nodes[i].clone())
        .collect::<Vec<_>>();
    let indices: BTreeMap<_, _> = order
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect();
    let named: BTreeSet<_> = source.outputs.iter().map(String::as_str).collect();
    let mut uses = BTreeMap::<&str, usize>::new();
    for node in &order {
        for input in &node.inputs {
            *uses.entry(input).or_default() += 1;
        }
    }
    let mut removed = BTreeSet::<usize>::new();
    let mut replacements = BTreeMap::<usize, t::Node>::new();
    let mut report = UnaryFusionReport::default();
    // Sinks first so each maximal single-use chain is planned once and
    // no intermediate is selected twice. Bounded prefix chunks handle
    // chains longer than the kernel cap without exceeding it.
    for (sink_idx, sink) in order.iter().enumerate().rev() {
        if removed.contains(&sink_idx) {
            continue;
        }
        let Some(mut ops) = steps(&sink.op) else {
            continue;
        };
        let mut input = sink.inputs[0].clone();
        let mut members = vec![sink_idx];
        let bytes = validation.values()[&sink.id].logical_bytes;
        if bytes > policy.max_region_output_bytes {
            decline(&mut report, &sink.id, &input, DeclineReason::OutputBudget);
            continue;
        }
        if report.regions.len() >= policy.max_regions {
            decline(&mut report, &sink.id, &input, DeclineReason::RegionLimit);
            continue;
        }
        loop {
            let Some(&producer) = indices.get(input.as_str()) else {
                decline(&mut report, &sink.id, &input, DeclineReason::InputBoundary);
                break;
            };
            let p = &order[producer];
            if removed.contains(&producer) || replacements.contains_key(&producer) {
                decline(&mut report, &sink.id, &input, DeclineReason::AlreadyPlanned);
                break;
            }
            if named.contains(input.as_str()) {
                decline(&mut report, &sink.id, &input, DeclineReason::NamedOutput);
                break;
            }
            if uses.get(input.as_str()) != Some(&1) {
                decline(&mut report, &sink.id, &input, DeclineReason::Fanout);
                break;
            }
            let Some(mut prefix) = steps(&p.op) else {
                decline(
                    &mut report,
                    &sink.id,
                    &input,
                    if matches!(p.op, t::Op::FloatAssertFinite) {
                        DeclineReason::ObservableGuard
                    } else {
                        DeclineReason::UnsupportedPredecessor
                    },
                );
                break;
            };
            if ops.len() + prefix.len() > policy.max_steps {
                decline(&mut report, &sink.id, &input, DeclineReason::StepLimit);
                break;
            }
            if validation.values()[&p.id] != validation.values()[&sink.id] {
                return Err(err("validated unary chain metadata changed"));
            }
            prefix.append(&mut ops);
            ops = prefix;
            members.push(producer);
            input = p.inputs[0].clone();
        }
        if members.len() < 2 {
            continue;
        }
        for &idx in members.iter().skip(1) {
            removed.insert(idx);
        }
        members.reverse();
        report.removed_dispatches = report
            .removed_dispatches
            .checked_add(members.len() - 1)
            .ok_or(OptError::ArithmeticOverflow("fusion removed dispatches"))?;
        let v = &validation.values()[&sink.id];
        report.regions.push(FusedRegion {
            output: sink.id.clone(),
            input: input.clone(),
            members: members.iter().map(|&idx| order[idx].id.clone()).collect(),
            steps: ops.len(),
            dtype: v.dtype,
            shape: v.shape.clone(),
            output_logical_bytes: bytes,
        });
        replacements.insert(
            sink_idx,
            t::Node {
                id: sink.id.clone(),
                inputs: vec![input],
                op: t::Op::FloatUnaryChain { steps: ops },
            },
        );
    }
    let graph = t::Graph {
        version: source.version,
        inputs: source.inputs.clone(),
        nodes: order
            .into_iter()
            .enumerate()
            .filter_map(|(idx, n)| {
                if removed.contains(&idx) {
                    None
                } else {
                    Some(replacements.remove(&idx).unwrap_or(n))
                }
            })
            .collect(),
        outputs: source.outputs.clone(),
    };
    let verified = t::validate(&graph, limits).map_err(err)?;
    for (id, value) in verified.values() {
        if validation.values().get(id) != Some(value) {
            return Err(err(format!("fusion changed value metadata: {id}")));
        }
    }
    if source.nodes.len() - graph.nodes.len() != report.removed_dispatches {
        return Err(err("fusion report differs from graph"));
    }
    Ok((graph, report))
}
