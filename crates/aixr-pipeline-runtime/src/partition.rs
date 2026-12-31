//! Explicit graph-to-stage planner. Capability checks select placements only
//! under the supplied policy. No execution retries or hidden CPU fallback.
use crate::{
    bad, ext, plan, Binding, InputSpec, Output, Pipeline, PipelineLimits, Result, Source, Stage,
    StageBackend,
};
use aixr_graph::{
    capability::{inspect_backend, Admission, Backend},
    schema::{Graph, Input, TensorSet},
    validate::{valid_id, ValidatedGraph},
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "policy", rename_all = "snake_case", deny_unknown_fields)]
pub enum Policy {
    CpuOnly,
    StrictVulkan {
        device: String,
    },
    /// Explicitly authorizes CPU placement for statically unsupported
    /// Vulkan operators. Device or execution failures never trigger fallback.
    VulkanWithCpu {
        device: String,
    },
}
#[derive(Debug, Clone, Serialize)]
pub struct Placement {
    pub node: String,
    pub backend: StageBackend,
    pub reason: String,
}
#[derive(Debug, Serialize)]
pub struct Estimate {
    pub scope: &'static str,
    pub logical_stage_boundary_bytes: usize,
    pub logical_heterogeneous_boundary_bytes: usize,
    pub logical_pipeline_input_binding_bytes: usize,
    pub logical_publication_bytes: usize,
    pub extra_sink_outputs: usize,
    pub stages: usize,
    pub cpu_stages: usize,
    pub vulkan_stages: usize,
}
#[derive(Debug, Serialize)]
pub struct PartitionReport {
    pub policy: Policy,
    pub pipeline: Pipeline,
    pub placements: Vec<Placement>,
    pub estimate: Estimate,
    pub fallback_allowed: bool,
}

fn typed_input(id: &str, v: &ValidatedGraph) -> Result<Input> {
    let m = v
        .values
        .get(id)
        .ok_or_else(|| bad(format!("missing validated value {id}")))?;
    Ok(Input {
        id: id.to_owned(),
        shape: m.shape.clone(),
        dtype: m.dtype,
        data: None,
    })
}
/// Construct the minimal native graph needed for the exact operator's static
/// capability test. Boundaries materialize logical dense tensors, and the
/// entire grouped stage is also preflighted before returning a plan.
fn single(g: &Graph, index: usize, v: &ValidatedGraph) -> Result<Graph> {
    let n = &g.nodes[index];
    let unique: BTreeSet<_> = n.inputs.iter().map(String::as_str).collect();
    let inputs = unique
        .into_iter()
        .map(|id| typed_input(id, v))
        .collect::<Result<_>>()?;
    Ok(Graph {
        version: 1,
        inputs,
        nodes: vec![n.clone()],
        outputs: vec![n.id.clone()],
    })
}
fn placement(
    policy: &Policy,
    g: &Graph,
    index: usize,
    v: &ValidatedGraph,
    l: &PipelineLimits,
) -> Result<Placement> {
    let n = &g.nodes[index];
    match policy {
        Policy::CpuOnly => Ok(Placement {
            node: n.id.clone(),
            backend: StageBackend::Cpu,
            reason: "explicit CPU-only policy".into(),
        }),
        Policy::StrictVulkan { device } | Policy::VulkanWithCpu { device } => {
            if !valid_id(device) {
                return Err(bad("invalid requested Vulkan registration identifier"));
            }
            let test = single(g, index, v)?;
            let cap = inspect_backend(&test, &l.graph, Backend::Vulkan).map_err(ext)?;
            match cap.admission {
                Admission::Validated => Ok(Placement {
                    node: n.id.clone(),
                    backend: StageBackend::Vulkan(device.clone()),
                    reason: "exact single-node static Vulkan preflight passed".into(),
                }),
                Admission::Unsupported if matches!(policy, Policy::VulkanWithCpu { .. }) => {
                    Ok(Placement {
                        node: n.id.clone(),
                        backend: StageBackend::Cpu,
                        reason: format!(
                            "explicit CPU permission; {}",
                            cap.first_rejection
                                .unwrap_or_else(|| "unsupported Vulkan node".into())
                        ),
                    })
                }
                _ => Err(bad(format!(
                    "node {} rejected by Vulkan placement policy: {}",
                    n.id,
                    cap.first_rejection.unwrap_or_default()
                ))),
            }
        }
    }
}
#[derive(Debug)]
struct Group {
    backend: StageBackend,
    nodes: Vec<usize>,
    outputs: BTreeSet<String>,
}
fn stage_id(i: usize) -> String {
    format!("stage_{i:04}")
}
fn from_stage(i: usize, id: &str) -> Source {
    Source::Stage {
        stage: stage_id(i),
        output: id.into(),
    }
}
fn source(
    id: &str,
    groups: &BTreeMap<String, usize>,
    original: &BTreeMap<String, &Input>,
) -> Result<Source> {
    if let Some(&i) = groups.get(id) {
        return Ok(from_stage(i, id));
    }
    if original.get(id).is_some_and(|i| i.data.is_none()) {
        return Ok(Source::Input { id: id.into() });
    }
    Err(bad(format!("no declared boundary source for {id}")))
}
/// Group consecutive nodes with equal explicit placement in deterministic
/// topological order. Original names and attributes are preserved. Each
/// original node executes exactly once, including dead nodes. Groups with
/// no externally-used output expose an internal sink because native graphs
/// require at least one output; report this extra output separately.
pub fn partition(g: &Graph, policy: Policy, l: &PipelineLimits) -> Result<PartitionReport> {
    let validation = aixr_graph::validate(g, &l.graph).map_err(ext)?;
    if !matches!(policy, Policy::CpuOnly) {
        let device = match &policy {
            Policy::StrictVulkan { device } | Policy::VulkanWithCpu { device } => device,
            Policy::CpuOnly => unreachable!(),
        };
        if !valid_id(device) {
            return Err(bad("invalid Vulkan registration identifier"));
        }
        // A feature-unavailable build cannot accept a requested Vulkan
        // placement by silently using CPU for every node.
        if !cfg!(feature = "vulkan") {
            return Err(bad("requested Vulkan feature unavailable"));
        }
    }
    if matches!(policy, Policy::StrictVulkan { .. }) {
        let qualified = inspect_backend(g, &l.graph, Backend::Vulkan).map_err(ext)?;
        if qualified.admission != Admission::Validated {
            return Err(bad(format!(
                "strict Vulkan graph rejected: {}",
                qualified.first_rejection.unwrap_or_default()
            )));
        }
    }
    let mut placements = Vec::with_capacity(g.nodes.len());
    let mut groups: Vec<Group> = Vec::new();
    let mut producers = BTreeMap::new();
    let original: BTreeMap<_, _> = g.inputs.iter().map(|i| (i.id.clone(), i)).collect();
    for &idx in &validation.node_order {
        let placed = placement(&policy, g, idx, &validation, l)?;
        if !groups.last().is_some_and(|s| s.backend == placed.backend) {
            if groups.len() >= l.max_stages {
                return Err(bad("partition stage limit exceeded"));
            }
            groups.push(Group {
                backend: placed.backend.clone(),
                nodes: vec![],
                outputs: BTreeSet::new(),
            });
        }
        let i = groups.len() - 1;
        groups[i].nodes.push(idx);
        producers.insert(g.nodes[idx].id.clone(), i);
        placements.push(placed);
    }
    // Identify producer outputs required by later groups.
    for i in 0..groups.len() {
        let mut exports = vec![];
        for &idx in &groups[i].nodes {
            for id in &g.nodes[idx].inputs {
                if let Some(&upstream) = producers.get(id) {
                    if upstream != i {
                        exports.push((upstream, id.clone()));
                    }
                }
            }
        }
        for (upstream, id) in exports {
            groups[upstream].outputs.insert(id);
        }
    }
    // Direct input graph outputs have no producer node. Materialize
    // them in an explicit native passthrough stage, grouped by policy/type.
    let mut passthrough: BTreeMap<String, usize> = BTreeMap::new();
    let mut passthrough_inputs: BTreeMap<usize, Vec<Input>> = BTreeMap::new();
    for output in &g.outputs {
        if let Some(&i) = producers.get(output) {
            groups[i].outputs.insert(output.clone());
        } else if let Some(i) = original.get(output) {
            let candidate = Graph {
                version: 1,
                inputs: vec![(*i).clone()],
                nodes: vec![],
                outputs: vec![output.clone()],
            };
            let backend = match &policy {
                Policy::CpuOnly => StageBackend::Cpu,
                Policy::StrictVulkan { device } | Policy::VulkanWithCpu { device } => {
                    let cap =
                        inspect_backend(&candidate, &l.graph, Backend::Vulkan).map_err(ext)?;
                    match cap.admission {
                        Admission::Validated => StageBackend::Vulkan(device.clone()),
                        Admission::Unsupported
                            if matches!(policy, Policy::VulkanWithCpu { .. }) =>
                        {
                            StageBackend::Cpu
                        }
                        _ => {
                            return Err(bad(format!(
                                "direct input output {output} rejected by Vulkan policy"
                            )))
                        }
                    }
                }
            };
            if groups.len() >= l.max_stages {
                return Err(bad("partition passthrough stage limit"));
            }
            let group = groups.len();
            groups.push(Group {
                backend,
                nodes: vec![],
                outputs: [output.clone()].into(),
            });
            passthrough.insert(output.clone(), group);
            passthrough_inputs.insert(group, vec![(*i).clone()]);
        }
    }
    if groups.is_empty() {
        return Err(bad("partition has no executable stages"));
    }
    let mut extra_sink_outputs = 0;
    let mut stages = Vec::with_capacity(groups.len());
    for (i, mut group) in groups.into_iter().enumerate() {
        let mut input_ids = BTreeSet::new();
        for &idx in &group.nodes {
            for id in &g.nodes[idx].inputs {
                if producers.get(id).copied() != Some(i) {
                    input_ids.insert(id.clone());
                }
            }
        }
        let mut inputs = vec![];
        let mut bindings = vec![];
        for id in input_ids {
            let inp = if let Some(i) = original.get(&id) {
                (*i).clone()
            } else {
                typed_input(&id, &validation)?
            };
            if inp.data.is_none() {
                bindings.push(Binding {
                    input: id.clone(),
                    from: source(&id, &producers, &original)?,
                });
            }
            inputs.push(inp);
        }
        if let Some(pass) = passthrough_inputs.remove(&i) {
            for inp in pass {
                if inp.data.is_none() {
                    bindings.push(Binding {
                        input: inp.id.clone(),
                        from: Source::Input { id: inp.id.clone() },
                    });
                }
                inputs.push(inp);
            }
        }
        if group.outputs.is_empty() {
            group.outputs.insert(
                g.nodes[*group
                    .nodes
                    .last()
                    .ok_or_else(|| bad("empty partition stage"))?]
                .id
                .clone(),
            );
            extra_sink_outputs += 1;
        }
        let graph = Graph {
            version: 1,
            inputs,
            nodes: group
                .nodes
                .iter()
                .map(|&idx| g.nodes[idx].clone())
                .collect(),
            outputs: group.outputs.into_iter().collect(),
        };
        // A single-node admission can be insufficient for whole-stage
        // layout/work. Reject the full group, never reassign at execution.
        let backend = match group.backend {
            StageBackend::Cpu => Backend::Cpu,
            StageBackend::Vulkan(_) => Backend::Vulkan,
        };
        let check = inspect_backend(&graph, &l.graph, backend).map_err(ext)?;
        if check.admission != Admission::Validated {
            return Err(bad(format!(
                "stage {} rejected: {}",
                stage_id(i),
                check.first_rejection.unwrap_or_default()
            )));
        }
        stages.push(Stage {
            id: stage_id(i),
            backend: group.backend,
            graph,
            bindings,
        });
    }
    let inputs = g
        .inputs
        .iter()
        .filter(|i| i.data.is_none())
        .map(|i| InputSpec {
            id: i.id.clone(),
            shape: i.shape.clone(),
            dtype: i.dtype,
        })
        .collect();
    let outputs = g
        .outputs
        .iter()
        .map(|id| {
            let from = if let Some(&i) = passthrough.get(id) {
                from_stage(i, id)
            } else {
                source(id, &producers, &original)?
            };
            Ok(Output {
                id: id.clone(),
                from,
            })
        })
        .collect::<Result<_>>()?;
    let pipeline = Pipeline {
        version: 1,
        inputs,
        stages,
        outputs,
    };
    let p = plan(&pipeline, l)?;
    let cpu_stages = pipeline
        .stages
        .iter()
        .filter(|s| s.backend == StageBackend::Cpu)
        .count();
    let estimate = Estimate {
        scope: "logical boundary bytes from declared shapes; no measurement or P2P claim",
        logical_stage_boundary_bytes: p.logical_stage_boundary_bytes,
        logical_heterogeneous_boundary_bytes: p.logical_heterogeneous_boundary_bytes,
        logical_pipeline_input_binding_bytes: p.logical_input_binding_bytes,
        logical_publication_bytes: p.logical_publication_bytes,
        extra_sink_outputs,
        stages: pipeline.stages.len(),
        cpu_stages,
        vulkan_stages: pipeline.stages.len() - cpu_stages,
    };
    Ok(PartitionReport {
        policy,
        pipeline,
        placements,
        estimate,
        fallback_allowed: false,
    })
}

/// Verify a completed explicit pipeline against the original unsplit graph's
/// independent oracle. Reference uses the original graph inputs, not the
/// planner's intermediates or a hidden CPU execution of the partition.
pub fn verify_original(
    g: &Graph,
    x: &TensorSet,
    actual: &crate::PipelineReport,
    l: &PipelineLimits,
) -> Result<aixr_graph::oracle::VerifyReport> {
    if actual.status != crate::Status::Completed || actual.fallback_used {
        return Err(bad("cannot verify incomplete partition execution"));
    }
    let expected = aixr_graph::oracle::reference_outputs(g, x, &l.graph).map_err(ext)?;
    let mut r =
        aixr_graph::oracle::compare_outputs(&actual.outputs, &expected, None).map_err(ext)?;
    r.candidate = "explicit graph partition pipeline".into();
    Ok(r)
}
