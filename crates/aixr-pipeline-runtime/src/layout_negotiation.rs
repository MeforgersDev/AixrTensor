//! Explicit provider layout negotiation. Original graph is first admitted,
//! then a restricted layout-equivariant region is transformed and admitted
//! independently. No implicit runtime fallback or arbitrary reshape algebra.
use crate::{
    bad, ext,
    typed_provider::{CompiledPlan, Feeds, Policy, Provider, RunOutput, Session},
    Result,
};
use aixr_typed_graph as tg;
use std::{collections::BTreeMap, sync::Arc};
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Nchw,
    Nhwc,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preference {
    Accept,
    Prefer(Layout),
    Require(Layout),
}
#[derive(Debug, Clone, Copy)]
pub struct Negotiation {
    pub preference: Preference,
    /// Explicit extra logical reorder byte budget. A preference is
    /// applied only if requested savings outweigh reorder traffic;
    /// a requirement rejects if this budget is not satisfied.
    pub max_reorder_bytes: usize,
    pub estimated_saved_bytes: usize,
}
#[derive(Debug)]
pub struct NegotiatedPlan {
    plan: Arc<CompiledPlan>,
    pub layout: Layout,
    pub conversion_bytes: usize,
    pub baseline_nodes: usize,
    pub rewritten_nodes: usize,
    pub baseline_capabilities: usize,
    pub rewritten_capabilities: usize,
}
impl NegotiatedPlan {
    pub fn execute(
        &self,
        session: &Session,
        feeds: &Feeds,
        cancel: &tg::CancellationToken,
    ) -> Result<RunOutput> {
        session.execute(&self.plan, feeds, cancel).map_err(ext)
    }
}
fn rewrite(g: &tg::Graph, l: &tg::Limits) -> Result<(tg::Graph, usize)> {
    let validated = tg::validate(g, l).map_err(ext)?;
    let values = validated.values();
    if values.values().any(|v| v.shape.len() != 4) {
        return Err(bad("layout negotiation only rank-four admitted values"));
    }
    let mut ids = BTreeMap::new();
    let mut nodes = Vec::new();
    let mut cost = 0usize;
    let unique = |id: &str| -> Result<String> {
        let t = format!("nhwc_{id}");
        if values.contains_key(&t) {
            return Err(bad("layout rewrite identifier collision"));
        }
        Ok(t)
    };
    let convert = |cost: &mut usize, id: &str| -> Result<()> {
        *cost = cost
            .checked_add(values[id].logical_bytes)
            .ok_or_else(|| bad("layout conversion cost overflow"))?;
        Ok(())
    };
    for i in &g.inputs {
        let new = unique(&i.id)?;
        nodes.push(tg::Node {
            id: new.clone(),
            inputs: vec![i.id.clone()],
            op: tg::Op::Permute {
                axes: vec![0, 2, 3, 1],
            },
        });
        ids.insert(i.id.clone(), new);
        convert(&mut cost, &i.id)?;
    }
    for &index in validated.order() {
        let node = &g.nodes[index];
        let mut op = node.op.clone();
        let remap = |axes: &mut Vec<usize>| {
            for a in axes {
                *a = [0, 3, 1, 2][*a];
            }
        };
        match &mut op {
            tg::Op::FloatBinary { .. }
            | tg::Op::FloatUnary { .. }
            | tg::Op::FloatPowI { .. }
            | tg::Op::FloatUnaryChain { .. }
            | tg::Op::FloatAssertFinite
            | tg::Op::IntegerBinary { .. }
            | tg::Op::IntegerUnary { .. }
            | tg::Op::Logical { .. }
            | tg::Op::Not
            | tg::Op::Compare { .. }
            | tg::Op::Select
            | tg::Op::Cast { .. } => {}
            tg::Op::FloatReduceAxes {
                axes,
                keepdim: true,
                ..
            }
            | tg::Op::IntegerReduceAxes {
                axes,
                keepdim: true,
                ..
            }
            | tg::Op::BoolReduceAxes {
                axes,
                keepdim: true,
                ..
            } => {
                if axes.len() > 1 {
                    return Err(bad("layout rewrite multi-axis reduction order unsupported"));
                }
                remap(axes)
            }
            tg::Op::Concat { axis } | tg::Op::Slice { axis, .. } => *axis = [0, 3, 1, 2][*axis],
            _ => return Err(bad("layout-sensitive operation has no checked rewrite")),
        }
        let id = unique(&node.id)?;
        nodes.push(tg::Node {
            id: id.clone(),
            inputs: node.inputs.iter().map(|i| ids[i].clone()).collect(),
            op,
        });
        ids.insert(node.id.clone(), id);
    }
    for id in &g.outputs {
        if g.inputs.iter().any(|i| i.id == *id) {
            return Err(bad("layout rewrite input publication unsupported"));
        }
        nodes.push(tg::Node {
            id: id.clone(),
            inputs: vec![ids[id].clone()],
            op: tg::Op::Permute {
                axes: vec![0, 3, 1, 2],
            },
        });
        convert(&mut cost, id)?;
    }
    let out = tg::Graph {
        version: g.version,
        inputs: g.inputs.clone(),
        nodes,
        outputs: g.outputs.clone(),
    };
    let after = tg::validate(&out, l).map_err(ext)?;
    for (old, new) in &ids {
        let original = &values[old];
        let shape = vec![
            original.shape[0],
            original.shape[2],
            original.shape[3],
            original.shape[1],
        ];
        let updated = &after.values()[new];
        if shape != updated.shape
            || original.dtype != updated.dtype
            || original.elements != updated.elements
        {
            return Err(bad("layout rewrite changed internal logical contract"));
        }
    }
    for id in &g.outputs {
        if values[id] != after.values()[id] {
            return Err(bad("layout rewrite changed published value contract"));
        }
    }
    Ok((out, cost))
}
pub fn negotiate(
    session: &Session,
    g: &tg::Graph,
    policy: Policy,
    feeds: &Feeds,
    limits: &tg::Limits,
    request: Negotiation,
) -> Result<NegotiatedPlan> {
    // First capability pass over original full graph.
    let baseline = session.compile(g, policy, feeds)?;
    let original = || NegotiatedPlan {
        plan: baseline.clone(),
        layout: Layout::Nchw,
        conversion_bytes: 0,
        baseline_nodes: g.nodes.len(),
        rewritten_nodes: g.nodes.len(),
        baseline_capabilities: baseline.capabilities().len(),
        rewritten_capabilities: baseline.capabilities().len(),
    };
    if !matches!(
        request.preference,
        Preference::Prefer(Layout::Nhwc) | Preference::Require(Layout::Nhwc)
    ) {
        return Ok(original());
    }
    let required = request.preference == Preference::Require(Layout::Nhwc);
    let transformed = rewrite(g, limits);
    let (rewritten, cost) = match transformed {
        Ok(x) => x,
        Err(e) if required => return Err(e),
        Err(_) => return Ok(original()),
    };
    if cost > request.max_reorder_bytes || (!required && cost > request.estimated_saved_bytes) {
        return if required {
            Err(bad("required layout exceeds conversion budget"))
        } else {
            Ok(original())
        };
    }
    // Second capability pass: independently admit rewritten operators and
    // materialization effects. Strict Vulkan does not permit CPU fallback.
    let plan = match session.compile(&rewritten, policy, feeds) {
        Ok(x) => x,
        Err(e) if required => return Err(e),
        Err(_) => return Ok(original()),
    };
    if policy == Policy::StrictVulkan
        && plan
            .capabilities()
            .iter()
            .any(|c| c.selected != Provider::Vulkan)
    {
        return Err(bad("rewritten provider mismatch"));
    }
    Ok(NegotiatedPlan {
        baseline_nodes: g.nodes.len(),
        rewritten_nodes: rewritten.nodes.len(),
        baseline_capabilities: baseline.capabilities().len(),
        rewritten_capabilities: plan.capabilities().len(),
        plan,
        layout: Layout::Nhwc,
        conversion_bytes: cost,
    })
}

/// Versionless in-process policy registry, not a claim of device capabilities
/// without the two actual admission passes. Layout profiles are registered by
/// the application for built-in concrete provider kinds; no fallback if a
/// required profile cannot be honored.
#[derive(Debug, Clone, Copy)]
pub struct LayoutProfile {
    pub accepts_nchw: bool,
    pub accepts_nhwc: bool,
    pub preference: Preference,
}
impl LayoutProfile {
    fn accepts(self, l: Layout) -> bool {
        match l {
            Layout::Nchw => self.accepts_nchw,
            Layout::Nhwc => self.accepts_nhwc,
        }
    }
    fn validate(self) -> Result<()> {
        if !self.accepts_nchw && !self.accepts_nhwc {
            return Err(bad("provider accepts no layouts"));
        }
        if let Preference::Prefer(l) | Preference::Require(l) = self.preference {
            if !self.accepts(l) {
                return Err(bad("provider preference not accepted"));
            }
        }
        Ok(())
    }
}
#[derive(Debug, Default)]
pub struct LayoutRegistry {
    cpu: Option<LayoutProfile>,
    vulkan: Option<LayoutProfile>,
}
impl LayoutRegistry {
    pub fn register(&mut self, provider: Provider, profile: LayoutProfile) -> Result<()> {
        profile.validate()?;
        let slot = match provider {
            Provider::Cpu => &mut self.cpu,
            Provider::Vulkan => &mut self.vulkan,
        };
        if slot.is_some() {
            return Err(bad("duplicate layout provider policy"));
        }
        *slot = Some(profile);
        Ok(())
    }
    pub fn profile(&self, provider: Provider) -> Option<LayoutProfile> {
        match provider {
            Provider::Cpu => self.cpu,
            Provider::Vulkan => self.vulkan,
        }
    }
    fn resolve(&self, policy: Policy) -> Result<Preference> {
        let get = |p| {
            self.profile(p)
                .ok_or_else(|| bad("layout provider policy missing"))
        };
        let profiles = match policy {
            Policy::CpuOnly => vec![get(Provider::Cpu)?],
            Policy::StrictVulkan => vec![get(Provider::Vulkan)?],
            Policy::VulkanWithExplicitCpu => vec![get(Provider::Cpu)?, get(Provider::Vulkan)?],
        };
        let common = [Layout::Nchw, Layout::Nhwc]
            .into_iter()
            .filter(|l| profiles.iter().all(|p| p.accepts(*l)))
            .collect::<Vec<_>>();
        if common.is_empty() {
            return Err(bad("provider layout policies have no shared layout"));
        }
        let required: Vec<_> = profiles
            .iter()
            .filter_map(|p| {
                if let Preference::Require(l) = p.preference {
                    Some(l)
                } else {
                    None
                }
            })
            .collect();
        if let Some(&l) = required.first() {
            if !common.contains(&l) || required.iter().any(|x| *x != l) {
                return Err(bad("conflicting required provider layouts"));
            }
            return Ok(Preference::Require(l));
        }
        if common.len() == 1 {
            return Ok(Preference::Require(common[0]));
        }
        let preferred: Vec<_> = profiles
            .iter()
            .filter_map(|p| {
                if let Preference::Prefer(l) = p.preference {
                    Some(l)
                } else {
                    None
                }
            })
            .collect();
        if let Some(&l) = preferred.first() {
            if common.contains(&l) && preferred.iter().all(|x| *x == l) {
                return Ok(Preference::Prefer(l));
            }
        }
        Ok(Preference::Accept)
    }
    pub fn compile(
        &self,
        session: &Session,
        g: &tg::Graph,
        policy: Policy,
        feeds: &Feeds,
        limits: &tg::Limits,
        mut budget: Negotiation,
    ) -> Result<NegotiatedPlan> {
        budget.preference = self.resolve(policy)?;
        negotiate(session, g, policy, feeds, limits, budget)
    }
}
