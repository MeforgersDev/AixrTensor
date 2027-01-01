//! Explicit heterogeneous external native / CPU / Vulkan typed regions.
//! Selection is a compile-time ordered capability negotiation; runtime
//! failure, cancellation or stale ownership never retries another provider.
use crate::{
    bad, ext, external_provider,
    owned_layout::OwnedTensor,
    typed_provider::{Feeds, Policy, ProviderLimits, Session},
    Result,
};
use aixr_native_provider::{DType, Error as NativeError, Lease, Op};
use aixr_typed_graph as tg;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum ProviderKind {
    External,
    Cpu,
    Vulkan,
}
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegionInfo {
    pub provider: ProviderKind,
    pub nodes: Vec<String>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}
#[derive(Debug, Clone, serde::Serialize)]
pub struct Boundary {
    pub value: String,
    pub from: ProviderKind,
    pub to: ProviderKind,
    /// Bytes cloned from the producing region's canonical host result into
    /// the consuming region's host feed. Distinct from native transfer bytes.
    pub host_payload_bytes: usize,
}
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Counters {
    pub input_host_bytes: usize,
    pub output_host_bytes: usize,
    pub native_upload_bytes: u64,
    pub native_download_bytes: u64,
    pub native_validation_bytes: u64,
    pub native_dispatches: u64,
}
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegionTrace {
    pub info: RegionInfo,
    pub counters: Counters,
}
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct MixedTrace {
    pub external_identity: String,
    pub external_generation: u64,
    pub vulkan_identity: Option<crate::owned_layout::DeviceIdentity>,
    pub regions: Vec<RegionTrace>,
    pub boundaries: Vec<Boundary>,
}
pub struct MixedOutput {
    pub outputs: tg::BinaryTensorSet,
    pub trace: MixedTrace,
}
enum Executable {
    External(external_provider::ExternalPlan),
    Builtin(tg::Graph),
}
struct Region {
    info: RegionInfo,
    exec: Executable,
}
pub struct MixedPlan {
    owner: Arc<()>,
    regions: Vec<Region>,
    input_info: BTreeMap<String, tg::ValueInfo>,
    outputs: Vec<String>,
    uses: BTreeMap<String, usize>,
}
impl MixedPlan {
    pub fn regions(&self) -> impl Iterator<Item = &RegionInfo> {
        self.regions.iter().map(|r| &r.info)
    }
}
pub struct MixedSession {
    owner: Arc<()>,
    limits: ProviderLimits,
    external: Lease,
    cpu: Session,
    #[cfg(feature = "vulkan")]
    gpu: Option<(Session, aixr_vulkan::VulkanBackend)>,
}
impl MixedSession {
    pub fn cpu(external: Lease, limits: ProviderLimits) -> Self {
        let cpu = Session::cpu(limits.clone());
        Self {
            owner: Arc::new(()),
            limits,
            external,
            cpu,
            #[cfg(feature = "vulkan")]
            gpu: None,
        }
    }
    #[cfg(feature = "vulkan")]
    pub fn with_vulkan(
        external: Lease,
        limits: ProviderLimits,
        gpu: aixr_vulkan::VulkanBackend,
    ) -> Self {
        let cpu = Session::cpu(limits.clone());
        let session = Session::with_vulkan(limits.clone(), gpu.clone());
        Self {
            owner: Arc::new(()),
            limits,
            external,
            cpu,
            gpu: Some((session, gpu)),
        }
    }
    fn external_candidate(&self, n: &tg::Node, v: &tg::ValidatedGraph) -> Result<bool> {
        let op = match n.op {
            tg::Op::FloatBinary {
                op: tg::Binary::Add,
            }
            | tg::Op::IntegerBinary {
                op: tg::IntegerBinary::Add,
                overflow: tg::Overflow::Checked,
            } => Op::Add,
            tg::Op::FloatBinary {
                op: tg::Binary::Mul,
            }
            | tg::Op::IntegerBinary {
                op: tg::IntegerBinary::Mul,
                overflow: tg::Overflow::Checked,
            } => Op::Mul,
            tg::Op::FloatUnary {
                op: tg::FloatUnary::Relu,
            } => Op::Relu,
            tg::Op::FloatMatmul => Op::Matmul,
            _ => return Ok(false),
        };
        let dtype = |d| match d {
            tg::DType::F32 => Some(DType::F32),
            tg::DType::I32 => Some(DType::I32),
            _ => None,
        };
        let a = &v.values()[&n.inputs[0]];
        let Some(ad) = dtype(a.dtype) else {
            return Ok(false);
        };
        let b = if let Some(id) = n.inputs.get(1) {
            let b = &v.values()[id];
            let Some(bd) = dtype(b.dtype) else {
                return Ok(false);
            };
            if bd != ad
                || op != Op::Matmul && b.shape != a.shape
                || op == Op::Matmul && (a.shape.len() != 2 || b.shape.len() != 2)
            {
                return Ok(false);
            }
            Some((bd, b.shape.as_slice()))
        } else {
            None
        };
        match self.external.query_shape(op, ad, &a.shape, b) {
            Ok(shape) if shape == v.values()[&n.id].shape => Ok(true),
            Ok(_) => Err(bad("native provider query returned mismatched contract")),
            Err(NativeError::Unsupported | NativeError::Invalid(_)) => Ok(false),
            Err(e) => Err(ext(e)),
        }
    }
    fn candidate(&self, p: ProviderKind, n: &tg::Node, v: &tg::ValidatedGraph) -> Result<bool> {
        match p {
            ProviderKind::External => self.external_candidate(n, v),
            ProviderKind::Cpu => Ok(true),
            ProviderKind::Vulkan => {
                #[cfg(feature = "vulkan")]
                {
                    let Some((_, gpu)) = &self.gpu else {
                        return Err(bad("Vulkan provider not registered"));
                    };
                    let singleton =
                        region_graph(std::slice::from_ref(n), v, std::slice::from_ref(&n.id))?;
                    let checked = tg::validate(&singleton, &self.limits.graph).map_err(ext)?;
                    Ok(
                        tg::validate_vulkan(&checked, gpu, self.limits.max_resident_per_region)
                            .is_ok(),
                    )
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    Err(bad("Vulkan provider not built"))
                }
            }
        }
    }
    pub fn compile(&self, g: &tg::Graph, priority: &[ProviderKind]) -> Result<MixedPlan> {
        let v = tg::validate(g, &self.limits.graph).map_err(ext)?;
        if priority.is_empty()
            || priority.len() > 3
            || priority.iter().collect::<BTreeSet<_>>().len() != priority.len()
        {
            return Err(bad("duplicate or empty native provider priority"));
        }
        if priority.contains(&ProviderKind::External) && !self.external.is_active() {
            return Err(bad("external provider released"));
        }
        if priority.contains(&ProviderKind::Vulkan) {
            #[cfg(feature = "vulkan")]
            if self.gpu.is_none() {
                return Err(bad("Vulkan provider not registered"));
            }
            #[cfg(not(feature = "vulkan"))]
            return Err(bad("Vulkan provider not built"));
        }
        if g.inputs.iter().any(|i| i.constant.is_some()) {
            return Err(bad("mixed native graph constant feeds unsupported"));
        }
        let mut input_info = BTreeMap::new();
        for i in &g.inputs {
            input_info.insert(i.id.clone(), v.values()[&i.id].clone());
        }
        let mut drafts: Vec<(ProviderKind, Vec<tg::Node>)> = Vec::new();
        for &idx in v.order() {
            let node = &g.nodes[idx];
            let mut chosen = None;
            for &provider in priority {
                if self.candidate(provider, node, &v)? {
                    chosen = Some(provider);
                    break;
                }
            }
            let p = chosen.ok_or_else(|| bad(format!("no admitted provider for {}", node.id)))?;
            match drafts.last_mut() {
                Some((kind, nodes))
                    if *kind == p && nodes.len() < self.limits.max_nodes_per_region =>
                {
                    nodes.push(node.clone())
                }
                _ => drafts.push((p, vec![node.clone()])),
            }
        }
        if drafts.len() > self.limits.max_regions
            || (!drafts.is_empty() && self.limits.max_nodes_per_region == 0)
        {
            return Err(bad("mixed region limit"));
        }
        let mut owner = BTreeMap::new();
        for (r, (_, nodes)) in drafts.iter().enumerate() {
            for n in nodes {
                owner.insert(n.id.clone(), r);
            }
        }
        let mut needed = BTreeSet::new();
        for out in &g.outputs {
            needed.insert(out.clone());
        }
        for (r, (_, nodes)) in drafts.iter().enumerate() {
            for n in nodes {
                for id in &n.inputs {
                    if owner.get(id).is_some_and(|x| *x != r) {
                        needed.insert(id.clone());
                    }
                }
            }
        }
        let mut regions = Vec::new();
        let mut uses = BTreeMap::new();
        for (provider, nodes) in drafts {
            let mut outputs: Vec<String> = nodes
                .iter()
                .filter(|n| needed.contains(&n.id))
                .map(|n| n.id.clone())
                .collect();
            // Even a dead checked region executes: publish one local result
            // only to discard it after validation. No source op is skipped.
            if outputs.is_empty() {
                outputs.push(nodes.last().expect("nonempty region").id.clone());
            }
            let graph = region_graph(&nodes, &v, &outputs)?;
            let checked = tg::validate(&graph, &self.limits.graph).map_err(ext)?;
            let exec = match provider {
                ProviderKind::External => Executable::External(external_provider::compile(
                    self.external.clone(),
                    &graph,
                    &self.limits.graph,
                )?),
                ProviderKind::Cpu => Executable::Builtin(graph.clone()),
                ProviderKind::Vulkan => {
                    #[cfg(feature = "vulkan")]
                    {
                        let (_, gpu) = self
                            .gpu
                            .as_ref()
                            .ok_or_else(|| bad("Vulkan provider not registered"))?;
                        tg::validate_vulkan(&checked, gpu, self.limits.max_resident_per_region)
                            .map_err(ext)?;
                        Executable::Builtin(graph.clone())
                    }
                    #[cfg(not(feature = "vulkan"))]
                    {
                        return Err(bad("Vulkan provider not built"));
                    }
                }
            };
            #[cfg(not(feature = "vulkan"))]
            let _ = checked;
            let inputs: Vec<_> = graph.inputs.iter().map(|i| i.id.clone()).collect();
            for i in &inputs {
                *uses.entry(i.clone()).or_insert(0usize) += 1;
            }
            regions.push(Region {
                info: RegionInfo {
                    provider,
                    nodes: nodes.iter().map(|n| n.id.clone()).collect(),
                    inputs,
                    outputs,
                },
                exec,
            });
        }
        for id in &g.outputs {
            *uses.entry(id.clone()).or_insert(0usize) += 1;
        }
        Ok(MixedPlan {
            owner: self.owner.clone(),
            regions,
            input_info,
            outputs: g.outputs.clone(),
            uses,
        })
    }
    pub fn execute(
        &self,
        plan: &MixedPlan,
        feeds: &tg::BinaryTensorSet,
        cancel: &AtomicBool,
    ) -> Result<MixedOutput> {
        if !Arc::ptr_eq(&self.owner, &plan.owner) {
            return Err(bad("foreign mixed native plan"));
        }
        if feeds.len() != plan.input_info.len() {
            return Err(bad("mixed input count"));
        }
        if cancel.load(Ordering::Acquire) {
            return Err(bad("mixed cancelled"));
        }
        // All input payload validation precedes every native region.
        for (id, info) in &plan.input_info {
            let v = feeds.get(id).ok_or_else(|| bad("mixed input missing"))?;
            if v.shape != info.shape || v.dtype != info.dtype || v.bytes.len() != info.logical_bytes
            {
                return Err(bad("mixed input contract"));
            }
            if v.dtype == tg::DType::Bool && v.bytes.iter().any(|b| *b > 1) {
                return Err(bad("mixed noncanonical bool"));
            }
        }
        if plan
            .regions
            .iter()
            .any(|r| r.info.provider == ProviderKind::External)
            && !self.external.is_active()
        {
            return Err(bad("mixed provider released before execution"));
        }
        let mut values = feeds.clone();
        let mut owners = BTreeMap::new();
        let mut uses = plan.uses.clone();
        let mut trace = MixedTrace {
            external_identity: self.external.capabilities().identity.clone(),
            external_generation: self.external.generation(),
            ..MixedTrace::default()
        };
        #[cfg(feature = "vulkan")]
        if let Some((_, gpu)) = &self.gpu {
            trace.vulkan_identity = Some(crate::owned_layout::DeviceIdentity::vulkan(gpu));
        }
        for r in &plan.regions {
            if cancel.load(Ordering::Acquire) {
                return Err(bad("mixed cancelled"));
            }
            let mut input = BTreeMap::new();
            let mut counters = Counters::default();
            for id in &r.info.inputs {
                let v = values
                    .get(id)
                    .ok_or_else(|| bad("mixed region value missing"))?;
                counters.input_host_bytes = counters
                    .input_host_bytes
                    .checked_add(v.bytes.len())
                    .ok_or_else(|| bad("mixed input byte overflow"))?;
                if let Some(&from) = owners.get(id) {
                    if from != r.info.provider {
                        trace.boundaries.push(Boundary {
                            value: id.clone(),
                            from,
                            to: r.info.provider,
                            host_payload_bytes: v.bytes.len(),
                        });
                    }
                }
                // Exactly one host binary feed clone per region input.
                input.insert(id.clone(), v.clone());
            }
            let out = match &r.exec {
                Executable::External(p) => p.execute(&input, cancel)?,
                Executable::Builtin(g) => {
                    let mut native_feeds = Feeds::new();
                    for (id, v) in input {
                        native_feeds.insert(id, OwnedTensor::host_binary(v, &self.limits.layout)?);
                    }
                    let (session, policy) = match r.info.provider {
                        ProviderKind::Cpu => (&self.cpu, Policy::CpuOnly),
                        ProviderKind::Vulkan => {
                            #[cfg(feature = "vulkan")]
                            {
                                (
                                    &self
                                        .gpu
                                        .as_ref()
                                        .ok_or_else(|| bad("Vulkan not registered"))?
                                        .0,
                                    Policy::StrictVulkan,
                                )
                            }
                            #[cfg(not(feature = "vulkan"))]
                            {
                                return Err(bad("Vulkan provider not built"));
                            }
                        }
                        ProviderKind::External => return Err(bad("invalid mixed runnable region")),
                    };
                    let compiled = session.compile(g, policy, &native_feeds)?;
                    // The source token may change during actual builtin execution;
                    // bridge cancellation through a bounded scoped watcher.
                    let token = tg::CancellationToken::new();
                    let done = AtomicBool::new(false);
                    struct Done<'a>(&'a AtomicBool);
                    impl Drop for Done<'_> {
                        fn drop(&mut self) {
                            self.0.store(true, Ordering::Release);
                        }
                    }
                    let result = std::thread::scope(|s| {
                        let _completion = Done(&done);
                        let watcher = s.spawn(|| {
                            while !done.load(Ordering::Acquire) {
                                if cancel.load(Ordering::Acquire) {
                                    token.cancel();
                                    break;
                                }
                                std::thread::park_timeout(std::time::Duration::from_millis(1));
                            }
                        });
                        let result = session.execute(&compiled, &native_feeds, &token);
                        done.store(true, Ordering::Release);
                        watcher.thread().unpark();
                        let _ = watcher.join();
                        result
                    })
                    .map_err(ext)?;
                    for t in &result.trace.transfers {
                        counters.native_upload_bytes = counters
                            .native_upload_bytes
                            .checked_add(t.actual_upload_bytes)
                            .ok_or_else(|| bad("mixed upload count"))?;
                        counters.native_download_bytes = counters
                            .native_download_bytes
                            .checked_add(t.actual_download_bytes)
                            .ok_or_else(|| bad("mixed download count"))?;
                        counters.native_validation_bytes = counters
                            .native_validation_bytes
                            .checked_add(t.actual_validation_bytes)
                            .ok_or_else(|| bad("mixed validation count"))?;
                    }
                    for t in &result.trace.regions {
                        counters.native_dispatches = counters
                            .native_dispatches
                            .checked_add(t.native_dispatches)
                            .ok_or_else(|| bad("mixed dispatch count"))?;
                        // Region validation readbacks are not necessarily boundary
                        // transfers. Record them separately and include actual
                        // bytes in total downloaded.
                        counters.native_validation_bytes = counters
                            .native_validation_bytes
                            .checked_add(t.validation_download_bytes)
                            .ok_or_else(|| bad("mixed validation count"))?;
                        counters.native_download_bytes = counters
                            .native_download_bytes
                            .checked_add(t.validation_download_bytes)
                            .ok_or_else(|| bad("mixed download count"))?;
                    }
                    result.outputs
                }
            };
            if cancel.load(Ordering::Acquire) {
                return Err(bad("mixed cancelled"));
            }
            for id in &r.info.inputs {
                let n = uses
                    .get_mut(id)
                    .ok_or_else(|| bad("mixed use count missing"))?;
                *n = n.checked_sub(1).ok_or_else(|| bad("mixed use underflow"))?;
                if *n == 0 {
                    values.remove(id);
                    owners.remove(id);
                }
            }
            for (id, v) in out {
                counters.output_host_bytes = counters
                    .output_host_bytes
                    .checked_add(v.bytes.len())
                    .ok_or_else(|| bad("mixed output byte overflow"))?;
                if uses.get(&id).copied().unwrap_or(0) != 0 {
                    owners.insert(id.clone(), r.info.provider);
                    values.insert(id, v);
                }
            }
            trace.regions.push(RegionTrace {
                info: r.info.clone(),
                counters,
            });
        }
        if cancel.load(Ordering::Acquire) {
            return Err(bad("mixed cancelled"));
        }
        let mut outputs = BTreeMap::new();
        for id in &plan.outputs {
            outputs.insert(
                id.clone(),
                values
                    .remove(id)
                    .ok_or_else(|| bad("mixed output missing"))?,
            );
        }
        Ok(MixedOutput { outputs, trace })
    }
}
fn region_graph(nodes: &[tg::Node], v: &tg::ValidatedGraph, outs: &[String]) -> Result<tg::Graph> {
    let internal: BTreeSet<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
    let mut dependencies = BTreeSet::new();
    for n in nodes {
        for i in &n.inputs {
            if !internal.contains(i.as_str()) {
                dependencies.insert(i.clone());
            }
        }
    }
    let mut inputs = Vec::new();
    for id in dependencies {
        let info = v
            .values()
            .get(&id)
            .ok_or_else(|| bad("mixed region unresolved input"))?;
        inputs.push(tg::Input {
            id,
            shape: info.shape.clone(),
            dtype: info.dtype,
            constant: None,
        });
    }
    Ok(tg::Graph {
        version: 1,
        inputs,
        nodes: nodes.to_vec(),
        outputs: outs.to_vec(),
    })
}
