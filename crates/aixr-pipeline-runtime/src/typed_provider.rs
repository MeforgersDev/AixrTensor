//! Native typed provider regions. Compile against the actual registered
//! device; materialization and transfers are explicit, no fallback after
//! admission. Immutable plan cache keys include graph, input layout, precision
//! and backend capability identity. Only actual execution produces counters.
use crate::owned_layout::{Descriptor, DeviceIdentity, LayoutLimits, OwnedTensor, Scalar};
use crate::{bad, ext, Result};
use aixr_typed_graph as tg;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
};

pub type Feeds = BTreeMap<String, OwnedTensor>;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    CpuOnly,
    StrictVulkan,
    /// Static unsupported-placement permission only. Runtime native errors,
    /// allocation failure and cancellation never cause an execution retry.
    VulkanWithExplicitCpu,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    Cpu,
    Vulkan,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    ImmutableAlias,
    Materialize,
    PureArithmetic,
    CheckedArithmetic,
    CheckedIndex,
}
fn effect(op: &tg::Op) -> Effect {
    use tg::Op::*;
    match op {
        Reshape { .. } => Effect::ImmutableAlias,
        Permute { .. }
        | Broadcast { .. }
        | Slice { .. }
        | Concat { .. }
        | Stack { .. }
        | Select
        | Triangular { .. }
        | OneHot { .. } => Effect::Materialize,
        Gather { .. }
        | GatherAxis { .. }
        | GatherNd { .. }
        | IndexSelect { .. }
        | IntegerScatterAdd { .. }
        | FloatScatterAdd { .. }
        | ScatterSet { .. }
        | IntegerScatterNdAdd { .. }
        | FloatScatterNdAdd { .. }
        | ScatterNdSet { .. } => Effect::CheckedIndex,
        IntegerRange { .. }
        | FloatRange { .. }
        | CumulativeSum { .. }
        | IntegerBinary { .. }
        | IntegerUnary { .. }
        | IntegerReduce { .. }
        | IntegerReduceAxes { .. }
        | IntegerMatmul { .. }
        | Cast { .. }
        | FloatAssertFinite
        | FloatPowI { .. }
        | FloatUnaryChain { .. }
        | QuantizeLinearU8 { .. }
        | DequantizeLinearU8 { .. } => Effect::CheckedArithmetic,
        FloatBinary { .. }
        | FloatUnary { .. }
        | FloatReduce { .. }
        | FloatReduceAxes { .. }
        | FloatMatmul => Effect::CheckedArithmetic,
        Compare { .. } | Logical { .. } | Not | BoolReduce { .. } | BoolReduceAxes { .. } => {
            Effect::PureArithmetic
        }
    }
}
#[derive(Debug, Clone)]
pub struct ProviderLimits {
    pub graph: tg::Limits,
    pub layout: LayoutLimits,
    pub max_regions: usize,
    pub max_nodes_per_region: usize,
    pub max_resident_per_region: u64,
    pub max_key_bytes: usize,
    pub max_cache_bytes: usize,
    pub max_cache_entries: usize,
}
impl Default for ProviderLimits {
    fn default() -> Self {
        Self {
            graph: tg::Limits::default(),
            layout: LayoutLimits::default(),
            max_regions: 256,
            max_nodes_per_region: 128,
            max_resident_per_region: 512 * 1024 * 1024,
            max_key_bytes: 64 * 1024 * 1024,
            max_cache_bytes: 128 * 1024 * 1024,
            max_cache_entries: 16,
        }
    }
}
#[derive(Debug, Clone, Serialize)]
pub struct Capability {
    pub node: String,
    pub selected: Provider,
    pub cpu_supported: bool,
    pub vulkan_supported: Option<bool>,
    pub reason: String,
    pub effect: Effect,
    pub output_dtype: Scalar,
    pub output_shape: Vec<usize>,
}
#[derive(Debug)]
struct Region {
    provider: Provider,
    graph: tg::Graph,
    validated: tg::ValidatedGraph,
    admitted_device_bytes: Option<u64>,
}
#[derive(Debug, Clone, Serialize)]
pub struct RegionInfo {
    pub provider: Provider,
    pub nodes: Vec<String>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub admitted_device_bytes: Option<u64>,
}
#[derive(Debug)]
pub struct CompiledPlan {
    policy: Policy,
    source: tg::Graph,
    external: BTreeMap<String, Descriptor>,
    identity: Vec<u8>,
    limits_key: Vec<u8>,
    regions: Vec<Region>,
    placements: Vec<Capability>,
    charge: usize,
}
struct RegionDraft {
    regions: Vec<Region>,
    charge: usize,
}
struct Specialization {
    external: BTreeMap<String, Descriptor>,
    identity: Vec<u8>,
    limits_key: Vec<u8>,
    key_size: usize,
}
impl CompiledPlan {
    pub fn capabilities(&self) -> &[Capability] {
        &self.placements
    }
    pub fn regions(&self) -> Vec<RegionInfo> {
        self.regions
            .iter()
            .map(|r| RegionInfo {
                provider: r.provider,
                nodes: r.graph.nodes.iter().map(|n| n.id.clone()).collect(),
                inputs: r.graph.inputs.iter().map(|n| n.id.clone()).collect(),
                outputs: r.graph.outputs.clone(),
                admitted_device_bytes: r.admitted_device_bytes,
            })
            .collect()
    }
    pub fn source_graph(&self) -> &tg::Graph {
        &self.source
    }
    pub fn policy(&self) -> Policy {
        self.policy
    }
    pub fn logical_cache_charge(&self) -> usize {
        self.charge
    }
}
#[derive(Default, Debug, Clone, Copy, Serialize)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub compilations: u64,
    pub evictions: u64,
    pub entries: usize,
    pub charged_bytes: usize,
}
struct Slot {
    plan: Arc<CompiledPlan>,
    tick: u64,
}
#[derive(Default)]
struct Cache {
    slots: BTreeMap<Vec<u8>, Slot>,
    tick: u64,
    stats: CacheStats,
}
pub struct Session {
    limits: ProviderLimits,
    cache: Mutex<Cache>,
    #[cfg(feature = "vulkan")]
    gpu: Option<aixr_vulkan::VulkanBackend>,
}
/// Count only these actual boundaries; pure same-resident bindings are aliases,
/// not reported as transfers. Counters report actual backend stats deltas, not
/// theoretical wire size. They are exclusive-session observations.
#[derive(Debug, Clone, Serialize)]
pub struct Transfer {
    pub value: String,
    pub source: Provider,
    pub destination: Provider,
    pub logical_bytes: usize,
    pub actual_upload_bytes: u64,
    pub actual_download_bytes: u64,
    pub actual_validation_bytes: u64,
    pub materialized: bool,
}
#[derive(Debug, Clone, Serialize)]
pub struct RegionRun {
    pub region: usize,
    pub provider: Provider,
    pub executed_nodes: usize,
    pub native_dispatches: u64,
    pub validation_download_bytes: u64,
}
#[derive(Debug, Default, Clone, Serialize)]
pub struct RunTrace {
    pub regions: Vec<RegionRun>,
    pub transfers: Vec<Transfer>,
    pub failed_region: Option<Box<FailedRegion>>,
}
#[derive(Debug, Clone, Serialize)]
pub struct FailedRegion {
    pub region: usize,
    pub provider: Provider,
    pub native_dispatches: u64,
    pub actual_upload_bytes: u64,
    pub actual_download_bytes: u64,
    pub validation_download_bytes: u64,
    pub error: String,
}
#[derive(Debug)]
pub struct RunOutput {
    pub outputs: tg::BinaryTensorSet,
    pub trace: RunTrace,
}
#[derive(Debug)]
pub struct RunFailure {
    pub region: Option<usize>,
    pub message: String,
    pub trace: RunTrace,
}
impl std::fmt::Display for RunFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "provider region {:?}: {}", self.region, self.message)
    }
}
impl std::error::Error for RunFailure {}
/// Small capped writer: do not create an unbounded temporary serialized graph
/// key and only then discover that it violated the key budget.
struct Capped {
    data: Vec<u8>,
    cap: usize,
}
impl std::io::Write for Capped {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if b.len() > self.cap.saturating_sub(self.data.len()) {
            return Err(std::io::Error::other("provider serialization cap"));
        }
        self.data
            .try_reserve(b.len())
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        self.data.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
fn capped(v: &impl Serialize, cap: usize) -> Result<Vec<u8>> {
    let mut w = Capped { data: vec![], cap };
    serde_json::to_writer(&mut w, v).map_err(ext)?;
    Ok(w.data)
}
fn cpu_dtype(v: &tg::ValueInfo, id: &str) -> tg::Input {
    tg::Input {
        id: id.into(),
        shape: v.shape.clone(),
        dtype: v.dtype,
        constant: None,
    }
}
fn check_cancel(token: &tg::CancellationToken) -> Result<()> {
    if token.is_cancelled() {
        Err(bad("provider run cancelled"))
    } else {
        Ok(())
    }
}
fn provider_of(d: &Descriptor) -> Provider {
    match d.device {
        DeviceIdentity::Cpu => Provider::Cpu,
        DeviceIdentity::Vulkan { .. } => Provider::Vulkan,
    }
}
impl Session {
    pub fn cpu(limits: ProviderLimits) -> Self {
        Self {
            limits,
            cache: Mutex::new(Cache::default()),
            #[cfg(feature = "vulkan")]
            gpu: None,
        }
    }
    #[cfg(feature = "vulkan")]
    pub fn with_vulkan(limits: ProviderLimits, gpu: aixr_vulkan::VulkanBackend) -> Self {
        Self {
            limits,
            cache: Mutex::new(Cache::default()),
            gpu: Some(gpu),
        }
    }
    fn identity(&self) -> Result<Vec<u8>> {
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            let i = gpu.info();
            return capped(
                &(
                    DeviceIdentity::vulkan(gpu),
                    i.vendor_id,
                    i.device_id,
                    i.api_version,
                    i.shader_int64,
                    i.shader_float64,
                    i.max_storage_buffer_range,
                    i.max_per_stage_descriptor_storage_buffers,
                    i.max_descriptor_set_storage_buffers,
                    i.max_compute_work_group_count,
                    i.max_compute_work_group_size,
                    i.max_compute_work_group_invocations,
                    i.max_compute_shared_memory_size,
                    i.max_memory_allocation_count,
                    i.compute_queue_family,
                ),
                self.limits.max_key_bytes,
            );
        }
        capped(&DeviceIdentity::Cpu, self.limits.max_key_bytes)
    }
    fn limits_key(&self) -> Result<Vec<u8>> {
        let l = &self.limits.graph;
        capped(
            &(
                (
                    l.max_inputs,
                    l.max_nodes,
                    l.max_outputs,
                    l.max_edges,
                    l.max_rank,
                    l.max_elements,
                    l.max_logical_bytes,
                    l.max_scalar_work,
                    l.max_id_bytes,
                    l.max_file_bytes,
                ),
                &self.limits.layout,
                self.limits.max_regions,
                self.limits.max_nodes_per_region,
                self.limits.max_resident_per_region,
                self.limits.max_key_bytes,
                self.limits.max_cache_bytes,
                self.limits.max_cache_entries,
            ),
            self.limits.max_key_bytes,
        )
    }
    fn verify_feeds(&self, g: &tg::Graph, feeds: &Feeds) -> Result<BTreeMap<String, Descriptor>> {
        if feeds.len() != g.inputs.iter().filter(|i| i.constant.is_none()).count() {
            return Err(bad("provider external count"));
        }
        let mut result = BTreeMap::new();
        for i in &g.inputs {
            if i.constant.is_some() {
                if feeds.contains_key(&i.id) {
                    return Err(bad("provider constant override"));
                }
                continue;
            }
            let v = feeds
                .get(&i.id)
                .ok_or_else(|| bad(format!("missing provider feed {}", i.id)))?;
            let d = v.descriptor();
            if d.layout.shape != i.shape || d.dtype.graph_dtype()? != i.dtype {
                return Err(bad(format!("provider feed {} metadata mismatch", i.id)));
            }
            crate::owned_layout::CheckedLayout::new(
                d.layout.clone(),
                d.dtype,
                d.storage_elements,
                &self.limits.layout,
            )?;
            if provider_of(d) == Provider::Vulkan {
                #[cfg(feature = "vulkan")]
                {
                    let gpu = self
                        .gpu
                        .as_ref()
                        .ok_or_else(|| bad("native feed requires registered Vulkan"))?;
                    if d.device != DeviceIdentity::vulkan(gpu) {
                        return Err(bad("provider feed belongs to foreign native session"));
                    }
                }
                #[cfg(not(feature = "vulkan"))]
                return Err(bad("native feed unavailable in CPU-only build"));
            }
            result.insert(i.id.clone(), d.clone());
        }
        Ok(result)
    }
    fn gpu_preflight(&self, v: &tg::ValidatedGraph) -> Result<u64> {
        #[cfg(feature = "vulkan")]
        {
            let gpu = self
                .gpu
                .as_ref()
                .ok_or_else(|| bad("Vulkan provider not registered"))?;
            gpu.check_health().map_err(ext)?;
            tg::validate_vulkan(v, gpu, self.limits.max_resident_per_region).map_err(ext)
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = v;
            Err(bad("Vulkan feature unavailable"))
        }
    }
    fn require_gpu(&self) -> Result<()> {
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = &self.gpu {
            return gpu.check_health().map_err(ext);
        }
        Err(bad("requested Vulkan provider unavailable"))
    }
    fn node_capability(
        &self,
        g: &tg::Graph,
        v: &tg::ValidatedGraph,
        index: usize,
        policy: Policy,
    ) -> Result<Capability> {
        let n = &g.nodes[index];
        let m = &v.values()[&n.id];
        let mut c = Capability {
            node: n.id.clone(),
            selected: Provider::Cpu,
            cpu_supported: true,
            vulkan_supported: None,
            reason: "explicit CPU policy".into(),
            effect: effect(&n.op),
            output_dtype: m.dtype.into(),
            output_shape: m.shape.clone(),
        };
        if policy != Policy::CpuOnly {
            self.require_gpu()?;
            let single = tg::Graph {
                version: 1,
                inputs: n
                    .inputs
                    .iter()
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .map(|id| cpu_dtype(&v.values()[id], id))
                    .collect(),
                nodes: vec![n.clone()],
                outputs: vec![n.id.clone()],
            };
            let valid = tg::validate(&single, &self.limits.graph).map_err(ext)?;
            match self.gpu_preflight(&valid) {
                Ok(_) => {
                    c.selected = Provider::Vulkan;
                    c.vulkan_supported = Some(true);
                    c.reason = "exact registered native capability preflight".into();
                }
                Err(e) => {
                    // A lost/unhealthy context must never be interpreted as
                    // a static permission to execute on CPU.
                    self.require_gpu()?;
                    if policy == Policy::StrictVulkan {
                        return Err(bad(format!("strict native node {} rejected: {e}", n.id)));
                    }
                    c.vulkan_supported = Some(false);
                    c.reason = format!("explicit static CPU permission: {e}");
                }
            }
        }
        Ok(c)
    }
    fn region(
        &self,
        g: &tg::Graph,
        v: &tg::ValidatedGraph,
        indices: &[usize],
        provider: Provider,
    ) -> Result<Region> {
        let inside = indices
            .iter()
            .map(|i| g.nodes[*i].id.as_str())
            .collect::<BTreeSet<_>>();
        let inputs = indices
            .iter()
            .flat_map(|i| g.nodes[*i].inputs.iter())
            .filter(|id| !inside.contains(id.as_str()))
            .collect::<BTreeSet<_>>();
        let original = g
            .inputs
            .iter()
            .map(|i| (i.id.as_str(), i))
            .collect::<BTreeMap<_, _>>();
        let inputs = inputs
            .into_iter()
            .map(|id| {
                if let Some(i) = original.get(id.as_str()) {
                    (*i).clone()
                } else {
                    cpu_dtype(&v.values()[id], id)
                }
            })
            .collect();
        let mut output = BTreeSet::new();
        // Preserve all graph-visible or cross-region values. A dead checked
        // node is executed, never removed merely because its output is unused.
        for n in &g.nodes {
            if !inside.contains(n.id.as_str()) {
                for id in &n.inputs {
                    if inside.contains(id.as_str()) {
                        output.insert(id.clone());
                    }
                }
            }
        }
        for id in &g.outputs {
            if inside.contains(id.as_str()) {
                output.insert(id.clone());
            }
        }
        if output.is_empty() {
            output.insert(g.nodes[*indices.last().unwrap()].id.clone());
        }
        let graph = tg::Graph {
            version: 1,
            inputs,
            nodes: indices.iter().map(|i| g.nodes[*i].clone()).collect(),
            outputs: output.into_iter().collect(),
        };
        let validated = tg::validate(&graph, &self.limits.graph).map_err(ext)?;
        let admitted_device_bytes = if provider == Provider::Vulkan {
            Some(self.gpu_preflight(&validated)?)
        } else {
            None
        };
        Ok(Region {
            provider,
            graph,
            validated,
            admitted_device_bytes,
        })
    }
    fn compile_uncached(
        &self,
        g: &tg::Graph,
        v: &tg::ValidatedGraph,
        policy: Policy,
        specialization: Specialization,
    ) -> Result<CompiledPlan> {
        let Specialization {
            external,
            identity,
            limits_key,
            key_size,
        } = specialization;
        let charge = key_size
            .checked_mul(2)
            .ok_or_else(|| bad("provider cache charge overflow"))?;
        if charge > self.limits.max_cache_bytes {
            return Err(bad("provider plan base cache budget"));
        }
        let mut draft = RegionDraft {
            regions: vec![],
            charge,
        };
        let mut placements = vec![];
        let mut grouped = vec![];
        let mut current = None;
        if self.limits.max_regions == 0 || self.limits.max_nodes_per_region == 0 {
            return Err(bad("provider region capacity zero"));
        }
        for &i in v.order() {
            let capability = self.node_capability(g, v, i, policy)?;
            if let Some(provider) = current {
                if provider != capability.selected
                    || grouped.len() == self.limits.max_nodes_per_region
                {
                    self.finish_group(g, v, &grouped, provider, &mut draft)?;
                    grouped.clear();
                }
            }
            grouped.push(i);
            current = Some(capability.selected);
            placements.push(capability);
        }
        if let Some(p) = current {
            self.finish_group(g, v, &grouped, p, &mut draft)?;
        }
        Ok(CompiledPlan {
            policy,
            source: g.clone(),
            external,
            identity,
            limits_key,
            regions: draft.regions,
            placements,
            charge: draft.charge,
        })
    }
    fn finish_group(
        &self,
        g: &tg::Graph,
        v: &tg::ValidatedGraph,
        ids: &[usize],
        provider: Provider,
        draft: &mut RegionDraft,
    ) -> Result<()> {
        if draft.regions.len() >= self.limits.max_regions {
            return Err(bad("provider region count cap"));
        }
        match self.region(g, v, ids, provider) {
            Ok(r) => {
                // Check cumulative serialized charge before retaining each
                // region, especially repeated constant payloads.
                let size = capped(&r.graph, self.limits.max_key_bytes)?.len();
                draft.charge = draft
                    .charge
                    .checked_add(
                        size.checked_mul(3)
                            .ok_or_else(|| bad("provider region cache charge overflow"))?,
                    )
                    .ok_or_else(|| bad("provider cache charge overflow"))?;
                if draft.charge > self.limits.max_cache_bytes {
                    return Err(bad("provider cumulative region cache budget"));
                }
                draft.regions.push(r);
                Ok(())
            }
            Err(e) if ids.len() > 1 => {
                if provider == Provider::Vulkan {
                    self.require_gpu()?;
                }
                // Split admission-limited regions; never change provider.
                let _ = e;
                let half = ids.len() / 2;
                self.finish_group(g, v, &ids[..half], provider, draft)?;
                self.finish_group(g, v, &ids[half..], provider, draft)
            }
            Err(e) => Err(e),
        }
    }
    pub fn compile(
        &self,
        g: &tg::Graph,
        policy: Policy,
        feeds: &Feeds,
    ) -> Result<Arc<CompiledPlan>> {
        // Validate full IR, including dead nodes, before any placement.
        let v = tg::validate(g, &self.limits.graph).map_err(ext)?;
        if policy != Policy::CpuOnly {
            self.require_gpu()?;
        }
        let external = self.verify_feeds(g, feeds)?;
        let identity = self.identity()?;
        let limits_key = self.limits_key()?;
        let key = capped(
            &(g, policy, &external, &identity, &limits_key),
            self.limits.max_key_bytes,
        )?;
        let mut cache = self.cache.lock().map_err(ext)?;
        cache.tick = cache
            .tick
            .checked_add(1)
            .ok_or_else(|| bad("provider cache clock exhausted"))?;
        let tick = cache.tick;
        if let Some(slot) = cache.slots.get_mut(&key) {
            slot.tick = tick;
            let result = slot.plan.clone();
            cache.stats.hits += 1;
            return Ok(result);
        }
        cache.stats.misses += 1;
        let plan = Arc::new(self.compile_uncached(
            g,
            &v,
            policy,
            Specialization {
                external,
                identity,
                limits_key,
                key_size: key.len(),
            },
        )?);
        if self.limits.max_cache_entries == 0 || plan.charge > self.limits.max_cache_bytes {
            return Err(bad("provider plan exceeds cache capacity"));
        }
        // Plan leased by another caller remains pinned. Determine all victims
        // first so a failed insertion cannot partially evict unrelated plans.
        let mut victims = vec![];
        let mut bytes = cache.stats.charged_bytes;
        let mut count = cache.slots.len();
        let mut eligible = cache
            .slots
            .iter()
            .filter(|(_, s)| Arc::strong_count(&s.plan) == 1)
            .collect::<Vec<_>>();
        eligible.sort_by_key(|(_, s)| s.tick);
        for (k, s) in eligible {
            if count < self.limits.max_cache_entries
                && bytes <= self.limits.max_cache_bytes - plan.charge
            {
                break;
            }
            victims.push(k.clone());
            bytes -= s.plan.charge;
            count -= 1;
        }
        if count >= self.limits.max_cache_entries
            || bytes > self.limits.max_cache_bytes - plan.charge
        {
            return Err(bad("provider cache pressure: all candidates pinned"));
        }
        for k in victims {
            cache.slots.remove(&k);
            cache.stats.evictions += 1;
        }
        cache.slots.insert(
            key,
            Slot {
                plan: plan.clone(),
                tick,
            },
        );
        cache.stats.entries = count + 1;
        cache.stats.charged_bytes = bytes + plan.charge;
        cache.stats.compilations += 1;
        Ok(plan)
    }
    pub fn cache_stats(&self) -> Result<CacheStats> {
        Ok(self.cache.lock().map_err(ext)?.stats)
    }
    fn move_value(
        &self,
        id: &str,
        v: &OwnedTensor,
        to: Provider,
        trace: &mut RunTrace,
    ) -> Result<OwnedTensor> {
        let from = provider_of(v.descriptor());
        let l = &self.limits.layout;
        #[cfg(feature = "vulkan")]
        let before = self.gpu.as_ref().map(|g| g.stats());
        let result = match (from, to) {
            (Provider::Cpu, Provider::Cpu) => v.materialize_host(l)?,
            #[cfg(feature = "vulkan")]
            (Provider::Cpu, Provider::Vulkan) => {
                let gpu = self
                    .gpu
                    .as_ref()
                    .ok_or_else(|| bad("missing native transfer context"))?;
                v.materialize_host(l)?
                    .upload_backing(gpu, l)?
                    .materialize_vulkan(gpu, l)?
            }
            #[cfg(feature = "vulkan")]
            (Provider::Vulkan, Provider::Vulkan) => v.materialize_vulkan(
                self.gpu
                    .as_ref()
                    .ok_or_else(|| bad("missing native materialization context"))?,
                l,
            )?,
            #[cfg(feature = "vulkan")]
            (Provider::Vulkan, Provider::Cpu) => v.download(
                self.gpu
                    .as_ref()
                    .ok_or_else(|| bad("missing native download context"))?,
                l,
            )?,
            #[cfg(not(feature = "vulkan"))]
            _ => return Err(bad("native transfers disabled")),
        };
        let t = Transfer {
            value: id.into(),
            source: from,
            destination: to,
            logical_bytes: v.descriptor().logical_bytes,
            actual_upload_bytes: 0,
            actual_download_bytes: 0,
            actual_validation_bytes: 0,
            materialized: !v.shares_storage(&result),
        };
        #[cfg(feature = "vulkan")]
        let mut t = t;
        #[cfg(feature = "vulkan")]
        if let (Some(b), Some(g)) = (before, &self.gpu) {
            let a = g.stats();
            t.actual_upload_bytes = a.tensor_upload_bytes.saturating_sub(b.tensor_upload_bytes);
            t.actual_download_bytes = a.download_bytes.saturating_sub(b.download_bytes);
            t.actual_validation_bytes = a
                .validation_download_bytes
                .saturating_sub(b.validation_download_bytes);
        }
        if from != to || t.materialized {
            trace.transfers.push(t);
        }
        Ok(result)
    }
    fn run_region(
        &self,
        r: &Region,
        index: usize,
        values: &Feeds,
        trace: &mut RunTrace,
        cancel: &tg::CancellationToken,
    ) -> Result<Feeds> {
        check_cancel(cancel)?;
        let moved = r
            .graph
            .inputs
            .iter()
            .filter(|i| i.constant.is_none())
            .map(|i| {
                let v = values
                    .get(&i.id)
                    .ok_or_else(|| bad(format!("provider missing region input {}", i.id)))?;
                Ok((i.id.clone(), self.move_value(&i.id, v, r.provider, trace)?))
            })
            .collect::<Result<Feeds>>()?;
        let report = RegionRun {
            region: index,
            provider: r.provider,
            executed_nodes: r.graph.nodes.len(),
            native_dispatches: 0,
            validation_download_bytes: 0,
        };
        #[cfg(feature = "vulkan")]
        let mut report = report;
        let result = match r.provider {
            Provider::Cpu => {
                let input = moved
                    .iter()
                    .map(|(id, v)| Ok((id.clone(), v.host_literal(&self.limits.layout)?)))
                    .collect::<Result<tg::BinaryTensorSet>>()?;
                tg::execute_binary_validated(&r.validated, &input, &self.limits.graph)
                    .map_err(ext)?
                    .into_iter()
                    .map(|(id, v)| Ok((id, OwnedTensor::host_binary(v, &self.limits.layout)?)))
                    .collect::<Result<Feeds>>()?
            }
            Provider::Vulkan => {
                #[cfg(feature = "vulkan")]
                {
                    let gpu = self
                        .gpu
                        .as_ref()
                        .ok_or_else(|| bad("native region context missing"))?;
                    let before = gpu.stats();
                    let input = moved
                        .iter()
                        .map(|(id, v)| Ok((id.clone(), v.native_dense(gpu)?.clone())))
                        .collect::<Result<tg::resident::ResidentSet>>()?;
                    let outputs = tg::resident::execute_validated_region(
                        &r.validated,
                        &input,
                        gpu,
                        self.limits.max_resident_per_region,
                        cancel,
                    )
                    .map_err(ext)?;
                    let after = gpu.stats();
                    report.native_dispatches = after.dispatches.saturating_sub(before.dispatches);
                    report.validation_download_bytes = after
                        .validation_download_bytes
                        .saturating_sub(before.validation_download_bytes);
                    outputs
                        .into_iter()
                        .map(|(id, v)| {
                            Ok((id, OwnedTensor::dense_vulkan(gpu, v, &self.limits.layout)?))
                        })
                        .collect::<Result<Feeds>>()?
                }
                #[cfg(not(feature = "vulkan"))]
                return Err(bad("native region feature missing"));
            }
        };
        check_cancel(cancel)?;
        trace.regions.push(report);
        Ok(result)
    }
    pub fn execute(
        &self,
        plan: &CompiledPlan,
        feeds: &Feeds,
        cancel: &tg::CancellationToken,
    ) -> std::result::Result<RunOutput, RunFailure> {
        let (owned, trace) = self.execute_owned(plan, feeds, &BTreeMap::new(), cancel)?;
        let outputs = owned
            .into_iter()
            .map(|(id, value)| {
                check_cancel(cancel)?;
                Ok((id, value.host_literal(&self.limits.layout)?))
            })
            .collect::<Result<tg::BinaryTensorSet>>();
        match outputs.and_then(|outputs| {
            check_cancel(cancel)?;
            Ok(outputs)
        }) {
            Ok(outputs) => Ok(RunOutput { outputs, trace }),
            Err(error) => Err(RunFailure {
                region: None,
                message: error.to_string(),
                trace,
            }),
        }
    }
    /// Internal all-or-nothing publication. Unspecified outputs are CPU.
    /// Explicit native placements allow stateful request storage to keep native
    /// immutable buffers between inference steps without implicit downloads.
    fn execute_owned(
        &self,
        plan: &CompiledPlan,
        feeds: &Feeds,
        placements: &BTreeMap<String, Provider>,
        cancel: &tg::CancellationToken,
    ) -> std::result::Result<(Feeds, RunTrace), RunFailure> {
        let mut trace = RunTrace::default();
        let mut current = None;
        let mut run = || -> Result<Feeds> {
            check_cancel(cancel)?;
            if placements
                .keys()
                .any(|id| !plan.source.outputs.contains(id))
            {
                return Err(bad("provider output placement references unknown output"));
            }
            if placements.values().any(|p| *p == Provider::Vulkan) {
                self.require_gpu()?;
            }
            if self.identity()? != plan.identity
                || self.limits_key()? != plan.limits_key
                || self.verify_feeds(&plan.source, feeds)? != plan.external
            {
                return Err(bad(
                    "compiled provider specialization identity or layout changed",
                ));
            }
            if plan.policy != Policy::CpuOnly {
                self.require_gpu()?;
            }
            let mut values = feeds.clone();
            let mut uses = BTreeMap::new();
            for r in &plan.regions {
                for i in &r.graph.inputs {
                    if i.constant.is_none() {
                        *uses.entry(i.id.clone()).or_insert(0usize) += 1;
                    }
                }
            }
            for id in &plan.source.outputs {
                *uses.entry(id.clone()).or_insert(0) += 1;
            }
            // Original graph constants may themselves be published outputs.
            for i in &plan.source.inputs {
                if i.constant.is_some() && plan.source.outputs.contains(&i.id) {
                    let graph = tg::Graph {
                        version: 1,
                        inputs: vec![i.clone()],
                        nodes: vec![],
                        outputs: vec![i.id.clone()],
                    };
                    let mut output =
                        tg::execute_binary(&graph, &BTreeMap::new(), &self.limits.graph)
                            .map_err(ext)?;
                    values.insert(
                        i.id.clone(),
                        OwnedTensor::host_binary(
                            output
                                .remove(&i.id)
                                .ok_or_else(|| bad("constant publication missing"))?,
                            &self.limits.layout,
                        )?,
                    );
                }
            }
            for (index, r) in plan.regions.iter().enumerate() {
                current = Some(index);
                #[cfg(feature = "vulkan")]
                let before = self.gpu.as_ref().map(|g| g.stats());
                let out = match self.run_region(r, index, &values, &mut trace, cancel) {
                    Ok(out) => out,
                    Err(e) => {
                        let evidence = FailedRegion {
                            region: index,
                            provider: r.provider,
                            native_dispatches: 0,
                            actual_upload_bytes: 0,
                            actual_download_bytes: 0,
                            validation_download_bytes: 0,
                            error: e.to_string(),
                        };
                        #[cfg(feature = "vulkan")]
                        let mut evidence = evidence;
                        #[cfg(feature = "vulkan")]
                        if let (Some(b), Some(g)) = (before, &self.gpu) {
                            let a = g.stats();
                            evidence.native_dispatches = a.dispatches.saturating_sub(b.dispatches);
                            evidence.actual_upload_bytes =
                                a.tensor_upload_bytes.saturating_sub(b.tensor_upload_bytes);
                            evidence.actual_download_bytes =
                                a.download_bytes.saturating_sub(b.download_bytes);
                            evidence.validation_download_bytes = a
                                .validation_download_bytes
                                .saturating_sub(b.validation_download_bytes);
                        }
                        trace.failed_region = Some(Box::new(evidence));
                        return Err(e);
                    }
                };
                for i in &r.graph.inputs {
                    if i.constant.is_none() {
                        let n = uses
                            .get_mut(&i.id)
                            .ok_or_else(|| bad("provider region use count missing"))?;
                        *n = n
                            .checked_sub(1)
                            .ok_or_else(|| bad("provider use count underflow"))?;
                        if *n == 0 {
                            values.remove(&i.id);
                        }
                    }
                }
                values.extend(
                    out.into_iter()
                        .filter(|(id, _)| uses.get(id).copied().unwrap_or(0) != 0),
                );
            }
            current = None;
            let mut result = BTreeMap::new();
            for id in &plan.source.outputs {
                check_cancel(cancel)?;
                let v = values
                    .get(id)
                    .ok_or_else(|| bad("provider publication missing"))?;
                let to = placements.get(id).copied().unwrap_or(Provider::Cpu);
                result.insert(id.clone(), self.move_value(id, v, to, &mut trace)?);
            }
            check_cancel(cancel)?;
            Ok(result)
        };
        match run() {
            Ok(outputs) => Ok((outputs, trace)),
            Err(e) => Err(RunFailure {
                region: current,
                message: e.to_string(),
                trace,
            }),
        }
    }
}

mod artifact;
pub use artifact::ArtifactLimits;

pub mod stateful;
