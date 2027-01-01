#![forbid(unsafe_code)]
//! Explicit heterogeneous graph DAG: CPU and persistent strict Vulkan graph
//! sessions. Every stage boundary is host-materialized, never implicit P2P.
pub use aixr_graph::device_pool::{
    DevicePoolConfig, DevicePoolJobTrace, DevicePoolPurge, DevicePoolSnapshot,
};
pub use aixr_graph::staging::{
    StagingJobTrace, StagingPoolConfig, StagingPoolPurge, StagingPoolSnapshot,
};
pub use aixr_graph::suballocation::{
    SuballocationConfig, SuballocationJobTrace, SuballocationPurge, SuballocationSnapshot,
};
use aixr_graph::{
    capability::{inspect_backend, Admission, Backend},
    schema::{FloatType, Graph, Limits, TensorSet},
    validate::{shape_elements, valid_id, validate_tensor_data},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

#[derive(Debug)]
pub struct PipelineError(String);
impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl Error for PipelineError {}
pub type Result<T> = std::result::Result<T, PipelineError>;
fn bad(s: impl Into<String>) -> PipelineError {
    PipelineError(s.into())
}
fn ext(e: impl fmt::Display) -> PipelineError {
    bad(e.to_string())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| bad("pipeline byte/element count overflow"))
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| bad("pipeline byte count overflow"))
}

#[derive(Debug, Clone)]
pub struct PipelineLimits {
    pub graph: Limits,
    pub pipeline_file_bytes: usize,
    pub max_stages: usize,
    pub max_bindings: usize,
    pub max_total_nodes: usize,
    pub max_total_elements: usize,
    pub max_total_scalar_work: u64,
    pub max_boundary_bytes: usize,
    pub max_devices: usize,
}
impl Default for PipelineLimits {
    fn default() -> Self {
        Self {
            graph: Limits::default(),
            pipeline_file_bytes: 8 * 1024 * 1024,
            max_stages: 128,
            max_bindings: 4096,
            max_total_nodes: 8192,
            max_total_elements: 32 * 1024 * 1024,
            max_total_scalar_work: 2_000_000_000,
            max_boundary_bytes: 128 * 1024 * 1024,
            max_devices: 8,
        }
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum StageBackend {
    Cpu,
    Vulkan(String),
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(tag = "source", rename_all = "snake_case", deny_unknown_fields)]
pub enum Source {
    Input { id: String },
    Stage { stage: String, output: String },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputSpec {
    pub id: String,
    pub shape: Vec<usize>,
    pub dtype: FloatType,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    pub input: String,
    pub from: Source,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    pub id: String,
    pub backend: StageBackend,
    pub graph: Graph,
    pub bindings: Vec<Binding>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub id: String,
    pub from: Source,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pipeline {
    pub version: u32,
    pub inputs: Vec<InputSpec>,
    pub stages: Vec<Stage>,
    pub outputs: Vec<Output>,
}
#[derive(Debug, Clone, Serialize)]
pub struct ValueSpec {
    pub shape: Vec<usize>,
    pub dtype: FloatType,
    pub bytes: usize,
}
#[derive(Debug, Serialize)]
pub struct Edge {
    pub consumer_stage: String,
    pub consumer_input: String,
    pub source: Source,
    pub logical_host_bytes: usize,
    pub path: &'static str,
    pub source_backend: Option<StageBackend>,
    pub destination_backend: StageBackend,
}
#[derive(Debug, Serialize)]
pub struct PipelinePlan {
    pub order: Vec<usize>,
    pub stage_ids: Vec<String>,
    pub edges: Vec<Edge>,
    pub stage_values: BTreeMap<String, BTreeMap<String, ValueSpec>>,
    pub output_values: BTreeMap<String, ValueSpec>,
    pub total_nodes: usize,
    pub total_elements: usize,
    pub estimated_scalar_work: u64,
    pub logical_stage_boundary_bytes: usize,
    pub logical_heterogeneous_boundary_bytes: usize,
    pub logical_input_binding_bytes: usize,
    pub logical_publication_bytes: usize,
}
fn id_check(set: &mut BTreeSet<String>, id: &str) -> Result<()> {
    if !valid_id(id) || !set.insert(id.to_owned()) {
        return Err(bad("invalid or duplicate identifier"));
    }
    Ok(())
}
fn spec(shape: &[usize], dtype: FloatType, l: &Limits) -> Result<ValueSpec> {
    Ok(ValueSpec {
        shape: shape.to_vec(),
        dtype,
        bytes: mul(shape_elements(shape, l).map_err(ext)?, dtype.byte_size())?,
    })
}
pub fn parse(bytes: &[u8], l: &PipelineLimits) -> Result<Pipeline> {
    if bytes.len() > l.pipeline_file_bytes {
        return Err(bad("pipeline file exceeds byte cap"));
    }
    serde_json::from_slice(bytes).map_err(ext)
}
/// Full static validation of *all* stages and every binding before any
/// execution. Ordering is deterministic Kahn traversal by declaration index.
pub fn plan(p: &Pipeline, l: &PipelineLimits) -> Result<PipelinePlan> {
    if p.version != 1 || p.stages.is_empty() || p.outputs.is_empty() {
        return Err(bad("pipeline version or empty stage/output list"));
    }
    if p.stages.len() > l.max_stages
        || p.inputs.len() > l.graph.max_inputs
        || p.outputs.len() > l.graph.max_outputs
    {
        return Err(bad("pipeline count limit"));
    }
    let mut inputs = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for i in &p.inputs {
        id_check(&mut ids, &i.id)?;
        inputs.insert(i.id.clone(), spec(&i.shape, i.dtype, &l.graph)?);
    }
    let mut stage_indices = BTreeMap::new();
    let mut sids = BTreeSet::new();
    let (mut total_nodes, mut total_elements, mut work) = (0usize, 0usize, 0u64);
    let mut stage_values = BTreeMap::new();
    for (i, s) in p.stages.iter().enumerate() {
        id_check(&mut sids, &s.id)?;
        stage_indices.insert(s.id.clone(), i);
        if let StageBackend::Vulkan(id) = &s.backend {
            if !valid_id(id) {
                return Err(bad("invalid Vulkan registration identifier"));
            }
        }
        let backend = match s.backend {
            StageBackend::Cpu => Backend::Cpu,
            StageBackend::Vulkan(_) => Backend::Vulkan,
        };
        let admission = inspect_backend(&s.graph, &l.graph, backend).map_err(ext)?;
        if admission.admission != Admission::Validated {
            return Err(bad(format!(
                "stage {} preflight rejected: {}",
                s.id,
                admission.first_rejection.unwrap_or_default()
            )));
        }
        let v = aixr_graph::validate(&s.graph, &l.graph).map_err(ext)?;
        total_nodes = add(total_nodes, s.graph.nodes.len())?;
        total_elements = add(total_elements, v.total_logical_elements)?;
        work = work
            .checked_add(v.estimated_scalar_work)
            .ok_or_else(|| bad("pipeline scalar work overflow"))?;
        if total_nodes > l.max_total_nodes
            || total_elements > l.max_total_elements
            || work > l.max_total_scalar_work
        {
            return Err(bad("pipeline cumulative graph budget exceeded"));
        }
        let mut out = BTreeMap::new();
        for id in &s.graph.outputs {
            let m = &v.values[id];
            out.insert(id.clone(), spec(&m.shape, m.dtype, &l.graph)?);
        }
        stage_values.insert(s.id.clone(), out);
    }
    let resolve = |s: &Source| -> Result<&ValueSpec> {
        match s {
            Source::Input { id } => inputs
                .get(id)
                .ok_or_else(|| bad(format!("unknown pipeline input {id}"))),
            Source::Stage { stage, output } => stage_values
                .get(stage)
                .and_then(|v| v.get(output))
                .ok_or_else(|| bad(format!("unknown declared stage output {stage}.{output}"))),
        }
    };
    let mut indegree = vec![0usize; p.stages.len()];
    let mut consumers = vec![Vec::new(); p.stages.len()];
    let (mut edges, mut binding_count, mut boundary, mut heterogeneous, mut input_bytes) =
        (vec![], 0usize, 0usize, 0usize, 0usize);
    for (i, s) in p.stages.iter().enumerate() {
        binding_count = add(binding_count, s.bindings.len())?;
        if binding_count > l.max_bindings {
            return Err(bad("pipeline binding count limit"));
        }
        let mut bound = BTreeSet::new();
        let mut deps = BTreeSet::new();
        for b in &s.bindings {
            id_check(&mut bound, &b.input)?;
            let target = s
                .graph
                .inputs
                .iter()
                .find(|i| i.id == b.input)
                .ok_or_else(|| bad("binding targets undeclared stage input"))?;
            if target.data.is_some() {
                return Err(bad("binding targets inline constant"));
            }
            let source = resolve(&b.from)?;
            if target.shape != source.shape || target.dtype != source.dtype {
                return Err(bad(format!(
                    "stage {} input {} shape/dtype mismatch",
                    s.id, b.input
                )));
            }
            let from_backend = match &b.from {
                Source::Input { .. } => {
                    input_bytes = add(input_bytes, source.bytes)?;
                    None
                }
                Source::Stage { stage, .. } => {
                    let producer = stage_indices[stage];
                    deps.insert(producer);
                    boundary = add(boundary, source.bytes)?;
                    let upstream = p.stages[producer].backend.clone();
                    if upstream != s.backend {
                        heterogeneous = add(heterogeneous, source.bytes)?;
                    }
                    Some(upstream)
                }
            };
            edges.push(Edge {
                consumer_stage: s.id.clone(),
                consumer_input: b.input.clone(),
                source: b.from.clone(),
                logical_host_bytes: source.bytes,
                path: if from_backend.is_some() {
                    "host_materialized_stage_boundary"
                } else {
                    "host_pipeline_input"
                },
                source_backend: from_backend,
                destination_backend: s.backend.clone(),
            });
        }
        if s.graph.inputs.iter().filter(|i| i.data.is_none()).count() != bound.len() {
            return Err(bad(format!("stage {} has missing bindings", s.id)));
        }
        indegree[i] = deps.len();
        for d in deps {
            consumers[d].push(i);
        }
    }
    if add(boundary, input_bytes)? > l.max_boundary_bytes {
        return Err(bad("pipeline logical binding bytes exceed limit"));
    }
    let mut ready: BTreeSet<_> = indegree
        .iter()
        .enumerate()
        .filter(|(_, n)| **n == 0)
        .map(|(i, _)| i)
        .collect();
    let mut order = vec![];
    while let Some(i) = ready.pop_first() {
        order.push(i);
        for &j in &consumers[i] {
            indegree[j] -= 1;
            if indegree[j] == 0 {
                ready.insert(j);
            }
        }
    }
    if order.len() != p.stages.len() {
        return Err(bad("pipeline dependency cycle"));
    }
    let mut out = BTreeMap::new();
    let mut oids = BTreeSet::new();
    let mut publication = 0usize;
    for o in &p.outputs {
        id_check(&mut oids, &o.id)?;
        let v = resolve(&o.from)?;
        publication = add(publication, v.bytes)?;
        total_elements = add(
            total_elements,
            shape_elements(&v.shape, &l.graph).map_err(ext)?,
        )?;
        out.insert(o.id.clone(), v.clone());
    }
    for v in inputs.values() {
        total_elements = add(
            total_elements,
            shape_elements(&v.shape, &l.graph).map_err(ext)?,
        )?;
    }
    if total_elements > l.max_total_elements
        || add(add(boundary, input_bytes)?, publication)? > l.max_boundary_bytes
    {
        return Err(bad("pipeline input/publication budget exceeded"));
    }
    Ok(PipelinePlan {
        stage_ids: order.iter().map(|&i| p.stages[i].id.clone()).collect(),
        order,
        edges,
        stage_values,
        output_values: out,
        total_nodes,
        total_elements,
        estimated_scalar_work: work,
        logical_stage_boundary_bytes: boundary,
        logical_heterogeneous_boundary_bytes: heterogeneous,
        logical_input_binding_bytes: input_bytes,
        logical_publication_bytes: publication,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryBudgetSpec {
    pub max_device_bytes: u64,
    pub max_staging_bytes: u64,
    pub max_total_bytes: u64,
    pub max_allocations: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VulkanRegistration {
    pub id: String,
    pub uuid: String,
    pub expected_index: Option<usize>,
    pub allow_software: bool,
    pub cache_bytes: usize,
    pub cache_entries: usize,
    #[serde(default)]
    pub memory_budget: Option<MemoryBudgetSpec>,
    #[serde(default)]
    pub staging_pool: StagingPoolConfig,
    #[serde(default)]
    pub device_pool: DevicePoolConfig,
    #[serde(default)]
    pub suballocation: Option<SuballocationConfig>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PipelineStagingStats {
    pub device_id: String,
    pub uuid: String,
    pub native_session_id: u64,
    pub staging_live_bytes: u64,
    pub staging: StagingPoolSnapshot,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PipelineDevicePoolStats {
    pub device_id: String,
    pub uuid: String,
    pub native_session_id: u64,
    pub device_live_bytes: u64,
    pub device_pool: DevicePoolSnapshot,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PipelineSuballocationStats {
    pub device_id: String,
    pub uuid: String,
    pub native_session_id: u64,
    pub device_live_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suballocation: Option<SuballocationSnapshot>,
}
#[cfg(feature = "vulkan")]
struct Device {
    session: aixr_graph::vulkan::VulkanGraphSession,
    uuid: String,
    native_session_id: u64,
}
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
    #[cfg(feature = "vulkan")]
    native: aixr_graph::vulkan::CancellationToken,
}
impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        #[cfg(feature = "vulkan")]
        self.native.cancel();
        self.cancelled.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        #[cfg(feature = "vulkan")]
        if self.native.is_cancelled() {
            return true;
        }
        self.cancelled.load(Ordering::Acquire)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Completed,
    Failed,
    Cancelled,
}
#[derive(Debug, Clone, Default, Serialize)]
pub struct TransferCounters {
    pub device_tensor_upload_bytes: u64,
    pub device_download_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub validation_download_bytes: u64,
    pub dispatches: u64,
    pub submissions: u64,
}
impl TransferCounters {
    #[cfg(feature = "vulkan")]
    fn add_native(&mut self, d: aixr_graph::vulkan::StatsSnapshot) -> Result<()> {
        fn plus(x: &mut u64, y: u64) -> Result<()> {
            *x = x
                .checked_add(y)
                .ok_or_else(|| bad("pipeline native counter overflow"))?;
            Ok(())
        }
        plus(&mut self.device_tensor_upload_bytes, d.tensor_upload_bytes)?;
        plus(&mut self.device_download_bytes, d.download_bytes)?;
        plus(&mut self.parameter_upload_bytes, d.parameter_upload_bytes)?;
        plus(
            &mut self.validation_download_bytes,
            d.validation_download_bytes,
        )?;
        plus(&mut self.dispatches, d.dispatches)?;
        plus(&mut self.submissions, d.submissions)
    }
}
#[derive(Debug, Serialize)]
pub struct StageTrace {
    pub id: String,
    pub backend: StageBackend,
    pub status: Status,
    pub elapsed_ns: u128,
    pub error: Option<String>,
    pub logical_stage_input_bytes: usize,
    pub logical_heterogeneous_input_bytes: usize,
    pub logical_pipeline_input_bytes: usize,
    pub native_session_id: Option<u64>,
    pub uuid: Option<String>,
    pub session_job_id: Option<u64>,
    pub physical_gpu: Option<bool>,
    pub counters: Option<TransferCounters>,
    pub cache_hits: Option<u64>,
    pub staging: Option<StagingJobTrace>,
    pub device_pool: Option<DevicePoolJobTrace>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suballocation: Option<SuballocationJobTrace>,
}
#[derive(Debug, Serialize)]
pub struct PipelineReport {
    pub run_id: u64,
    pub status: Status,
    pub error: Option<String>,
    pub outputs: TensorSet,
    pub trace: Vec<StageTrace>,
    pub fallback_used: bool,
    pub transfers: TransferCounters,
    pub logical_stage_boundary_bytes: usize,
    pub logical_heterogeneous_boundary_bytes: usize,
    pub logical_input_binding_bytes: usize,
    pub logical_publication_bytes: usize,
}
pub struct PipelineRuntime {
    #[cfg(feature = "vulkan")]
    devices: BTreeMap<String, Device>,
    sequence: Mutex<u64>,
}
#[cfg(feature = "vulkan")]
fn uuid(text: &str) -> Result<[u8; 16]> {
    if text.len() != 32 || !text.bytes().all(|x| x.is_ascii_hexdigit()) {
        return Err(bad("UUID requires 32 hexadecimal characters"));
    }
    let mut id = [0; 16];
    for (i, x) in id.iter_mut().enumerate() {
        *x = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16).map_err(ext)?;
    }
    if id == [0; 16] {
        return Err(bad("zero UUID invalid"));
    }
    Ok(id)
}
impl PipelineRuntime {
    pub fn open(config: &[VulkanRegistration], l: &PipelineLimits) -> Result<Self> {
        if config.len() > l.max_devices {
            return Err(bad("Vulkan registration cap exceeded"));
        }
        #[cfg(not(feature = "vulkan"))]
        {
            if !config.is_empty() {
                return Err(bad("Vulkan feature unavailable"));
            }
            Ok(Self {
                sequence: Mutex::new(0),
            })
        }
        #[cfg(feature = "vulkan")]
        {
            use aixr_graph::vulkan::{SessionSelector, VulkanGraphSession};
            let mut ids = BTreeSet::new();
            let mut devices = BTreeMap::new();
            for c in config {
                id_check(&mut ids, &c.id)?;
                let expected = uuid(&c.uuid)?;
                let selector = c
                    .expected_index
                    .map_or(SessionSelector::Uuid(expected), |index| {
                        SessionSelector::ExpectedUuid {
                            index,
                            uuid: expected,
                        }
                    });
                let budget =
                    c.memory_budget
                        .as_ref()
                        .map_or(aixr_vulkan::MemoryBudget::UNLIMITED, |b| {
                            aixr_vulkan::MemoryBudget {
                                max_device_bytes: b.max_device_bytes,
                                max_staging_bytes: b.max_staging_bytes,
                                max_total_bytes: b.max_total_bytes,
                                max_allocations: b.max_allocations,
                            }
                        });
                let session = if let Some(shared) = c.suballocation {
                    if c.device_pool != DevicePoolConfig::DISABLED {
                        return Err(bad(
                            "shared suballocation and whole-buffer cache are mutually exclusive",
                        ));
                    }
                    VulkanGraphSession::open_with_suballocation(
                        selector,
                        c.allow_software,
                        c.cache_bytes,
                        c.cache_entries,
                        budget,
                        c.staging_pool,
                        shared,
                    )
                } else {
                    VulkanGraphSession::open_with_allocation_pools(
                        selector,
                        c.allow_software,
                        c.cache_bytes,
                        c.cache_entries,
                        budget,
                        c.staging_pool,
                        c.device_pool,
                    )
                }
                .map_err(ext)?;
                let info = session.statistics().map_err(ext)?;
                if !info.adapter.uuid.eq_ignore_ascii_case(&c.uuid) {
                    return Err(bad("registered device UUID mismatch"));
                }
                devices.insert(
                    c.id.clone(),
                    Device {
                        session,
                        uuid: info.adapter.uuid,
                        native_session_id: info.native_session_id,
                    },
                );
            }
            Ok(Self {
                devices,
                sequence: Mutex::new(0),
            })
        }
    }
    /// Snapshots lock each native context independently. An active pipeline
    /// may advance between devices; reports are not globally atomic.
    pub fn staging_pool_stats(&self) -> Result<Vec<PipelineStagingStats>> {
        #[cfg(feature = "vulkan")]
        {
            self.devices
                .iter()
                .map(|(id, device)| {
                    let s = device.session.statistics().map_err(ext)?;
                    if s.native_session_id != device.native_session_id
                        || s.adapter.uuid != device.uuid
                    {
                        return Err(bad("registered staging context identity mismatch"));
                    }
                    Ok(PipelineStagingStats {
                        device_id: id.clone(),
                        uuid: device.uuid.clone(),
                        native_session_id: device.native_session_id,
                        staging_live_bytes: s.memory.staging.live_bytes,
                        staging: s.staging,
                    })
                })
                .collect()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            Ok(Vec::new())
        }
    }
    /// Purges one registered device's idle staging allocations. Does not
    /// drop resident constants and does not cancel queued or running jobs.
    pub fn purge_staging_pool(&self, id: &str) -> Result<StagingPoolPurge> {
        #[cfg(feature = "vulkan")]
        {
            self.devices
                .get(id)
                .ok_or_else(|| bad(format!("unregistered Vulkan device {id}")))?
                .session
                .purge_staging_pool()
                .map_err(ext)
        }
        #[cfg(not(feature = "vulkan"))]
        {
            Err(bad(format!("Vulkan feature unavailable for {id}")))
        }
    }
    /// Native device-cache charges and lifetime counters (not heap capacity).
    pub fn device_pool_stats(&self) -> Result<Vec<PipelineDevicePoolStats>> {
        #[cfg(feature = "vulkan")]
        {
            self.devices
                .iter()
                .map(|(id, device)| {
                    let s = device.session.statistics().map_err(ext)?;
                    if s.native_session_id != device.native_session_id
                        || s.adapter.uuid != device.uuid
                    {
                        return Err(bad("registered device-pool context identity mismatch"));
                    }
                    Ok(PipelineDevicePoolStats {
                        device_id: id.clone(),
                        uuid: device.uuid.clone(),
                        native_session_id: device.native_session_id,
                        device_live_bytes: s.memory.device.live_bytes,
                        device_pool: s.device_pool,
                    })
                })
                .collect()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            Ok(Vec::new())
        }
    }
    /// Free idle native device allocations without dropping resident constants.
    pub fn purge_device_pool(&self, id: &str) -> Result<DevicePoolPurge> {
        #[cfg(feature = "vulkan")]
        {
            self.devices
                .get(id)
                .ok_or_else(|| bad(format!("unregistered Vulkan device {id}")))?
                .session
                .purge_device_pool()
                .map_err(ext)
        }
        #[cfg(not(feature = "vulkan"))]
        {
            Err(bad(format!("Vulkan feature unavailable for {id}")))
        }
    }
    /// Per native context physical shared-block and logical range usage.
    pub fn suballocation_stats(&self) -> Result<Vec<PipelineSuballocationStats>> {
        #[cfg(feature = "vulkan")]
        {
            self.devices
                .iter()
                .map(|(id, device)| {
                    let s = device.session.statistics().map_err(ext)?;
                    if s.native_session_id != device.native_session_id
                        || s.adapter.uuid != device.uuid
                    {
                        return Err(bad("registered suballocation context identity mismatch"));
                    }
                    Ok(PipelineSuballocationStats {
                        device_id: id.clone(),
                        uuid: device.uuid.clone(),
                        native_session_id: device.native_session_id,
                        device_live_bytes: s.memory.device.live_bytes,
                        suballocation: s.suballocation,
                    })
                })
                .collect()
        }
        #[cfg(not(feature = "vulkan"))]
        {
            Ok(Vec::new())
        }
    }
    /// Explicitly purge shared blocks for this persistent stage device.
    /// None indicates the configured device uses whole-buffer mode.
    pub fn purge_suballocation(&self, id: &str) -> Result<Option<SuballocationPurge>> {
        #[cfg(feature = "vulkan")]
        {
            self.devices
                .get(id)
                .ok_or_else(|| bad(format!("unregistered Vulkan device {id}")))?
                .session
                .purge_suballocation()
                .map_err(ext)
        }
        #[cfg(not(feature = "vulkan"))]
        {
            Err(bad(format!("Vulkan feature unavailable for {id}")))
        }
    }
    fn check_devices(&self, p: &Pipeline) -> Result<()> {
        for stage in &p.stages {
            if let StageBackend::Vulkan(id) = &stage.backend {
                #[cfg(feature = "vulkan")]
                if !self.devices.contains_key(id) {
                    return Err(bad(format!("unregistered Vulkan stage device {id}")));
                }
                #[cfg(not(feature = "vulkan"))]
                return Err(bad(format!("Vulkan feature unavailable for {id}")));
            }
        }
        Ok(())
    }
    /// No output publishes until all stages and final output bindings succeed.
    /// Successful stage outputs live only within this call; errors preserve
    /// trace/counters but discard every partial graph value.
    pub fn run(
        &self,
        p: &Pipeline,
        external: &TensorSet,
        l: &PipelineLimits,
        cancel: &CancellationToken,
    ) -> Result<PipelineReport> {
        let plan = plan(p, l)?;
        self.check_devices(p)?;
        check_inputs(p, external, l)?;
        let mut seq = self
            .sequence
            .lock()
            .map_err(|_| bad("pipeline run lock poisoned"))?;
        *seq = seq
            .checked_add(1)
            .ok_or_else(|| bad("pipeline sequence overflow"))?;
        let mut result = PipelineReport {
            run_id: *seq,
            status: Status::Completed,
            error: None,
            outputs: TensorSet::new(),
            trace: vec![],
            fallback_used: false,
            transfers: TransferCounters::default(),
            logical_stage_boundary_bytes: 0,
            logical_heterogeneous_boundary_bytes: 0,
            logical_input_binding_bytes: 0,
            logical_publication_bytes: 0,
        };
        let mut values = BTreeMap::new();
        let mut uses = uses(p);
        for &i in &plan.order {
            if cancel.is_cancelled() {
                result.status = Status::Cancelled;
                return Ok(result);
            }
            let stage = &p.stages[i];
            let start = Instant::now();
            let ins = stage_inputs(stage, external, &values)?;
            if cancel.is_cancelled() {
                result.status = Status::Cancelled;
                return Ok(result);
            }
            let mut trace = StageTrace {
                id: stage.id.clone(),
                backend: stage.backend.clone(),
                status: Status::Completed,
                elapsed_ns: 0,
                error: None,
                logical_stage_input_bytes: 0,
                logical_heterogeneous_input_bytes: 0,
                logical_pipeline_input_bytes: 0,
                native_session_id: None,
                uuid: None,
                session_job_id: None,
                physical_gpu: None,
                counters: None,
                cache_hits: None,
                staging: None,
                device_pool: None,
                suballocation: None,
            };
            for e in plan.edges.iter().filter(|e| e.consumer_stage == stage.id) {
                if let Some(src) = &e.source_backend {
                    trace.logical_stage_input_bytes =
                        add(trace.logical_stage_input_bytes, e.logical_host_bytes)?;
                    if src != &stage.backend {
                        trace.logical_heterogeneous_input_bytes = add(
                            trace.logical_heterogeneous_input_bytes,
                            e.logical_host_bytes,
                        )?;
                    }
                } else {
                    trace.logical_pipeline_input_bytes =
                        add(trace.logical_pipeline_input_bytes, e.logical_host_bytes)?;
                }
            }
            result.logical_stage_boundary_bytes = add(
                result.logical_stage_boundary_bytes,
                trace.logical_stage_input_bytes,
            )?;
            result.logical_heterogeneous_boundary_bytes = add(
                result.logical_heterogeneous_boundary_bytes,
                trace.logical_heterogeneous_input_bytes,
            )?;
            result.logical_input_binding_bytes = add(
                result.logical_input_binding_bytes,
                trace.logical_pipeline_input_bytes,
            )?;
            let output: Result<TensorSet> = match &stage.backend {
                StageBackend::Cpu => aixr_graph::execute(&stage.graph, &ins, &l.graph)
                    .map_err(ext)
                    .and_then(|r| {
                        if r.device != "cpu" || r.fallback_used || r.vulkan.is_some() {
                            Err(bad("CPU stage backend mismatch"))
                        } else {
                            Ok(r.outputs)
                        }
                    }),
                StageBackend::Vulkan(id) => {
                    #[cfg(feature = "vulkan")]
                    {
                        use aixr_graph::vulkan::JobStatus;
                        let device = &self.devices[id];
                        trace.native_session_id = Some(device.native_session_id);
                        trace.uuid = Some(device.uuid.clone());
                        match device
                            .session
                            .run(&stage.graph, &ins, &l.graph, &cancel.native)
                        {
                            Err(e) => Err(ext(e)),
                            Ok(job) => {
                                trace.session_job_id = Some(job.id);
                                trace.cache_hits = Some(job.cache.hits);
                                trace.staging = Some(job.staging);
                                trace.device_pool = Some(job.device_pool);
                                trace.suballocation = job.suballocation;
                                if let Some(delta) = job.counters_delta {
                                    let mut count = TransferCounters::default();
                                    count.add_native(delta)?;
                                    result.transfers.add_native(delta)?;
                                    trace.counters = Some(count);
                                }
                                if job.status == JobStatus::Cancelled {
                                    trace.status = Status::Cancelled;
                                }
                                if let Some(r) = job.report {
                                    let vk = r
                                        .vulkan
                                        .as_ref()
                                        .ok_or_else(|| bad("missing real Vulkan stage report"))?;
                                    trace.physical_gpu = Some(vk.adapter.physical_gpu);
                                    if r.fallback_used
                                        || vk.adapter.uuid != device.uuid
                                        || job.status != JobStatus::Completed
                                        || job.counters_delta.is_none()
                                    {
                                        Err(bad("strict Vulkan stage identity/report mismatch"))
                                    } else {
                                        Ok(r.outputs)
                                    }
                                } else {
                                    Err(bad(job.error.unwrap_or_else(|| {
                                        "Vulkan stage failed or cancelled".into()
                                    })))
                                }
                            }
                        }
                    }
                    #[cfg(not(feature = "vulkan"))]
                    {
                        Err(bad(format!("Vulkan feature unavailable for {id}")))
                    }
                }
            };
            trace.elapsed_ns = start.elapsed().as_nanos();
            match output {
                Ok(out) if !cancel.is_cancelled() => {
                    if let Err(e) = verify_outputs(&out, &plan.stage_values[&stage.id], &l.graph) {
                        trace.status = Status::Failed;
                        trace.error = Some(e.to_string());
                        result.status = Status::Failed;
                        result.error = trace.error.clone();
                        result.trace.push(trace);
                        return Ok(result);
                    }
                    for (name, t) in out {
                        let key = Source::Stage {
                            stage: stage.id.clone(),
                            output: name,
                        };
                        if uses.contains_key(&key) {
                            values.insert(key, t);
                        }
                    }
                    for b in &stage.bindings {
                        release(&b.from, &mut uses, &mut values)?;
                    }
                    result.trace.push(trace);
                }
                Ok(_) => {
                    trace.status = Status::Cancelled;
                    result.status = Status::Cancelled;
                    result.trace.push(trace);
                    return Ok(result);
                }
                Err(e) => {
                    if trace.status == Status::Cancelled || cancel.is_cancelled() {
                        trace.status = Status::Cancelled;
                    } else {
                        trace.status = Status::Failed;
                    }
                    trace.error = Some(e.to_string());
                    result.status = trace.status;
                    result.error = trace.error.clone();
                    result.trace.push(trace);
                    return Ok(result);
                }
            }
        }
        if cancel.is_cancelled() {
            result.status = Status::Cancelled;
            return Ok(result);
        }
        for o in &p.outputs {
            let t = get(&o.from, external, &values)?.clone();
            result.outputs.insert(o.id.clone(), t);
        }
        if cancel.is_cancelled() {
            result.outputs.clear();
            result.status = Status::Cancelled;
            return Ok(result);
        }
        result.logical_publication_bytes = plan.logical_publication_bytes;
        Ok(result)
    }
}
fn check_inputs(p: &Pipeline, external: &TensorSet, l: &PipelineLimits) -> Result<()> {
    if p.inputs.len() != external.len() {
        return Err(bad("pipeline external input count mismatch"));
    }
    for i in &p.inputs {
        let t = external
            .get(&i.id)
            .ok_or_else(|| bad("missing pipeline input"))?;
        if i.shape != t.shape || i.dtype != t.dtype {
            return Err(bad("pipeline external metadata mismatch"));
        }
        validate_tensor_data(t, &l.graph).map_err(ext)?;
    }
    Ok(())
}
type Values = BTreeMap<Source, aixr_graph::TensorData>;
fn uses(p: &Pipeline) -> BTreeMap<Source, usize> {
    let mut out = BTreeMap::new();
    for s in &p.stages {
        for b in &s.bindings {
            *out.entry(b.from.clone()).or_insert(0) += 1;
        }
    }
    for o in &p.outputs {
        *out.entry(o.from.clone()).or_insert(0) += 1;
    }
    out
}
fn get<'a>(
    source: &Source,
    external: &'a TensorSet,
    values: &'a Values,
) -> Result<&'a aixr_graph::TensorData> {
    match source {
        Source::Input { id } => external.get(id),
        Source::Stage { .. } => values.get(source),
    }
    .ok_or_else(|| bad("missing live pipeline value"))
}
fn release(s: &Source, uses: &mut BTreeMap<Source, usize>, values: &mut Values) -> Result<()> {
    let n = uses
        .get_mut(s)
        .ok_or_else(|| bad("missing pipeline consumer count"))?;
    *n = n
        .checked_sub(1)
        .ok_or_else(|| bad("pipeline liveness underflow"))?;
    if *n == 0 {
        uses.remove(s);
        values.remove(s);
    }
    Ok(())
}
fn stage_inputs(stage: &Stage, external: &TensorSet, values: &Values) -> Result<TensorSet> {
    stage
        .bindings
        .iter()
        .map(|b| Ok((b.input.clone(), get(&b.from, external, values)?.clone())))
        .collect()
}
fn verify_outputs(
    values: &TensorSet,
    specs: &BTreeMap<String, ValueSpec>,
    l: &Limits,
) -> Result<()> {
    if values.len() != specs.len() {
        return Err(bad("stage output count mismatch"));
    }
    for (id, s) in specs {
        let t = values.get(id).ok_or_else(|| bad("missing stage output"))?;
        if t.shape != s.shape || t.dtype != s.dtype {
            return Err(bad("stage output metadata mismatch"));
        }
        validate_tensor_data(t, l).map_err(ext)?;
    }
    Ok(())
}
/// Independent scalar F64 graph oracle at every stage. Runtime boundaries
/// round to declared dtype when consumed by downstream native graphs.
pub fn reference(p: &Pipeline, x: &TensorSet, l: &PipelineLimits) -> Result<TensorSet> {
    let plan = plan(p, l)?;
    check_inputs(p, x, l)?;
    let mut values = Values::new();
    let mut uses = uses(p);
    for &i in &plan.order {
        let s = &p.stages[i];
        let ins = stage_inputs(s, x, &values)?;
        let out = aixr_graph::oracle::reference_outputs(&s.graph, &ins, &l.graph).map_err(ext)?;
        for (name, t) in out {
            let key = Source::Stage {
                stage: s.id.clone(),
                output: name,
            };
            if uses.contains_key(&key) {
                values.insert(key, t);
            }
        }
        for b in &s.bindings {
            release(&b.from, &mut uses, &mut values)?;
        }
    }
    p.outputs
        .iter()
        .map(|o| Ok((o.id.clone(), get(&o.from, x, &values)?.clone())))
        .collect()
}
pub mod asynchronous;
pub mod partition;

pub mod custom_primitive;
pub mod external_provider;
pub mod graph_batching;
pub mod layout_negotiation;
pub mod mixed_native;
pub mod owned_layout;
pub mod prepost;
pub mod provider_lifecycle;
pub mod quant_ancillary;
pub mod typed_provider;
pub mod vmap;
pub mod worker_generation;
