pub use aixr_graph::device_pool::{
    DevicePoolConfig, DevicePoolCounters, DevicePoolJobTrace, DevicePoolPurge, DevicePoolSnapshot,
};
pub use aixr_graph::staging::{
    StagingCounters, StagingJobTrace, StagingPoolConfig, StagingPoolPurge, StagingPoolSnapshot,
};
pub use aixr_graph::suballocation::{
    SuballocationConfig, SuballocationCounters, SuballocationJobTrace, SuballocationPurge,
    SuballocationSnapshot,
};
use aixr_graph::{schema::FloatType, Limits};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId {
    pub(crate) runtime: u64,
    pub(crate) seq: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DeviceId {
    pub(crate) runtime: u64,
    pub(crate) ordinal: u32,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EventId {
    pub(crate) runtime: u64,
    pub(crate) session: u64,
    pub(crate) seq: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OutputId {
    pub(crate) runtime: u64,
    pub(crate) session: u64,
    pub(crate) seq: u64,
}
impl SessionId {
    pub fn runtime_id(self) -> u64 {
        self.runtime
    }
    pub fn sequence(self) -> u64 {
        self.seq
    }
}
impl DeviceId {
    pub fn runtime_id(self) -> u64 {
        self.runtime
    }
    pub fn ordinal(self) -> u32 {
        self.ordinal
    }
}
impl EventId {
    pub fn runtime_id(self) -> u64 {
        self.runtime
    }
    pub fn sequence(self) -> u64 {
        self.seq
    }
}
impl OutputId {
    pub fn runtime_id(self) -> u64 {
        self.runtime
    }
    pub fn sequence(self) -> u64 {
        self.seq
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    NativeCpu,
    VulkanPhysical,
    VulkanSoftware,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanAdapterInfo {
    pub adapter_index: usize,
    pub name: String,
    pub kind: String,
    pub uuid: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub driver_version: u32,
    pub physical_gpu: bool,
    pub software_cpu: bool,
    pub compute_queue: bool,
    pub shader_int64: bool,
    /// Driver-reported heap size, never a measured free-memory budget.
    pub memory_heaps: Vec<(u64, bool)>,
}
/// Explicit per-logical-context limits on actual Vulkan buffer allocations.
/// Not physical free VRAM, and driver/internal allocations are outside scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VulkanMemoryBudget {
    pub max_device_bytes: u64,
    pub max_staging_bytes: u64,
    pub max_total_bytes: u64,
    pub max_allocations: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VulkanMemoryStats {
    pub device_live_bytes: u64,
    pub staging_live_bytes: u64,
    pub total_live_bytes: u64,
    pub total_pending_bytes: u64,
    pub total_peak_reserved_bytes: u64,
    pub total_live_allocations: u64,
    pub effective_allocation_limit: u64,
    pub denied_reservations: u64,
    pub rolled_back_reservations: u64,
    pub retained_bytes: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanDeviceConfig {
    pub adapter_index: usize,
    pub expected_uuid: Option<String>,
    pub allow_software: bool,
    /// Outstanding queued + running jobs for this registered adapter.
    pub max_inflight: usize,
    /// Number of persistent, independently serialized Vulkan contexts.
    /// This is not a GPU hardware queue count.
    pub max_contexts: usize,
    /// Per-context resident inline constant logical device byte cap and independent host key cap.
    pub constant_cache_bytes_per_context: usize,
    pub constant_cache_entries_per_context: usize,
    /// Independent ceiling per registered context; None uses backend default.
    pub device_memory_budget_per_context: Option<VulkanMemoryBudget>,
    /// Opt-in reusable host-visible staging allocations per context.
    pub staging_pool_per_context: StagingPoolConfig,
    /// Opt-in complete native device allocation reuse per context.
    pub device_pool_per_context: DevicePoolConfig,
    /// Optional shared VkDeviceMemory blocks, mutually exclusive with the
    /// complete-VkBuffer device cache. Per persistent native context.
    pub suballocation_per_context: Option<SuballocationConfig>,
}
impl VulkanDeviceConfig {
    pub fn new(adapter_index: usize, allow_software: bool) -> Self {
        Self {
            adapter_index,
            expected_uuid: None,
            allow_software,
            max_inflight: 2,
            max_contexts: 1,
            constant_cache_bytes_per_context: 4 * 1024 * 1024,
            constant_cache_entries_per_context: 128,
            device_memory_budget_per_context: None,
            staging_pool_per_context: StagingPoolConfig::DISABLED,
            device_pool_per_context: DevicePoolConfig::DISABLED,
            suballocation_per_context: None,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanCounters {
    pub dispatches: u64,
    pub tensor_upload_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub download_bytes: u64,
    pub validation_download_bytes: u64,
    pub submissions: u64,
    pub host_submit_wait_ns: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanCacheTrace {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub retained_entries: usize,
    pub retained_device_logical_bytes: usize,
    pub retained_host_key_bytes: usize,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanContextStats {
    pub context_index: usize,
    pub native_session_id: u64,
    pub memory: VulkanMemoryStats,
    pub staging: StagingPoolSnapshot,
    pub device_pool: DevicePoolSnapshot,
    pub suballocation: Option<SuballocationSnapshot>,
    pub adapter: VulkanAdapterInfo,
    pub terminal_reason: Option<String>,
    pub jobs_started: u64,
    pub jobs_completed: u64,
    pub jobs_failed: u64,
    pub jobs_cancelled: u64,
    pub cumulative: VulkanCounters,
    pub cache: VulkanCacheTrace,
}
/// Explicit complete native fence-DAG limits. This opt-in never falls back to
/// the synchronous Vulkan route or CPU; unsupported lowering is an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeFenceLimits {
    pub max_events: usize,
    pub max_pending_submissions: usize,
    pub max_retained_readback_bytes: u64,
}
impl Default for NativeFenceLimits {
    fn default() -> Self {
        Self {
            max_events: 256,
            max_pending_submissions: 32,
            max_retained_readback_bytes: 64 * 1024 * 1024,
        }
    }
}
impl NativeFenceLimits {
    pub(crate) fn validate(self) -> Result<()> {
        if self.max_events == 0
            || self.max_pending_submissions == 0
            || self.max_pending_submissions > self.max_events
        {
            return Err(Error::InvalidConfig("invalid native fence limits"));
        }
        Ok(())
    }
}
/// Internal typed fence admission. Public complete and windowed routes
/// remain distinct, preserving explicit rejection of an oversized complete DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TypedFenceMode {
    Complete(NativeFenceLimits),
    Windowed(NativeFenceLimits),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeFenceCounters {
    pub submissions: u64,
    pub dispatches_submitted: u64,
    pub fences_completed: u64,
    pub fences_failed: u64,
    pub fence_polls: u64,
    pub fence_waits: u64,
    pub fence_not_ready: u64,
    pub unobserved_submissions: usize,
    pub peak_unobserved_submissions: usize,
    pub live_events: usize,
    pub released_events: u64,
    pub retained_readback_bytes: u64,
    pub peak_retained_readback_bytes: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeFenceEvent {
    pub event: u64,
    pub role: &'static str,
    pub value: String,
    pub operation: &'static str,
    pub dependencies: Vec<u64>,
    pub native_submission: bool,
    pub validation_readback: bool,
    pub elements: usize,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeFenceTrace {
    pub issue_mode: &'static str,
    pub submitted: NativeFenceCounters,
    pub completed: NativeFenceCounters,
    pub events: Vec<NativeFenceEvent>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanExecutionTrace {
    pub context_index: usize,
    pub context_job_id: u64,
    pub native_fence: Option<NativeFenceTrace>,
    pub context_terminal: bool,
    pub before: VulkanCounters,
    pub after: VulkanCounters,
    pub cache: VulkanCacheTrace,
    pub staging: StagingJobTrace,
    pub device_pool: DevicePoolJobTrace,
    pub suballocation: Option<SuballocationJobTrace>,
    pub validation_download_bytes: u64,
    pub mask_upload_bytes: Option<u64>,
    pub index_upload_bytes: Option<u64>,
    pub adapter: VulkanAdapterInfo,
    pub dispatches: u64,
    pub tensor_upload_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub download_bytes: u64,
    pub submissions: u64,
    pub host_submit_wait_ns: u64,
    pub fallback_used: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextStagingPurge {
    pub context_index: usize,
    pub native_session_id: u64,
    pub removed: StagingPoolPurge,
}
pub type ContextDevicePoolPurge = ContextStagingPurge;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextSuballocationPurge {
    pub context_index: usize,
    pub native_session_id: u64,
    /// None indicates this context uses whole-buffer mode.
    pub removed: Option<SuballocationPurge>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceQueueStats {
    pub id: DeviceId,
    pub queued: usize,
    pub running: usize,
    pub inflight: usize,
    pub max_inflight: usize,
    pub max_contexts: usize,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub id: DeviceId,
    pub kind: DeviceKind,
    pub backend: &'static str,
    pub workers: usize,
    pub host_pool_budget_bytes: usize,
    pub supported_dtypes: Vec<FloatType>,
    pub selector: String,
    pub adapter: Option<VulkanAdapterInfo>,
    pub max_inflight: usize,
    pub max_contexts: usize,
}
pub use aixr_execution_plan::{
    KernelPolicy as PreparedKernelPolicy, PackedExecutionOptions, PreparedPackedConfig,
    ResidentAlgorithm, ResidentTuneConfig,
};
#[derive(Debug, Clone)]
pub struct PreparedCpuConfig {
    pub contexts: usize,
    pub arena_budget_per_context: usize,
    pub scratch_budget_per_context: usize,
    pub tile_elements: usize,
    pub workers_per_context: usize,
    pub worker_queue_capacity: usize,
    /// Explicit strict native packed constant RHS. Cache budget is per
    /// context, separate from arena/tile scratch; None preserves the
    /// original structural prepared CPU execution route.
    pub packed_rhs: Option<PreparedPackedConfig>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuArenaTrace {
    pub context_index: usize,
    pub prepared_hit: bool,
    pub run_index: usize,
    pub arena_requested_bytes: usize,
    pub arena_physical_capacity_bytes: usize,
    pub arena_lifetime_new_allocations: u64,
    pub arena_new_allocations_this_run: u64,
    pub physical_slot_reassignments: usize,
    pub scratch_peak_capacity_bytes: usize,
    pub scratch_preflight_bound_bytes: usize,
    pub input_scalar_capacity_bytes: usize,
    pub output_scalar_capacity_bytes: usize,
    pub configured_workers: usize,
    pub distinct_workers_used: usize,
    pub tiles_executed: usize,
    pub resident_rhs_count: usize,
    pub resident_rhs_allocations: usize,
    pub resident_rhs_capacity_bytes: usize,
    /// Execution phase allocations, excludes context preparation.
    pub resident_rhs_cache_allocations_this_run: usize,
    /// Actual nonempty packed allocations on a cold context replacement.
    pub resident_rhs_allocations_this_job: usize,
    pub packed_simd_groups: usize,
    pub packed_multirow_blocks: usize,
    pub packed_scalar_elements: usize,
    pub packed_k_panels: usize,
    pub fused_post_ops: usize,
    pub fused_post_op_values: usize,
    pub epilogue_constant_capacity_bytes: usize,
    pub tuner_scratch_reservation_bytes: usize,
    pub tuner_peak_trial_capacity_bytes: usize,
    pub tuner_hits: usize,
    pub tuner_misses: usize,
    pub tuned_single_row_tiles: usize,
    pub tuned_multirow_tiles: usize,
    pub tuned_blocked_tiles: usize,
}
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Explicit strict prepared CPU executor, disabled by default.
    pub prepared_cpu: Option<PreparedCpuConfig>,
    /// Separate explicit opt-in. Existing prepared CPU callers retain the
    /// original route. Fusion costs share packed_rhs max_cache_bytes;
    /// tuner trials share scratch_budget_per_context.
    pub prepared_cpu_optimization: Option<PackedExecutionOptions>,
    pub host_pool: aixr_memory::PoolConfig,
    pub workers: usize,
    pub max_inflight: usize,
    pub max_session_inflight: usize,
    pub max_sessions: usize,
    pub max_events: usize,
    pub max_output_handles: usize,
    pub graph_limits: Limits,
    /// Optional explicitly selected Vulkan adapters. Empty by default.
    pub vulkan_devices: Vec<VulkanDeviceConfig>,
    /// Conservative cumulative graph value bytes. Actual W1 core temporaries
    /// are not allocated from the host pool; this is admission, not RSS.
    pub max_graph_logical_bytes: usize,
}
impl RuntimeConfig {
    pub fn bounded(host_bytes: usize, workers: usize) -> Self {
        Self {
            prepared_cpu: None,
            prepared_cpu_optimization: None,
            host_pool: aixr_memory::PoolConfig::bounded(host_bytes),
            workers,
            max_inflight: workers.saturating_mul(4).max(1),
            max_session_inflight: workers.saturating_mul(2).max(1),
            max_sessions: 64,
            max_events: 1024,
            max_output_handles: 2048,
            graph_limits: Limits::default(),
            vulkan_devices: Vec::new(),
            max_graph_logical_bytes: host_bytes,
        }
    }
    pub(crate) fn validate(&self) -> Result<()> {
        if self.workers == 0
            || self.workers > 64
            || self.max_inflight == 0
            || self.workers > self.max_inflight
            || self.max_session_inflight == 0
            || self.max_session_inflight > self.max_inflight
            || self.max_sessions == 0
            || self.max_events < self.max_inflight
            || self.max_output_handles == 0
        {
            return Err(Error::InvalidConfig(
                "invalid worker, queue, session or record limit",
            ));
        }
        if let Some(options) = self.prepared_cpu_optimization {
            let Some(p) = &self.prepared_cpu else {
                return Err(Error::InvalidConfig(
                    "CPU optimizations require prepared CPU",
                ));
            };
            if p.packed_rhs.is_none()
                || options.validate().is_err()
                || options
                    .tuning
                    .is_some_and(|t| t.max_trial_scratch_bytes >= p.scratch_budget_per_context)
            {
                return Err(Error::InvalidConfig(
                    "invalid packed CPU optimization or scratch reservation",
                ));
            }
        }
        if let Some(p) = &self.prepared_cpu {
            if p.contexts == 0
                || p.contexts > self.workers
                || p.workers_per_context == 0
                || p.workers_per_context > 64
                || p.worker_queue_capacity == 0
                || p.tile_elements == 0
                || p.arena_budget_per_context == 0
                || p.scratch_budget_per_context == 0
                || p.contexts
                    .checked_mul(p.workers_per_context)
                    .is_none_or(|n| n > 128)
                || p.contexts.checked_mul(p.arena_budget_per_context).is_none()
                || p.contexts
                    .checked_mul(p.scratch_budget_per_context)
                    .is_none()
                || p.packed_rhs.is_some_and(|packing| {
                    packing.kernel == PreparedKernelPolicy::Avx2Fma
                        || p.arena_budget_per_context
                            .checked_add(p.scratch_budget_per_context)
                            .and_then(|bytes| bytes.checked_add(packing.max_cache_bytes))
                            .and_then(|bytes| bytes.checked_mul(p.contexts))
                            .is_none()
                })
            {
                return Err(Error::InvalidConfig(
                    "invalid prepared CPU context, worker or memory limit",
                ));
            }
        }
        let mut seen = std::collections::BTreeSet::new();
        for v in &self.vulkan_devices {
            if !seen.insert(v.adapter_index)
                || v.max_inflight == 0
                || v.max_contexts == 0
                || v.max_contexts > v.max_inflight
                || v.max_contexts > self.workers
                || v.max_inflight > self.max_inflight
                || v.constant_cache_entries_per_context > 4096
                || v.constant_cache_bytes_per_context
                    .checked_mul(v.max_contexts)
                    .is_none()
            {
                return Err(Error::InvalidConfig(
                    "duplicate adapter or invalid per-device queue/context limit",
                ));
            }
        }
        Ok(())
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    InvalidConfig(&'static str),
    Shutdown,
    ForeignHandle,
    StaleSession,
    StaleEvent,
    StaleOutput,
    UnsupportedDevice(String),
    Busy {
        resource: &'static str,
        limit: usize,
    },
    Overflow,
    GraphValidation(String),
    GraphExecution(String),
    GraphUnsupported(String),
    AdapterChanged(String),
    Memory(aixr_memory::Error),
    Timeout,
    EventNotTerminal,
    WorkerSpawn(String),
    WorkerPanicked,
    Internal(&'static str),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(s) => write!(f, "invalid runtime config: {s}"),
            Self::Shutdown => write!(f, "runtime is shutting down"),
            Self::ForeignHandle => write!(f, "handle belongs to a different session or runtime"),
            Self::StaleSession => write!(f, "session is closed or stale"),
            Self::StaleEvent => write!(f, "event is absent or stale"),
            Self::StaleOutput => write!(f, "output is absent or stale"),
            Self::UnsupportedDevice(d) => write!(f, "unsupported device: {d}"),
            Self::Busy { resource, limit } => write!(f, "{resource} capacity {limit} reached"),
            Self::Overflow => write!(f, "runtime arithmetic overflow"),
            Self::GraphValidation(s) => write!(f, "graph validation: {s}"),
            Self::GraphExecution(s) => write!(f, "graph execution: {s}"),
            Self::GraphUnsupported(s) => write!(f, "graph unsupported: {s}"),
            Self::AdapterChanged(s) => write!(f, "Vulkan adapter identity changed: {s}"),
            Self::Memory(e) => write!(f, "memory: {e}"),
            Self::Timeout => write!(f, "event wait timed out"),
            Self::EventNotTerminal => write!(f, "event still running or queued"),
            Self::WorkerSpawn(s) => write!(f, "worker creation failed: {s}"),
            Self::WorkerPanicked => write!(f, "execution worker panicked"),
            Self::Internal(s) => write!(f, "runtime invariant: {s}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<aixr_memory::Error> for Error {
    fn from(e: aixr_memory::Error) -> Self {
        Self::Memory(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputInfo {
    pub id: OutputId,
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: FloatType,
    pub logical_bytes: usize,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobPhase {
    Queued,
    Running,
    Succeeded(Vec<OutputInfo>),
    Failed(Error),
    Cancelled,
}
impl JobPhase {
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Succeeded(_) | Self::Failed(_) | Self::Cancelled)
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeTrace {
    pub backend: &'static str,
    pub device: String,
    pub id: String,
    pub operation: &'static str,
    pub timing_scope: &'static str,
    pub actual_host_wall_ns: u128,
}
/// Backward compatible name for CPU callers.
pub type CpuNodeTrace = NodeTrace;
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventTrace {
    pub cpu_arena: Option<CpuArenaTrace>,
    pub requested_backend: &'static str,
    pub requested_adapter: Option<VulkanAdapterInfo>,
    pub vulkan: Option<VulkanExecutionTrace>,
    pub submitted_ns: u128,
    pub admitted_ns: u128,
    pub started_ns: Option<u128>,
    pub finished_ns: Option<u128>,
    pub worker: Option<usize>,
    /// Actual backend graph host-wall measurement returned by aixr-graph (not GPU timestamps).
    pub graph_wall_ns: Option<u128>,
    pub input_capacity_bytes: usize,
    pub output_capacity_bytes: usize,
    /// Reservation charge for cumulative graph value bytes; not physically backed.
    pub admission_charge_bytes: usize,
    pub logical_graph_bytes: usize,
    pub nodes: Vec<NodeTrace>,
}
impl EventTrace {
    pub fn queue_wait_ns(&self) -> Option<u128> {
        self.started_ns.map(|s| s.saturating_sub(self.admitted_ns))
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventStatus {
    pub event: EventId,
    pub device: DeviceId,
    pub phase: JobPhase,
    pub cancel_requested: bool,
    pub trace: EventTrace,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelResult {
    CancelledQueued,
    RequestedRunning,
    AlreadyTerminal,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeStats {
    pub dispatch_paused: bool,
    pub sessions: usize,
    pub closing_sessions: usize,
    /// Both floating/Vulkan and typed CPU jobs in the common dispatch queues.
    pub queued: usize,
    pub running: usize,
    /// Includes unused reserved typed jobs in addition to queued/running jobs.
    pub inflight: usize,
    /// Includes all retained typed job records, even after result transfer.
    pub event_records: usize,
    /// Floating output handles plus retained typed successful output slots.
    pub outputs: usize,
    pub reserved_output_handles: usize,
    pub completed_jobs: u64,
    pub failed_jobs: u64,
    pub cancelled_jobs: u64,
    pub rejected_submissions: u64,
    pub host_pool: aixr_memory::PoolStats,
}
