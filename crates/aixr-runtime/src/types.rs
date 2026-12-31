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
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceInfo {
    pub id: DeviceId,
    pub kind: DeviceKind,
    pub backend: &'static str,
    pub workers: usize,
    pub host_pool_budget_bytes: usize,
    pub supported_dtypes: [FloatType; 2],
}
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub host_pool: aixr_memory::PoolConfig,
    pub workers: usize,
    pub max_inflight: usize,
    pub max_session_inflight: usize,
    pub max_sessions: usize,
    pub max_events: usize,
    pub max_output_handles: usize,
    pub graph_limits: Limits,
    /// Conservative cumulative graph value bytes. Actual W1 core temporaries
    /// are not allocated from the host pool; this is admission, not RSS.
    pub max_graph_logical_bytes: usize,
}
impl RuntimeConfig {
    pub fn bounded(host_bytes: usize, workers: usize) -> Self {
        Self {
            host_pool: aixr_memory::PoolConfig::bounded(host_bytes),
            workers,
            max_inflight: workers.saturating_mul(4).max(1),
            max_session_inflight: workers.saturating_mul(2).max(1),
            max_sessions: 64,
            max_events: 1024,
            max_output_handles: 2048,
            graph_limits: Limits::default(),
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
            Self::Memory(e) => write!(f, "memory: {e}"),
            Self::Timeout => write!(f, "event wait timed out"),
            Self::EventNotTerminal => write!(f, "event still running or queued"),
            Self::WorkerSpawn(s) => write!(f, "worker creation failed: {s}"),
            Self::WorkerPanicked => write!(f, "CPU worker panicked"),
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
pub struct CpuNodeTrace {
    pub id: String,
    pub operation: &'static str,
    pub timing_scope: &'static str,
    pub actual_host_wall_ns: u128,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventTrace {
    pub submitted_ns: u128,
    pub admitted_ns: u128,
    pub started_ns: Option<u128>,
    pub finished_ns: Option<u128>,
    pub worker: Option<usize>,
    /// Actual native graph CPU wall measurement returned by aixr-graph.
    pub graph_wall_ns: Option<u128>,
    pub input_capacity_bytes: usize,
    pub output_capacity_bytes: usize,
    /// Reservation charge for cumulative graph value bytes; not physically backed.
    pub admission_charge_bytes: usize,
    pub logical_graph_bytes: usize,
    pub nodes: Vec<CpuNodeTrace>,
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
    pub queued: usize,
    pub running: usize,
    pub inflight: usize,
    pub event_records: usize,
    pub outputs: usize,
    pub reserved_output_handles: usize,
    pub completed_jobs: u64,
    pub failed_jobs: u64,
    pub cancelled_jobs: u64,
    pub rejected_submissions: u64,
    pub host_pool: aixr_memory::PoolStats,
}
