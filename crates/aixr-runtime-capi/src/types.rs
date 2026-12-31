use crate::error::*;
use aixr_graph::schema::FloatType;
use aixr_runtime as rt;

macro_rules! handle {
    ($name:ident) => {
        #[repr(C)]
        #[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord)]
        pub struct $name {
            pub token: u64,
        }
    };
}
handle!(RuntimeId);
handle!(SessionId);
handle!(JobId);
handle!(ResultId);
pub const CPU: u32 = 1;
pub const F32: u32 = 1;
pub const F64: u32 = 2;
pub const FORMAT_NONE: u32 = 0;
pub const FORMAT_JSON: u32 = 1;
pub const FORMAT_SAFETENSORS: u32 = 2;
pub const QUEUED: u32 = 1;
pub const RUNNING: u32 = 2;
pub const SUCCEEDED: u32 = 3;
pub const FAILED: u32 = 4;
pub const CANCELLED: u32 = 5;
pub const CANCELLED_QUEUED: u32 = 1;
pub const CANCEL_REQUESTED: u32 = 2;
pub const ALREADY_TERMINAL: u32 = 3;
pub fn dtype(t: FloatType) -> u32 {
    match t {
        FloatType::F32 => F32,
        FloatType::F64 => F64,
    }
}
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    pub struct_size: usize,
    pub host_pool_budget_bytes: usize,
    pub workers: usize,
    pub max_inflight: usize,
    pub max_session_inflight: usize,
    pub max_sessions: usize,
    pub max_events: usize,
    pub max_output_handles: usize,
    pub max_graph_bytes: usize,
    pub max_input_bytes: usize,
    pub max_header_bytes: usize,
    pub max_inputs: usize,
    pub max_nodes: usize,
    pub max_outputs: usize,
    pub max_rank: usize,
    pub max_dim: usize,
    pub max_elements: usize,
    pub max_total_elements: usize,
    pub max_scalar_work: u64,
    pub max_graph_logical_bytes: usize,
}
impl Default for Config {
    fn default() -> Self {
        let host = 128 * 1024 * 1024;
        let workers = 2;
        let r = rt::RuntimeConfig::bounded(host, workers);
        let l = r.graph_limits;
        Self {
            struct_size: std::mem::size_of::<Self>(),
            host_pool_budget_bytes: host,
            workers,
            max_inflight: r.max_inflight,
            max_session_inflight: r.max_session_inflight,
            max_sessions: r.max_sessions,
            max_events: r.max_events,
            max_output_handles: r.max_output_handles,
            max_graph_bytes: l.graph_file_bytes,
            max_input_bytes: l.input_file_bytes,
            max_header_bytes: l.header_bytes,
            max_inputs: l.max_inputs,
            max_nodes: l.max_nodes,
            max_outputs: l.max_outputs,
            max_rank: l.max_rank,
            max_dim: l.max_dim,
            max_elements: l.max_elements,
            max_total_elements: l.max_total_elements,
            max_scalar_work: l.max_scalar_work,
            max_graph_logical_bytes: r.max_graph_logical_bytes,
        }
    }
}
impl Config {
    pub(crate) fn native(self) -> Result<rt::RuntimeConfig> {
        if self.struct_size != std::mem::size_of::<Self>() {
            return Err(err(ABI_MISMATCH, "runtime config size mismatch"));
        }
        let d = Self::default();
        macro_rules! limit {($($f:ident),+)=>{if $(self.$f==0||self.$f>d.$f)||+{return Err(err(INVALID,"graph limits must be positive and no larger than defaults"));}}}
        limit!(
            max_sessions,
            max_events,
            max_output_handles,
            max_graph_bytes,
            max_input_bytes,
            max_header_bytes,
            max_inputs,
            max_nodes,
            max_outputs,
            max_rank,
            max_dim,
            max_elements,
            max_total_elements,
            max_scalar_work
        );
        if self.host_pool_budget_bytes == 0
            || self.host_pool_budget_bytes > 2 * 1024 * 1024 * 1024usize
            || self.workers == 0
            || self.workers > 16
            || self.max_inflight < self.workers
            || self.max_inflight > 256
            || self.max_session_inflight == 0
            || self.max_session_inflight > self.max_inflight
            || self.max_events < self.max_inflight
            || self.max_graph_logical_bytes == 0
            || self.max_graph_logical_bytes > self.host_pool_budget_bytes
        {
            return Err(err(INVALID, "invalid bounded runtime/worker/queue config"));
        }
        let mut r = rt::RuntimeConfig::bounded(self.host_pool_budget_bytes, self.workers);
        r.max_inflight = self.max_inflight;
        r.max_session_inflight = self.max_session_inflight;
        r.max_sessions = self.max_sessions;
        r.max_events = self.max_events;
        r.max_output_handles = self.max_output_handles;
        r.max_graph_logical_bytes = self.max_graph_logical_bytes;
        r.graph_limits = aixr_graph::Limits {
            graph_file_bytes: self.max_graph_bytes,
            input_file_bytes: self.max_input_bytes,
            header_bytes: self.max_header_bytes,
            max_inputs: self.max_inputs,
            max_nodes: self.max_nodes,
            max_outputs: self.max_outputs,
            max_rank: self.max_rank,
            max_dim: self.max_dim,
            max_elements: self.max_elements,
            max_total_elements: self.max_total_elements,
            max_scalar_work: self.max_scalar_work,
        };
        Ok(r)
    }
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeInfo {
    pub queued: usize,
    pub running: usize,
    pub inflight: usize,
    pub sessions: usize,
    pub closing_sessions: usize,
    pub event_records: usize,
    pub outputs: usize,
    pub reserved_output_handles: usize,
    pub completed_jobs: u64,
    pub failed_jobs: u64,
    pub cancelled_jobs: u64,
    pub rejected_submissions: u64,
    pub host_charged_bytes: usize,
    pub host_physical_capacity_bytes: usize,
    pub host_cached_capacity_bytes: usize,
    pub host_live_capacity_bytes: usize,
    pub host_reserved_charge_bytes: usize,
    pub dispatch_paused: u8,
}
impl From<rt::RuntimeStats> for RuntimeInfo {
    fn from(r: rt::RuntimeStats) -> Self {
        let p = r.host_pool;
        Self {
            queued: r.queued,
            running: r.running,
            inflight: r.inflight,
            sessions: r.sessions,
            closing_sessions: r.closing_sessions,
            event_records: r.event_records,
            outputs: r.outputs,
            reserved_output_handles: r.reserved_output_handles,
            completed_jobs: r.completed_jobs,
            failed_jobs: r.failed_jobs,
            cancelled_jobs: r.cancelled_jobs,
            rejected_submissions: r.rejected_submissions,
            host_charged_bytes: p.charged_bytes(),
            host_physical_capacity_bytes: p.physical_capacity_bytes(),
            host_cached_capacity_bytes: p.cached_capacity_bytes,
            host_live_capacity_bytes: p.live_capacity_bytes,
            host_reserved_charge_bytes: p.reserved_charge_bytes,
            dispatch_paused: u8::from(r.dispatch_paused),
        }
    }
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JobInfo {
    pub phase: u32,
    pub backend: u32,
    pub failure_status: Status,
    pub output_count: usize,
    pub node_count: usize,
    pub cancel_requested: u8,
    pub has_started: u8,
    pub has_finished: u8,
    pub has_graph_wall: u8,
    pub submitted_ns: u64,
    pub admitted_ns: u64,
    pub started_ns: u64,
    pub finished_ns: u64,
    pub graph_wall_ns: u64,
    pub input_capacity_bytes: usize,
    pub output_capacity_bytes: usize,
    pub admission_charge_bytes: usize,
    pub graph_logical_bytes: usize,
}
fn as_u64(n: u128) -> Result<u64> {
    u64::try_from(n).map_err(|_| err(OVERFLOW, "runtime timestamp overflow"))
}
impl TryFrom<&rt::EventStatus> for JobInfo {
    type Error = Error;
    fn try_from(s: &rt::EventStatus) -> Result<Self> {
        let (phase, output_count, failure_status) = match &s.phase {
            rt::JobPhase::Queued => (QUEUED, 0, OK),
            rt::JobPhase::Running => (RUNNING, 0, OK),
            rt::JobPhase::Succeeded(v) => (SUCCEEDED, v.len(), OK),
            rt::JobPhase::Failed(e) => (FAILED, 0, Error::from(e.clone()).code),
            rt::JobPhase::Cancelled => (CANCELLED, 0, OK),
        };
        let t = &s.trace;
        let backend = if let Some(adapter) = &t.requested_adapter {
            if adapter.physical_gpu {
                2
            } else if adapter.software_cpu {
                3
            } else {
                return Err(err(INTERNAL, "unexpected runtime adapter kind"));
            }
        } else {
            if !matches!(
                t.requested_backend,
                "aixr-core native CPU" | "aixr-execution-plan native CPU arena"
            ) || t.vulkan.is_some()
            {
                return Err(err(INTERNAL, "unexpected runtime event backend"));
            }
            CPU
        };
        Ok(Self {
            phase,
            backend,
            failure_status,
            output_count,
            node_count: t.nodes.len(),
            cancel_requested: u8::from(s.cancel_requested),
            has_started: u8::from(t.started_ns.is_some()),
            has_finished: u8::from(t.finished_ns.is_some()),
            has_graph_wall: u8::from(t.graph_wall_ns.is_some()),
            submitted_ns: as_u64(t.submitted_ns)?,
            admitted_ns: as_u64(t.admitted_ns)?,
            started_ns: as_u64(t.started_ns.unwrap_or(0))?,
            finished_ns: as_u64(t.finished_ns.unwrap_or(0))?,
            graph_wall_ns: as_u64(t.graph_wall_ns.unwrap_or(0))?,
            input_capacity_bytes: t.input_capacity_bytes,
            output_capacity_bytes: t.output_capacity_bytes,
            admission_charge_bytes: t.admission_charge_bytes,
            graph_logical_bytes: t.logical_graph_bytes,
        })
    }
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OutputInfo {
    pub dtype: u32,
    pub rank: usize,
    pub elements: usize,
    pub logical_bytes: usize,
    pub capacity_bytes: usize,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeInfo {
    pub actual_host_wall_ns: u64,
}
impl TryFrom<&rt::NodeTrace> for NodeInfo {
    type Error = Error;
    fn try_from(n: &rt::NodeTrace) -> Result<Self> {
        Ok(Self {
            actual_host_wall_ns: as_u64(n.actual_host_wall_ns)?,
        })
    }
}
