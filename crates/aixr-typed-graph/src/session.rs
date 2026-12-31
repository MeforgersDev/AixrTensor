//! Reusable typed graph session atop the persistent bounded native CPU pool.
//! Jobs own their input payloads, use one prevalidated graph, and publish only
//! complete successful results. This is a job-level executor, not a node-parallel
//! replacement for the existing generic graph/runtime.
use crate::{
    execute::{execute_checked, validate_external},
    ExecutionReport, Graph, GraphError, Limits, TensorSet, ValidatedGraph,
};
use aixr_cpu_executor::{CancellationToken, CpuPool, ExecutorError, PoolConfig};
use serde::Serialize;
use std::{
    fmt,
    sync::{Arc, Mutex, MutexGuard},
};

#[derive(Debug, Clone, Copy)]
pub struct SessionConfig {
    pub workers: PoolConfig,
    pub max_inflight_jobs: usize,
    pub max_inflight_logical_bytes: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LogicalReservation {
    /// Declared logical bytes of all graph-native values (including views).
    pub native_graph_bytes: usize,
    /// Owned external typed input logical bytes, separate from native copies.
    pub external_input_bytes: usize,
    /// Owned returned typed output logical bytes, separate from native values.
    pub output_bytes: usize,
    pub total_bytes: usize,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionError {
    InvalidConfig(&'static str),
    Overflow,
    Preflight(GraphError),
    InvalidInput(GraphError),
    Execution(GraphError),
    Cancelled,
    Capacity {
        requested_bytes: usize,
        inflight_bytes: usize,
        max_bytes: usize,
        inflight_jobs: usize,
        max_jobs: usize,
    },
    Executor(ExecutorError),
    Internal(&'static str),
}
impl fmt::Display for SessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self{
            Self::InvalidConfig(s)=>write!(f,"invalid session configuration: {s}"),
            Self::Overflow=>f.write_str("session size or job identity overflow"),
            Self::Preflight(e)=>write!(f,"graph preflight: {e}"),
            Self::InvalidInput(e)=>write!(f,"job input: {e}"),
            Self::Execution(e)=>write!(f,"job execution: {e}"),
            Self::Cancelled=>f.write_str("job cancelled"),
            Self::Capacity{requested_bytes,inflight_bytes,max_bytes,inflight_jobs,max_jobs}=>write!(f,"session admission capacity exceeded: requested {requested_bytes}, inflight {inflight_bytes}/{max_bytes} logical bytes, {inflight_jobs}/{max_jobs} jobs"),
            Self::Executor(e)=>write!(f,"job executor: {e}"),
            Self::Internal(s)=>write!(f,"session invariant: {s}"),
        }
    }
}
impl std::error::Error for SessionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Preflight(e) | Self::InvalidInput(e) | Self::Execution(e) => Some(e),
            Self::Executor(e) => Some(e),
            _ => None,
        }
    }
}
pub type SessionResult<T> = std::result::Result<T, SessionError>;
#[derive(Debug, Serialize)]
pub struct JobReport {
    pub job_id: u64,
    pub worker_thread: String,
    pub logical_reservation: LogicalReservation,
    pub execution: ExecutionReport,
}
/// Admission counters describe only this session. Lifetime counters saturate,
/// job IDs instead fail before wrapping. Worker snapshots may lag result
/// delivery momentarily because completion bookkeeping follows send.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct SessionStats {
    pub inflight_jobs: usize,
    pub inflight_logical_bytes: usize,
    pub peak_inflight_jobs: usize,
    pub peak_inflight_logical_bytes: usize,
    pub admitted_jobs: u64,
    pub successful_jobs: u64,
    pub failed_jobs: u64,
    pub cancelled_jobs: u64,
    pub rejected_capacity: u64,
    pub rejected_input: u64,
    pub cancelled_before_admission: u64,
    pub worker_submitted: usize,
    pub worker_completed_snapshot: usize,
    pub worker_panicked: usize,
    pub worker_peak_queued: usize,
}
#[derive(Default)]
struct Admission {
    stats: SessionStats,
    next_id: u64,
}
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
fn add(a: usize, b: usize) -> SessionResult<usize> {
    a.checked_add(b).ok_or(SessionError::Overflow)
}
pub fn reservation(g: &ValidatedGraph) -> SessionResult<LogicalReservation> {
    let mut external = 0usize;
    let mut output = 0usize;
    for inp in &g.graph.inputs {
        if inp.constant.is_none() {
            external = add(external, g.values[&inp.id].logical_bytes)?;
        }
    }
    for id in &g.graph.outputs {
        output = add(output, g.values[id].logical_bytes)?;
    }
    let native = g.total_logical_bytes();
    Ok(LogicalReservation {
        native_graph_bytes: native,
        external_input_bytes: external,
        output_bytes: output,
        total_bytes: add(add(native, external)?, output)?,
    })
}
#[derive(Clone, Copy)]
enum Outcome {
    Success,
    Failure,
    Cancelled,
}
struct Permit<'a> {
    admission: &'a Mutex<Admission>,
    bytes: usize,
    id: u64,
    outcome: Outcome,
}
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut a = lock(self.admission);
        a.stats.inflight_jobs -= 1;
        a.stats.inflight_logical_bytes -= self.bytes;
        let counter = match self.outcome {
            Outcome::Success => &mut a.stats.successful_jobs,
            Outcome::Failure => &mut a.stats.failed_jobs,
            Outcome::Cancelled => &mut a.stats.cancelled_jobs,
        };
        *counter = counter.saturating_add(1);
    }
}
pub struct TypedSession {
    graph: Arc<ValidatedGraph>,
    pool: CpuPool,
    config: SessionConfig,
    reservation: LogicalReservation,
    admission: Mutex<Admission>,
}
impl TypedSession {
    /// Validates and snapshots the graph once, then starts persistent workers.
    /// A job that cannot fit even in an idle session is rejected at creation.
    pub fn new(g: &Graph, l: &Limits, config: SessionConfig) -> SessionResult<Self> {
        let window = add(config.workers.workers, config.workers.queue_capacity)?;
        if config.max_inflight_jobs == 0 || config.max_inflight_jobs > window {
            return Err(SessionError::InvalidConfig(
                "max inflight jobs must be in 1..=workers+queue capacity",
            ));
        }
        let graph = Arc::new(crate::validate(g, l).map_err(SessionError::Preflight)?);
        let reservation = reservation(&graph)?;
        if reservation.total_bytes > config.max_inflight_logical_bytes {
            return Err(SessionError::InvalidConfig(
                "one validated job exceeds logical admission budget",
            ));
        }
        let pool = CpuPool::new(config.workers).map_err(SessionError::Executor)?;
        Ok(Self {
            graph,
            pool,
            config,
            reservation,
            admission: Mutex::new(Admission::default()),
        })
    }
    pub fn graph(&self) -> &ValidatedGraph {
        &self.graph
    }
    pub fn reservation(&self) -> LogicalReservation {
        self.reservation
    }
    pub fn config(&self) -> SessionConfig {
        self.config
    }
    pub fn stats(&self) -> SessionStats {
        let mut s = lock(&self.admission).stats;
        let w = self.pool.stats();
        s.worker_submitted = w.submitted;
        s.worker_completed_snapshot = w.completed;
        s.worker_panicked = w.panicked;
        s.worker_peak_queued = w.peak_queued;
        s
    }
    fn admit(&self, cancel: &CancellationToken) -> SessionResult<Permit<'_>> {
        let mut a = lock(&self.admission);
        if cancel.is_cancelled() {
            a.stats.cancelled_before_admission =
                a.stats.cancelled_before_admission.saturating_add(1);
            return Err(SessionError::Cancelled);
        }
        let bytes = self.reservation.total_bytes;
        if a.stats.inflight_jobs >= self.config.max_inflight_jobs
            || bytes > self.config.max_inflight_logical_bytes - a.stats.inflight_logical_bytes
        {
            a.stats.rejected_capacity = a.stats.rejected_capacity.saturating_add(1);
            return Err(SessionError::Capacity {
                requested_bytes: bytes,
                inflight_bytes: a.stats.inflight_logical_bytes,
                max_bytes: self.config.max_inflight_logical_bytes,
                inflight_jobs: a.stats.inflight_jobs,
                max_jobs: self.config.max_inflight_jobs,
            });
        }
        let id = a.next_id.checked_add(1).ok_or(SessionError::Overflow)?;
        a.next_id = id;
        a.stats.admitted_jobs = a.stats.admitted_jobs.saturating_add(1);
        a.stats.inflight_jobs += 1;
        a.stats.inflight_logical_bytes += bytes;
        a.stats.peak_inflight_jobs = a.stats.peak_inflight_jobs.max(a.stats.inflight_jobs);
        a.stats.peak_inflight_logical_bytes = a
            .stats
            .peak_inflight_logical_bytes
            .max(a.stats.inflight_logical_bytes);
        Ok(Permit {
            admission: &self.admission,
            bytes,
            id,
            outcome: Outcome::Failure,
        })
    }
    /// Synchronous submit of an owned external payload. Concurrent callers
    /// can submit independently; admission is non-waiting and rejects excess.
    /// Once admitted the pool may wait for a queue slot, with cancellation
    /// checks. All admitted work is drained before returning.
    pub fn run(&self, external: TensorSet, cancel: &CancellationToken) -> SessionResult<JobReport> {
        if let Err(e) = validate_external(&self.graph, &external, Some(cancel)) {
            let mut a = lock(&self.admission);
            if cancel.is_cancelled() {
                a.stats.cancelled_before_admission =
                    a.stats.cancelled_before_admission.saturating_add(1);
                return Err(SessionError::Cancelled);
            }
            a.stats.rejected_input = a.stats.rejected_input.saturating_add(1);
            return Err(SessionError::InvalidInput(e));
        }
        let mut permit = self.admit(cancel)?;
        // One-shot payload holder ensures input memory is relinquished before
        // admission is released even if the pool skips a cancelled callback.
        let payload = Arc::new(Mutex::new(Some(external)));
        let worker_payload = payload.clone();
        let graph = self.graph.clone();
        let executed = self.pool.map_tiles(1, 1, cancel, move |_, token| {
            let input = lock(&worker_payload)
                .take()
                .ok_or_else(|| ExecutorError::Task("job input already consumed".into()))?;
            let result = execute_checked(&graph, &input, Some(token));
            drop(input);
            let worker = std::thread::current();
            Ok((result, format!("{:?}", worker.id())))
        });
        // map_tiles drains accepted callbacks before return, but may still
        // hold callback Arc handles momentarily. Clear any unconsumed payload.
        drop(lock(&payload).take());
        let mut completed = match executed {
            Ok(v) => v,
            Err(ExecutorError::Cancelled) => {
                permit.outcome = Outcome::Cancelled;
                return Err(SessionError::Cancelled);
            }
            Err(e) => return Err(SessionError::Executor(e)),
        };
        let (result, worker_thread) = completed
            .pop()
            .ok_or(SessionError::Internal("missing worker result"))?;
        if !completed.is_empty() {
            return Err(SessionError::Internal("unexpected worker result count"));
        }
        if cancel.is_cancelled() {
            permit.outcome = Outcome::Cancelled;
            return Err(SessionError::Cancelled);
        }
        let execution = result.map_err(SessionError::Execution)?;
        // Publication linearizes at this last cancellation check. Returned
        // owned result is no longer counted as in-flight after permit drops.
        if cancel.is_cancelled() {
            permit.outcome = Outcome::Cancelled;
            return Err(SessionError::Cancelled);
        }
        permit.outcome = Outcome::Success;
        Ok(JobReport {
            job_id: permit.id,
            worker_thread,
            logical_reservation: self.reservation,
            execution,
        })
    }
    /// Consume session, close its native worker queue and join all workers.
    pub fn shutdown(self) -> SessionResult<()> {
        self.pool.shutdown().map_err(SessionError::Executor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn session(max_jobs: usize, max_bytes: usize) -> TypedSession {
        let graph: Graph = serde_json::from_str(include_str!("../fixtures/session.json")).unwrap();
        TypedSession::new(
            &graph,
            &Limits::default(),
            SessionConfig {
                workers: PoolConfig {
                    workers: 1,
                    queue_capacity: 1,
                },
                max_inflight_jobs: max_jobs,
                max_inflight_logical_bytes: max_bytes,
            },
        )
        .unwrap()
    }
    #[test]
    fn byte_and_job_caps_are_independent_and_raii_releases() {
        for (jobs, bytes) in [(2, 96), (1, 192)] {
            let s = session(jobs, bytes);
            let token = CancellationToken::new();
            let permit = s.admit(&token).unwrap();
            let e = s.admit(&token).err().expect("second admission must fail");
            assert!(matches!(
                e,
                SessionError::Capacity {
                    requested_bytes: 96,
                    inflight_bytes: 96,
                    inflight_jobs: 1,
                    ..
                }
            ));
            drop(permit);
            let permit = s.admit(&token).unwrap();
            assert_eq!(permit.id, 2);
            drop(permit);
            let st = s.stats();
            assert_eq!(st.inflight_jobs, 0);
            assert_eq!(st.inflight_logical_bytes, 0);
            assert_eq!(st.rejected_capacity, 1);
        }
    }
}
