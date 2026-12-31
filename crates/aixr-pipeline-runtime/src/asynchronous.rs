//! Bounded asynchronous pipeline sessions on one persistent native dispatcher.
//! The synchronous PipelineRuntime serializes complete pipelines; this queue
//! deliberately uses one worker rather than pretending to overlap contexts.
use super::{
    check_inputs, plan, CancellationToken, Pipeline, PipelineLimits, PipelineReport,
    PipelineRuntime, Status, TransferCounters, VulkanRegistration,
};
use aixr_graph::schema::TensorSet;
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    error::Error,
    fmt,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Condvar, Mutex, MutexGuard,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

static NEXT_RUNTIME: AtomicU64 = AtomicU64::new(1);
fn next_runtime() -> Result<u64> {
    loop {
        let current = NEXT_RUNTIME.load(Ordering::Relaxed);
        let next = current.checked_add(1).ok_or(QueueError::Overflow)?;
        if NEXT_RUNTIME
            .compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return Ok(current);
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueueError {
    InvalidConfig(&'static str),
    InvalidSubmission(String),
    QueuePoisoned,
    WorkerSpawn(String),
    Shutdown,
    ForeignHandle,
    StaleSession,
    StaleJob,
    NotTerminal,
    Timeout,
    Overflow,
    Busy {
        resource: &'static str,
        limit: usize,
    },
}
impl fmt::Display for QueueError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(s) => write!(f, "invalid queue configuration: {s}"),
            Self::InvalidSubmission(s) => write!(f, "pipeline admission: {s}"),
            Self::QueuePoisoned => f.write_str("pipeline queue lock poisoned"),
            Self::WorkerSpawn(s) => write!(f, "dispatcher creation: {s}"),
            Self::Shutdown => f.write_str("pipeline queue has shut down"),
            Self::ForeignHandle => f.write_str("handle belongs to another runtime or session"),
            Self::StaleSession => f.write_str("session closed or stale"),
            Self::StaleJob => f.write_str("job released or stale"),
            Self::NotTerminal => f.write_str("job still queued or running"),
            Self::Timeout => f.write_str("job wait timed out; job not cancelled"),
            Self::Overflow => f.write_str("pipeline queue accounting overflow"),
            Self::Busy { resource, limit } => {
                write!(f, "pipeline {resource} capacity {limit} reached")
            }
        }
    }
}
impl Error for QueueError {}
pub type Result<T> = std::result::Result<T, QueueError>;
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(QueueError::Overflow)
}

#[derive(Debug, Clone)]
pub struct QueueLimits {
    pub max_sessions: usize,
    /// Queued + running work, excluding terminal results.
    pub max_inflight: usize,
    pub max_session_inflight: usize,
    /// All retained records, including terminal results.
    pub max_jobs: usize,
    /// Conservative logical tensor payload charges for admitted work plus
    /// retained output copies; not allocator capacity/RSS/VRAM.
    pub max_logical_bytes: usize,
    pub max_session_logical_bytes: usize,
}
impl QueueLimits {
    pub fn bounded(max_logical_bytes: usize) -> Self {
        Self {
            max_sessions: 32,
            max_inflight: 8,
            max_session_inflight: 4,
            max_jobs: 64,
            max_logical_bytes,
            max_session_logical_bytes: max_logical_bytes,
        }
    }
    fn validate(&self) -> Result<()> {
        if self.max_sessions == 0
            || self.max_inflight == 0
            || self.max_session_inflight == 0
            || self.max_session_inflight > self.max_inflight
            || self.max_jobs < self.max_inflight
            || self.max_logical_bytes == 0
            || self.max_session_logical_bytes == 0
            || self.max_session_logical_bytes > self.max_logical_bytes
        {
            return Err(QueueError::InvalidConfig("session/job/byte limits"));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct SessionId {
    runtime: u64,
    sequence: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct JobId {
    runtime: u64,
    session: u64,
    sequence: u64,
}
impl JobId {
    /// Runtime-wide monotonic admission sequence. Ord additionally includes
    /// owner scope, so callers needing admission order use this accessor.
    pub fn sequence(self) -> u64 {
        self.sequence
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}
impl Phase {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelResult {
    CancelledQueued,
    RequestedRunning,
    AlreadyTerminal,
}
#[derive(Debug, Clone, Serialize)]
pub struct JobStatus {
    pub job: JobId,
    pub phase: Phase,
    pub cancel_requested: bool,
    pub error: Option<String>,
    pub submitted_ns: u128,
    pub started_ns: Option<u128>,
    pub finished_ns: Option<u128>,
    /// Admission upper-bound estimate, not actual retained allocation.
    pub admitted_logical_bytes: usize,
    /// Current charge, switched to output payload at successful completion.
    pub charged_logical_bytes: usize,
    pub published_output_count: usize,
    pub actual_transfers: Option<TransferCounters>,
    pub pipeline_run_id: Option<u64>,
}
#[derive(Debug, Serialize)]
pub struct Completion {
    pub status: JobStatus,
    /// Unique owned report moved out of runtime. Caller storage is no longer
    /// charged to this queue. Queued cancellation has no native report.
    pub report: Option<PipelineReport>,
}
#[derive(Debug, Clone, Serialize)]
pub struct QueueStats {
    pub paused: bool,
    pub shutdown: bool,
    pub worker_exited: bool,
    pub open_sessions: usize,
    pub queued: usize,
    pub running: usize,
    pub terminal_records: usize,
    pub active_logical_bytes: usize,
    pub retained_output_logical_bytes: usize,
    pub charged_logical_bytes: usize,
    pub max_logical_bytes: usize,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
}
struct Work {
    id: JobId,
    session: SessionId,
    pipeline: Pipeline,
    inputs: TensorSet,
    token: CancellationToken,
}
struct Record {
    status: JobStatus,
    owner: SessionId,
    token: CancellationToken,
    expected_output_bytes: usize,
    report: Option<PipelineReport>,
}
#[derive(Default)]
struct State {
    open_sessions: BTreeSet<SessionId>,
    records: BTreeMap<JobId, Record>,
    queue: VecDeque<Work>,
    next_session: u64,
    next_job: u64,
    paused: bool,
    shutdown: bool,
    worker_exited: bool,
    completed: u64,
    failed: u64,
    cancelled: u64,
}
impl State {
    fn counts(&self, owner: Option<SessionId>) -> Result<(usize, usize, usize, usize)> {
        let (mut active, mut retained, mut active_bytes, mut retained_bytes) =
            (0usize, 0usize, 0usize, 0usize);
        for record in self
            .records
            .values()
            .filter(|r| owner.is_none_or(|o| o == r.owner))
        {
            if record.status.phase.is_terminal() {
                retained += 1;
                retained_bytes = add(retained_bytes, record.status.charged_logical_bytes)?;
            } else {
                active += 1;
                active_bytes = add(active_bytes, record.status.charged_logical_bytes)?;
            }
        }
        Ok((active, retained, active_bytes, retained_bytes))
    }
}
struct Shared {
    id: u64,
    runtime: PipelineRuntime,
    pipeline_limits: PipelineLimits,
    queue_limits: QueueLimits,
    start: Instant,
    state: Mutex<State>,
    wake: Condvar,
}
impl Shared {
    fn now(&self) -> u128 {
        self.start.elapsed().as_nanos()
    }
    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        self.state.lock().map_err(|_| QueueError::QueuePoisoned)
    }
    fn session(&self, s: &State, id: SessionId) -> Result<()> {
        if id.runtime != self.id {
            return Err(QueueError::ForeignHandle);
        }
        if !s.open_sessions.contains(&id) {
            return Err(QueueError::StaleSession);
        }
        Ok(())
    }
    fn record<'a>(&self, s: &'a State, session: SessionId, job: JobId) -> Result<&'a Record> {
        self.session(s, session)?;
        if job.runtime != self.id || job.session != session.sequence {
            return Err(QueueError::ForeignHandle);
        }
        s.records.get(&job).ok_or(QueueError::StaleJob)
    }
}
/// A reusable queue owns exactly one persistent native dispatcher and the
/// registered PipelineRuntime. Multiple callers can submit concurrently;
// full-pipeline dispatch is deliberately serialized.
pub struct AsyncPipelineRuntime {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}
impl AsyncPipelineRuntime {
    pub fn open(
        registrations: &[VulkanRegistration],
        pipeline_limits: PipelineLimits,
        queue_limits: QueueLimits,
    ) -> Result<Self> {
        queue_limits.validate()?;
        let runtime = PipelineRuntime::open(registrations, &pipeline_limits)
            .map_err(|e| QueueError::InvalidSubmission(e.to_string()))?;
        let shared = Arc::new(Shared {
            id: next_runtime()?,
            runtime,
            pipeline_limits,
            queue_limits,
            start: Instant::now(),
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
        });
        let dispatch = shared.clone();
        let worker = thread::Builder::new()
            .name("aixr-pipeline-dispatch".into())
            .spawn(move || worker(dispatch))
            .map_err(|e| QueueError::WorkerSpawn(e.to_string()))?;
        Ok(Self {
            shared,
            worker: Mutex::new(Some(worker)),
        })
    }
    /// May wait for the current native stage; no scheduler lock is held
    /// while taking context snapshots.
    pub fn staging_pool_stats(&self) -> Result<Vec<super::PipelineStagingStats>> {
        self.shared
            .runtime
            .staging_pool_stats()
            .map_err(|e| QueueError::InvalidSubmission(e.to_string()))
    }
    /// Explicitly purge idle staging buffers without cancelling queued jobs.
    pub fn purge_staging_pool(&self, device_id: &str) -> Result<super::StagingPoolPurge> {
        if self.shared.lock()?.shutdown {
            return Err(QueueError::Shutdown);
        }
        self.shared
            .runtime
            .purge_staging_pool(device_id)
            .map_err(|e| QueueError::InvalidSubmission(e.to_string()))
    }
    /// Snapshot complete native device allocations and cache counters.
    pub fn device_pool_stats(&self) -> Result<Vec<super::PipelineDevicePoolStats>> {
        self.shared
            .runtime
            .device_pool_stats()
            .map_err(|e| QueueError::InvalidSubmission(e.to_string()))
    }
    /// Purge cached native device allocations without cancelling work.
    pub fn purge_device_pool(&self, device_id: &str) -> Result<super::DevicePoolPurge> {
        if self.shared.lock()?.shutdown {
            return Err(QueueError::Shutdown);
        }
        self.shared
            .runtime
            .purge_device_pool(device_id)
            .map_err(|e| QueueError::InvalidSubmission(e.to_string()))
    }
    pub fn suballocation_stats(&self) -> Result<Vec<super::PipelineSuballocationStats>> {
        self.shared
            .runtime
            .suballocation_stats()
            .map_err(|e| QueueError::InvalidSubmission(e.to_string()))
    }
    /// Purge idle shared blocks without cancelling queued future work.
    pub fn purge_suballocation(
        &self,
        device_id: &str,
    ) -> Result<Option<super::SuballocationPurge>> {
        if self.shared.lock()?.shutdown {
            return Err(QueueError::Shutdown);
        }
        self.shared
            .runtime
            .purge_suballocation(device_id)
            .map_err(|e| QueueError::InvalidSubmission(e.to_string()))
    }
    pub fn open_session(&self) -> Result<SessionId> {
        let mut s = self.shared.lock()?;
        if s.shutdown {
            return Err(QueueError::Shutdown);
        }
        if s.open_sessions.len() >= self.shared.queue_limits.max_sessions {
            return Err(QueueError::Busy {
                resource: "session",
                limit: self.shared.queue_limits.max_sessions,
            });
        }
        let id = SessionId {
            runtime: self.shared.id,
            sequence: s.next_session,
        };
        s.next_session = s.next_session.checked_add(1).ok_or(QueueError::Overflow)?;
        s.open_sessions.insert(id);
        Ok(id)
    }
    /// Input ownership transfers to the queue only after full graph/device/
    /// binding validation and bounded logical-byte admission. The estimate
    /// uses 8 bytes per cumulative tensor element (max supported dtype),
    /// including declared inputs and final publication copies.
    pub fn submit(
        &self,
        session: SessionId,
        pipeline: Pipeline,
        inputs: TensorSet,
    ) -> Result<JobId> {
        let submitted = self.shared.now();
        // Precheck handle/shutdown without holding the scheduler lock during
        // potentially expensive native graph preflight.
        {
            let s = self.shared.lock()?;
            self.shared.session(&s, session)?;
            if s.shutdown {
                return Err(QueueError::Shutdown);
            }
        }
        let l = &self.shared.pipeline_limits;
        let p = plan(&pipeline, l).map_err(|e| QueueError::InvalidSubmission(e.to_string()))?;
        self.shared
            .runtime
            .check_devices(&pipeline)
            .map_err(|e| QueueError::InvalidSubmission(e.to_string()))?;
        check_inputs(&pipeline, &inputs, l)
            .map_err(|e| QueueError::InvalidSubmission(e.to_string()))?;
        let work_bytes = p
            .total_elements
            .checked_mul(8)
            .ok_or(QueueError::Overflow)?;
        let charge = work_bytes.max(p.logical_publication_bytes);
        let mut s = self.shared.lock()?;
        self.shared.session(&s, session)?;
        if s.shutdown {
            return Err(QueueError::Shutdown);
        }
        let limits = &self.shared.queue_limits;
        let (global_active, _, active_bytes, retained_bytes) = s.counts(None)?;
        let (local_active, _, local_active_bytes, local_retained_bytes) =
            s.counts(Some(session))?;
        if s.records.len() >= limits.max_jobs {
            return Err(QueueError::Busy {
                resource: "job record",
                limit: limits.max_jobs,
            });
        }
        if global_active >= limits.max_inflight {
            return Err(QueueError::Busy {
                resource: "global inflight",
                limit: limits.max_inflight,
            });
        }
        if local_active >= limits.max_session_inflight {
            return Err(QueueError::Busy {
                resource: "session inflight",
                limit: limits.max_session_inflight,
            });
        }
        if add(add(active_bytes, retained_bytes)?, charge)? > limits.max_logical_bytes {
            return Err(QueueError::Busy {
                resource: "global logical bytes",
                limit: limits.max_logical_bytes,
            });
        }
        if add(add(local_active_bytes, local_retained_bytes)?, charge)?
            > limits.max_session_logical_bytes
        {
            return Err(QueueError::Busy {
                resource: "session logical bytes",
                limit: limits.max_session_logical_bytes,
            });
        }
        let id = JobId {
            runtime: self.shared.id,
            session: session.sequence,
            sequence: s.next_job,
        };
        s.next_job = s.next_job.checked_add(1).ok_or(QueueError::Overflow)?;
        let token = CancellationToken::new();
        let status = JobStatus {
            job: id,
            phase: Phase::Queued,
            cancel_requested: false,
            error: None,
            submitted_ns: submitted,
            started_ns: None,
            finished_ns: None,
            admitted_logical_bytes: charge,
            charged_logical_bytes: charge,
            published_output_count: 0,
            actual_transfers: None,
            pipeline_run_id: None,
        };
        s.records.insert(
            id,
            Record {
                status,
                owner: session,
                token: token.clone(),
                expected_output_bytes: p.logical_publication_bytes,
                report: None,
            },
        );
        s.queue.push_back(Work {
            id,
            session,
            pipeline,
            inputs,
            token,
        });
        self.shared.wake.notify_all();
        Ok(id)
    }
    pub fn poll(&self, session: SessionId, job: JobId) -> Result<JobStatus> {
        let s = self.shared.lock()?;
        Ok(self.shared.record(&s, session, job)?.status.clone())
    }
    pub fn wait(&self, session: SessionId, job: JobId, timeout: Duration) -> Result<JobStatus> {
        let start = Instant::now();
        let mut s = self.shared.lock()?;
        loop {
            let r = self.shared.record(&s, session, job)?;
            if r.status.phase.is_terminal() {
                return Ok(r.status.clone());
            }
            let Some(left) = timeout.checked_sub(start.elapsed()) else {
                return Err(QueueError::Timeout);
            };
            if left.is_zero() {
                return Err(QueueError::Timeout);
            }
            let pair = self
                .shared
                .wake
                .wait_timeout(s, left)
                .map_err(|_| QueueError::QueuePoisoned)?;
            s = pair.0;
        }
    }
    pub fn cancel(&self, session: SessionId, job: JobId) -> Result<CancelResult> {
        let mut s = self.shared.lock()?;
        let phase = self.shared.record(&s, session, job)?.status.phase;
        let result = match phase {
            Phase::Queued => {
                cancel_queued(&self.shared, &mut s, job)?;
                CancelResult::CancelledQueued
            }
            Phase::Running => {
                let r = s.records.get_mut(&job).ok_or(QueueError::StaleJob)?;
                r.token.cancel();
                r.status.cancel_requested = true;
                CancelResult::RequestedRunning
            }
            _ => CancelResult::AlreadyTerminal,
        };
        self.shared.wake.notify_all();
        Ok(result)
    }
    /// Terminal record is consumed and becomes stale; no result clone escapes
    /// the logical-byte accounting. Caller now uniquely owns the report.
    pub fn take_result(&self, session: SessionId, job: JobId) -> Result<Completion> {
        let mut s = self.shared.lock()?;
        if !self
            .shared
            .record(&s, session, job)?
            .status
            .phase
            .is_terminal()
        {
            return Err(QueueError::NotTerminal);
        }
        let r = s.records.remove(&job).ok_or(QueueError::StaleJob)?;
        self.shared.wake.notify_all();
        Ok(Completion {
            status: r.status,
            report: r.report,
        })
    }
    pub fn release(&self, session: SessionId, job: JobId) -> Result<()> {
        drop(self.take_result(session, job)?);
        Ok(())
    }
    /// Immediately invalidates all handles. Queued inputs and completed
    /// outputs are dropped; an in-flight operation is cancelled cooperatively
    /// and its admission charge is retained until worker completion.
    pub fn close_session(&self, session: SessionId) -> Result<()> {
        let mut s = self.shared.lock()?;
        self.shared.session(&s, session)?;
        s.open_sessions.remove(&session);
        let jobs: Vec<_> = s
            .records
            .iter()
            .filter(|(_, r)| r.owner == session)
            .map(|(&id, r)| (id, r.status.phase))
            .collect();
        for (id, phase) in jobs {
            match phase {
                Phase::Queued => {
                    cancel_queued(&self.shared, &mut s, id)?;
                    s.records.remove(&id);
                }
                Phase::Running => {
                    let r = s.records.get_mut(&id).ok_or(QueueError::StaleJob)?;
                    r.token.cancel();
                    r.status.cancel_requested = true;
                }
                _ => {
                    s.records.remove(&id);
                }
            }
        }
        self.shared.wake.notify_all();
        Ok(())
    }
    pub fn pause_dispatch(&self) -> Result<()> {
        let mut s = self.shared.lock()?;
        if s.shutdown {
            return Err(QueueError::Shutdown);
        }
        s.paused = true;
        Ok(())
    }
    pub fn resume_dispatch(&self) -> Result<()> {
        let mut s = self.shared.lock()?;
        if s.shutdown {
            return Err(QueueError::Shutdown);
        }
        s.paused = false;
        self.shared.wake.notify_all();
        Ok(())
    }
    pub fn stats(&self) -> Result<QueueStats> {
        let s = self.shared.lock()?;
        let (_, terminal, active_bytes, retained_bytes) = s.counts(None)?;
        Ok(QueueStats {
            paused: s.paused,
            shutdown: s.shutdown,
            worker_exited: s.worker_exited,
            open_sessions: s.open_sessions.len(),
            queued: s.queue.len(),
            running: s
                .records
                .values()
                .filter(|r| r.status.phase == Phase::Running)
                .count(),
            terminal_records: terminal,
            active_logical_bytes: active_bytes,
            retained_output_logical_bytes: retained_bytes,
            charged_logical_bytes: add(active_bytes, retained_bytes)?,
            max_logical_bytes: self.shared.queue_limits.max_logical_bytes,
            completed: s.completed,
            failed: s.failed,
            cancelled: s.cancelled,
        })
    }
    /// Stops admission, cancels queued and active jobs, joins the worker.
    /// Already terminal outputs remain available until release/session close.
    pub fn shutdown(&self) -> Result<()> {
        {
            let mut s = self.shared.lock()?;
            if !s.shutdown {
                s.shutdown = true;
                s.paused = false;
                let jobs: Vec<_> = s.queue.iter().map(|w| w.id).collect();
                for id in jobs {
                    cancel_queued(&self.shared, &mut s, id)?;
                }
                for record in s
                    .records
                    .values_mut()
                    .filter(|r| r.status.phase == Phase::Running)
                {
                    record.token.cancel();
                    record.status.cancel_requested = true;
                }
            }
            self.shared.wake.notify_all();
        }
        let mut worker = self.worker.lock().map_err(|_| QueueError::QueuePoisoned)?;
        if let Some(w) = worker.take() {
            w.join().map_err(|_| QueueError::QueuePoisoned)?;
        }
        Ok(())
    }
}
impl Drop for AsyncPipelineRuntime {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn cancel_queued(shared: &Shared, s: &mut State, job: JobId) -> Result<()> {
    let pos = s
        .queue
        .iter()
        .position(|w| w.id == job)
        .ok_or(QueueError::StaleJob)?;
    // Drop actual owned input tensors and graph before publishing cancellation.
    s.queue.remove(pos);
    let r = s.records.get_mut(&job).ok_or(QueueError::StaleJob)?;
    r.token.cancel();
    r.status.cancel_requested = true;
    r.status.phase = Phase::Cancelled;
    r.status.finished_ns = Some(shared.now());
    r.status.charged_logical_bytes = 0;
    s.cancelled = s.cancelled.saturating_add(1);
    Ok(())
}

fn worker(shared: Arc<Shared>) {
    loop {
        let work = {
            let mut s = match shared.lock() {
                Ok(s) => s,
                Err(_) => return,
            };
            loop {
                if s.shutdown && s.queue.is_empty() {
                    s.worker_exited = true;
                    shared.wake.notify_all();
                    return;
                }
                if !s.paused {
                    if let Some(w) = s.queue.pop_front() {
                        let Some(record) = s.records.get_mut(&w.id) else {
                            continue;
                        };
                        record.status.phase = Phase::Running;
                        record.status.started_ns = Some(shared.now());
                        shared.wake.notify_all();
                        break w;
                    }
                }
                s = match shared.wake.wait(s) {
                    Ok(s) => s,
                    Err(_) => return,
                };
            }
        };
        let id = work.id;
        let owner = work.session;
        // A panic cannot publish outputs; lock poisoning in the underlying
        // synchronous runtime marks subsequent jobs failed rather than fallback.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            shared.runtime.run(
                &work.pipeline,
                &work.inputs,
                &shared.pipeline_limits,
                &work.token,
            )
        }));
        // Queue-owned input and graph allocations drop before terminal status.
        drop(work);
        let mut s = match shared.lock() {
            Ok(s) => s,
            Err(_) => return,
        };
        let owner_open = s.open_sessions.contains(&owner);
        let shutdown = s.shutdown;
        let Some(record) = s.records.get_mut(&id) else {
            continue;
        };
        let cancelled = record.token.is_cancelled() || !owner_open || shutdown;
        let mut report = match result {
            Ok(Ok(report)) => Some(report),
            Ok(Err(error)) => {
                record.status.error = Some(error.to_string());
                None
            }
            Err(_) => {
                record.status.error = Some("pipeline worker panicked; no results published".into());
                None
            }
        };
        let mut phase = if cancelled {
            Phase::Cancelled
        } else {
            match report.as_ref().map(|r| r.status) {
                Some(Status::Completed) => Phase::Completed,
                Some(Status::Cancelled) => Phase::Cancelled,
                Some(Status::Failed) | None => Phase::Failed,
            }
        };
        if let Some(r) = report.as_mut() {
            record.status.actual_transfers = Some(r.transfers.clone());
            record.status.pipeline_run_id = Some(r.run_id);
            if record.status.error.is_none() {
                record.status.error = r.error.clone();
            }
            if phase == Phase::Completed
                && (r.fallback_used || r.logical_publication_bytes != record.expected_output_bytes)
            {
                phase = Phase::Failed;
                record.status.error = Some("pipeline output admission invariant failed".into());
            }
            if phase != Phase::Completed {
                r.outputs.clear();
                r.logical_publication_bytes = 0;
                r.status = if phase == Phase::Cancelled {
                    Status::Cancelled
                } else {
                    Status::Failed
                };
                if r.error.is_none() {
                    r.error = record.status.error.clone();
                }
            }
        }
        record.status.cancel_requested |= cancelled;
        record.status.phase = phase;
        record.status.finished_ns = Some(shared.now());
        record.status.charged_logical_bytes = if phase == Phase::Completed {
            record.expected_output_bytes
        } else {
            0
        };
        record.status.published_output_count = if phase == Phase::Completed {
            report.as_ref().map_or(0, |r| r.outputs.len())
        } else {
            0
        };
        record.report = report;
        match phase {
            Phase::Completed => s.completed = s.completed.saturating_add(1),
            Phase::Failed => s.failed = s.failed.saturating_add(1),
            Phase::Cancelled => s.cancelled = s.cancelled.saturating_add(1),
            _ => unreachable!(),
        }
        if !owner_open {
            s.records.remove(&id);
        }
        shared.wake.notify_all();
    }
}
