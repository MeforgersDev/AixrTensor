//! Scheduler-owned typed work. A queued job owns its native typed input;
//! only Runtime's existing dispatch workers may transition it to Running.
use super::*;
use crate::typed_executor::TypedExecutor;
use crate::{
    typed::{TypedJob, TypedQueuedJob},
    TypedCancelResult, TypedJobId, TypedJobPhase as Phase, TypedJobStatus, TypedJobTrace,
    TypedRuntimeReport,
};
use aixr_typed_graph::{CancellationToken, TensorSet as TypedInputs};

pub(super) struct TypedDispatch {
    id: TypedJobId,
    external: TypedInputs,
    executor: Arc<TypedExecutor>,
    cancel: CancellationToken,
}

impl Runtime {
    /// Reserve a job identity and logical host-pool charge. Caller may
    /// cancel or release it before running. No input has been consumed.
    pub fn reserve_typed_job(&self, session: SessionId) -> Result<TypedJobId> {
        let mut s = self.shared.lock();
        reserve_locked(&self.shared, &mut s, session)
    }

    /// Admit an owned typed graph input and queue it on the same bounded
    /// dispatcher as floating and Vulkan graphs. The persistent session
    /// supplies independent native typed compute workers. The returned
    /// handle is observable immediately, even with dispatch paused.
    pub fn submit_typed_job(
        &self,
        session: SessionId,
        external: TypedInputs,
    ) -> Result<TypedJobId> {
        let mut s = self.shared.lock();
        let outcome = (|| {
            check_open(&self.shared, &s, session)?;
            validate_input(&s, session, &external)?;
            let slots = check_output_capacity(&self.shared, &s, session)?;
            let id = reserve_locked(&self.shared, &mut s, session)?;
            publish_locked(&self.shared, &mut s, id, external, slots, false);
            Ok(id)
        })();
        if outcome.is_err() {
            s.rejected = s.rejected.saturating_add(1);
        }
        drop(s);
        self.shared.wake.notify_all();
        outcome
    }

    /// Queue a previously reserved job exactly once. Input or capacity
    /// rejection leaves the unused reservation available for retry/release.
    pub fn enqueue_typed_job(
        &self,
        session: SessionId,
        job: TypedJobId,
        external: TypedInputs,
    ) -> Result<()> {
        let mut s = self.shared.lock();
        check_open(&self.shared, &s, session)?;
        require_reserved(&self.shared, &s, session, job)?;
        let slots = if s.typed.jobs[&job].cancel.is_cancelled() {
            // Cancellation was already linearized before publication.
            // Drop even malformed caller input without native evaluation.
            0
        } else {
            validate_input(&s, session, &external)?;
            check_output_capacity(&self.shared, &s, session)?
        };
        publish_locked(&self.shared, &mut s, job, external, slots, false);
        drop(s);
        self.shared.wake.notify_all();
        Ok(())
    }

    pub fn typed_job_status(&self, session: SessionId, job: TypedJobId) -> Result<TypedJobStatus> {
        let s = self.shared.lock();
        check_job(&self.shared, &s, session, job)?;
        Ok(s.typed.jobs[&job].snapshot())
    }

    /// One-shot native typed job completion on the same bounded completion
    /// worker as float jobs. Reserved handles are not executions and must
    /// be queued first. Terminal snapshots are independently owned.
    pub fn set_typed_completion_callback(
        &self,
        session: SessionId,
        job: TypedJobId,
        callback: impl FnOnce(TypedJobStatus) + Send + 'static,
    ) -> Result<()> {
        let mut s = self.shared.lock();
        if s.shutdown {
            return Err(Error::Shutdown);
        }
        check_job(&self.shared, &s, session, job)?;
        let r = &s.typed.jobs[&job];
        if r.status.phase == Phase::Reserved || r.callback_registered {
            return Err(Error::InvalidConfig(
                "typed callback requires a queued/running/terminal unregistered job",
            ));
        }
        if s.callbacks_outstanding >= self.shared.config.max_events {
            return Err(Error::Busy {
                resource: "completion callback",
                limit: self.shared.config.max_events,
            });
        }
        s.callbacks_outstanding += 1;
        let r = s.typed.jobs.get_mut(&job).expect("checked typed job");
        r.callback_registered = true;
        r.callback = Some(Box::new(callback));
        if r.status.phase.is_terminal() {
            queue_typed_completion(&mut s, job);
        }
        drop(s);
        self.shared.wake.notify_all();
        Ok(())
    }

    /// Wait for native terminal state; timeout does not cancel or consume.
    /// Reserved jobs may be queued by another caller; close invalidates all
    /// owned handles and wakes a blocked waiter.
    pub fn wait_typed_job(
        &self,
        session: SessionId,
        job: TypedJobId,
        timeout: Duration,
    ) -> Result<TypedJobStatus> {
        let start = Instant::now();
        let mut s = self.shared.lock();
        loop {
            check_job(&self.shared, &s, session, job)?;
            let record = &s.typed.jobs[&job];
            if record.status.phase.is_terminal() {
                return Ok(record.snapshot());
            }
            let remaining = timeout.checked_sub(start.elapsed()).ok_or(Error::Timeout)?;
            let (guard, _) = self
                .shared
                .wake
                .wait_timeout(s, remaining.min(Duration::from_secs(60)))
                .unwrap_or_else(|e| e.into_inner());
            s = guard;
        }
    }

    /// Compatibility wrapper for callers interested only in requesting cancellation.
    pub fn cancel_typed_job(&self, session: SessionId, job: TypedJobId) -> Result<()> {
        self.request_typed_cancel(session, job).map(|_| ())
    }

    /// Cancel queued work by dropping its owned input and charges before
    /// publishing Cancelled. Running work cooperates at native graph boundaries.
    /// A reserved handle keeps its cancellation token and can be released or
    /// executed (in which case it cannot perform arithmetic).
    pub fn request_typed_cancel(
        &self,
        session: SessionId,
        job: TypedJobId,
    ) -> Result<TypedCancelResult> {
        let mut s = self.shared.lock();
        check_job(&self.shared, &s, session, job)?;
        let outcome = match s.typed.jobs[&job].status.phase {
            Phase::Reserved => {
                s.typed.jobs[&job].cancel.cancel();
                // A reservation is not a queued execution, and keeps its
                // existing W13 semantics for the synchronous convenience API.
                TypedCancelResult::MarkedReserved
            }
            Phase::Queued => {
                let pos = s
                    .typed
                    .queue
                    .iter()
                    .position(|q| q.id == job)
                    .ok_or(Error::Internal("queued typed job absent"))?;
                drop(s.typed.queue.remove(pos).unwrap());
                set_cancelled(&self.shared, &mut s, job);
                TypedCancelResult::CancelledQueued
            }
            Phase::Running => {
                s.typed.jobs[&job].cancel.cancel();
                TypedCancelResult::RequestedRunning
            }
            _ => TypedCancelResult::AlreadyTerminal,
        };
        drop(s);
        self.shared.wake.notify_all();
        Ok(outcome)
    }

    /// Transfer one successful asynchronous report without floating-point
    /// conversion. The result owns all native typed payloads and outlives
    /// Runtime/session. A second transfer fails. Untaken result charges stay
    /// held until transfer/discard; caller-owned results are no longer
    /// accounted within Runtime.
    pub fn take_typed_result(
        &self,
        session: SessionId,
        job: TypedJobId,
    ) -> Result<TypedRuntimeReport> {
        let mut s = self.shared.lock();
        check_job(&self.shared, &s, session, job)?;
        let r = s.typed.jobs.get_mut(&job).unwrap();
        if r.synchronous {
            return Err(Error::Busy {
                resource: "synchronous typed result owned by executor caller",
                limit: 1,
            });
        }
        take_result_locked(r)
    }

    /// Release unused reservations or discard a terminal asynchronous job.
    /// Queued/running jobs must first be cancelled/drained. A synchronous
    /// convenience call owns its result until the call returns.
    pub fn release_typed_job(&self, session: SessionId, job: TypedJobId) -> Result<()> {
        let mut s = self.shared.lock();
        check_job(&self.shared, &s, session, job)?;
        let r = &s.typed.jobs[&job];
        if r.synchronous || matches!(r.status.phase, Phase::Queued | Phase::Running) {
            return Err(Error::Busy {
                resource: "active typed job",
                limit: 1,
            });
        }
        s.typed.jobs.remove(&job);
        drop(s);
        self.shared.wake.notify_all();
        Ok(())
    }

    /// Backward-compatible synchronous convenience API. Internally this now
    /// publishes to the shared floating/typed/Vulkan dispatcher, waits for one
    /// exclusively owned report, then discards the terminal event record.
    /// A call made while dispatch is paused fails immediately (the reservation
    /// remains usable). A concurrent pause after publication holds queued work
    /// until another caller resumes, cancels, closes or shuts down the Runtime.
    /// Already-running native arithmetic is not stopped by a pause.
    pub fn execute_typed_job(
        &self,
        session: SessionId,
        job: TypedJobId,
        external: TypedInputs,
    ) -> Result<TypedRuntimeReport> {
        let mut s = self.shared.lock();
        check_open(&self.shared, &s, session)?;
        require_reserved(&self.shared, &s, session, job)?;
        if s.paused {
            return Err(Error::Busy {
                resource: "paused dispatch",
                limit: 0,
            });
        }
        let slots = if s.typed.jobs[&job].cancel.is_cancelled() {
            0
        } else {
            let slots = check_output_capacity(&self.shared, &s, session)?;
            // Old synchronous API consumes the reserved handle on execution
            // failure. Preserve that behavior for malformed input, except
            // when cancellation has already linearized above.
            if let Err(e) = validate_input(&s, session, &external) {
                s.typed.jobs.remove(&job);
                s.typed.failed = s.typed.failed.saturating_add(1);
                self.shared.wake.notify_all();
                return Err(Error::GraphExecution(e.to_string()));
            }
            slots
        };
        publish_locked(&self.shared, &mut s, job, external, slots, true);
        self.shared.wake.notify_all();
        loop {
            // A close must invalidate public handles immediately but this
            // blocking compatibility call still waits for actual native
            // execution and worker retirement to drain. No stale reexecution.
            if let Some(r) = s.typed.jobs.get(&job) {
                if r.status.phase.is_terminal() {
                    let mut r = s.typed.jobs.remove(&job).unwrap();
                    return take_result_locked(&mut r);
                }
            } else if !s.typed.owners.contains_key(&session) && s.typed.retiring_workers == 0 {
                return Err(Error::GraphExecution("typed job cancelled".into()));
            }
            s = self.shared.wake.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
}

fn check_open(shared: &Shared, s: &State, session: SessionId) -> Result<()> {
    if s.shutdown {
        return Err(Error::Shutdown);
    }
    shared.session(s, session)
}
fn check_job(shared: &Shared, s: &State, session: SessionId, job: TypedJobId) -> Result<()> {
    shared.session(s, session)?;
    if job.owner() != session {
        return Err(Error::ForeignHandle);
    }
    if !s.typed.jobs.contains_key(&job) {
        return Err(Error::StaleEvent);
    }
    Ok(())
}
fn require_reserved(shared: &Shared, s: &State, session: SessionId, job: TypedJobId) -> Result<()> {
    check_job(shared, s, session, job)?;
    if s.typed.jobs[&job].status.phase != Phase::Reserved {
        return Err(Error::Busy {
            resource: "typed job already dispatched",
            limit: 1,
        });
    }
    Ok(())
}
fn validate_input(s: &State, session: SessionId, external: &TypedInputs) -> Result<()> {
    let owner = s
        .typed
        .owners
        .get(&session)
        .ok_or_else(|| Error::GraphUnsupported("not a typed session".into()))?;
    // Reject an oversized/mismatched payload before ever queueing it against
    // a smaller logical reservation. Session.run revalidates scalar content.
    if external.len() != owner.external_inputs.len() {
        return Err(Error::GraphValidation("typed input count differs".into()));
    }
    for (name, x) in external {
        if !owner.external_inputs.contains(name) {
            return Err(Error::GraphValidation(
                "unexpected typed input identity".into(),
            ));
        }
        let v = &owner.executor.graph().values()[name];
        if x.shape != v.shape || x.data.dtype() != v.dtype || x.data.len() != v.elements {
            return Err(Error::GraphValidation(
                "typed input shape/dtype/count differs".into(),
            ));
        }
    }
    Ok(())
}
fn check_output_capacity(shared: &Shared, s: &State, session: SessionId) -> Result<usize> {
    let owner = s
        .typed
        .owners
        .get(&session)
        .ok_or_else(|| Error::GraphUnsupported("not a typed session".into()))?;
    let slots = owner.output_slots;
    let total = s
        .outputs
        .len()
        .checked_add(s.reserved_output_handles)
        .and_then(|v| v.checked_add(s.typed.output_slots()))
        .and_then(|v| v.checked_add(slots))
        .ok_or(Error::Overflow)?;
    if total > shared.config.max_output_handles {
        return Err(Error::Busy {
            resource: "output handle",
            limit: shared.config.max_output_handles,
        });
    }
    Ok(slots)
}
fn reserve_locked(shared: &Shared, s: &mut State, session: SessionId) -> Result<TypedJobId> {
    check_open(shared, s, session)?;
    let c = &shared.config;
    let owner = s
        .typed
        .owners
        .get(&session)
        .ok_or_else(|| Error::GraphUnsupported("not a typed session".into()))?;
    let max = owner.executor.config().max_inflight_jobs;
    if s.typed.active_count(session) >= max {
        return Err(Error::Busy {
            resource: "typed session inflight",
            limit: max,
        });
    }
    if s.inflight + s.typed.inflight() >= c.max_inflight {
        return Err(Error::Busy {
            resource: "global inflight",
            limit: c.max_inflight,
        });
    }
    if s.events.len() + s.typed.jobs.len() >= c.max_events {
        return Err(Error::Busy {
            resource: "event record",
            limit: c.max_events,
        });
    }
    let device = owner.device;
    let registered = &shared.devices[&device].info;
    let (queued, running) = device_queue_count(s, device);
    if queued + running + typed_reserved_count(s, device) >= registered.max_inflight {
        return Err(Error::Busy {
            resource: "device inflight",
            limit: registered.max_inflight,
        });
    }
    let logical = owner.executor.reservation();
    let total = s
        .typed
        .charged_bytes(session)
        .and_then(|n| n.checked_add(logical.total_bytes))
        .ok_or(Error::Overflow)?;
    if total > owner.executor.config().max_inflight_logical_bytes {
        return Err(Error::Busy {
            resource: "typed session logical bytes",
            limit: owner.executor.config().max_inflight_logical_bytes,
        });
    }
    let reservation = shared.pool.reserve(Request::new(logical.total_bytes, 1))?;
    let id = TypedJobId {
        runtime: shared.id,
        session: session.seq,
        seq: s.typed.next_job,
    };
    s.typed.next_job = s.typed.next_job.checked_add(1).ok_or(Error::Overflow)?;
    s.typed.jobs.insert(
        id,
        TypedJob {
            callback: None,
            callback_registered: false,
            status: TypedJobStatus {
                id,
                device,
                device_kind: owner.device_kind,
                admitted_resident_word_bytes: owner.executor.resident_bytes(),
                phase: Phase::Reserved,
                cancel_requested: false,
                failure: None,
                result_available: false,
                output_count: 0,
                logical_reservation: logical,
                retained_charge_bytes: reservation.charge_bytes(),
                trace: TypedJobTrace {
                    reserved_ns: shared.now(),
                    ..Default::default()
                },
            },
            cancel: CancellationToken::new(),
            reservation: Some(reservation),
            output_slots: 0,
            result: None,
            synchronous: false,
        },
    );
    Ok(id)
}
fn publish_locked(
    shared: &Shared,
    s: &mut State,
    job: TypedJobId,
    external: TypedInputs,
    slots: usize,
    synchronous: bool,
) {
    let r = s.typed.jobs.get_mut(&job).expect("reserved typed job");
    debug_assert_eq!(r.status.phase, Phase::Reserved);
    r.synchronous = synchronous;
    if r.cancel.is_cancelled() {
        // Cancellation before queueing never runs the graph.
        drop(external);
        set_cancelled(shared, s, job);
    } else {
        r.status.phase = Phase::Queued;
        r.status.trace.queued_ns = Some(shared.now());
        r.output_slots = slots;
        s.typed
            .queue
            .push_back(TypedQueuedJob { id: job, external });
    }
}
fn set_cancelled(shared: &Shared, s: &mut State, job: TypedJobId) {
    let r = s.typed.jobs.get_mut(&job).expect("cancelled typed job");
    debug_assert!(!r.status.phase.is_terminal());
    r.cancel.cancel();
    r.clear_charge();
    r.status.trace.finished_ns = Some(shared.now());
    r.status.phase = Phase::Cancelled;
    s.typed.cancelled = s.typed.cancelled.saturating_add(1);
    queue_typed_completion(s, job);
}
fn queue_typed_completion(s: &mut State, job: TypedJobId) {
    let r = s.typed.jobs.get_mut(&job).expect("terminal typed job");
    debug_assert!(r.status.phase.is_terminal());
    if let Some(callback) = r.callback.take() {
        let status = r.snapshot();
        s.callback_queue
            .push_back(Box::new(move || callback(status)));
    }
}
fn take_result_locked(r: &mut TypedJob) -> Result<TypedRuntimeReport> {
    match r.status.phase {
        Phase::Succeeded => {
            let result = r.result.take().ok_or(Error::StaleOutput)?;
            r.clear_charge();
            Ok(result)
        }
        Phase::Failed => Err(r
            .status
            .failure
            .clone()
            .ok_or(Error::Internal("failed typed job without diagnostic"))?),
        Phase::Cancelled => Err(Error::GraphExecution("typed job cancelled".into())),
        _ => Err(Error::EventNotTerminal),
    }
}

pub(super) fn pop_dispatch(
    shared: &Shared,
    s: &mut State,
    ordinal: usize,
    pos: usize,
) -> TypedDispatch {
    let queued = s.typed.queue.remove(pos).expect("queued typed payload");
    let owner = &s.typed.owners[&queued.id.owner()];
    let r = s.typed.jobs.get_mut(&queued.id).expect("queued typed job");
    debug_assert_eq!(r.status.phase, Phase::Queued);
    r.status.phase = Phase::Running;
    r.status.trace.started_ns = Some(shared.now());
    r.status.trace.dispatcher_worker = Some(ordinal);
    TypedDispatch {
        id: queued.id,
        external: queued.external,
        executor: owner.executor.clone(),
        cancel: r.cancel.clone(),
    }
}

pub(super) fn run_dispatch(shared: &Shared, job: TypedDispatch) {
    let TypedDispatch {
        id,
        external,
        executor,
        cancel,
    } = job;
    let session = id.owner();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        executor.run(external, &cancel)
    }))
    .map_err(|_| Error::WorkerPanicked)
    .and_then(|r| r);
    let mut s = shared.lock();
    let closing = s.sessions.get(&session).is_none_or(|x| !x.open);
    if cancel.is_cancelled() || s.shutdown || closing {
        drop(outcome);
        set_cancelled(shared, &mut s, id);
    } else {
        let r = s.typed.jobs.get_mut(&id).expect("running typed job");
        r.status.trace.finished_ns = Some(shared.now());
        match outcome {
            Ok((report, vulkan))
                if !report.execution.fallback_used
                    && (r.status.device.ordinal != 0) == vulkan.is_some()
                    && report.execution.outputs.len() == r.output_slots =>
            {
                r.status.output_count = report.execution.outputs.len();
                r.result = Some(TypedRuntimeReport {
                    id,
                    device: r.status.device,
                    report,
                    vulkan,
                });
                r.status.phase = Phase::Succeeded;
                s.typed.completed = s.typed.completed.saturating_add(1);
            }
            result => {
                r.status.failure = Some(match result {
                    Err(e) => e,
                    Ok(_) => Error::Internal("typed backend fallback or output count mismatch"),
                });
                r.status.phase = Phase::Failed;
                r.clear_charge();
                s.typed.failed = s.typed.failed.saturating_add(1);
            }
        }
    }
    queue_typed_completion(&mut s, id);
    // Pool remains owned by the map until the dispatch clone is released.
    drop(executor);
    let retiring = if closing {
        s.typed.jobs.remove(&id);
        if s.typed.count(session) == 0 {
            s.sessions.remove(&session);
            take_typed_owner(&mut s, session)
        } else {
            None
        }
    } else {
        None
    };
    drop(s);
    retire_typed(shared, retiring);
    shared.wake.notify_all();
}
pub(super) fn close_typed_locked(
    shared: &Shared,
    s: &mut State,
    session: SessionId,
) -> Option<crate::typed::TypedOwner> {
    s.sessions.get_mut(&session).expect("typed owner").open = false;
    // Drop queue payloads first, publish cancellation, then invalidate owner
    // tokens; running work keeps its charge until the dispatcher drains it.
    let mut i = 0;
    while i < s.typed.queue.len() {
        if s.typed.queue[i].id.owner() == session {
            let queued = s.typed.queue.remove(i).unwrap();
            let id = queued.id;
            drop(queued);
            set_cancelled(shared, s, id);
        } else {
            i += 1;
        }
    }
    s.typed.jobs.retain(|id, j| {
        if id.owner() != session {
            true
        } else if j.status.phase == Phase::Running {
            j.cancel.cancel();
            true
        } else {
            false
        }
    });
    if s.typed.count(session) == 0 {
        s.sessions.remove(&session);
        take_typed_owner(s, session)
    } else {
        None
    }
}
pub(super) fn validate_accounting(shared: &Shared, s: &State) -> Result<()> {
    let t = &s.typed;
    let queued_ids: BTreeSet<_> = t.queue.iter().map(|q| q.id).collect();
    if queued_ids.len() != t.queue.len() || t.phase_count(Phase::Queued) != t.queue.len() {
        return Err(Error::Internal("typed queue count mismatch"));
    }
    for (id, j) in &t.jobs {
        let owner = id.owner();
        let phase = j.status.phase;
        let charged = j.reservation.is_some();
        let result = j.result.is_some();
        if t.owners.get(&owner).is_none_or(|o| {
            o.device != j.status.device
                || o.device_kind != j.status.device_kind
                || o.executor.resident_bytes() != j.status.admitted_resident_word_bytes
        }) || s
            .sessions
            .get(&owner)
            .is_none_or(|r| !r.open && phase != Phase::Running)
            || (phase == Phase::Queued) != queued_ids.contains(id)
            || (result && phase != Phase::Succeeded)
            || charged != (!phase.is_terminal() || result)
            || (j.output_slots != 0 && !matches!(phase, Phase::Queued | Phase::Running) && !result)
            || (phase == Phase::Failed) != j.status.failure.is_some()
        {
            return Err(Error::Internal("typed job phase/charge/result mismatch"));
        }
    }
    for (id, owner) in &t.owners {
        if t.active_count(*id) > owner.executor.config().max_inflight_jobs
            || t.charged_bytes(*id)
                .is_none_or(|b| b > owner.executor.config().max_inflight_logical_bytes)
        {
            return Err(Error::Internal("typed per-session admission exceeded"));
        }
    }
    if s.running + t.running() > shared.config.workers {
        return Err(Error::Internal("shared dispatcher worker count exceeded"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{mpsc, Barrier};
    struct OccupiedWorker {
        entered: mpsc::Sender<()>,
        unblock: Barrier,
    }
    impl GraphBackend for OccupiedWorker {
        fn dispatch(
            &self,
            g: &Graph,
            x: &TensorSet,
            l: &aixr_graph::Limits,
        ) -> Result<aixr_graph::RunReport> {
            self.entered.send(()).unwrap();
            self.unblock.wait();
            // Test control latch only. Actual float calculation remains native.
            NativeCpu.dispatch(g, x, l)
        }
    }
    fn setup() -> (
        Arc<Runtime>,
        Arc<OccupiedWorker>,
        mpsc::Receiver<()>,
        SessionId,
        SessionId,
        EventId,
    ) {
        let (tx, rx) = mpsc::channel();
        let backend = Arc::new(OccupiedWorker {
            entered: tx,
            unblock: Barrier::new(2),
        });
        let r = Arc::new(
            Runtime::new_with_backend(RuntimeConfig::bounded(65536, 1), backend.clone()).unwrap(),
        );
        let typed: aixr_typed_graph::Graph = serde_json::from_str(
            r#"{"version":1,"inputs":[{"id":"x","shape":[],"dtype":"i64","constant":{"dtype":"i64","values":[9007199254740993]}}],
            "nodes":[],"outputs":["x"]}"#
        ).unwrap();
        let owner = r
            .open_typed_session(
                r.cpu_device(),
                &typed,
                &Default::default(),
                aixr_typed_graph::SessionConfig {
                    workers: aixr_typed_graph::WorkerConfig {
                        workers: 1,
                        queue_capacity: 1,
                    },
                    max_inflight_jobs: 1,
                    max_inflight_logical_bytes: 4096,
                },
            )
            .unwrap();
        let floating = r.open_session().unwrap();
        let g: Graph = serde_json::from_str(
            r#"{"version":1,"inputs":[{"id":"x","shape":[],"dtype":"f32","data":[1]}],
              "nodes":[],"outputs":["x"]}"#,
        )
        .unwrap();
        let event = r
            .submit_graph(floating, r.cpu_device(), g, Default::default())
            .unwrap();
        (r, backend, rx, owner, floating, event)
    }
    const TIMEOUT: Duration = Duration::from_secs(5);
    fn wait_queued(r: &Runtime, owner: SessionId, j: TypedJobId) {
        let start = Instant::now();
        let mut s = r.shared.lock();
        loop {
            check_job(&r.shared, &s, owner, j).unwrap();
            if s.typed.jobs[&j].status.phase == Phase::Queued {
                return;
            }
            let remaining = TIMEOUT
                .checked_sub(start.elapsed())
                .expect("sync call never queued");
            s = r.shared.wake.wait_timeout(s, remaining).unwrap().0;
        }
    }
    #[test]
    fn compatibility_call_paused_before_or_after_queue_can_resume() {
        let (r, b, rx, owner, floating, event) = setup();
        rx.recv_timeout(TIMEOUT).unwrap();
        let j = r.reserve_typed_job(owner).unwrap();
        r.pause_dispatch().unwrap();
        assert!(matches!(
            r.execute_typed_job(owner, j, Default::default()),
            Err(Error::Busy {
                resource: "paused dispatch",
                ..
            })
        ));
        assert_eq!(r.typed_job_status(owner, j).unwrap().phase, Phase::Reserved);
        r.resume_dispatch().unwrap();
        let running = r.clone();
        let (finish, result) = mpsc::channel();
        let t = thread::spawn(move || {
            finish
                .send(running.execute_typed_job(owner, j, Default::default()))
                .unwrap()
        });
        wait_queued(&r, owner, j);
        r.pause_dispatch().unwrap();
        b.unblock.wait();
        assert!(r
            .wait(floating, event, TIMEOUT)
            .unwrap()
            .phase
            .is_terminal());
        assert_eq!(r.typed_job_status(owner, j).unwrap().phase, Phase::Queued);
        assert!(matches!(
            result.recv_timeout(Duration::from_millis(10)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        r.resume_dispatch().unwrap();
        let report = result.recv_timeout(TIMEOUT).unwrap().unwrap();
        assert!(
            matches!(&report.report.execution.outputs["x"].data,aixr_typed_graph::Data::I64(v) if v==&[9007199254740993])
        );
        assert_eq!(r.typed_job_status(owner, j), Err(Error::StaleEvent));
        t.join().unwrap();
        r.validate_accounting().unwrap();
    }
    #[test]
    fn compatibility_call_queue_pause_then_shutdown_cancels_and_joins() {
        let (r, b, rx, owner, _floating, _event) = setup();
        rx.recv_timeout(TIMEOUT).unwrap();
        let j = r.reserve_typed_job(owner).unwrap();
        let worker = r.clone();
        let (finish, result) = mpsc::channel();
        let t = thread::spawn(move || {
            finish
                .send(worker.execute_typed_job(owner, j, Default::default()))
                .unwrap()
        });
        wait_queued(&r, owner, j);
        r.pause_dispatch().unwrap();
        let closing = r.clone();
        let (closed, finished) = mpsc::channel();
        let shutdown = thread::spawn(move || {
            closing.shutdown();
            closed.send(()).unwrap();
        });
        // The sync queued job has no active compute and is cancelled even
        // while the only dispatcher is occupied by another native job.
        assert!(matches!(
            result.recv_timeout(TIMEOUT).unwrap(),
            Err(Error::GraphExecution(_))
        ));
        assert!(matches!(
            finished.recv_timeout(Duration::from_millis(10)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        b.unblock.wait();
        finished.recv_timeout(TIMEOUT).unwrap();
        t.join().unwrap();
        shutdown.join().unwrap();
        assert_eq!(r.stats().inflight, 0);
        assert_eq!(r.typed_stats().worker_threads, 0);
        r.validate_accounting().unwrap();
    }
}
