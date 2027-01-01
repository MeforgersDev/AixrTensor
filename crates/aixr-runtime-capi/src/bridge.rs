//! C handle ownership maps to real aixr-runtime session/event/pooled-output resources.
use crate::{error::*, types::*};
use aixr_graph::io::{parse_graph, parse_json_inputs, parse_safetensors};
use aixr_runtime as rt;
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, MutexGuard, OnceLock,
    },
    time::Duration,
};

#[path = "typed_bridge.rs"]
mod typed_bridge;
pub(crate) use typed_bridge::{release_typed_result, typed_result};

const MAX_RUNTIMES: usize = 8;
const TOKEN_NAMESPACE: u64 = 0xA105_0000_0000_0000;
const TOKEN_LOCAL_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;
const MAX_RESULTS: usize = 256;
const MAX_RESULT_CAPACITY: usize = 512 * 1024 * 1024;
static NEXT: AtomicU64 = AtomicU64::new(1);
fn token(tag: u64) -> Result<u64> {
    token_from(&NEXT, tag)
}
fn token_from(counter: &AtomicU64, tag: u64) -> Result<u64> {
    loop {
        let n = counter.load(Ordering::Relaxed);
        let id = n
            .checked_mul(4)
            .and_then(|v| v.checked_add(tag))
            .filter(|v| *v <= TOKEN_LOCAL_MASK)
            .ok_or_else(|| err(OVERFLOW, "runtime handle space exhausted"))?;
        let next = n
            .checked_add(1)
            .ok_or_else(|| err(OVERFLOW, "runtime handle space exhausted"))?;
        if counter
            .compare_exchange_weak(n, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return Ok(TOKEN_NAMESPACE | id);
        }
    }
}
#[derive(Default)]
struct State {
    closed: bool,
    sessions: BTreeMap<SessionId, rt::SessionId>,
    jobs: BTreeMap<JobId, Job>,
    typed_sessions: BTreeMap<SessionId, typed_bridge::TypedSessionRecord>,
    typed_jobs: BTreeMap<JobId, typed_bridge::TypedJobRecord>,
}
struct Job {
    owner: SessionId,
    event: rt::EventId,
    output_names: Vec<String>,
    taken: bool,
}
pub(crate) struct Bridge {
    runtime: rt::Runtime,
    config: Config,
    gate: Mutex<State>,
}
struct Output {
    pub name: String,
    pub tensor: rt::PooledTensor,
}
pub(crate) struct ResultRecord {
    outputs: Vec<Output>,
    pub status: rt::EventStatus,
    // Keep native pool accounting alive even if the runtime token was destroyed.
    // Output buffers are dropped before this owning runtime reference.
    _runtime: Arc<Bridge>,
    // Drop quota last: an in-progress C read can still hold an Arc after
    // token release. The global count/charge tracks that actual ownership.
    _quota: ResultQuota,
}
#[derive(Default)]
struct Registry {
    runtimes: BTreeMap<RuntimeId, Arc<Bridge>>,
    results: BTreeMap<ResultId, Arc<ResultRecord>>,
    typed_results: BTreeMap<ResultId, Arc<typed_bridge::TypedResultRecord>>,
    // Float records charge real pooled capacity; typed records charge their
    // conservative owned payload/storage estimate (no RSS claim).
    result_capacity: usize,
    result_records_live: usize,
}
struct ResultQuota {
    charge: usize,
}
impl Drop for ResultQuota {
    fn drop(&mut self) {
        let mut r = global();
        r.result_capacity -= self.charge;
        r.result_records_live -= 1;
    }
}
fn check_result_quota(r: &Registry, charge: usize) -> Result<()> {
    if r.result_records_live >= MAX_RESULTS || charge > MAX_RESULT_CAPACITY - r.result_capacity {
        return Err(err(LIMIT, "owned result registry quota"));
    }
    Ok(())
}
/// Called under the registry mutex only after all fallible operations/checks
/// finish. Its guard must never be dropped until that mutex is released.
fn acquire_result_quota(r: &mut Registry, charge: usize) -> ResultQuota {
    debug_assert!(check_result_quota(r, charge).is_ok());
    r.result_capacity += charge;
    r.result_records_live += 1;
    ResultQuota { charge }
}
fn global() -> MutexGuard<'static, Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(Registry::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}
pub(crate) fn create(config: Config) -> Result<RuntimeId> {
    create_native(config, config.native()?)
}
pub(crate) fn create_native(config: Config, native: rt::RuntimeConfig) -> Result<RuntimeId> {
    let mut r = global();
    if r.runtimes.len() >= MAX_RUNTIMES {
        return Err(err(LIMIT, "runtime descriptor limit"));
    }
    let id = RuntimeId { token: token(0)? };
    let runtime = rt::Runtime::new(native)?;
    r.runtimes.insert(
        id,
        Arc::new(Bridge {
            runtime,
            config,
            gate: Mutex::new(State::default()),
        }),
    );
    Ok(id)
}
pub(crate) fn get(id: RuntimeId) -> Result<Arc<Bridge>> {
    global()
        .runtimes
        .get(&id)
        .cloned()
        .ok_or_else(|| err(HANDLE, "invalid/stale runtime token"))
}
pub(crate) fn destroy(id: RuntimeId) -> Result<()> {
    // Keep a closing runtime registered until its actual workers join, so a
    // racing constructor cannot oversubscribe the global worker-bearing cap.
    let b = get(id)?;
    if !b.shutdown() {
        return Err(err(HANDLE, "runtime destruction already started"));
    }
    let removed = global()
        .runtimes
        .remove(&id)
        .ok_or_else(|| err(INTERNAL, "closing runtime missing from registry"))?;
    drop(removed);
    Ok(())
}
pub(crate) fn result(id: ResultId) -> Result<Arc<ResultRecord>> {
    global()
        .results
        .get(&id)
        .cloned()
        .ok_or_else(|| err(HANDLE, "invalid/stale owned result"))
}
pub(crate) fn release_result(id: ResultId) -> Result<()> {
    let mut r = global();
    let record = r
        .results
        .remove(&id)
        .ok_or_else(|| err(HANDLE, "invalid/stale owned result"))?;
    drop(r);
    drop(record);
    Ok(())
}
fn session(s: &State, id: SessionId) -> Result<rt::SessionId> {
    if s.closed {
        return Err(err(SHUTDOWN, "runtime closed"));
    }
    s.sessions
        .get(&id)
        .copied()
        .ok_or_else(|| err(HANDLE, "invalid/stale or foreign session token"))
}
fn job(s: &State, session_id: SessionId, id: JobId) -> Result<&Job> {
    let j = s
        .jobs
        .get(&id)
        .ok_or_else(|| err(HANDLE, "invalid/stale or foreign job token"))?;
    if j.owner != session_id {
        return Err(err(FOREIGN, "job belongs to another session"));
    }
    Ok(j)
}
impl Bridge {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.gate.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn open(&self) -> Result<SessionId> {
        let mut s = self.lock();
        if s.closed {
            return Err(err(SHUTDOWN, "runtime closed"));
        }
        let id = SessionId { token: token(1)? };
        let native = self.runtime.open_session()?;
        s.sessions.insert(id, native);
        Ok(id)
    }
    pub fn close(&self, id: SessionId) -> Result<()> {
        let mut s = self.lock();
        let native = session(&s, id)?;
        self.runtime.close_session(native)?;
        s.sessions.remove(&id);
        s.jobs.retain(|_, j| j.owner != id);
        s.typed_jobs.retain(|_, j| j.owner != id);
        s.typed_sessions.remove(&id);
        Ok(())
    }
    pub fn submit(
        &self,
        owner: SessionId,
        backend: u32,
        graph: &[u8],
        format: u32,
        input: &[u8],
    ) -> Result<JobId> {
        if backend != CPU {
            return Err(err(
                UNSUPPORTED,
                "only explicit native CPU device supported",
            ));
        }
        self.submit_mode(owner, graph, format, input, None)
    }
    pub(crate) fn submit_vulkan_fence(
        &self,
        owner: SessionId,
        adapter_index: usize,
        limits: rt::NativeFenceLimits,
        graph: &[u8],
        format: u32,
        input: &[u8],
    ) -> Result<JobId> {
        self.submit_mode(owner, graph, format, input, Some((adapter_index, limits)))
    }
    fn submit_mode(
        &self,
        owner: SessionId,
        graph: &[u8],
        format: u32,
        input: &[u8],
        native_fence: Option<(usize, rt::NativeFenceLimits)>,
    ) -> Result<JobId> {
        // Serialize parsing/submission within this C runtime; native workers still execute
        // independently. No borrowed caller data remains after submit returns.
        let mut s = self.lock();
        let native = session(&s, owner)?;
        let limits = self.config.native()?.graph_limits;
        let graph = parse_graph(graph, &limits)?;
        let values = match format {
            FORMAT_NONE if input.is_empty() => aixr_graph::schema::TensorSet::new(),
            FORMAT_NONE => return Err(err(INVALID, "NONE input format requires zero bytes")),
            FORMAT_JSON => parse_json_inputs(input, &limits)?,
            FORMAT_SAFETENSORS => parse_safetensors(input, &limits)?,
            _ => {
                return Err(err(
                    UNSUPPORTED,
                    "unsupported native graph tensor input format",
                ))
            }
        };
        let id = JobId { token: token(2)? };
        let output_names = graph.outputs.clone();
        let event = match native_fence {
            Some((index, limits)) => {
                let device = self.runtime.find_device(&format!("vulkan:{index}"))?;
                self.runtime
                    .submit_graph_native_fence(native, device, graph, values, limits)?
            }
            None => self
                .runtime
                .submit_graph(native, self.runtime.cpu_device(), graph, values)?,
        };
        s.jobs.insert(
            id,
            Job {
                owner,
                event,
                output_names,
                taken: false,
            },
        );
        Ok(id)
    }
    fn event(&self, owner: SessionId, id: JobId) -> Result<(rt::SessionId, rt::EventId)> {
        let s = self.lock();
        Ok((session(&s, owner)?, job(&s, owner, id)?.event))
    }
    pub(crate) fn set_completion_callback(
        &self,
        owner: SessionId,
        id: JobId,
        callback: impl FnOnce(rt::EventStatus) + Send + 'static,
    ) -> Result<()> {
        let (session, event) = self.event(owner, id)?;
        Ok(self
            .runtime
            .set_completion_callback(session, event, callback)?)
    }
    pub fn poll(&self, owner: SessionId, id: JobId) -> Result<rt::EventStatus> {
        let (s, e) = self.event(owner, id)?;
        Ok(self.runtime.poll(s, e)?)
    }
    pub fn wait(&self, owner: SessionId, id: JobId, timeout: Duration) -> Result<rt::EventStatus> {
        let (s, e) = self.event(owner, id)?;
        // Do not hold the bridge mutex across wait; another caller can cancel,
        // resume dispatch or close the session while this thread is waiting.
        Ok(self.runtime.wait(s, e, timeout)?)
    }
    pub fn cancel(&self, owner: SessionId, id: JobId) -> Result<u32> {
        let (s, e) = self.event(owner, id)?;
        Ok(match self.runtime.cancel(s, e)? {
            rt::CancelResult::CancelledQueued => CANCELLED_QUEUED,
            rt::CancelResult::RequestedRunning => CANCEL_REQUESTED,
            rt::CancelResult::AlreadyTerminal => ALREADY_TERMINAL,
        })
    }
    pub fn take_result(self: &Arc<Self>, owner: SessionId, id: JobId) -> Result<ResultId> {
        let mut s = self.lock();
        let native = session(&s, owner)?;
        let j = job(&s, owner, id)?;
        if j.taken {
            return Err(err(ALREADY_TAKEN, "job result already transferred"));
        }
        let status = self.runtime.poll(native, j.event)?;
        let info = match &status.phase {
            rt::JobPhase::Succeeded(v) => v,
            rt::JobPhase::Queued | rt::JobPhase::Running => {
                return Err(err(NOT_TERMINAL, "job is not terminal"))
            }
            _ => return Err(err(NO_RESULT, "failed/cancelled job has no result")),
        };
        let mut outputs = Vec::with_capacity(info.len());
        let mut capacity = 0usize;
        // Restore graph declaration order (native runtime report stores outputs by name).
        if info.len() != j.output_names.len() {
            return Err(err(INTERNAL, "runtime output count mismatch"));
        }
        for name in &j.output_names {
            let o = info
                .iter()
                .find(|o| &o.name == name)
                .ok_or_else(|| err(INTERNAL, "runtime output name missing"))?;
            let tensor = self.runtime.borrow_output(native, o.id)?;
            capacity = capacity
                .checked_add(tensor.capacity_bytes())
                .ok_or_else(|| err(OVERFLOW, "owned output capacity overflow"))?;
            outputs.push(Output {
                name: name.clone(),
                tensor,
            });
        }
        let mut r = global();
        check_result_quota(&r, capacity)?;
        let result = ResultId { token: token(3)? };
        let quota = acquire_result_quota(&mut r, capacity);
        r.results.insert(
            result,
            Arc::new(ResultRecord {
                outputs,
                status,
                _runtime: self.clone(),
                _quota: quota,
            }),
        );
        // Native event output handles deliberately stay owned until forget/release
        // or session close. Result clones are independently owning, not new copies.
        s.jobs.get_mut(&id).unwrap().taken = true;
        Ok(result)
    }
    pub fn release_job(&self, owner: SessionId, id: JobId) -> Result<()> {
        let mut s = self.lock();
        let native = session(&s, owner)?;
        let event = job(&s, owner, id)?.event;
        let status = self.runtime.poll(native, event)?;
        if !status.phase.is_terminal() {
            return Err(err(NOT_TERMINAL, "job must be terminal before release"));
        }
        if let rt::JobPhase::Succeeded(outputs) = status.phase {
            for o in outputs {
                self.runtime.release_output(native, o.id)?;
            }
        }
        self.runtime.forget_event(native, event)?;
        s.jobs.remove(&id);
        Ok(())
    }
    pub fn pause(&self) -> Result<()> {
        self.runtime.pause_dispatch()?;
        Ok(())
    }
    pub fn resume(&self) -> Result<()> {
        self.runtime.resume_dispatch()?;
        Ok(())
    }
    pub fn info(&self) -> RuntimeInfo {
        self.runtime.stats().into()
    }
    pub fn purge(&self) -> usize {
        self.runtime.purge_idle_host_cache()
    }
    pub fn validate_accounting(&self) -> Result<()> {
        let s = self.lock();
        let native = self.runtime.stats();
        if !s.closed
            && (s.sessions.len() != native.sessions
                || s.jobs.len() + s.typed_jobs.len() > native.event_records
                || s.typed_sessions.keys().any(|k| !s.sessions.contains_key(k)))
        {
            return Err(err(INTERNAL, "bridge/native resource account mismatch"));
        }
        self.runtime.validate_accounting()?;
        Ok(())
    }
    fn shutdown(&self) -> bool {
        let mut s = self.lock();
        if s.closed {
            return false;
        }
        s.closed = true;
        s.sessions.clear();
        s.jobs.clear();
        s.typed_sessions.clear();
        s.typed_jobs.clear();
        drop(s); // callbacks may re-enter C queries during runtime shutdown
        self.runtime.shutdown();
        true
    }
}
impl ResultRecord {
    pub fn count(&self) -> usize {
        self.outputs.len()
    }
    fn output(&self, index: usize) -> Result<&Output> {
        self.outputs
            .get(index)
            .ok_or_else(|| err(BOUNDS, "owned result output index out of range"))
    }
    pub fn name(&self, index: usize) -> Result<&str> {
        Ok(&self.output(index)?.name)
    }
    pub fn tensor(&self, index: usize) -> Result<&rt::PooledTensor> {
        Ok(&self.output(index)?.tensor)
    }
    pub fn info(&self, index: usize) -> Result<OutputInfo> {
        let t = self.tensor(index)?;
        let b = t.logical_bytes();
        let size = t.dtype().byte_size();
        if !b.is_multiple_of(size) {
            return Err(err(INTERNAL, "output byte count mismatch"));
        }
        Ok(OutputInfo {
            dtype: dtype(t.dtype()),
            rank: t.shape().len(),
            elements: b / size,
            logical_bytes: b,
            capacity_bytes: t.capacity_bytes(),
        })
    }
}

#[cfg(test)]
mod namespace_boundary_tests {
    use super::*;
    #[test]
    fn final_runtime_result_generation_is_never_recycled() {
        let counter = AtomicU64::new(TOKEN_LOCAL_MASK / 4);
        assert_eq!(
            token_from(&counter, 3).unwrap(),
            TOKEN_NAMESPACE | TOKEN_LOCAL_MASK
        );
        for tag in 0..4 {
            assert!(token_from(&counter, tag).is_err());
        }
    }
}
