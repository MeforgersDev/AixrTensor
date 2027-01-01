#[cfg(feature = "vulkan")]
use crate::backend::{enumerate_vulkan_adapters, select_vulkan};
use crate::{
    backend::{GraphBackend, JobCancellation, NativeCpu},
    data::PooledTensor,
    types::*,
};
use aixr_graph::schema::{FloatType, TensorSet};
use aixr_graph::{Graph, TensorData};
use aixr_memory::{BufferPool, Request, Reservation};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[path = "typed_async.rs"]
mod typed_async;

static NEXT_RUNTIME: AtomicU64 = AtomicU64::new(1);
fn runtime_id() -> Result<u64> {
    loop {
        let id = NEXT_RUNTIME.load(Ordering::Relaxed);
        let next = id.checked_add(1).ok_or(Error::Overflow)?;
        if NEXT_RUNTIME
            .compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return Ok(id);
        }
    }
}
struct SessionRecord {
    open: bool,
    inflight: usize,
}
type CompletionCallback = Box<dyn FnOnce(EventStatus) + Send + 'static>;

struct EventRecord {
    status: EventStatus,
    callback: Option<CompletionCallback>,
    callback_registered: bool,
    cancel: Arc<JobCancellation>,
    output_slots: usize,
}
struct OutputRecord {
    owner: SessionId,
    tensor: PooledTensor,
}
struct Job {
    session: SessionId,
    event: EventId,
    device: DeviceId,
    graph: Graph,
    inline_ids: BTreeSet<String>,
    inputs: BTreeMap<String, PooledTensor>,
    outputs: BTreeMap<String, PooledTensor>,
    // Real host pool admission charge, held until job is terminal. Temporary
    // aixr-core allocations themselves are not physically backed by this reservation.
    _admission: Reservation,
    native_fence: Option<NativeFenceLimits>,
    cancel: Arc<JobCancellation>,
}
struct JobResult {
    outputs: BTreeMap<String, PooledTensor>,
    wall_ns: Option<u128>,
    failure: Option<Error>,
    cancelled: bool,
    nodes: Vec<NodeTrace>,
    vulkan: Option<VulkanExecutionTrace>,
    cpu_arena: Option<CpuArenaTrace>,
}
impl Job {
    fn run(
        mut self,
        limits: &aixr_graph::Limits,
        backend: &dyn GraphBackend,
    ) -> Result<Option<JobResult>> {
        if self.cancel.requested() {
            return Ok(None);
        }
        let mut input = TensorSet::new();
        for (name, t) in &self.inputs {
            input.insert(name.clone(), t.to_tensor_data()?);
        }
        if self.cancel.requested() {
            return Ok(None);
        }
        if backend.preserves_inline() {
            for i in &mut self.graph.inputs {
                if self.inline_ids.contains(&i.id) {
                    i.data = Some(
                        input
                            .remove(&i.id)
                            .ok_or(Error::Internal("missing staged inline value"))?
                            .data,
                    );
                }
            }
        }
        let outcome = backend.dispatch_job(
            &self.graph,
            &input,
            limits,
            Some(self.session),
            &self.cancel,
            self.native_fence,
        )?;
        let cancelled = self.cancel.requested() || outcome.cancelled;
        let mut failure = outcome.failure;
        let mut wall_ns = None;
        let mut nodes = Vec::new();
        if let Some(report) = outcome.report {
            if report.fallback_used {
                return Err(Error::Internal("backend fallback forbidden"));
            }
            wall_ns = Some(report.elapsed_ns);
            if !cancelled && failure.is_none() {
                let encoded = (|| {
                    if report.outputs.len() != self.outputs.len() {
                        return Err(Error::Internal("graph output count mismatch"));
                    }
                    for (name, data) in &report.outputs {
                        self.outputs
                            .get_mut(name)
                            .ok_or(Error::Internal("unknown graph output"))?
                            .encode(data)?;
                    }
                    Ok(())
                })();
                if let Err(e) = encoded {
                    failure = Some(e);
                }
            }
            nodes = report
                .trace
                .into_iter()
                .map(|n| NodeTrace {
                    backend: n.backend,
                    device: n.device,
                    id: n.id,
                    operation: n.operation,
                    timing_scope: n.timing_scope,
                    actual_host_wall_ns: n.elapsed_ns,
                })
                .collect();
        } else if !cancelled && failure.is_none() {
            return Err(Error::Internal("backend omitted graph report"));
        }
        Ok(Some(JobResult {
            outputs: if cancelled || failure.is_some() {
                BTreeMap::new()
            } else {
                std::mem::take(&mut self.outputs)
            },
            wall_ns,
            failure,
            cancelled,
            nodes,
            vulkan: outcome.trace,
            cpu_arena: outcome.cpu_arena,
        }))
    }
}
#[derive(Default)]
struct State {
    typed: crate::typed::TypedState,
    shutdown: bool,
    paused: bool,
    next_session: u64,
    next_event: u64,
    next_output: u64,
    sessions: BTreeMap<SessionId, SessionRecord>,
    events: BTreeMap<EventId, EventRecord>,
    outputs: BTreeMap<OutputId, OutputRecord>,
    queue: VecDeque<Job>,
    callback_queue: VecDeque<Box<dyn FnOnce() + Send + 'static>>,
    callbacks_outstanding: usize,
    inflight: usize,
    running: usize,
    reserved_output_handles: usize,
    completed: u64,
    failed: u64,
    cancelled: u64,
    rejected: u64,
}
struct RegisteredDevice {
    info: DeviceInfo,
    backend: Arc<dyn GraphBackend>,
}
fn register_devices(
    id: u64,
    config: &RuntimeConfig,
    cpu: Arc<dyn GraphBackend>,
) -> Result<BTreeMap<DeviceId, RegisteredDevice>> {
    let cpu_id = DeviceId {
        runtime: id,
        ordinal: 0,
    };
    #[cfg_attr(not(feature = "vulkan"), allow(unused_mut))]
    let mut devices = BTreeMap::from([(
        cpu_id,
        RegisteredDevice {
            info: DeviceInfo {
                id: cpu_id,
                kind: DeviceKind::NativeCpu,
                backend: if config.prepared_cpu.is_some() {
                    "aixr-execution-plan native CPU arena"
                } else {
                    "aixr-core native CPU"
                },
                workers: config
                    .prepared_cpu
                    .as_ref()
                    .map_or(config.workers, |p| p.contexts * p.workers_per_context),
                host_pool_budget_bytes: config.host_pool.budget_bytes,
                supported_dtypes: vec![FloatType::F32, FloatType::F64],
                selector: "cpu".into(),
                adapter: None,
                max_inflight: config.max_inflight,
                max_contexts: config
                    .prepared_cpu
                    .as_ref()
                    .map_or(config.workers, |p| p.contexts),
            },
            backend: cpu,
        },
    )]);
    if config.vulkan_devices.is_empty() {
        return Ok(devices);
    }
    #[cfg(not(feature = "vulkan"))]
    return Err(Error::UnsupportedDevice(
        "Vulkan support requires the vulkan Cargo feature".into(),
    ));
    #[cfg(feature = "vulkan")]
    {
        let adapters = enumerate_vulkan_adapters()?;
        for (slot, v) in config.vulkan_devices.iter().enumerate() {
            let adapter = select_vulkan(v, &adapters)?;
            let ordinal = u32::try_from(slot.checked_add(1).ok_or(Error::Overflow)?)
                .map_err(|_| Error::Overflow)?;
            let dev = DeviceId {
                runtime: id,
                ordinal,
            };
            let backend = Arc::new(crate::backend::NativeVulkan::open(v, adapter.clone())?);
            devices.insert(
                dev,
                RegisteredDevice {
                    info: DeviceInfo {
                        id: dev,
                        kind: if adapter.physical_gpu {
                            DeviceKind::VulkanPhysical
                        } else {
                            DeviceKind::VulkanSoftware
                        },
                        backend: "aixr-vulkan native Vulkan",
                        workers: v.max_contexts,
                        host_pool_budget_bytes: config.host_pool.budget_bytes,
                        supported_dtypes: vec![FloatType::F32],
                        selector: format!("vulkan:{}", v.adapter_index),
                        adapter: Some(adapter),
                        max_inflight: v.max_inflight,
                        max_contexts: v.max_contexts,
                    },
                    backend,
                },
            );
        }
        Ok(devices)
    }
}
fn device_queue_count(s: &State, d: DeviceId) -> (usize, usize) {
    let mut queued = 0;
    let mut running = 0;
    for event in s.events.values().filter(|r| r.status.device == d) {
        match event.status.phase {
            JobPhase::Queued => queued += 1,
            JobPhase::Running => running += 1,
            _ => {}
        }
    }
    // Typed and float jobs share per-device context admissions.
    for job in s.typed.jobs.values().filter(|j| j.status.device == d) {
        match job.status.phase {
            crate::TypedJobPhase::Queued => queued += 1,
            crate::TypedJobPhase::Running => running += 1,
            _ => {}
        }
    }
    (queued, running)
}
fn typed_reserved_count(s: &State, d: DeviceId) -> usize {
    s.typed
        .jobs
        .values()
        .filter(|j| j.status.device == d && j.status.phase == crate::TypedJobPhase::Reserved)
        .count()
}
struct Shared {
    id: u64,
    config: RuntimeConfig,
    pool: BufferPool,
    devices: BTreeMap<DeviceId, RegisteredDevice>,
    start: Instant,
    state: Mutex<State>,
    wake: Condvar,
}
impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn now(&self) -> u128 {
        self.start.elapsed().as_nanos()
    }
    fn cpu(&self) -> DeviceId {
        DeviceId {
            runtime: self.id,
            ordinal: 0,
        }
    }
    fn session(&self, s: &State, id: SessionId) -> Result<()> {
        if id.runtime != self.id {
            return Err(Error::ForeignHandle);
        }
        if s.sessions.get(&id).is_none_or(|r| !r.open) {
            return Err(Error::StaleSession);
        }
        Ok(())
    }
    fn check_event(&self, s: &State, session: SessionId, event: EventId) -> Result<()> {
        self.session(s, session)?;
        if event.runtime != self.id || event.session != session.seq {
            return Err(Error::ForeignHandle);
        }
        if !s.events.contains_key(&event) {
            return Err(Error::StaleEvent);
        }
        Ok(())
    }
    fn check_output(&self, s: &State, session: SessionId, output: OutputId) -> Result<()> {
        self.session(s, session)?;
        if output.runtime != self.id || output.session != session.seq {
            return Err(Error::ForeignHandle);
        }
        if s.outputs.get(&output).is_none_or(|o| o.owner != session) {
            return Err(Error::StaleOutput);
        }
        Ok(())
    }
}
/// Native CPU worker queue. Drop requests cancellation of queued/running work
/// and joins workers; a running non-interruptible kernel may finish first.
pub struct Runtime {
    shared: Arc<Shared>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    callback_worker: Mutex<Option<JoinHandle<()>>>,
    completion_thread_id: thread::ThreadId,
}
impl Runtime {
    pub fn new(config: RuntimeConfig) -> Result<Self> {
        config.validate()?;
        let backend: Arc<dyn GraphBackend> = if let Some(p) = config.prepared_cpu.clone() {
            Arc::new(crate::prepared_cpu::PreparedCpu::new(
                p,
                config.prepared_cpu_optimization,
            ))
        } else {
            Arc::new(NativeCpu)
        };
        Self::new_with_backend(config, backend)
    }
    fn new_with_backend(config: RuntimeConfig, backend: Arc<dyn GraphBackend>) -> Result<Self> {
        config.validate()?;
        let pool = BufferPool::new(config.host_pool.clone())?;
        let id = runtime_id()?;
        let devices = register_devices(id, &config, backend)?;
        let shared = Arc::new(Shared {
            id,
            config,
            pool,
            devices,
            start: Instant::now(),
            state: Mutex::new(State::default()),
            wake: Condvar::new(),
        });
        let mut workers = Vec::new();
        for ordinal in 0..shared.config.workers {
            let worker_shared = shared.clone();
            match thread::Builder::new()
                .name(format!("aixr-dispatch-{ordinal}"))
                .spawn(move || worker(worker_shared, ordinal))
            {
                Ok(thread) => workers.push(thread),
                Err(e) => {
                    shared.lock().shutdown = true;
                    shared.wake.notify_all();
                    for worker in workers {
                        let _ = worker.join();
                    }
                    return Err(Error::WorkerSpawn(e.to_string()));
                }
            }
        }
        let completion_shared = shared.clone();
        let callback_worker = match thread::Builder::new()
            .name("aixr-completion".into())
            .spawn(move || completion_worker(completion_shared))
        {
            Ok(worker) => worker,
            Err(error) => {
                shared.lock().shutdown = true;
                shared.wake.notify_all();
                for worker in workers {
                    let _ = worker.join();
                }
                return Err(Error::WorkerSpawn(error.to_string()));
            }
        };
        let completion_thread_id = callback_worker.thread().id();
        Ok(Self {
            shared,
            workers: Mutex::new(workers),
            callback_worker: Mutex::new(Some(callback_worker)),
            completion_thread_id,
        })
    }
    pub fn id(&self) -> u64 {
        self.shared.id
    }
    pub fn cpu_device(&self) -> DeviceId {
        self.shared.cpu()
    }
    pub fn devices(&self) -> Vec<DeviceInfo> {
        self.shared
            .devices
            .values()
            .map(|d| d.info.clone())
            .collect()
    }
    /// Snapshot each persistent native context. Acquires context locks without
    /// the runtime scheduler lock; snapshots across contexts are not atomic.
    pub fn vulkan_context_stats(&self, device: DeviceId) -> Result<Vec<VulkanContextStats>> {
        if device.runtime != self.id() {
            return Err(Error::ForeignHandle);
        }
        self.shared
            .devices
            .get(&device)
            .ok_or_else(|| Error::UnsupportedDevice(format!("ordinal {}", device.ordinal)))?
            .backend
            .vulkan_statistics()
    }
    /// Clear retained inline constants from each context. This waits for
    /// current native work, not for all queued future jobs; concurrent
    /// submissions can refill the cache after a context is cleared.
    pub fn clear_vulkan_cache(&self, device: DeviceId) -> Result<()> {
        if device.runtime != self.id() {
            return Err(Error::ForeignHandle);
        }
        self.shared
            .devices
            .get(&device)
            .ok_or_else(|| Error::UnsupportedDevice(format!("ordinal {}", device.ordinal)))?
            .backend
            .clear_vulkan_cache()
    }
    /// Purge idle staging pools, waiting for current context operations only.
    /// Future queued work may refill a context after it has been purged.
    pub fn purge_vulkan_staging_pool(
        &self,
        device: DeviceId,
    ) -> Result<Vec<crate::ContextStagingPurge>> {
        if device.runtime != self.id() {
            return Err(Error::ForeignHandle);
        }
        self.shared
            .devices
            .get(&device)
            .ok_or_else(|| Error::UnsupportedDevice(format!("ordinal {}", device.ordinal)))?
            .backend
            .purge_vulkan_staging_pool()
    }
    /// Purge cached complete native device allocations, not inline constants.
    /// Context operations complete first; concurrent queued work may refill.
    pub fn purge_vulkan_device_pool(
        &self,
        device: DeviceId,
    ) -> Result<Vec<crate::ContextDevicePoolPurge>> {
        if device.runtime != self.id() {
            return Err(Error::ForeignHandle);
        }
        self.shared
            .devices
            .get(&device)
            .ok_or_else(|| Error::UnsupportedDevice(format!("ordinal {}", device.ordinal)))?
            .backend
            .purge_vulkan_device_pool()
    }
    /// Purge idle shared blocks and retire constant-bearing active blocks
    /// independently for each native context. Queued work may refill later.
    pub fn purge_vulkan_suballocation(
        &self,
        device: DeviceId,
    ) -> Result<Vec<crate::ContextSuballocationPurge>> {
        if device.runtime != self.id() {
            return Err(Error::ForeignHandle);
        }
        self.shared
            .devices
            .get(&device)
            .ok_or_else(|| Error::UnsupportedDevice(format!("ordinal {}", device.ordinal)))?
            .backend
            .purge_vulkan_suballocation()
    }
    pub fn find_device(&self, name: &str) -> Result<DeviceId> {
        self.shared
            .devices
            .values()
            .find(|d| d.info.selector == name)
            .map(|d| d.info.id)
            .ok_or_else(|| Error::UnsupportedDevice(name.into()))
    }
    pub fn device_queue_stats(&self) -> Vec<DeviceQueueStats> {
        let s = self.shared.lock();
        self.shared
            .devices
            .values()
            .map(|d| {
                let (queued, running) = device_queue_count(&s, d.info.id);
                DeviceQueueStats {
                    id: d.info.id,
                    queued,
                    running,
                    inflight: queued + running + typed_reserved_count(&s, d.info.id),
                    max_inflight: d.info.max_inflight,
                    max_contexts: d.info.max_contexts,
                }
            })
            .collect()
    }
    pub fn open_session(&self) -> Result<SessionId> {
        let mut s = self.shared.lock();
        if s.shutdown {
            return Err(Error::Shutdown);
        }
        if s.sessions.len() >= self.shared.config.max_sessions {
            return Err(Error::Busy {
                resource: "session",
                limit: self.shared.config.max_sessions,
            });
        }
        let id = SessionId {
            runtime: self.id(),
            seq: s.next_session,
        };
        s.next_session = s.next_session.checked_add(1).ok_or(Error::Overflow)?;
        s.sessions.insert(
            id,
            SessionRecord {
                open: true,
                inflight: 0,
            },
        );
        Ok(id)
    }
    /// Submission performs strict graph validation and stages actual input/output bytes
    /// before publishing a queue record. On any failure RAII releases all reservations,
    /// leaving resource-table counts unchanged.
    pub fn submit_graph(
        &self,
        session: SessionId,
        device: DeviceId,
        graph: Graph,
        external: TensorSet,
    ) -> Result<EventId> {
        self.submit_graph_mode(session, device, graph, external, None)
    }

    /// Explicit native fence route on a registered Vulkan context, using
    /// the same bounded dispatch/output ownership as every Runtime job.
    pub fn submit_graph_native_fence(
        &self,
        session: SessionId,
        device: DeviceId,
        graph: Graph,
        external: TensorSet,
        limits: NativeFenceLimits,
    ) -> Result<EventId> {
        limits.validate()?;
        self.submit_graph_mode(session, device, graph, external, Some(limits))
    }

    fn submit_graph_mode(
        &self,
        session: SessionId,
        device: DeviceId,
        mut graph: Graph,
        external: TensorSet,
        native_fence: Option<NativeFenceLimits>,
    ) -> Result<EventId> {
        let submitted = self.shared.now();
        let mut s = self.shared.lock();
        let result = (|| {
            if s.shutdown {
                return Err(Error::Shutdown);
            }
            self.shared.session(&s, session)?;
            if s.typed.owners.contains_key(&session) {
                return Err(Error::GraphUnsupported(
                    "typed session requires typed graph API".into(),
                ));
            }
            if device.runtime != self.id() {
                return Err(Error::ForeignHandle);
            }
            let registered =
                self.shared.devices.get(&device).ok_or_else(|| {
                    Error::UnsupportedDevice(format!("ordinal {}", device.ordinal))
                })?;

            if native_fence.is_some() && registered.info.kind == DeviceKind::NativeCpu {
                return Err(Error::UnsupportedDevice(
                    "native fence mode requires Vulkan".into(),
                ));
            }
            let c = &self.shared.config;
            if s.inflight + s.typed.inflight() >= c.max_inflight {
                return Err(Error::Busy {
                    resource: "global inflight",
                    limit: c.max_inflight,
                });
            }
            let (queued, running) = device_queue_count(&s, device);
            if queued + running + typed_reserved_count(&s, device) >= registered.info.max_inflight {
                return Err(Error::Busy {
                    resource: "device inflight",
                    limit: registered.info.max_inflight,
                });
            }
            if s.sessions[&session].inflight >= c.max_session_inflight {
                return Err(Error::Busy {
                    resource: "session inflight",
                    limit: c.max_session_inflight,
                });
            }
            if s.events.len() + s.typed.jobs.len() >= c.max_events {
                return Err(Error::Busy {
                    resource: "event record",
                    limit: c.max_events,
                });
            }
            let output_slots = graph.outputs.len();
            let all_outputs = s
                .outputs
                .len()
                .checked_add(s.reserved_output_handles)
                .and_then(|n| n.checked_add(s.typed.output_slots()))
                .and_then(|n| n.checked_add(output_slots))
                .ok_or(Error::Overflow)?;
            if all_outputs > c.max_output_handles {
                return Err(Error::Busy {
                    resource: "output handle",
                    limit: c.max_output_handles,
                });
            }
            let validation = aixr_graph::validate(&graph, &c.graph_limits)
                .map_err(|e| Error::GraphValidation(e.to_string()))?;
            let graph_bytes = validation.values.values().try_fold(0usize, |sum, value| {
                sum.checked_add(
                    value
                        .elements
                        .checked_mul(value.dtype.byte_size())
                        .ok_or(Error::Overflow)?,
                )
                .ok_or(Error::Overflow)
            })?;
            if graph_bytes > c.max_graph_logical_bytes {
                return Err(Error::Busy {
                    resource: "graph logical byte estimate",
                    limit: c.max_graph_logical_bytes,
                });
            }
            // Reserve the graph's cumulative logical tensor bytes before staging.
            let admission = self.shared.pool.reserve(Request::new(graph_bytes, 1))?;
            let admission_charge = admission.charge_bytes();
            let resolved = aixr_graph::execute::resolve_inputs(&graph, &external, &c.graph_limits)
                .map_err(|e| Error::GraphValidation(e.to_string()))?;
            let mut inputs = BTreeMap::new();
            let mut input_capacity = 0usize;
            for (name, data) in resolved {
                let mut pooled =
                    PooledTensor::allocate(&self.shared.pool, data.shape.clone(), data.dtype)?;
                pooled.encode(&data)?;
                input_capacity = input_capacity
                    .checked_add(pooled.capacity_bytes())
                    .ok_or(Error::Overflow)?;
                inputs.insert(name, pooled);
            }
            // Inline values now exist in owned staged bytes; queued graph stores declarations only.
            let inline_ids = graph
                .inputs
                .iter()
                .filter(|i| i.data.is_some())
                .map(|i| i.id.clone())
                .collect();
            for i in &mut graph.inputs {
                i.data = None;
            }
            let mut outputs = BTreeMap::new();
            let mut output_capacity = 0usize;
            for name in &graph.outputs {
                let value = &validation.values[name];
                let pooled =
                    PooledTensor::allocate(&self.shared.pool, value.shape.clone(), value.dtype)?;
                output_capacity = output_capacity
                    .checked_add(pooled.capacity_bytes())
                    .ok_or(Error::Overflow)?;
                outputs.insert(name.clone(), pooled);
            }
            let event = EventId {
                runtime: self.id(),
                session: session.seq,
                seq: s.next_event,
            };
            s.next_event = s.next_event.checked_add(1).ok_or(Error::Overflow)?;
            let cancel = Arc::new(JobCancellation::new());
            let trace = EventTrace {
                cpu_arena: None,
                requested_backend: registered.info.backend,
                requested_adapter: registered.info.adapter.clone(),
                vulkan: None,
                submitted_ns: submitted,
                admitted_ns: self.shared.now(),
                started_ns: None,
                finished_ns: None,
                worker: None,
                graph_wall_ns: None,
                input_capacity_bytes: input_capacity,
                output_capacity_bytes: output_capacity,
                admission_charge_bytes: admission_charge,
                logical_graph_bytes: graph_bytes,
                nodes: Vec::new(),
            };
            s.events.insert(
                event,
                EventRecord {
                    callback: None,
                    callback_registered: false,
                    status: EventStatus {
                        event,
                        device,
                        phase: JobPhase::Queued,
                        cancel_requested: false,
                        trace,
                    },
                    cancel: cancel.clone(),
                    output_slots,
                },
            );
            s.sessions.get_mut(&session).unwrap().inflight += 1;
            s.inflight += 1;
            s.reserved_output_handles += output_slots;
            s.queue.push_back(Job {
                session,
                event,
                device,
                graph,
                inline_ids,
                inputs,
                outputs,
                _admission: admission,
                native_fence,
                cancel,
            });
            Ok(event)
        })();
        if result.is_err() {
            s.rejected = s.rejected.saturating_add(1);
        }
        drop(s);
        self.shared.wake.notify_all();
        result
    }
    /// Register a single one-shot completion callback, invoked on the
    /// runtime completion thread outside the registry lock. The callback owns
    /// a terminal status snapshot; registration after completion is allowed.
    /// Already accepted callbacks are delivered on close/cancel/shutdown.
    /// Callback panics are contained; callbacks must terminate. Callback
    /// registration has its own max_events quota (including invoking callbacks).
    pub fn set_completion_callback(
        &self,
        session: SessionId,
        event: EventId,
        callback: impl FnOnce(EventStatus) + Send + 'static,
    ) -> Result<()> {
        let mut s = self.shared.lock();
        if s.shutdown {
            return Err(Error::Shutdown);
        }
        self.shared.check_event(&s, session, event)?;
        if s.events[&event].callback_registered {
            return Err(Error::InvalidConfig("event callback already registered"));
        }
        if s.callbacks_outstanding >= self.shared.config.max_events {
            return Err(Error::Busy {
                resource: "completion callback",
                limit: self.shared.config.max_events,
            });
        }
        s.callbacks_outstanding += 1;
        let r = s.events.get_mut(&event).expect("checked event");
        r.callback_registered = true;
        r.callback = Some(Box::new(callback));
        if r.status.phase.is_terminal() {
            queue_completion(&mut s, event);
        }
        drop(s);
        self.shared.wake.notify_all();
        Ok(())
    }

    pub fn poll(&self, session: SessionId, event: EventId) -> Result<EventStatus> {
        let s = self.shared.lock();
        self.shared.check_event(&s, session, event)?;
        Ok(s.events[&event].status.clone())
    }
    /// Wait for terminal state, with a monotonic relative timeout.
    pub fn wait(
        &self,
        session: SessionId,
        event: EventId,
        timeout: Duration,
    ) -> Result<EventStatus> {
        let start = Instant::now();
        let mut s = self.shared.lock();
        loop {
            self.shared.check_event(&s, session, event)?;
            let status = &s.events[&event].status;
            if status.phase.is_terminal() {
                return Ok(status.clone());
            }
            let remaining = timeout.checked_sub(start.elapsed()).ok_or(Error::Timeout)?;
            let (guard, timed) = self
                .shared
                .wake
                .wait_timeout(s, remaining.min(Duration::from_secs(60)))
                .unwrap_or_else(|e| e.into_inner());
            s = guard;
            if timed.timed_out() && start.elapsed() >= timeout {
                self.shared.check_event(&s, session, event)?;
                if !s.events[&event].status.phase.is_terminal() {
                    return Err(Error::Timeout);
                }
            }
        }
    }
    pub fn cancel(&self, session: SessionId, event: EventId) -> Result<CancelResult> {
        let mut s = self.shared.lock();
        self.shared.check_event(&s, session, event)?;
        match s.events[&event].status.phase {
            JobPhase::Queued => {
                let pos = s
                    .queue
                    .iter()
                    .position(|j| j.event == event)
                    .ok_or(Error::Internal("queued event absent"))?;
                let job = s.queue.remove(pos).unwrap();
                // Drop the actual input/output buffers and admission charge before publishing terminal state.
                drop(job);
                terminal_cancel(&self.shared, &mut s, session, event);
                drop(s);
                self.shared.wake.notify_all();
                Ok(CancelResult::CancelledQueued)
            }
            JobPhase::Running => {
                let r = s.events.get_mut(&event).unwrap();
                r.cancel.cancel();
                r.status.cancel_requested = true;
                Ok(CancelResult::RequestedRunning)
            }
            _ => Ok(CancelResult::AlreadyTerminal),
        }
    }
    pub fn forget_event(&self, session: SessionId, event: EventId) -> Result<()> {
        let mut s = self.shared.lock();
        self.shared.check_event(&s, session, event)?;
        if !s.events[&event].status.phase.is_terminal() {
            return Err(Error::EventNotTerminal);
        }
        s.events.remove(&event);
        Ok(())
    }
    pub fn borrow_output(&self, session: SessionId, id: OutputId) -> Result<PooledTensor> {
        let s = self.shared.lock();
        self.shared.check_output(&s, session, id)?;
        Ok(s.outputs[&id].tensor.clone())
    }
    pub fn read_output(&self, session: SessionId, id: OutputId) -> Result<TensorData> {
        self.borrow_output(session, id)?.to_tensor_data()
    }
    pub fn release_output(&self, session: SessionId, id: OutputId) -> Result<()> {
        let mut s = self.shared.lock();
        self.shared.check_output(&s, session, id)?;
        s.outputs.remove(&id);
        Ok(())
    }
    /// Immediately invalidates session-owned handles, removes queued work and
    /// marks running work cancelled. A running native graph may finish first.
    pub fn close_session(&self, session: SessionId) -> Result<()> {
        let mut s = self.shared.lock();
        self.shared.session(&s, session)?;
        let typed = if s.typed.owners.contains_key(&session) {
            typed_async::close_typed_locked(&self.shared, &mut s, session)
        } else {
            close_locked(&self.shared, &mut s, session);
            None
        };
        drop(s);
        retire_typed(&self.shared, typed);
        self.shared.wake.notify_all();
        Ok(())
    }
    pub fn pause_dispatch(&self) -> Result<()> {
        let mut s = self.shared.lock();
        if s.shutdown {
            return Err(Error::Shutdown);
        }
        s.paused = true;
        Ok(())
    }
    pub fn resume_dispatch(&self) -> Result<()> {
        let mut s = self.shared.lock();
        if s.shutdown {
            return Err(Error::Shutdown);
        }
        s.paused = false;
        drop(s);
        self.shared.wake.notify_all();
        Ok(())
    }
    pub fn stats(&self) -> RuntimeStats {
        let s = self.shared.lock();
        RuntimeStats {
            dispatch_paused: s.paused,
            sessions: s.sessions.values().filter(|r| r.open).count(),
            closing_sessions: s.sessions.values().filter(|r| !r.open).count(),
            queued: s.queue.len() + s.typed.queue.len(),
            running: s.running + s.typed.running(),
            inflight: s.inflight + s.typed.inflight(),
            event_records: s.events.len() + s.typed.jobs.len(),
            outputs: s.outputs.len() + s.typed.retained_output_slots(),
            reserved_output_handles: s.reserved_output_handles + s.typed.reserved_output_slots(),
            completed_jobs: s.completed.saturating_add(s.typed.completed),
            failed_jobs: s.failed.saturating_add(s.typed.failed),
            cancelled_jobs: s.cancelled.saturating_add(s.typed.cancelled),
            rejected_submissions: s.rejected,
            host_pool: self.shared.pool.stats(),
        }
    }
    pub fn purge_idle_host_cache(&self) -> usize {
        self.shared.pool.purge()
    }
    pub fn validate_accounting(&self) -> Result<()> {
        let s = self.shared.lock();
        let inflight = s
            .events
            .values()
            .filter(|r| !r.status.phase.is_terminal())
            .count();
        let running = s
            .events
            .values()
            .filter(|r| r.status.phase == JobPhase::Running)
            .count();
        let reserved = s
            .events
            .values()
            .filter(|r| !r.status.phase.is_terminal())
            .map(|r| r.output_slots)
            .sum::<usize>();
        if inflight != s.inflight
            || running != s.running
            || s.queue.len() + running != inflight
            || reserved != s.reserved_output_handles
            || s.outputs.len() + reserved + s.typed.output_slots()
                > self.shared.config.max_output_handles
            || s.events.len() > self.shared.config.max_events
            || s.sessions.len() > self.shared.config.max_sessions
            || inflight + s.typed.inflight() > self.shared.config.max_inflight
            || s.events.len() + s.typed.jobs.len() > self.shared.config.max_events
        {
            return Err(Error::Internal("resource table count mismatch"));
        }
        for (id, session) in &s.sessions {
            if s.events
                .iter()
                .filter(|(e, r)| e.session == id.seq && !r.status.phase.is_terminal())
                .count()
                != session.inflight
            {
                return Err(Error::Internal("session inflight count mismatch"));
            }
        }
        for d in self.shared.devices.values() {
            let (queued, running) = device_queue_count(&s, d.info.id);
            if queued + running + typed_reserved_count(&s, d.info.id) > d.info.max_inflight
                || running > d.info.max_contexts
            {
                return Err(Error::Internal("per-device queue bound"));
            }
        }
        for job in &s.queue {
            if s.events
                .get(&job.event)
                .is_none_or(|r| r.status.phase != JobPhase::Queued)
            {
                return Err(Error::Internal("queue event mismatch"));
            }
        }
        if s.typed.workers() > self.shared.config.workers
            || s.typed
                .owners
                .iter()
                .any(|(id, _)| !s.sessions.contains_key(id))
            || s.typed.jobs.iter().any(|(id, j)| {
                let owner = SessionId {
                    runtime: id.runtime,
                    seq: id.session,
                };
                !s.typed.owners.contains_key(&owner)
                    || s.sessions
                        .get(&owner)
                        .is_none_or(|r| !r.open && j.status.phase != crate::TypedJobPhase::Running)
            })
        {
            return Err(Error::Internal("typed resource table mismatch"));
        }
        let awaiting_callbacks = s.events.values().filter(|r| r.callback.is_some()).count()
            + s.typed
                .jobs
                .values()
                .filter(|r| r.callback.is_some())
                .count();
        let queued_callbacks = s.callback_queue.len();
        if s.callbacks_outstanding > self.shared.config.max_events
            || s.callbacks_outstanding < awaiting_callbacks + queued_callbacks
            || s.callbacks_outstanding - awaiting_callbacks - queued_callbacks > 1
        {
            return Err(Error::Internal("completion callback accounting mismatch"));
        }
        typed_async::validate_accounting(&self.shared, &s)?;
        self.shared.pool.validate_accounting()?;
        Ok(())
    }
    /// Stops admission, cancels all sessions and joins worker threads.
    pub fn shutdown(&self) {
        let mut s = self.shared.lock();
        s.shutdown = true;
        let sessions: Vec<_> = s
            .sessions
            .iter()
            .filter_map(|(id, r)| r.open.then_some(*id))
            .collect();
        let mut typed = Vec::new();
        for session in sessions {
            if s.typed.owners.contains_key(&session) {
                typed.extend(typed_async::close_typed_locked(
                    &self.shared,
                    &mut s,
                    session,
                ));
            } else {
                close_locked(&self.shared, &mut s, session);
            }
        }
        drop(s);
        for owner in typed {
            retire_typed(&self.shared, Some(owner));
        }
        self.shared.wake.notify_all();
        let mut s = self.shared.lock();
        while !s.typed.jobs.is_empty() || s.typed.retiring_workers != 0 {
            s = self.shared.wake.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        drop(s);
        let workers = std::mem::take(&mut *self.workers.lock().unwrap_or_else(|e| e.into_inner()));
        for h in workers {
            let _ = h.join();
        }
        // Never hold the handle lock through join. A completion callback is
        // allowed to re-enter shutdown; skip joining its own current thread.
        let callback_worker = self
            .callback_worker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if thread::current().id() != self.completion_thread_id {
            // A callback that re-entered shutdown can already have detached
            // the callback worker handle. External shutdown still waits until
            // every accepted callback has actually returned.
            let mut s = self.shared.lock();
            while s.callbacks_outstanding != 0 {
                s = self.shared.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            drop(s);
            if let Some(h) = callback_worker {
                let _ = h.join();
            }
        }
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn release_slots(s: &mut State, session: SessionId, event: EventId) {
    let output_slots = s.events[&event].output_slots;
    s.reserved_output_handles -= output_slots;
    s.inflight -= 1;
    s.sessions
        .get_mut(&session)
        .expect("live job session")
        .inflight -= 1;
}
fn terminal_cancel(shared: &Shared, s: &mut State, session: SessionId, event: EventId) {
    release_slots(s, session, event);
    let r = s.events.get_mut(&event).unwrap();
    r.cancel.cancel();
    r.status.cancel_requested = true;
    r.status.phase = JobPhase::Cancelled;
    r.status.trace.finished_ns = Some(shared.now());
    s.cancelled = s.cancelled.saturating_add(1);
    queue_completion(s, event);
}
fn close_locked(shared: &Shared, s: &mut State, session: SessionId) {
    s.sessions.get_mut(&session).unwrap().open = false;
    let mut i = 0;
    while i < s.queue.len() {
        if s.queue[i].session == session {
            let job = s.queue.remove(i).unwrap();
            let event = job.event;
            drop(job);
            terminal_cancel(shared, s, session, event);
        } else {
            i += 1;
        }
    }
    for (id, r) in &mut s.events {
        if id.session == session.seq && r.status.phase == JobPhase::Running {
            r.cancel.cancel();
            r.status.cancel_requested = true;
        }
    }
    s.events
        .retain(|id, r| id.session != session.seq || !r.status.phase.is_terminal());
    s.outputs.retain(|_, o| o.owner != session);
    if s.sessions[&session].inflight == 0 {
        s.sessions.remove(&session);
    }
}
fn queue_completion(s: &mut State, event: EventId) {
    let r = s.events.get_mut(&event).expect("completion event exists");
    debug_assert!(r.status.phase.is_terminal());
    if let Some(callback) = r.callback.take() {
        let status = r.status.clone();
        s.callback_queue
            .push_back(Box::new(move || callback(status)));
    }
}
fn completion_worker(shared: Arc<Shared>) {
    loop {
        let callback = {
            let mut s = shared.lock();
            loop {
                if let Some(job) = s.callback_queue.pop_front() {
                    break job;
                }
                if s.shutdown && s.callbacks_outstanding == 0 {
                    return;
                }
                s = shared.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(callback));
        let mut s = shared.lock();
        s.callbacks_outstanding -= 1;
        drop(s);
        shared.wake.notify_all();
    }
}
fn worker(shared: Arc<Shared>, ordinal: usize) {
    'dispatch: loop {
        let job = {
            let mut s = shared.lock();
            loop {
                if s.queue.is_empty() && s.typed.queue.is_empty() && s.shutdown {
                    return;
                }
                if !s.paused {
                    let float_pos = s.queue.iter().position(|j| {
                        device_queue_count(&s, j.device).1
                            < shared.devices[&j.device].info.max_contexts
                    });
                    let typed_pos = s.typed.queue.iter().position(|j| {
                        let device = s.typed.jobs[&j.id].status.device;
                        device_queue_count(&s, device).1 < shared.devices[&device].info.max_contexts
                    });
                    if let Some(pos) =
                        typed_pos.filter(|_| s.typed.prefer_typed || float_pos.is_none())
                    {
                        s.typed.prefer_typed = false;
                        let job = typed_async::pop_dispatch(&shared, &mut s, ordinal, pos);
                        drop(s);
                        shared.wake.notify_all();
                        typed_async::run_dispatch(&shared, job);
                        continue 'dispatch;
                    }
                    if let Some(pos) = float_pos {
                        s.typed.prefer_typed = true;
                        let job = s.queue.remove(pos).expect("registered queued job");
                        let r = s.events.get_mut(&job.event).expect("queued event");
                        r.status.phase = JobPhase::Running;
                        r.status.trace.started_ns = Some(shared.now());
                        r.status.trace.worker = Some(ordinal);
                        s.running += 1;
                        shared.wake.notify_all();
                        break job;
                    }
                }
                s = shared.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        let session = job.session;
        let event = job.event;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let backend = shared.devices[&job.device].backend.as_ref();
            job.run(&shared.config.graph_limits, backend)
        }))
        .unwrap_or(Err(Error::WorkerPanicked));
        let mut s = shared.lock();
        s.running -= 1;
        // The job owned its staging inputs and admission reservation; these
        // dropped before the completion state is published.
        let closing = !s.sessions[&session].open;
        let cancelled = s.events[&event].cancel.requested() || closing || s.shutdown;
        release_slots(&mut s, session, event);
        let mut wall = None;
        let mut nodes = Vec::new();
        let mut vulkan = None;
        let mut cpu_arena = None;
        let phase = if cancelled {
            if let Ok(Some(result)) = result {
                wall = result.wall_ns;
                nodes = result.nodes;
                vulkan = result.vulkan;
                cpu_arena = result.cpu_arena;
                drop(result.outputs);
            }
            s.cancelled = s.cancelled.saturating_add(1);
            JobPhase::Cancelled
        } else {
            match result {
                Ok(Some(result)) => {
                    wall = result.wall_ns;
                    nodes = result.nodes;
                    vulkan = result.vulkan;
                    cpu_arena = result.cpu_arena;
                    let count = u64::try_from(result.outputs.len()).ok();
                    if result.cancelled {
                        s.cancelled = s.cancelled.saturating_add(1);
                        JobPhase::Cancelled
                    } else if let Some(e) = result.failure {
                        s.failed = s.failed.saturating_add(1);
                        JobPhase::Failed(e)
                    } else if count.and_then(|n| s.next_output.checked_add(n)).is_none() {
                        s.failed = s.failed.saturating_add(1);
                        JobPhase::Failed(Error::Overflow)
                    } else {
                        let mut handles = Vec::new();
                        for (name, tensor) in result.outputs {
                            let id = OutputId {
                                runtime: shared.id,
                                session: session.seq,
                                seq: s.next_output,
                            };
                            s.next_output += 1;
                            handles.push(OutputInfo {
                                id,
                                name,
                                shape: tensor.shape().to_vec(),
                                dtype: tensor.dtype(),
                                logical_bytes: tensor.logical_bytes(),
                            });
                            s.outputs.insert(
                                id,
                                OutputRecord {
                                    owner: session,
                                    tensor,
                                },
                            );
                        }
                        s.completed = s.completed.saturating_add(1);
                        JobPhase::Succeeded(handles)
                    }
                }
                Ok(None) => {
                    s.cancelled = s.cancelled.saturating_add(1);
                    JobPhase::Cancelled
                }
                Err(e) => {
                    s.failed = s.failed.saturating_add(1);
                    JobPhase::Failed(e)
                }
            }
        };
        {
            let r = s.events.get_mut(&event).unwrap();
            r.status.phase = phase;
            r.status.trace.finished_ns = Some(shared.now());
            r.status.trace.graph_wall_ns = wall;
            r.status.trace.nodes = nodes;
            r.status.trace.vulkan = vulkan;
            r.status.trace.cpu_arena = cpu_arena;
        }
        queue_completion(&mut s, event);
        if closing {
            s.events.remove(&event);
            if s.sessions[&session].inflight == 0 {
                s.sessions.remove(&session);
            }
        }
        drop(s);
        shared.wake.notify_all();
    }
}

// These methods intentionally reuse the same State lock as the floating graph
// path. Native TypedSession work and teardown occur outside that lock.
impl Runtime {
    /// Create a strict typed CPU or registered Vulkan session. CPU uses a
    /// bounded native worker pool; Vulkan uses the common registered
    /// context queue and default per-job resident cap. No F64 coercion.
    pub fn open_typed_session(
        &self,
        device: DeviceId,
        graph: &aixr_typed_graph::Graph,
        limits: &aixr_typed_graph::Limits,
        config: aixr_typed_graph::SessionConfig,
    ) -> Result<SessionId> {
        self.open_typed_session_with_device_budget(
            device,
            graph,
            limits,
            config,
            self.shared.config.max_graph_logical_bytes as u64,
        )
    }

    /// Typed GPU admission has an explicit conservative resident-word cap;
    /// CPU uses only existing logical host limits. Registered native context
    /// physical allocation budgets remain independently enforced.
    pub fn open_typed_session_with_device_budget(
        &self,
        device: DeviceId,
        graph: &aixr_typed_graph::Graph,
        limits: &aixr_typed_graph::Limits,
        config: aixr_typed_graph::SessionConfig,
        max_resident_word_bytes: u64,
    ) -> Result<SessionId> {
        self.open_typed_session_mode(device, graph, limits, config, max_resident_word_bytes, None)
    }
    /// Explicit signed native event DAG on a registered Vulkan context. This
    /// session's immutable graph is preflighted before admission and no
    /// unsupported dtype/op silently falls back to synchronous or CPU work.
    pub fn open_typed_session_native_fence(
        &self,
        device: DeviceId,
        graph: &aixr_typed_graph::Graph,
        limits: &aixr_typed_graph::Limits,
        config: aixr_typed_graph::SessionConfig,
        max_resident_word_bytes: u64,
        native_fence: NativeFenceLimits,
    ) -> Result<SessionId> {
        native_fence.validate()?;
        self.open_typed_session_mode(
            device,
            graph,
            limits,
            config,
            max_resident_word_bytes,
            Some(crate::TypedFenceMode::Complete(native_fence)),
        )
    }

    /// Explicit bounded-window signed native event DAG. All lowering is
    /// checked before session admission; fence-complete dead backing leases
    /// retire between windows. This route never silently falls back.
    pub fn open_typed_session_native_fence_windowed(
        &self,
        device: DeviceId,
        graph: &aixr_typed_graph::Graph,
        limits: &aixr_typed_graph::Limits,
        config: aixr_typed_graph::SessionConfig,
        max_resident_word_bytes: u64,
        native_fence: NativeFenceLimits,
    ) -> Result<SessionId> {
        native_fence.validate()?;
        self.open_typed_session_mode(
            device,
            graph,
            limits,
            config,
            max_resident_word_bytes,
            Some(crate::TypedFenceMode::Windowed(native_fence)),
        )
    }

    fn open_typed_session_mode(
        &self,
        device: DeviceId,
        graph: &aixr_typed_graph::Graph,
        limits: &aixr_typed_graph::Limits,
        config: aixr_typed_graph::SessionConfig,
        max_resident_word_bytes: u64,
        native_fence: Option<crate::TypedFenceMode>,
    ) -> Result<SessionId> {
        if device.runtime != self.id() {
            return Err(Error::ForeignHandle);
        }
        let registered = self
            .shared
            .devices
            .get(&device)
            .ok_or_else(|| Error::UnsupportedDevice(format!("ordinal {}", device.ordinal)))?;
        let cpu = device == self.cpu_device();
        if cpu && native_fence.is_some() {
            return Err(Error::UnsupportedDevice(
                "native typed fence route requires Vulkan".into(),
            ));
        }
        let c = &self.shared.config;
        let window = config
            .workers
            .workers
            .checked_add(config.workers.queue_capacity)
            .ok_or(Error::Overflow)?;
        if config.workers.workers == 0
            || config.workers.workers > c.workers
            || config.workers.queue_capacity == 0
            || config.max_inflight_jobs == 0
            || config.max_inflight_jobs > window
            || (!cpu && config.max_inflight_jobs > registered.info.max_inflight)
            || config.max_inflight_jobs > c.max_session_inflight
            || config.max_inflight_logical_bytes > c.host_pool.budget_bytes
        {
            return Err(Error::InvalidConfig(
                "typed session exceeds runtime worker/job/byte limits",
            ));
        }
        // Validate before allocating workers; keep the final admission check
        // in the scheduler lock to avoid racing other session creation.
        if cpu && c.prepared_cpu.is_some() {
            return Err(Error::GraphUnsupported(
                "typed graphs do not use prepared CPU arena".into(),
            ));
        }
        if graph.inputs.len() > c.graph_limits.max_inputs
            || graph.nodes.len() > c.graph_limits.max_nodes
            || graph.outputs.len() > c.graph_limits.max_outputs
        {
            return Err(Error::GraphValidation(
                "typed graph exceeds runtime graph count limits".into(),
            ));
        }
        let validated = aixr_typed_graph::validate(graph, limits)
            .map_err(|e| Error::GraphValidation(e.to_string()))?;
        if validated.estimated_scalar_work() > c.graph_limits.max_scalar_work {
            return Err(Error::GraphValidation(
                "typed graph exceeds runtime scalar work limit".into(),
            ));
        }
        let mut total_elements = 0usize;
        for v in validated.values().values() {
            if v.shape.len() > c.graph_limits.max_rank
                || v.shape.iter().any(|&d| d > c.graph_limits.max_dim)
                || v.elements > c.graph_limits.max_elements
            {
                return Err(Error::GraphValidation(
                    "typed graph exceeds runtime shape limits".into(),
                ));
            }
            total_elements = total_elements
                .checked_add(v.elements)
                .ok_or(Error::Overflow)?;
        }
        if total_elements > c.graph_limits.max_total_elements {
            return Err(Error::GraphValidation(
                "typed graph exceeds runtime total element limit".into(),
            ));
        }
        if validated.total_logical_bytes() > c.max_graph_logical_bytes {
            return Err(Error::Busy {
                resource: "typed graph logical byte estimate",
                limit: c.max_graph_logical_bytes,
            });
        }
        let gpu_executor = if cpu {
            None
        } else {
            #[cfg(feature = "vulkan")]
            {
                if max_resident_word_bytes == 0 {
                    return Err(Error::InvalidConfig("zero typed Vulkan resident cap"));
                }
                Some(crate::typed_executor::TypedExecutor::vulkan(
                    validated,
                    config,
                    registered.backend.clone(),
                    max_resident_word_bytes,
                    native_fence,
                )?)
            }
            #[cfg(not(feature = "vulkan"))]
            {
                let _ = max_resident_word_bytes;
                return Err(Error::UnsupportedDevice(
                    "typed Vulkan requires vulkan feature".into(),
                ));
            }
        };
        let worker_count = if cpu { config.workers.workers } else { 0 };
        let mut s = self.shared.lock();
        if s.shutdown {
            return Err(Error::Shutdown);
        }
        if s.sessions.len() >= c.max_sessions {
            return Err(Error::Busy {
                resource: "session",
                limit: c.max_sessions,
            });
        }
        if s.typed
            .workers()
            .checked_add(worker_count)
            .ok_or(Error::Overflow)?
            > c.workers
        {
            return Err(Error::Busy {
                resource: "typed worker",
                limit: c.workers,
            });
        }
        let id = SessionId {
            runtime: self.id(),
            seq: s.next_session,
        };
        let next = s.next_session.checked_add(1).ok_or(Error::Overflow)?;
        let executor = match gpu_executor {
            Some(s) => s,
            None => crate::typed_executor::TypedExecutor::cpu(graph, limits, config)?,
        };
        s.next_session = next;
        s.sessions.insert(
            id,
            SessionRecord {
                open: true,
                inflight: 0,
            },
        );
        s.typed.owners.insert(
            id,
            crate::typed::TypedOwner {
                executor: Arc::new(executor),
                workers: worker_count,
                device,
                device_kind: registered.info.kind,
                external_inputs: graph
                    .inputs
                    .iter()
                    .filter(|i| i.constant.is_none())
                    .map(|i| i.id.clone())
                    .collect(),
                output_slots: graph.outputs.len(),
            },
        );
        Ok(id)
    }
    pub fn typed_session_stats(
        &self,
        session: SessionId,
    ) -> Result<aixr_typed_graph::SessionStats> {
        let s = self.shared.lock();
        self.shared.session(&s, session)?;
        Ok(s.typed
            .owners
            .get(&session)
            .ok_or(Error::StaleSession)?
            .executor
            .stats())
    }
    pub fn typed_stats(&self) -> crate::TypedRuntimeStats {
        let s = self.shared.lock();
        let running = s.typed.running();
        crate::TypedRuntimeStats {
            sessions: s
                .typed
                .owners
                .keys()
                .filter(|id| s.sessions.get(id).is_some_and(|r| r.open))
                .count(),
            closed_draining_sessions: s
                .typed
                .owners
                .keys()
                .filter(|id| s.sessions.get(id).is_some_and(|r| !r.open))
                .count(),
            reserved: s.typed.phase_count(crate::TypedJobPhase::Reserved),
            queued: s.typed.queue.len(),
            running,
            terminal: s.typed.jobs.len() - s.typed.inflight(),
            results_retained: s.typed.jobs.values().filter(|j| j.result.is_some()).count(),
            retained_output_slots: s.typed.retained_output_slots(),
            worker_threads: s.typed.workers(),
            reserved_logical_bytes: s
                .typed
                .jobs
                .values()
                .filter(|j| j.reservation.is_some())
                .map(|j| j.status.logical_reservation.total_bytes)
                .sum(),
            completed: s.typed.completed,
            failed: s.typed.failed,
            cancelled: s.typed.cancelled,
        }
    }
}
fn take_typed_owner(s: &mut State, id: SessionId) -> Option<crate::typed::TypedOwner> {
    let owner = s.typed.owners.remove(&id)?;
    s.typed.retiring_workers += owner.workers;
    Some(owner)
}
fn retire_typed(shared: &Shared, owner: Option<crate::typed::TypedOwner>) {
    if let Some(owner) = owner {
        let workers = owner.workers;
        drop(owner); // native pool joins outside scheduler lock
        shared.lock().typed.retiring_workers -= workers;
        shared.wake.notify_all();
    }
}
#[cfg(test)]
mod failure_tests {
    use super::*;
    use aixr_graph::schema::{Attributes, Input, Node, Operation, Scalar};
    use std::sync::atomic::AtomicUsize;
    struct FaultOnce {
        calls: AtomicUsize,
        panic: bool,
    }
    impl GraphBackend for FaultOnce {
        fn dispatch(
            &self,
            g: &Graph,
            x: &TensorSet,
            l: &aixr_graph::Limits,
        ) -> Result<aixr_graph::RunReport> {
            // Explicit unit-test failure injection. Successful second call uses
            // actual native CPU execution, not a simulated backend result.
            if self.calls.fetch_add(1, Ordering::Relaxed) == 0 {
                if self.panic {
                    panic!("injected worker-dispatch panic");
                }
                return Err(Error::GraphExecution("injected backend failure".into()));
            }
            NativeCpu.dispatch(g, x, l)
        }
    }
    fn scalar_graph() -> Graph {
        Graph {
            version: 1,
            inputs: vec![Input {
                id: "x".into(),
                shape: vec![],
                dtype: FloatType::F32,
                data: Some(vec![Scalar::Number(7.)]),
            }],
            nodes: vec![Node {
                id: "neg".into(),
                op: Operation::Neg,
                inputs: vec!["x".into()],
                attrs: Attributes::default(),
            }],
            outputs: vec!["neg".into()],
        }
    }
    fn fault_test(panic: bool, expected: Error) {
        let r = Runtime::new_with_backend(
            RuntimeConfig::bounded(4096, 1),
            Arc::new(FaultOnce {
                calls: AtomicUsize::new(0),
                panic,
            }),
        )
        .unwrap();
        let s = r.open_session().unwrap();
        let a = r
            .submit_graph(s, r.cpu_device(), scalar_graph(), TensorSet::new())
            .unwrap();
        assert_eq!(
            r.wait(s, a, Duration::from_secs(10)).unwrap().phase,
            JobPhase::Failed(expected)
        );
        assert_eq!(r.stats().failed_jobs, 1);
        assert_eq!(r.stats().inflight, 0);
        assert_eq!(r.stats().reserved_output_handles, 0);
        assert_eq!(r.stats().host_pool.reservations, 0);
        assert_eq!(r.stats().host_pool.live_capacity_bytes, 0);
        r.purge_idle_host_cache();
        assert_eq!(r.stats().host_pool.charged_bytes(), 0);
        let b = r
            .submit_graph(s, r.cpu_device(), scalar_graph(), TensorSet::new())
            .unwrap();
        let phase = r.wait(s, b, Duration::from_secs(10)).unwrap().phase;
        let JobPhase::Succeeded(out) = phase else {
            panic!("worker did not recover")
        };
        assert_eq!(r.read_output(s, out[0].id).unwrap().data[0].value(), -7.);
        assert_eq!(r.stats().completed_jobs, 1);
        r.validate_accounting().unwrap();
    }
    #[test]
    fn backend_error_releases_every_charge_and_worker_recovers() {
        fault_test(
            false,
            Error::GraphExecution("injected backend failure".into()),
        );
    }
    #[test]
    fn worker_panic_releases_every_charge_and_worker_recovers() {
        fault_test(true, Error::WorkerPanicked);
    }
}
