//! Strict native dispatch. Registered Vulkan devices own bounded persistent contexts.
#[cfg(feature = "vulkan")]
use crate::VulkanDeviceConfig;
use crate::{Error, Result, VulkanAdapterInfo, VulkanContextStats, VulkanExecutionTrace};
use aixr_graph::schema::TensorSet;
use aixr_graph::{Graph, Limits, RunReport};
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) struct JobCancellation {
    pub(crate) cpu_token: aixr_execution_plan::CancellationToken,
    flag: AtomicBool,
    #[cfg(feature = "vulkan")]
    token: aixr_graph::vulkan::CancellationToken,
}
impl JobCancellation {
    pub fn new() -> Self {
        Self {
            flag: AtomicBool::new(false),
            cpu_token: aixr_execution_plan::CancellationToken::new(),
            #[cfg(feature = "vulkan")]
            token: aixr_graph::vulkan::CancellationToken::new(),
        }
    }
    pub fn requested(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }
    pub fn cancel(&self) {
        self.cpu_token.cancel();
        self.flag.store(true, Ordering::Release);
        #[cfg(feature = "vulkan")]
        self.token.cancel();
    }
}
pub(crate) struct DispatchOutcome {
    pub cpu_arena: Option<crate::CpuArenaTrace>,
    pub report: Option<RunReport>,
    pub trace: Option<VulkanExecutionTrace>,
    pub failure: Option<Error>,
    pub cancelled: bool,
}
pub(crate) trait GraphBackend: Send + Sync {
    fn dispatch(&self, graph: &Graph, inputs: &TensorSet, limits: &Limits) -> Result<RunReport>;
    fn dispatch_job(
        &self,
        graph: &Graph,
        inputs: &TensorSet,
        limits: &Limits,
        _owner: Option<crate::SessionId>,
        _cancel: &JobCancellation,
        native_fence: Option<crate::NativeFenceLimits>,
    ) -> Result<DispatchOutcome> {
        if native_fence.is_some() {
            return Err(Error::UnsupportedDevice(
                "native fence mode requires Vulkan".into(),
            ));
        }
        Ok(DispatchOutcome {
            cpu_arena: None,
            report: Some(self.dispatch(graph, inputs, limits)?),
            trace: None,
            failure: None,
            cancelled: false,
        })
    }
    fn preserves_inline(&self) -> bool {
        false
    }
    #[cfg(feature = "vulkan")]
    fn typed_preflight(
        &self,
        _graph: &aixr_typed_graph::ValidatedGraph,
        _max_resident_bytes: u64,
        _native_fence: Option<crate::TypedFenceMode>,
    ) -> Result<u64> {
        Err(Error::UnsupportedDevice("not a typed Vulkan device".into()))
    }
    #[cfg(feature = "vulkan")]
    fn dispatch_typed(
        &self,
        _graph: &aixr_typed_graph::ValidatedGraph,
        _external: &aixr_typed_graph::TensorSet,
        _max_resident_bytes: u64,
        _cancel: &aixr_typed_graph::CancellationToken,
        _native_fence: Option<crate::TypedFenceMode>,
    ) -> Result<(aixr_typed_graph::ExecutionReport, crate::TypedVulkanTrace)> {
        Err(Error::UnsupportedDevice("not a typed Vulkan device".into()))
    }
    fn vulkan_statistics(&self) -> Result<Vec<VulkanContextStats>> {
        Err(Error::UnsupportedDevice("not a Vulkan device".into()))
    }
    fn clear_vulkan_cache(&self) -> Result<()> {
        Err(Error::UnsupportedDevice("not a Vulkan device".into()))
    }
    fn purge_vulkan_staging_pool(&self) -> Result<Vec<crate::ContextStagingPurge>> {
        Err(Error::UnsupportedDevice("not a Vulkan device".into()))
    }
    fn purge_vulkan_device_pool(&self) -> Result<Vec<crate::ContextDevicePoolPurge>> {
        Err(Error::UnsupportedDevice("not a Vulkan device".into()))
    }
    fn purge_vulkan_suballocation(&self) -> Result<Vec<crate::ContextSuballocationPurge>> {
        Err(Error::UnsupportedDevice("not a Vulkan device".into()))
    }
}
pub(crate) struct NativeCpu;
impl GraphBackend for NativeCpu {
    fn dispatch(&self, graph: &Graph, inputs: &TensorSet, limits: &Limits) -> Result<RunReport> {
        let report = aixr_graph::execute(graph, inputs, limits)
            .map_err(|e| Error::GraphExecution(e.to_string()))?;
        if report.device != "cpu" || report.fallback_used || report.vulkan.is_some() {
            return Err(Error::Internal(
                "native CPU dispatch returned another backend",
            ));
        }
        Ok(report)
    }
}

#[cfg(feature = "vulkan")]
fn adapter_info(i: aixr_vulkan::DeviceInfo) -> VulkanAdapterInfo {
    VulkanAdapterInfo {
        adapter_index: i.index,
        name: i.name,
        kind: format!("{:?}", i.kind),
        uuid: i.uuid.iter().map(|b| format!("{b:02x}")).collect(),
        vendor_id: i.vendor_id,
        device_id: i.device_id,
        api_version: i.api_version,
        driver_version: i.driver_version,
        physical_gpu: i.kind.is_physical_gpu(),
        software_cpu: i.kind == aixr_vulkan::AdapterKind::SoftwareCpu,
        compute_queue: i.compute_queue_family.is_some(),
        shader_int64: i.shader_int64,
        memory_heaps: i
            .memory_heaps
            .iter()
            .map(|h| (h.size_bytes, h.device_local))
            .collect(),
    }
}
pub fn enumerate_vulkan_adapters() -> Result<Vec<VulkanAdapterInfo>> {
    #[cfg(feature = "vulkan")]
    {
        Ok(aixr_vulkan::enumerate_devices()
            .map_err(|e| Error::UnsupportedDevice(e.to_string()))?
            .into_iter()
            .map(adapter_info)
            .collect())
    }
    #[cfg(not(feature = "vulkan"))]
    {
        Err(Error::UnsupportedDevice(
            "Vulkan support requires the vulkan Cargo feature".into(),
        ))
    }
}
#[cfg(feature = "vulkan")]
pub(crate) fn select_vulkan(
    config: &VulkanDeviceConfig,
    adapters: &[VulkanAdapterInfo],
) -> Result<VulkanAdapterInfo> {
    let a = adapters
        .iter()
        .find(|a| a.adapter_index == config.adapter_index)
        .ok_or_else(|| {
            Error::UnsupportedDevice(format!("vulkan:{} absent", config.adapter_index))
        })?;
    if !a.compute_queue {
        return Err(Error::UnsupportedDevice(
            "selected adapter has no compute queue".into(),
        ));
    }
    if !a.physical_gpu && !(a.software_cpu && config.allow_software) {
        return Err(Error::UnsupportedDevice(format!(
            "selected {} adapter requires a physical GPU or explicitly permitted software Vulkan",
            a.kind
        )));
    }
    if let Some(uuid) = &config.expected_uuid {
        if !uuid.eq_ignore_ascii_case(&a.uuid) {
            return Err(Error::AdapterChanged(format!(
                "expected UUID {uuid}, found {}",
                a.uuid
            )));
        }
    }
    if a.uuid.len() != 32 || a.uuid.bytes().all(|b| b == b'0') {
        return Err(Error::UnsupportedDevice(
            "adapter has no valid device UUID".into(),
        ));
    }
    Ok(a.clone())
}
#[cfg(feature = "vulkan")]
fn uuid_bytes(text: &str) -> Result<[u8; 16]> {
    if text.len() != 32 || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::AdapterChanged("invalid registered UUID".into()));
    }
    let mut uuid = [0; 16];
    for (i, slot) in uuid.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&text[i * 2..i * 2 + 2], 16)
            .map_err(|_| Error::AdapterChanged("invalid registered UUID".into()))?;
    }
    if uuid == [0; 16] {
        return Err(Error::AdapterChanged("zero registered UUID".into()));
    }
    Ok(uuid)
}
#[cfg(feature = "vulkan")]
pub(crate) struct NativeVulkan {
    adapter: VulkanAdapterInfo,
    contexts: Vec<aixr_graph::vulkan::VulkanGraphSession>,
    // Scheduler admits at most max_contexts active jobs; still enforce
    // ownership locally so every native session has one exclusive lease.
    available: std::sync::Mutex<Vec<usize>>,
    wake: std::sync::Condvar,
}
#[cfg(feature = "vulkan")]
struct ContextLease<'a> {
    owner: &'a NativeVulkan,
    index: usize,
}
#[cfg(feature = "vulkan")]
impl Drop for ContextLease<'_> {
    fn drop(&mut self) {
        if let Ok(mut free) = self.owner.available.lock() {
            free.push(self.index);
            self.owner.wake.notify_one();
        }
    }
}
#[cfg(feature = "vulkan")]
fn graph_error(e: aixr_graph::GraphError) -> Error {
    match e {
        aixr_graph::GraphError::Unsupported(s) => Error::GraphUnsupported(s),
        aixr_graph::GraphError::AdapterIdentity(s) => Error::AdapterChanged(s),
        e => Error::GraphExecution(e.to_string()),
    }
}
#[cfg(feature = "vulkan")]
fn counters(s: aixr_graph::vulkan::StatsSnapshot) -> crate::VulkanCounters {
    crate::VulkanCounters {
        dispatches: s.dispatches,
        tensor_upload_bytes: s.tensor_upload_bytes,
        parameter_upload_bytes: s.parameter_upload_bytes,
        download_bytes: s.download_bytes,
        validation_download_bytes: s.validation_download_bytes,
        submissions: s.submissions,
        host_submit_wait_ns: s.host_submit_wait_ns,
    }
}
#[cfg(feature = "vulkan")]
fn cache(s: aixr_graph::vulkan::CacheReport) -> crate::VulkanCacheTrace {
    crate::VulkanCacheTrace {
        hits: s.hits,
        misses: s.misses,
        evictions: s.evictions,
        retained_entries: s.retained_entries,
        retained_device_logical_bytes: s.retained_device_logical_bytes,
        retained_host_key_bytes: s.retained_host_key_bytes,
    }
}
#[cfg(feature = "vulkan")]
impl NativeVulkan {
    pub fn open(config: &VulkanDeviceConfig, adapter: VulkanAdapterInfo) -> Result<Self> {
        use aixr_graph::vulkan::{SessionSelector, VulkanGraphSession};
        if config.suballocation_per_context.is_some()
            && config.device_pool_per_context != crate::DevicePoolConfig::DISABLED
        {
            return Err(Error::UnsupportedDevice(
                "shared suballocation and whole-buffer cache are mutually exclusive".into(),
            ));
        }
        let uuid = uuid_bytes(&adapter.uuid)?;
        let mut contexts = Vec::with_capacity(config.max_contexts);
        for _ in 0..config.max_contexts {
            let budget = config.device_memory_budget_per_context.map_or(
                aixr_vulkan::MemoryBudget::UNLIMITED,
                |b| aixr_vulkan::MemoryBudget {
                    max_device_bytes: b.max_device_bytes,
                    max_staging_bytes: b.max_staging_bytes,
                    max_total_bytes: b.max_total_bytes,
                    max_allocations: b.max_allocations,
                },
            );
            let selector = SessionSelector::ExpectedUuid {
                index: adapter.adapter_index,
                uuid,
            };
            let context = if let Some(shared) = config.suballocation_per_context {
                VulkanGraphSession::open_with_suballocation(
                    selector,
                    config.allow_software,
                    config.constant_cache_bytes_per_context,
                    config.constant_cache_entries_per_context,
                    budget,
                    config.staging_pool_per_context,
                    shared,
                )
            } else {
                VulkanGraphSession::open_with_allocation_pools(
                    selector,
                    config.allow_software,
                    config.constant_cache_bytes_per_context,
                    config.constant_cache_entries_per_context,
                    budget,
                    config.staging_pool_per_context,
                    config.device_pool_per_context,
                )
            }
            .map_err(graph_error)?;
            let observed = context.statistics().map_err(graph_error)?.adapter;
            Self::verify_identity(&adapter, &observed)?;
            contexts.push(context);
        }
        Ok(Self {
            adapter,
            contexts,
            available: std::sync::Mutex::new((0..config.max_contexts).rev().collect()),
            wake: std::sync::Condvar::new(),
        })
    }
    fn acquire(&self, cancelled: impl Fn() -> bool) -> Result<Option<ContextLease<'_>>> {
        let mut free = self
            .available
            .lock()
            .map_err(|_| Error::Internal("Vulkan context lease lock poisoned"))?;
        loop {
            if cancelled() {
                return Ok(None);
            }
            if let Some(index) = free.pop() {
                return Ok(Some(ContextLease { owner: self, index }));
            }
            // Defensive timed wait allows cancellation even if admission
            // is bypassed internally. Normal scheduler never overcommits.
            free = self
                .wake
                .wait_timeout(free, std::time::Duration::from_millis(10))
                .map_err(|_| Error::Internal("Vulkan context lease lock poisoned"))?
                .0;
        }
    }
    fn verify_identity(
        expected: &VulkanAdapterInfo,
        a: &aixr_graph::execute::VulkanAdapterReport,
    ) -> Result<()> {
        if a.uuid != expected.uuid
            || a.name != expected.name
            || a.kind != expected.kind
            || a.vendor_id != expected.vendor_id
            || a.device_id != expected.device_id
            || a.api_version != expected.api_version
            || a.driver_version != expected.driver_version
            || a.physical_gpu != expected.physical_gpu
        {
            return Err(Error::AdapterChanged(
                "persistent logical context identity differs from registered adapter".into(),
            ));
        }
        Ok(())
    }
    fn verify_report(&self, report: &RunReport) -> Result<()> {
        if report.fallback_used || report.device != format!("vulkan:{}", self.adapter.adapter_index)
        {
            return Err(Error::Internal(
                "Vulkan dispatch did not use the exact requested selector",
            ));
        }
        let r = report
            .vulkan
            .as_ref()
            .ok_or(Error::Internal("Vulkan execution stats absent"))?;
        Self::verify_identity(&self.adapter, &r.adapter)
    }
}
#[cfg(feature = "vulkan")]
impl GraphBackend for NativeVulkan {
    fn dispatch(&self, graph: &Graph, inputs: &TensorSet, limits: &Limits) -> Result<RunReport> {
        let r = self.dispatch_job(graph, inputs, limits, None, &JobCancellation::new(), None)?;
        if let Some(e) = r.failure {
            return Err(e);
        }
        r.report
            .ok_or(Error::Internal("Vulkan job did not produce report"))
    }
    fn preserves_inline(&self) -> bool {
        true
    }
    fn dispatch_job(
        &self,
        graph: &Graph,
        inputs: &TensorSet,
        limits: &Limits,
        _owner: Option<crate::SessionId>,
        cancel: &JobCancellation,
        native_fence: Option<crate::NativeFenceLimits>,
    ) -> Result<DispatchOutcome> {
        use aixr_graph::vulkan::{JobStatus, SessionState};
        let Some(lease) = self.acquire(|| cancel.requested())? else {
            return Ok(DispatchOutcome {
                cpu_arena: None,
                report: None,
                trace: None,
                failure: None,
                cancelled: true,
            });
        };
        let context = &self.contexts[lease.index];
        let job = match native_fence {
            Some(c) => context.run_native_fence(
                graph,
                inputs,
                limits,
                &cancel.token,
                aixr_vulkan::AsyncLimits {
                    max_events: c.max_events,
                    max_pending_submissions: c.max_pending_submissions,
                    max_retained_readback_bytes: c.max_retained_readback_bytes,
                },
            ),
            None => context.run(graph, inputs, limits, &cancel.token),
        }
        .map_err(graph_error)?;
        if let Some(report) = &job.report {
            self.verify_report(report)?;
        }
        let trace = job.counters_delta.map(|d| VulkanExecutionTrace {
            native_fence: job.native_fence.map(native_fence_trace),
            context_index: lease.index,
            context_job_id: job.id,
            context_terminal: job.state_after == SessionState::Terminal,
            before: counters(job.counters_before),
            after: counters(job.counters_after),
            cache: cache(job.cache),
            staging: job.staging,
            device_pool: job.device_pool,
            suballocation: job.suballocation,
            adapter: self.adapter.clone(),
            dispatches: d.dispatches,
            tensor_upload_bytes: d.tensor_upload_bytes,
            parameter_upload_bytes: d.parameter_upload_bytes,
            download_bytes: d.download_bytes,
            validation_download_bytes: d.validation_download_bytes,
            mask_upload_bytes: job
                .report
                .as_ref()
                .and_then(|r| r.vulkan.as_ref().map(|v| v.mask_upload_bytes)),
            index_upload_bytes: job
                .report
                .as_ref()
                .and_then(|r| r.vulkan.as_ref().map(|v| v.index_upload_bytes)),
            submissions: d.submissions,
            host_submit_wait_ns: d.host_submit_wait_ns,
            fallback_used: false,
        });
        let failure = if job.status == JobStatus::Failed {
            let message = job
                .error
                .unwrap_or_else(|| "Vulkan session job failed".into());
            Some(if let Some(s) = message.strip_prefix("unsupported: ") {
                Error::GraphUnsupported(s.into())
            } else if let Some(s) = message.strip_prefix("adapter identity: ") {
                Error::AdapterChanged(s.into())
            } else {
                Error::GraphExecution(message)
            })
        } else {
            None
        };
        if job.status == JobStatus::Completed && (job.report.is_none() || trace.is_none()) {
            return Err(Error::Internal(
                "completed Vulkan session lacks report or delta",
            ));
        }
        Ok(DispatchOutcome {
            cpu_arena: None,
            report: job.report,
            trace,
            failure,
            cancelled: job.status == JobStatus::Cancelled,
        })
    }
    fn typed_preflight(
        &self,
        graph: &aixr_typed_graph::ValidatedGraph,
        max_resident_bytes: u64,
        native_fence: Option<crate::TypedFenceMode>,
    ) -> Result<u64> {
        // Every registered context shares adapter identity and device
        // capabilities. Validate each, so a terminal context cannot be
        // silently treated as ready during new session admission.
        let mut estimate = None;
        for context in &self.contexts {
            let n = match native_fence {
                Some(crate::TypedFenceMode::Complete(c)) => {
                    context.validate_typed_native_fence(graph, max_resident_bytes, fence_limits(c))
                }
                Some(crate::TypedFenceMode::Windowed(c)) => context
                    .validate_typed_native_fence_windowed(
                        graph,
                        max_resident_bytes,
                        fence_limits(c),
                    ),
                None => context.validate_typed(graph, max_resident_bytes),
            }
            .map_err(graph_error)?;
            if estimate.is_some_and(|v| v != n) {
                return Err(Error::Internal(
                    "registered typed contexts disagree on preflight",
                ));
            }
            estimate = Some(n);
        }
        estimate.ok_or(Error::Internal("registered Vulkan context pool empty"))
    }
    fn dispatch_typed(
        &self,
        graph: &aixr_typed_graph::ValidatedGraph,
        external: &aixr_typed_graph::TensorSet,
        max_resident_bytes: u64,
        cancel: &aixr_typed_graph::CancellationToken,
        native_fence: Option<crate::TypedFenceMode>,
    ) -> Result<(aixr_typed_graph::ExecutionReport, crate::TypedVulkanTrace)> {
        let lease = self
            .acquire(|| cancel.is_cancelled())?
            .ok_or_else(|| Error::GraphExecution("typed Vulkan cancelled".into()))?;
        let context = &self.contexts[lease.index];
        let (id, report) = match native_fence {
            Some(crate::TypedFenceMode::Complete(c)) => context.run_typed_native_fence(
                graph,
                external,
                max_resident_bytes,
                cancel,
                fence_limits(c),
            ),
            Some(crate::TypedFenceMode::Windowed(c)) => context.run_typed_native_fence_windowed(
                graph,
                external,
                max_resident_bytes,
                cancel,
                fence_limits(c),
            ),
            None => context.run_typed(graph, external, max_resident_bytes, cancel),
        }
        .map_err(graph_error)?;
        if report.fallback_used
            || report.device != "vulkan:typed_native"
            || report.adapter_name != self.adapter.name
            || report.adapter_kind != self.adapter.kind
            || report.adapter_uuid != uuid_bytes(&self.adapter.uuid)?
        {
            return Err(Error::Internal(
                "typed Vulkan returned unexpected backend identity",
            ));
        }
        let trace = crate::TypedVulkanTrace {
            native_fence: report.native_fence.map(typed_fence_trace),
            adapter: self.adapter.clone(),
            context_index: lease.index,
            context_job_id: id,
            admitted_resident_word_bytes: report.admitted_resident_word_bytes,
            dispatches: report.stats.dispatches,
            tensor_upload_bytes: report.stats.tensor_upload_bytes,
            parameter_upload_bytes: report.stats.parameter_upload_bytes,
            download_bytes: report.stats.download_bytes,
            validation_download_bytes: report.stats.validation_download_bytes,
            submissions: report.stats.submissions,
        };
        let execution = aixr_typed_graph::ExecutionReport {
            device: report.device,
            fallback_used: report.fallback_used,
            executed_nodes: report.executed_nodes,
            validated_logical_bytes: report.validated_logical_bytes,
            validated_scalar_work: report.validated_scalar_work,
            outputs: report.outputs,
        };
        Ok((execution, trace))
    }
    fn clear_vulkan_cache(&self) -> Result<()> {
        for context in &self.contexts {
            context.clear_cache().map_err(graph_error)?;
        }
        Ok(())
    }
    fn purge_vulkan_staging_pool(&self) -> Result<Vec<crate::ContextStagingPurge>> {
        self.contexts
            .iter()
            .enumerate()
            .map(|(context_index, context)| {
                let s = context.statistics().map_err(graph_error)?;
                Self::verify_identity(&self.adapter, &s.adapter)?;
                Ok(crate::ContextStagingPurge {
                    context_index,
                    native_session_id: s.native_session_id,
                    removed: context.purge_staging_pool().map_err(graph_error)?,
                })
            })
            .collect()
    }
    fn purge_vulkan_device_pool(&self) -> Result<Vec<crate::ContextDevicePoolPurge>> {
        self.contexts
            .iter()
            .enumerate()
            .map(|(context_index, context)| {
                let s = context.statistics().map_err(graph_error)?;
                Self::verify_identity(&self.adapter, &s.adapter)?;
                Ok(crate::ContextDevicePoolPurge {
                    context_index,
                    native_session_id: s.native_session_id,
                    removed: context.purge_device_pool().map_err(graph_error)?,
                })
            })
            .collect()
    }
    fn purge_vulkan_suballocation(&self) -> Result<Vec<crate::ContextSuballocationPurge>> {
        self.contexts
            .iter()
            .enumerate()
            .map(|(context_index, context)| {
                let s = context.statistics().map_err(graph_error)?;
                Self::verify_identity(&self.adapter, &s.adapter)?;
                Ok(crate::ContextSuballocationPurge {
                    context_index,
                    native_session_id: s.native_session_id,
                    removed: context.purge_suballocation().map_err(graph_error)?,
                })
            })
            .collect()
    }
    fn vulkan_statistics(&self) -> Result<Vec<VulkanContextStats>> {
        self.contexts
            .iter()
            .enumerate()
            .map(|(context_index, context)| {
                let s = context.statistics().map_err(graph_error)?;
                Self::verify_identity(&self.adapter, &s.adapter)?;
                Ok(VulkanContextStats {
                    context_index,
                    native_session_id: s.native_session_id,
                    memory: crate::VulkanMemoryStats {
                        device_live_bytes: s.memory.device.live_bytes,
                        staging_live_bytes: s.memory.staging.live_bytes,
                        total_live_bytes: s.memory.total.live_bytes,
                        total_pending_bytes: s.memory.total.pending_bytes,
                        total_peak_reserved_bytes: s.memory.total.peak_reserved_bytes,
                        total_live_allocations: s.memory.total.live_allocations,
                        effective_allocation_limit: s.memory.effective_allocation_limit,
                        denied_reservations: s.memory.denied_reservations,
                        rolled_back_reservations: s.memory.rolled_back_reservations,
                        retained_bytes: s.memory.total.retained_bytes,
                    },
                    adapter: self.adapter.clone(),
                    terminal_reason: s.terminal_reason,
                    jobs_started: s.jobs_started,
                    jobs_completed: s.jobs_completed,
                    jobs_failed: s.jobs_failed,
                    jobs_cancelled: s.jobs_cancelled,
                    cumulative: counters(s.cumulative),
                    cache: cache(s.cache),
                    staging: s.staging,
                    device_pool: s.device_pool,
                    suballocation: s.suballocation,
                })
            })
            .collect()
    }
}

#[cfg(feature = "vulkan")]
fn native_fence_trace(
    s: aixr_graph::vulkan::native_async::NativeFenceEvidence,
) -> crate::NativeFenceTrace {
    fn counter(
        s: aixr_graph::vulkan::native_async::NativeGraphStatistics,
    ) -> crate::NativeFenceCounters {
        crate::NativeFenceCounters {
            submissions: s.native_submissions,
            dispatches_submitted: s.native_dispatches_submitted,
            fences_completed: s.native_fences_completed,
            fences_failed: s.native_fences_failed,
            fence_polls: s.fence_polls,
            fence_waits: s.fence_waits,
            fence_not_ready: s.fence_not_ready,
            unobserved_submissions: s.unobserved_submissions,
            peak_unobserved_submissions: s.peak_unobserved_submissions,
            live_events: s.live_events,
            released_events: s.released_events,
            retained_readback_bytes: s.retained_readback_bytes,
            peak_retained_readback_bytes: s.peak_retained_readback_bytes,
        }
    }
    crate::NativeFenceTrace {
        issue_mode: s.issue_mode,
        submitted: counter(s.submitted),
        completed: counter(s.completed),
        events: s
            .events
            .into_iter()
            .map(|e| crate::NativeFenceEvent {
                event: e.event,
                role: e.role,
                value: e.value,
                operation: e.operation,
                dependencies: e.dependencies,
                native_submission: e.native_submission,
                validation_readback: false,
                elements: e.elements,
            })
            .collect(),
    }
}

#[cfg(feature = "vulkan")]
fn fence_limits(c: crate::NativeFenceLimits) -> aixr_vulkan::AsyncLimits {
    aixr_vulkan::AsyncLimits {
        max_events: c.max_events,
        max_pending_submissions: c.max_pending_submissions,
        max_retained_readback_bytes: c.max_retained_readback_bytes,
    }
}
#[cfg(feature = "vulkan")]
fn typed_fence_trace(s: aixr_typed_graph::TypedFenceEvidence) -> crate::NativeFenceTrace {
    fn counter(s: aixr_typed_graph::TypedFenceStatistics) -> crate::NativeFenceCounters {
        crate::NativeFenceCounters {
            submissions: s.native_submissions,
            dispatches_submitted: s.native_dispatches_submitted,
            fences_completed: s.native_fences_completed,
            fences_failed: s.native_fences_failed,
            fence_polls: s.fence_polls,
            fence_waits: s.fence_waits,
            fence_not_ready: s.fence_not_ready,
            unobserved_submissions: s.unobserved_submissions,
            peak_unobserved_submissions: s.peak_unobserved_submissions,
            live_events: s.live_events,
            released_events: s.released_events,
            retained_readback_bytes: s.retained_readback_bytes,
            peak_retained_readback_bytes: s.peak_retained_readback_bytes,
        }
    }
    crate::NativeFenceTrace {
        issue_mode: s.issue_mode,
        submitted: counter(s.submitted),
        completed: counter(s.completed),
        events: s
            .events
            .into_iter()
            .map(|e| crate::NativeFenceEvent {
                event: e.event,
                role: e.role,
                value: e.value,
                operation: e.operation,
                dependencies: e.dependencies,
                native_submission: e.native_submission,
                validation_readback: e.validation_readback,
                // Preflight checked shape products. Zero axes yield zero.
                elements: if e.shape.contains(&0) {
                    0
                } else {
                    e.shape.iter().product()
                },
            })
            .collect(),
    }
}
