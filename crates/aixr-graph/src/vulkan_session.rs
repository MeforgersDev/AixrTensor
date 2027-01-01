//! Persistent strict graph sessions. The backend is private and cannot be
//! cloned outside the execution lock: per-job delta accounting is exclusive.
use super::{adapter_report, execute_prepared, prepare};
use crate::{
    device_pool::{DevicePoolConfig, DevicePoolJobTrace, DevicePoolPurge, DevicePoolSnapshot},
    error::{GraphError as E, Result},
    execute::{RunReport, VulkanAdapterReport},
    schema::{Graph, Limits, TensorSet},
    staging::{StagingJobTrace, StagingPoolConfig, StagingPoolPurge, StagingPoolSnapshot},
    suballocation::{
        SuballocationConfig, SuballocationJobTrace, SuballocationPurge, SuballocationSnapshot,
    },
};
use aixr_vulkan::{
    AdapterPolicy, AdapterSelector, ExecutionStats, GpuBuffer, MemoryBudget, MemoryUsage,
    VulkanBackend,
};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

/// Cancellation is cooperative at completed synchronous Vulkan operations.
/// No submitted command is forcibly interrupted or buffer freed in flight.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken(Arc<AtomicBool>);
impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

#[derive(Debug, Clone, Copy)]
pub enum SessionSelector {
    Uuid([u8; 16]),
    ExpectedUuid { index: usize, uuid: [u8; 16] },
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct StatsSnapshot {
    pub dispatches: u64,
    pub tensor_upload_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub download_bytes: u64,
    pub validation_download_bytes: u64,
    pub submissions: u64,
    pub host_submit_wait_ns: u64,
}
impl From<ExecutionStats> for StatsSnapshot {
    fn from(s: ExecutionStats) -> Self {
        Self {
            dispatches: s.dispatches,
            tensor_upload_bytes: s.tensor_upload_bytes,
            parameter_upload_bytes: s.parameter_upload_bytes,
            download_bytes: s.download_bytes,
            validation_download_bytes: s.validation_download_bytes,
            submissions: s.submissions,
            host_submit_wait_ns: s.host_submit_wait_ns,
        }
    }
}
impl StatsSnapshot {
    /// Saturating native counters cannot provide trustworthy deltas once
    /// saturated; a regression also indicates an invalid snapshot.
    pub fn checked_delta(self, before: Self) -> Result<Self> {
        fn delta(after: u64, before: u64) -> Result<u64> {
            if after == u64::MAX || before == u64::MAX {
                return Err(E::Limit("Vulkan counter saturated".into()));
            }
            after
                .checked_sub(before)
                .ok_or_else(|| E::Validation("Vulkan counter regressed".into()))
        }
        Ok(Self {
            dispatches: delta(self.dispatches, before.dispatches)?,
            tensor_upload_bytes: delta(self.tensor_upload_bytes, before.tensor_upload_bytes)?,
            parameter_upload_bytes: delta(
                self.parameter_upload_bytes,
                before.parameter_upload_bytes,
            )?,
            download_bytes: delta(self.download_bytes, before.download_bytes)?,
            validation_download_bytes: delta(
                self.validation_download_bytes,
                before.validation_download_bytes,
            )?,
            submissions: delta(self.submissions, before.submissions)?,
            host_submit_wait_ns: delta(self.host_submit_wait_ns, before.host_submit_wait_ns)?,
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    Ready,
    Terminal,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Completed,
    Cancelled,
    Failed,
}
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct CacheReport {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub retained_entries: usize,
    pub retained_device_logical_bytes: usize,
    pub retained_host_key_bytes: usize,
}
#[derive(Debug, Serialize)]
pub struct SessionJob {
    pub id: u64,
    pub status: JobStatus,
    pub state_after: SessionState,
    pub error: Option<String>,
    pub report: Option<RunReport>,
    pub counters_before: StatsSnapshot,
    pub counters_after: StatsSnapshot,
    pub counters_delta: Option<StatsSnapshot>,
    pub staging: StagingJobTrace,
    pub device_pool: DevicePoolJobTrace,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suballocation: Option<SuballocationJobTrace>,
    pub cache: CacheReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub native_fence: Option<super::native_async::NativeFenceEvidence>,
}
#[derive(Debug, Serialize)]
pub struct SessionStatistics {
    pub adapter: VulkanAdapterReport,
    /// Process-local native context identity, never a raw Vulkan handle.
    pub native_session_id: u64,
    /// Actual VkDeviceMemory backing, not device heap capacity or process RSS.
    pub memory: SessionMemoryReport,
    pub staging: StagingPoolSnapshot,
    pub device_pool: DevicePoolSnapshot,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub suballocation: Option<SuballocationSnapshot>,
    pub state: SessionState,
    pub terminal_reason: Option<String>,
    pub jobs_started: u64,
    pub jobs_completed: u64,
    pub jobs_failed: u64,
    pub jobs_cancelled: u64,
    pub cumulative: StatsSnapshot,
    pub cache: CacheReport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MemoryCategoryReport {
    pub live_bytes: u64,
    pub pending_bytes: u64,
    pub peak_live_bytes: u64,
    pub peak_reserved_bytes: u64,
    pub live_allocations: u64,
    pub pending_allocations: u64,
    pub peak_live_allocations: u64,
    pub peak_reserved_allocations: u64,
    pub retained_bytes: u64,
    pub retained_allocations: u64,
}
impl From<aixr_vulkan::MemoryCategoryUsage> for MemoryCategoryReport {
    fn from(u: aixr_vulkan::MemoryCategoryUsage) -> Self {
        Self {
            live_bytes: u.live_bytes,
            pending_bytes: u.pending_bytes,
            peak_live_bytes: u.peak_live_bytes,
            peak_reserved_bytes: u.peak_reserved_bytes,
            live_allocations: u.live_allocations,
            pending_allocations: u.pending_allocations,
            peak_live_allocations: u.peak_live_allocations,
            peak_reserved_allocations: u.peak_reserved_allocations,
            retained_bytes: u.retained_bytes,
            retained_allocations: u.retained_allocations,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SessionMemoryReport {
    pub budget_device_bytes: u64,
    pub budget_staging_bytes: u64,
    pub budget_total_bytes: u64,
    pub effective_allocation_limit: u64,
    pub total: MemoryCategoryReport,
    pub device: MemoryCategoryReport,
    pub tensor: MemoryCategoryReport,
    pub parameter: MemoryCategoryReport,
    pub staging: MemoryCategoryReport,
    pub denied_reservations: u64,
    pub rolled_back_reservations: u64,
}
impl From<MemoryUsage> for SessionMemoryReport {
    fn from(u: MemoryUsage) -> Self {
        Self {
            budget_device_bytes: u.budget.max_device_bytes,
            budget_staging_bytes: u.budget.max_staging_bytes,
            budget_total_bytes: u.budget.max_total_bytes,
            effective_allocation_limit: u.effective_allocation_limit,
            total: u.total.into(),
            device: u.device.into(),
            tensor: u.tensor.into(),
            parameter: u.parameter.into(),
            staging: u.staging.into(),
            denied_reservations: u.denied_reservations,
            rolled_back_reservations: u.rolled_back_reservations,
        }
    }
}
struct Entry {
    bits: Vec<u32>,
    buffer: GpuBuffer,
    last_use: u64,
}
struct ResidentCache {
    entries: BTreeMap<String, Entry>,
    logical_bytes: usize,
    key_bytes: usize,
    byte_limit: usize,
    max_entries: usize,
}
impl ResidentCache {
    fn new(byte_limit: usize, max_entries: usize) -> Self {
        Self {
            entries: BTreeMap::new(),
            logical_bytes: 0,
            key_bytes: 0,
            byte_limit,
            max_entries,
        }
    }
    fn report(&self) -> CacheReport {
        CacheReport {
            retained_entries: self.entries.len(),
            retained_device_logical_bytes: self.logical_bytes,
            retained_host_key_bytes: self.key_bytes,
            ..CacheReport::default()
        }
    }
    fn remove(&mut self, id: &str) -> bool {
        if let Some(old) = self.entries.remove(id) {
            self.logical_bytes -= old.buffer.logical_bytes() as usize;
            self.key_bytes -= old.bits.capacity() * std::mem::size_of::<u32>();
            true
        } else {
            false
        }
    }
    fn clear(&mut self) {
        self.entries.clear();
        self.logical_bytes = 0;
        self.key_bytes = 0;
    }
}
pub(super) struct JobHooks<'a> {
    token: Option<&'a CancellationToken>,
    cache: Option<&'a mut ResidentCache>,
    job: u64,
    observed_cancel: bool,
    report: CacheReport,
}
impl<'a> JobHooks<'a> {
    pub(super) fn none() -> Self {
        Self {
            token: None,
            cache: None,
            job: 0,
            observed_cancel: false,
            report: CacheReport::default(),
        }
    }
    pub(super) fn check_cancel(&mut self) -> Result<()> {
        if self.token.is_some_and(CancellationToken::is_cancelled) {
            self.observed_cancel = true;
            return Err(E::Execution {
                node: "session cancellation".into(),
                detail: "cancelled at a completed Vulkan operation boundary".into(),
            });
        }
        Ok(())
    }
    pub(super) fn upload(
        &mut self,
        backend: &VulkanBackend,
        id: &str,
        values: &[f32],
        inline: bool,
    ) -> Result<GpuBuffer> {
        let create = || {
            backend.upload(values).map_err(|e| E::Execution {
                node: id.into(),
                detail: e.to_string(),
            })
        };
        // No caching of external activations, empty values, or one-shot jobs.
        let Some(cache) = self
            .cache
            .as_deref_mut()
            .filter(|c| inline && !values.is_empty() && c.byte_limit > 0 && c.max_entries > 0)
        else {
            return create();
        };
        if let Some(entry) = cache.entries.get_mut(id) {
            if entry.bits.len() == values.len()
                && entry
                    .bits
                    .iter()
                    .zip(values)
                    .all(|(&b, x)| b == x.to_bits())
            {
                self.report.hits += 1;
                entry.last_use = self.job;
                return Ok(entry.buffer.clone());
            }
        }
        self.report.misses += 1;
        let bytes = values
            .len()
            .checked_mul(4)
            .ok_or_else(|| E::Limit("resident cache bytes".into()))?;
        if cache.remove(id) {
            self.report.evictions += 1;
        }
        if bytes > cache.byte_limit {
            return create();
        }
        // Both GPU logical payload and host exact-bit keys are separately
        // bounded by the same configurable byte limit.
        let mut bits = Vec::new();
        bits.try_reserve_exact(values.len())
            .map_err(|e| E::Limit(format!("resident key allocation: {e}")))?;
        bits.extend(values.iter().map(|x| x.to_bits()));
        let key_bytes = bits
            .capacity()
            .checked_mul(4)
            .ok_or_else(|| E::Limit("resident key bytes".into()))?;
        if key_bytes > cache.byte_limit {
            return create();
        }
        while cache.entries.len() >= cache.max_entries
            || cache.logical_bytes > cache.byte_limit - bytes
            || cache.key_bytes > cache.byte_limit - key_bytes
        {
            let victim = cache
                .entries
                .iter()
                .min_by_key(|(id, e)| (e.last_use, *id))
                .map(|(id, _)| id.clone())
                .ok_or_else(|| E::Validation("resident cache eviction invariant".into()))?;
            cache.remove(&victim);
            self.report.evictions += 1;
        }
        let buffer = create()?;
        if usize::try_from(buffer.logical_bytes()).ok() != Some(bytes) {
            return Err(E::Validation("resident upload extent mismatch".into()));
        }
        cache.entries.insert(
            id.to_owned(),
            Entry {
                bits,
                buffer: buffer.clone(),
                last_use: self.job,
            },
        );
        cache.logical_bytes += bytes;
        cache.key_bytes += key_bytes;
        Ok(buffer)
    }
    fn finish_cache(&self) -> CacheReport {
        if let Some(cache) = self.cache.as_deref() {
            CacheReport {
                hits: self.report.hits,
                misses: self.report.misses,
                evictions: self.report.evictions,
                ..cache.report()
            }
        } else {
            self.report
        }
    }
}

struct Inner {
    backend: VulkanBackend,
    cache: ResidentCache,
    terminal_reason: Option<String>,
    jobs_started: u64,
    jobs_completed: u64,
    jobs_failed: u64,
    jobs_cancelled: u64,
}
/// One native Vulkan context and one serialized queue of graph jobs.
/// Callers may share an Arc<Session>; no backend handle is exposed.
pub struct VulkanGraphSession {
    inner: Mutex<Inner>,
}
enum AllocationMode {
    WholeBuffers(DevicePoolConfig),
    SharedBlocks(SuballocationConfig),
}
impl VulkanGraphSession {
    /// Explicit nonzero device UUID required. Optional expected ordinal is
    /// verified atomically on the actual creation handle by the backend.
    pub fn open(
        selector: SessionSelector,
        allow_software: bool,
        cache_bytes: usize,
        max_cache_entries: usize,
    ) -> Result<Self> {
        Self::open_with_memory_budget(
            selector,
            allow_software,
            cache_bytes,
            max_cache_entries,
            MemoryBudget::UNLIMITED,
        )
    }
    /// Open a strict device session with per-context actual buffer-allocation
    /// ceilings. The logical constant-cache bound is enforced independently.
    pub fn open_with_memory_budget(
        selector: SessionSelector,
        allow_software: bool,
        cache_bytes: usize,
        max_cache_entries: usize,
        budget: MemoryBudget,
    ) -> Result<Self> {
        Self::open_with_staging_pool(
            selector,
            allow_software,
            cache_bytes,
            max_cache_entries,
            budget,
            StagingPoolConfig::DISABLED,
        )
    }
    /// Opt-in pool shares this context's physical allocation budget.
    pub fn open_with_staging_pool(
        selector: SessionSelector,
        allow_software: bool,
        cache_bytes: usize,
        max_cache_entries: usize,
        budget: MemoryBudget,
        staging_pool: StagingPoolConfig,
    ) -> Result<Self> {
        Self::open_with_allocation_pools(
            selector,
            allow_software,
            cache_bytes,
            max_cache_entries,
            budget,
            staging_pool,
            DevicePoolConfig::DISABLED,
        )
    }
    /// Configure independently bounded caches sharing the actual allocation ledger.
    pub fn open_with_allocation_pools(
        selector: SessionSelector,
        allow_software: bool,
        cache_bytes: usize,
        max_cache_entries: usize,
        budget: MemoryBudget,
        staging_pool: StagingPoolConfig,
        device_pool: DevicePoolConfig,
    ) -> Result<Self> {
        Self::open_configured(
            selector,
            allow_software,
            cache_bytes,
            max_cache_entries,
            budget,
            staging_pool,
            AllocationMode::WholeBuffers(device_pool),
        )
    }
    /// Use native shared VkDeviceMemory blocks in the same persistent graph
    /// executor, with independent staging and constant-cache limits.
    pub fn open_with_suballocation(
        selector: SessionSelector,
        allow_software: bool,
        cache_bytes: usize,
        max_cache_entries: usize,
        budget: MemoryBudget,
        staging_pool: StagingPoolConfig,
        suballocation: SuballocationConfig,
    ) -> Result<Self> {
        Self::open_configured(
            selector,
            allow_software,
            cache_bytes,
            max_cache_entries,
            budget,
            staging_pool,
            AllocationMode::SharedBlocks(suballocation),
        )
    }
    fn open_configured(
        selector: SessionSelector,
        allow_software: bool,
        cache_bytes: usize,
        max_cache_entries: usize,
        budget: MemoryBudget,
        staging_pool: StagingPoolConfig,
        mode: AllocationMode,
    ) -> Result<Self> {
        if max_cache_entries > 4096 {
            return Err(E::Limit("resident cache entry cap".into()));
        }
        let policy = if allow_software {
            AdapterPolicy::AnyVulkan
        } else {
            AdapterPolicy::PhysicalGpuOnly
        };
        let backend_selector = match selector {
            SessionSelector::Uuid(uuid) => AdapterSelector::Uuid(uuid),
            SessionSelector::ExpectedUuid { index, uuid } => {
                AdapterSelector::ExpectedUuid { index, uuid }
            }
        };
        let backend = match mode {
            AllocationMode::WholeBuffers(device_pool) => VulkanBackend::open_with_allocation_pools(
                backend_selector,
                policy,
                budget,
                staging_pool.into(),
                device_pool.into(),
            ),
            AllocationMode::SharedBlocks(config) => VulkanBackend::open_with_suballocation(
                backend_selector,
                policy,
                budget,
                staging_pool.into(),
                config.into(),
            ),
        }
        .map_err(|e| match e {
            aixr_vulkan::Error::InvalidAdapterUuid
            | aixr_vulkan::Error::AdapterUuidNotFound(_)
            | aixr_vulkan::Error::AmbiguousAdapterUuid(_)
            | aixr_vulkan::Error::AdapterUuidMismatch { .. } => E::AdapterIdentity(e.to_string()),
            _ => E::Execution {
                node: "Vulkan session open".into(),
                detail: e.to_string(),
            },
        })?;
        let expected = match selector {
            SessionSelector::Uuid(uuid) | SessionSelector::ExpectedUuid { uuid, .. } => uuid,
        };
        if backend.info().uuid != expected {
            return Err(E::AdapterIdentity(
                "session device differs from requested UUID".into(),
            ));
        }
        Ok(Self {
            inner: Mutex::new(Inner {
                backend,
                cache: ResidentCache::new(cache_bytes, max_cache_entries),
                terminal_reason: None,
                jobs_started: 0,
                jobs_completed: 0,
                jobs_failed: 0,
                jobs_cancelled: 0,
            }),
        })
    }
    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Inner>> {
        self.inner.lock().map_err(|_| E::Execution {
            node: "Vulkan session".into(),
            detail: "session lock poisoned; close session".into(),
        })
    }
    pub fn clear_cache(&self) -> Result<()> {
        let mut inner = self.lock()?;
        inner.cache.clear();
        Ok(())
    }
    /// Waits for the current graph job. Future jobs may refill the pool.
    pub fn purge_staging_pool(&self) -> Result<StagingPoolPurge> {
        Ok(self.lock()?.backend.purge_staging_pool().into())
    }
    /// Free idle device allocations only, never resident constants or active aliases.
    pub fn purge_device_pool(&self) -> Result<DevicePoolPurge> {
        Ok(self.lock()?.backend.purge_device_pool().into())
    }
    /// Explicit shared-block purge retires blocks containing resident
    /// constants; those VkBuffers remain live and readable.
    pub fn purge_suballocation(&self) -> Result<Option<SuballocationPurge>> {
        Ok(self.lock()?.backend.purge_suballocation().map(Into::into))
    }
    pub fn memory_usage(&self) -> Result<MemoryUsage> {
        Ok(self.lock()?.backend.memory_usage())
    }
    pub fn statistics(&self) -> Result<SessionStatistics> {
        let inner = self.lock()?;
        Ok(SessionStatistics {
            adapter: adapter_report(inner.backend.info()),
            native_session_id: inner.backend.session_id(),
            memory: inner.backend.memory_usage().into(),
            staging: inner.backend.staging_pool_usage().into(),
            device_pool: inner.backend.device_pool_usage().into(),
            suballocation: inner.backend.suballocation_usage().map(Into::into),
            state: if inner.terminal_reason.is_some() {
                SessionState::Terminal
            } else {
                SessionState::Ready
            },
            terminal_reason: inner.terminal_reason.clone(),
            jobs_started: inner.jobs_started,
            jobs_completed: inner.jobs_completed,
            jobs_failed: inner.jobs_failed,
            jobs_cancelled: inner.jobs_cancelled,
            cumulative: inner.backend.stats().into(),
            cache: inner.cache.report(),
        })
    }
    /// Validate the typed dialect against the actual registered context, before
    /// any upload or execution. The typed budget counts conservative resident
    /// word payloads; the context also independently enforces native allocation
    /// budgets including retained float constants and allocation pool backing.
    pub fn validate_typed(
        &self,
        graph: &aixr_typed_graph::ValidatedGraph,
        max_resident_bytes: u64,
    ) -> Result<u64> {
        let inner = self.lock()?;
        if let Some(reason) = &inner.terminal_reason {
            return Err(E::Execution {
                node: "Vulkan session terminal".into(),
                detail: reason.clone(),
            });
        }
        aixr_typed_graph::validate_vulkan(graph, &inner.backend, max_resident_bytes)
            .map_err(|e| E::Unsupported(e.to_string()))
    }

    /// Strict native signed fence admission on the registered context.
    pub fn validate_typed_native_fence(
        &self,
        graph: &aixr_typed_graph::ValidatedGraph,
        max_resident_bytes: u64,
        limits: aixr_vulkan::AsyncLimits,
    ) -> Result<u64> {
        let inner = self.lock()?;
        if let Some(reason) = &inner.terminal_reason {
            return Err(E::Execution {
                node: "Vulkan session terminal".into(),
                detail: reason.clone(),
            });
        }
        aixr_typed_graph::validate_vulkan_fence(graph, &inner.backend, max_resident_bytes, limits)
            .map_err(|e| E::Unsupported(e.to_string()))
    }

    pub fn validate_typed_native_fence_windowed(
        &self,
        graph: &aixr_typed_graph::ValidatedGraph,
        max_resident_bytes: u64,
        limits: aixr_vulkan::AsyncLimits,
    ) -> Result<u64> {
        let inner = self.lock()?;
        if let Some(reason) = &inner.terminal_reason {
            return Err(E::Execution {
                node: "Vulkan session terminal".into(),
                detail: reason.clone(),
            });
        }
        aixr_typed_graph::validate_vulkan_fence_windowed(
            graph,
            &inner.backend,
            max_resident_bytes,
            limits,
        )
        .map(|p| p.peak_tensor_payload_bytes)
        .map_err(|e| E::Unsupported(e.to_string()))
    }

    /// Execute strict integer/Boolean tensors in the same serialized logical
    /// context and physical memory ledger used for floating graphs. The
    /// backend and its native storage cannot escape this lock. Cancellation
    /// cooperates between completed commands; no resource is freed in flight.
    pub fn run_typed(
        &self,
        graph: &aixr_typed_graph::ValidatedGraph,
        external: &aixr_typed_graph::TensorSet,
        max_resident_bytes: u64,
        cancel: &aixr_typed_graph::CancellationToken,
    ) -> Result<(u64, aixr_typed_graph::TypedVulkanReport)> {
        self.run_typed_mode(graph, external, max_resident_bytes, cancel, None)
    }
    pub fn run_typed_native_fence(
        &self,
        graph: &aixr_typed_graph::ValidatedGraph,
        external: &aixr_typed_graph::TensorSet,
        max_resident_bytes: u64,
        cancel: &aixr_typed_graph::CancellationToken,
        limits: aixr_vulkan::AsyncLimits,
    ) -> Result<(u64, aixr_typed_graph::TypedVulkanReport)> {
        self.run_typed_mode(
            graph,
            external,
            max_resident_bytes,
            cancel,
            Some((limits, false)),
        )
    }
    pub fn run_typed_native_fence_windowed(
        &self,
        graph: &aixr_typed_graph::ValidatedGraph,
        external: &aixr_typed_graph::TensorSet,
        max_resident_bytes: u64,
        cancel: &aixr_typed_graph::CancellationToken,
        limits: aixr_vulkan::AsyncLimits,
    ) -> Result<(u64, aixr_typed_graph::TypedVulkanReport)> {
        self.run_typed_mode(
            graph,
            external,
            max_resident_bytes,
            cancel,
            Some((limits, true)),
        )
    }
    fn run_typed_mode(
        &self,
        graph: &aixr_typed_graph::ValidatedGraph,
        external: &aixr_typed_graph::TensorSet,
        max_resident_bytes: u64,
        cancel: &aixr_typed_graph::CancellationToken,
        native_fence: Option<(aixr_vulkan::AsyncLimits, bool)>,
    ) -> Result<(u64, aixr_typed_graph::TypedVulkanReport)> {
        let mut inner = self.lock()?;
        if let Some(reason) = &inner.terminal_reason {
            return Err(E::Execution {
                node: "Vulkan session terminal".into(),
                detail: reason.clone(),
            });
        }
        if let Err(error) = inner.backend.check_health() {
            inner.terminal_reason = Some(error.to_string());
            inner.cache.clear();
            inner.backend.purge_staging_pool();
            inner.backend.purge_device_pool();
            inner.backend.purge_suballocation();
            return Err(E::Execution {
                node: "Vulkan session terminal".into(),
                detail: error.to_string(),
            });
        }
        inner.jobs_started = inner
            .jobs_started
            .checked_add(1)
            .ok_or_else(|| E::Limit("session job sequence overflow".into()))?;
        let id = inner.jobs_started;
        let result = match native_fence {
            Some((limits, true)) => aixr_typed_graph::execute_vulkan_fence_windowed(
                graph,
                external,
                &inner.backend,
                max_resident_bytes,
                limits,
                cancel,
            ),
            Some((limits, false)) => aixr_typed_graph::execute_vulkan_fence(
                graph,
                external,
                &inner.backend,
                max_resident_bytes,
                limits,
                cancel,
            ),
            None => aixr_typed_graph::execute_vulkan_cancelled(
                graph,
                external,
                &inner.backend,
                max_resident_bytes,
                cancel,
            ),
        };
        if let Err(error) = inner.backend.check_health() {
            inner.terminal_reason = Some(error.to_string());
            inner.cache.clear();
            inner.backend.purge_staging_pool();
            inner.backend.purge_device_pool();
            inner.backend.purge_suballocation();
            inner.jobs_failed += 1;
            return Err(E::Execution {
                node: "Vulkan session terminal".into(),
                detail: error.to_string(),
            });
        }
        if cancel.is_cancelled() {
            inner.jobs_cancelled += 1;
            return Err(E::Execution {
                node: "typed Vulkan session".into(),
                detail: "cancelled at native graph boundary".into(),
            });
        }
        match result {
            Ok(report) => {
                inner.jobs_completed += 1;
                Ok((id, report))
            }
            Err(e) => {
                inner.jobs_failed += 1;
                Err(E::Execution {
                    node: "typed Vulkan session".into(),
                    detail: e.to_string(),
                })
            }
        }
    }

    /// Every admitted call receives a monotonically numbered job outcome,
    /// even when preflight/cancellation fails. Terminal sessions reject new
    /// work; unsuccessful jobs expose partial real counters but no outputs.
    pub fn run(
        &self,
        graph: &Graph,
        external: &TensorSet,
        limits: &Limits,
        token: &CancellationToken,
    ) -> Result<SessionJob> {
        self.run_mode(graph, external, limits, token, None)
    }

    /// Opt-in native fence DAG on this exact persistent registered context.
    /// All supported commands are issued without intermediate host waits;
    /// context ownership persists until native completion/drain.
    pub fn run_native_fence(
        &self,
        graph: &Graph,
        external: &TensorSet,
        limits: &Limits,
        token: &CancellationToken,
        async_limits: aixr_vulkan::AsyncLimits,
    ) -> Result<SessionJob> {
        self.run_mode(graph, external, limits, token, Some(async_limits))
    }

    fn run_mode(
        &self,
        graph: &Graph,
        external: &TensorSet,
        limits: &Limits,
        token: &CancellationToken,
        async_limits: Option<aixr_vulkan::AsyncLimits>,
    ) -> Result<SessionJob> {
        let mut inner = self.lock()?;
        if let Some(reason) = &inner.terminal_reason {
            return Err(E::Execution {
                node: "Vulkan session terminal".into(),
                detail: reason.clone(),
            });
        }
        if let Err(e) = inner.backend.check_health() {
            inner.terminal_reason = Some(e.to_string());
            inner.cache.clear();
            inner.backend.purge_staging_pool();
            inner.backend.purge_device_pool();
            inner.backend.purge_suballocation();
            return Err(E::Execution {
                node: "Vulkan session terminal".into(),
                detail: e.to_string(),
            });
        }
        inner.jobs_started = inner
            .jobs_started
            .checked_add(1)
            .ok_or_else(|| E::Limit("session job sequence overflow".into()))?;
        let id = inner.jobs_started;
        let before = StatsSnapshot::from(inner.backend.stats());
        let staging_before = StagingPoolSnapshot::from(inner.backend.staging_pool_usage());
        let device_pool_before = DevicePoolSnapshot::from(inner.backend.device_pool_usage());
        let suballocation_before = inner
            .backend
            .suballocation_usage()
            .map(SuballocationSnapshot::from);
        let start = Instant::now();
        let device = format!("vulkan:{}", inner.backend.info().index);
        let Inner { backend, cache, .. } = &mut *inner;
        let mut hooks = JobHooks {
            token: Some(token),
            cache: Some(cache),
            job: id,
            observed_cancel: false,
            report: CacheReport::default(),
        };
        let mut native_fence = None;
        let result = (|| {
            hooks.check_cancel()?;
            if let Some(async_limits) = async_limits {
                use super::native_async::{submit_native_graph, NativeGraphStatus};
                let mut job = submit_native_graph(backend, graph, external, limits, async_limits)?;
                loop {
                    if token.is_cancelled() && !hooks.observed_cancel {
                        hooks.observed_cancel = true;
                        job.cancel()?;
                    }
                    let status = job.wait(std::time::Duration::from_millis(2))?;
                    if matches!(
                        status,
                        NativeGraphStatus::Ready
                            | NativeGraphStatus::Failed
                            | NativeGraphStatus::Cancelled
                    ) {
                        break;
                    }
                }
                // Handle cancellation between the final fence and publication.
                if token.is_cancelled() && !hooks.observed_cancel {
                    hooks.observed_cancel = true;
                    job.cancel()?;
                }
                native_fence = Some(job.evidence());
                let native = job.report()?;
                let snapshot = StatsSnapshot::from(backend.stats()).checked_delta(before)?;
                // Per-node host or GPU duration is not observed in the
                // batched native fence route. Preserve exact DAG events in
                // native_fence rather than fabricate node elapsed fields.
                Ok(RunReport {
                    schema_version: 1,
                    device,
                    fallback_used: false,
                    vulkan: Some(crate::execute::VulkanReport {
                        adapter: native.adapter,
                        dispatches: snapshot.dispatches,
                        tensor_upload_bytes: snapshot.tensor_upload_bytes,
                        parameter_upload_bytes: snapshot.parameter_upload_bytes,
                        download_bytes: snapshot.download_bytes,
                        mask_upload_bytes: 0,
                        index_upload_bytes: 0,
                        validation_download_bytes: snapshot.validation_download_bytes,
                        submissions: snapshot.submissions,
                        host_submit_wait_ns: snapshot.host_submit_wait_ns,
                    }),
                    validation: native.validation,
                    outputs: native.output,
                    trace: Vec::new(),
                    elapsed_ns: start.elapsed().as_nanos(),
                })
            } else {
                let prepared = prepare(graph, external, limits)?;
                hooks.check_cancel()?;
                execute_prepared(graph, prepared, backend, device, start, &mut hooks)
            }
        })();
        let observed_cancel = hooks.observed_cancel;
        let mut cache_report = hooks.finish_cache();
        let after = StatsSnapshot::from(inner.backend.stats());
        let (delta, delta_error) = match after.checked_delta(before) {
            Ok(s) => (Some(s), None),
            Err(e) => (None, Some(e.to_string())),
        };
        if let Some(error) = delta_error.clone() {
            inner.terminal_reason = Some(error);
        }
        if let Err(e) = inner.backend.check_health() {
            inner.terminal_reason = Some(e.to_string());
        }
        if inner.terminal_reason.is_some() {
            inner.cache.clear();
            cache_report.retained_entries = 0;
            cache_report.retained_device_logical_bytes = 0;
            cache_report.retained_host_key_bytes = 0;
        }
        let staging_after = StagingPoolSnapshot::from(inner.backend.staging_pool_usage());
        let staging_delta = staging_after
            .counters
            .checked_delta(staging_before.counters);
        let device_pool_after = DevicePoolSnapshot::from(inner.backend.device_pool_usage());
        let device_pool_delta = device_pool_after
            .counters
            .checked_delta(device_pool_before.counters);
        let suballocation_delta = match (
            suballocation_before,
            inner
                .backend
                .suballocation_usage()
                .map(SuballocationSnapshot::from),
        ) {
            (Some(before), Some(after)) => after.counters.checked_delta(before.counters).map(Some),
            (None, None) => Ok(None),
            _ => Err(E::Validation(
                "Vulkan suballocation mode changed within a session".into(),
            )),
        };
        if let Err(e) = staging_delta
            .as_ref()
            .map(|_| ())
            .and(device_pool_delta.as_ref().map(|_| ()))
            .and(suballocation_delta.as_ref().map(|_| ()))
        {
            inner.terminal_reason = Some(e.to_string());
            inner.cache.clear();
            cache_report.retained_entries = 0;
            cache_report.retained_device_logical_bytes = 0;
            cache_report.retained_host_key_bytes = 0;
        }
        if inner.terminal_reason.is_some() {
            inner.backend.purge_staging_pool();
            inner.backend.purge_device_pool();
            inner.backend.purge_suballocation();
        }
        let staging_after = StagingPoolSnapshot::from(inner.backend.staging_pool_usage());
        let staging = StagingJobTrace {
            before: staging_before,
            after: staging_after,
            delta: staging_after
                .counters
                .checked_delta(staging_before.counters)
                .ok(),
        };
        let device_pool_after = DevicePoolSnapshot::from(inner.backend.device_pool_usage());
        let device_pool = DevicePoolJobTrace {
            before: device_pool_before,
            after: device_pool_after,
            delta: device_pool_after
                .counters
                .checked_delta(device_pool_before.counters)
                .ok(),
        };
        let suballocation = suballocation_before.and_then(|before| {
            inner.backend.suballocation_usage().map(|usage| {
                let after = SuballocationSnapshot::from(usage);
                SuballocationJobTrace {
                    before,
                    after,
                    delta: after.counters.checked_delta(before.counters).ok(),
                }
            })
        });
        let (status, report, error) = match result {
            Ok(report) if inner.terminal_reason.is_none() => {
                (JobStatus::Completed, Some(report), None)
            }
            Ok(_) => (JobStatus::Failed, None, inner.terminal_reason.clone()),
            Err(e) => (
                if observed_cancel && inner.terminal_reason.is_none() {
                    JobStatus::Cancelled
                } else {
                    JobStatus::Failed
                },
                None,
                Some(e.to_string()),
            ),
        };
        match status {
            JobStatus::Completed => inner.jobs_completed += 1,
            JobStatus::Failed => inner.jobs_failed += 1,
            JobStatus::Cancelled => inner.jobs_cancelled += 1,
        }
        Ok(SessionJob {
            id,
            status,
            state_after: if inner.terminal_reason.is_some() {
                SessionState::Terminal
            } else {
                SessionState::Ready
            },
            error,
            report,
            counters_before: before,
            counters_after: after,
            counters_delta: delta,
            staging,
            device_pool,
            suballocation,
            cache: cache_report,
            native_fence,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancellation_observed_only_at_checked_boundary() {
        let token = CancellationToken::new();
        let mut hooks = JobHooks {
            token: Some(&token),
            cache: None,
            job: 1,
            observed_cancel: false,
            report: CacheReport::default(),
        };
        assert!(hooks.check_cancel().is_ok());
        token.clone().cancel();
        assert!(!hooks.observed_cancel);
        assert!(hooks.check_cancel().is_err());
        assert!(hooks.observed_cancel);
    }
}
