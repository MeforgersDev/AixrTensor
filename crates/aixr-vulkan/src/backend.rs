use crate::{
    context::Context,
    device_pool::{DeviceKind, DeviceLease},
    instance::{AdapterPolicy, AdapterSelector, DeviceInfo},
    memory::{self, Allocation, GpuBuffer, GpuMask},
    pipeline::{Kernel, Pipeline},
    Error, Result,
};
use ash::vk;
mod ragged_attention;
pub use ragged_attention::{
    RaggedAlibiDistance, RaggedAttentionBackwardResult, RaggedAttentionLayout,
    RaggedAttentionLimits, RaggedAttentionOptions, RaggedAttentionResult, RaggedAttentionShape,
    RaggedBlockCsr,
};
mod address_native;
mod local_ssa;
mod structured_tile;
mod uniformity;
pub use structured_tile::{
    AffineMap2, StencilTerm, StructuredTilePlan, StructuredTileProgram, StructuredTileResult,
    StructuredTileShader, TileGeometry, TileLimits,
};
pub use uniformity::{
    BarrierProof, BarrierScope, SimtExpr, SimtPredicate, SimtProgram, SimtStatement, UniformResult,
    UniformShader, Uniformity, UniformityReport,
};
mod split_k;
pub use local_ssa::{
    LocalExpr, LocalMode, LocalProgram, LocalResult, LocalShader, LocalSsaStats, LocalStatement,
};
pub use split_k::{SplitKPlan, SplitKResult, StreamKResult};
mod generated_graph;
mod recorded_address;
pub use generated_graph::{
    GeneratedCompiler, GeneratedCompilerStats, GeneratedGraph, GeneratedLimits, GeneratedNode,
    GeneratedOp, GraphShape, RecordedGraph, RecordedGraphStats,
};
pub use recorded_address::{RecordedAddressStats, RecordedAddressXor};
mod async_native;
pub(crate) mod compute_profile;
mod timestamp_native;
pub use address_native::AddressXorKernel;
pub use compute_profile::{ComputeObservation, ComputeProfile};
pub use timestamp_native::{TimestampCapability, TimestampObservation};
mod external_native;
mod mapped_qualification;
mod native_collective;
pub use external_native::{AddressableBuffer, NativeExternalReport, NativeMemoryCapabilities};
#[cfg(target_os = "linux")]
pub use external_native::{
    ExternalMemoryTicket, ExternalStreamLimits, ExternalStreamOp, ExternalStreamPlanSummary,
    ExternalStreamReport, ForeignVulkanImportReport, ForeignVulkanMemory, PendingExternalStream,
    PendingResidentExternal, ResidentExternalReport, ResidentExternalStream,
};
pub use mapped_qualification::{
    GuardedMappedArena, GuardedMappedInfo, HostMemoryTypeInfo, MappedGuardViolation,
    NativeMappedQualification, NativeMappedRequirements,
};
pub use native_collective::*;
mod resource_arena;
pub use resource_arena::{ImageArenaInfo, ImageWords, NativeImageArena, ResourceRange};
mod ggml_gpu;
mod packed_kv;
mod packed_optimizer;
mod spatial_window;
pub use ggml_gpu::{GgmlWorkLimit, GpuGgmlMatrix};
pub use packed_kv::{
    validate_packed_kv_bytes, GpuPackedKv, GpuPagedPackedKv, PackedArenaAttentionReport,
    PackedArenaPage, PackedArenaStats, PackedKvArena, PackedKvFormat, PackedPageAttentionReport,
};
pub use packed_optimizer::{PackedGpuAlgorithm, PackedGpuOptimizer, PackedGpuSlot, PackedGpuStep};
pub use spatial_window::*;
mod sparse_gpu;
mod typed_async_native;
mod typed_gpu;
pub use async_native::{
    AsyncEvent, AsyncEventInfo, AsyncEventKind, AsyncEventStatus, AsyncExecution, AsyncLimits,
    AsyncStats,
};
pub use sparse_gpu::{
    GpuSparseMatrix, GpuSparseSequence, SparseFormat, SparseMatrixSpec, SparsePayload,
    SparseSequenceLimits, SparseSequencePreflight, SparseWorkLimits,
};
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
pub use typed_async_native::{
    SignedFenceDType, SignedFenceEvent, SignedFenceEventInfo, SignedFenceExecution,
    SignedFenceStatus, SignedFenceValues,
};
pub use typed_gpu::{
    ArgsortPlan, ArgsortResult, F32FusionOp, GpuTypedTensor, GpuTypedView, IndirectPrefixResult,
    TopKPlan, TopKResult, TypedArithmetic, TypedCompare, TypedDType, TypedHostData, TypedLayout,
    TypedLogical, TypedMatmulAccumulator, TypedMatmulAlgorithm, TypedOverflow, TypedPackedStrategy,
    TypedReduction, TypedReductionAlgorithm, TypedReductionLimits, TypedReductionPreference,
    TypedReuse, TypedScatter, TypedUnary, TypedValues, TypedViewDescriptor,
};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    Maximum = 4,
    Minimum = 5,
    Equal = 6,
    Greater = 7,
}
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg = 0,
    Abs = 1,
    Relu = 2,
    Exp = 3,
    Log = 4,
    Sqrt = 5,
    Tanh = 6,
    Sigmoid = 7,
    Silu = 8,
}

/// Reductions along the last dimension of a contiguous row-major matrix.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowReduction {
    Sum = 0,
    Mean = 1,
    Max = 2,
    Min = 3,
    LogSumExp = 4,
}

/// Explicit contiguous Q[batches,query_rows,head_width],
/// K[batches,key_rows,head_width], V[batches,key_rows,value_width] shape.
/// Leading batch and head dimensions may be flattened if they are identical
/// across the inputs. Implicit batch broadcast and arbitrary strides are not
/// supported by this raw-buffer executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionShape {
    pub batches: usize,
    pub query_rows: usize,
    pub key_rows: usize,
    pub head_width: usize,
    pub value_width: usize,
}

#[derive(Debug)]
pub struct PartitionedAttentionResult {
    pub output: GpuBuffer,
    pub partitions: u32,
    pub scratch_bytes: u64,
}

/// Explicit limits for the correctness-oriented scalar-owner backward route.
/// The work estimate is a conservative dense-pair scalar operation budget,
/// independent of masks; the scratch cap covers three F32 values per query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionBackwardLimits {
    pub max_work_terms: u64,
    pub max_scratch_bytes: u64,
}

#[derive(Debug)]
pub struct AttentionBackwardResult {
    pub dq: GpuBuffer,
    pub dk: GpuBuffer,
    pub dv: GpuBuffer,
    pub scratch_bytes: u64,
    pub work_terms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionMaskLayout {
    /// One shared contiguous [query_rows,key_rows] mask.
    Shared,
    /// Contiguous [batches,query_rows,key_rows] mask.
    PerBatch,
}

#[derive(Debug, Clone, Copy)]
pub struct AttentionMask<'a> {
    pub buffer: &'a GpuMask,
    pub layout: AttentionMaskLayout,
}

/// Top-left causal mask (key index <= query index), optional explicit allow
/// mask, and nonnegative finite F32 score scale. None uses 1/sqrt(head_width).
/// A positive scale must be normal F32, not subnormal.
#[derive(Debug, Clone, Copy, Default)]
pub struct AttentionOptions<'a> {
    pub causal: bool,
    pub mask: Option<AttentionMask<'a>>,
    pub scale: Option<f32>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionStats {
    pub dispatches: u64,
    pub tensor_upload_bytes: u64,
    pub parameter_upload_bytes: u64,
    pub download_bytes: u64,
    /// Scalar validation readbacks, included in download_bytes.
    pub validation_download_bytes: u64,
    /// Completed explicit same-context native copy bytes (not host transfers).
    pub device_copy_bytes: u64,
    /// Explicit cross-context source downloads (subset of download_bytes).
    pub host_staged_download_bytes: u64,
    /// Explicit cross-context destination uploads (subset of tensor_upload_bytes).
    pub host_staged_upload_bytes: u64,
    pub submissions: u64,
    /// Host wall time for synchronous vkQueueSubmit + fence wait, including
    /// transfer and compute submissions. Async fence observations are not
    /// credited with scheduler delay. This is not a GPU timestamp.
    pub host_submit_wait_ns: u64,
}
#[derive(Default)]
struct Stats {
    dispatches: AtomicU64,
    tensor_upload_bytes: AtomicU64,
    parameter_upload_bytes: AtomicU64,
    download_bytes: AtomicU64,
    validation_download_bytes: AtomicU64,
    device_copy_bytes: AtomicU64,
    host_staged_download_bytes: AtomicU64,
    host_staged_upload_bytes: AtomicU64,
    submissions: AtomicU64,
    host_submit_wait_ns: AtomicU64,
    pressure_from_device: AtomicU64,
    pressure_from_staging: AtomicU64,
    pressure_retries_succeeded: AtomicU64,
    pressure_retries_failed: AtomicU64,
}

/// Opt-in coordinated reclamation accounting. Each counter records an actual
/// idle-reclaim retry, not an estimate of freed VRAM or a CPU fallback.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PressureReclaimStats {
    pub retries_reclaiming_device_idle: u64,
    pub retries_reclaiming_staging_idle: u64,
    pub retries_succeeded: u64,
    pub retries_failed: u64,
}
fn add_counter(counter: &AtomicU64, n: u64) {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        match counter.compare_exchange_weak(
            current,
            current.saturating_add(n),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(observed) => current = observed,
        }
    }
}
impl Stats {
    fn completed(&self, duration: Duration) {
        add_counter(&self.submissions, 1);
        add_counter(
            &self.host_submit_wait_ns,
            u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX),
        );
    }
    fn snapshot(&self) -> ExecutionStats {
        ExecutionStats {
            dispatches: self.dispatches.load(Ordering::Relaxed),
            tensor_upload_bytes: self.tensor_upload_bytes.load(Ordering::Relaxed),
            parameter_upload_bytes: self.parameter_upload_bytes.load(Ordering::Relaxed),
            download_bytes: self.download_bytes.load(Ordering::Relaxed),
            validation_download_bytes: self.validation_download_bytes.load(Ordering::Relaxed),
            device_copy_bytes: self.device_copy_bytes.load(Ordering::Relaxed),
            host_staged_download_bytes: self.host_staged_download_bytes.load(Ordering::Relaxed),
            host_staged_upload_bytes: self.host_staged_upload_bytes.load(Ordering::Relaxed),
            submissions: self.submissions.load(Ordering::Relaxed),
            host_submit_wait_ns: self.host_submit_wait_ns.load(Ordering::Relaxed),
        }
    }
}

/// A genuine Vulkan compute executor. All operations run in the explicitly
/// selected Vulkan device context; there is no CPU fallback. Default operations use
/// a synchronous fence per submission; an opt-in AsyncExecution issues actual
/// independent native fences and retains immutable buffer leases.
/// A software Vulkan driver is useful for correctness, not GPU qualification.
#[derive(Clone)]
pub struct VulkanBackend {
    ctx: Arc<Context>,
    pipelines: Arc<Mutex<HashMap<Kernel, Arc<Pipeline>>>>,
    stats: Arc<Stats>,
    staging_pool: Arc<crate::staging_pool::StagingPool>,
    device_pool: Arc<crate::device_pool::DevicePool>,
    cross_pool_pressure: bool,
}
impl VulkanBackend {
    pub fn new(adapter_index: usize, policy: AdapterPolicy) -> Result<Self> {
        Self::open(AdapterSelector::Index(adapter_index), policy)
    }
    pub fn open(selector: AdapterSelector, policy: AdapterPolicy) -> Result<Self> {
        Self::open_with_memory_budget(selector, policy, crate::MemoryBudget::UNLIMITED)
    }
    /// Open an independent native session with explicit buffer-allocation ceilings.
    pub fn open_with_memory_budget(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
    ) -> Result<Self> {
        Self::open_with_staging_pool(selector, policy, budget, crate::StagingPoolConfig::DISABLED)
    }
    /// Open a native session with an explicitly bounded reusable host staging cache.
    pub fn open_with_staging_pool(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
        pool_config: crate::StagingPoolConfig,
    ) -> Result<Self> {
        Self::open_with_allocation_pools(
            selector,
            policy,
            budget,
            pool_config,
            crate::DevicePoolConfig::DISABLED,
        )
    }
    /// Open with independently bounded native host-staging and device-local
    /// whole-buffer caches. Both remain charged to the shared memory budget.
    pub fn open_with_allocation_pools(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
        staging_config: crate::StagingPoolConfig,
        device_config: crate::DevicePoolConfig,
    ) -> Result<Self> {
        let ctx = Context::new(selector, policy, budget)?;
        Ok(Self {
            staging_pool: crate::staging_pool::StagingPool::new(ctx.clone(), staging_config),
            device_pool: crate::device_pool::DevicePool::new(ctx.clone(), device_config),
            ctx,
            pipelines: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Stats::default()),
            cross_pool_pressure: false,
        })
    }
    /// Native priority policy for dedicated and optional shared backing.
    /// Requested priorities are immutable for the session; incompatible
    /// device capabilities fail before allocating memory.
    pub fn open_with_memory_priority(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
        staging_config: crate::StagingPoolConfig,
        device_config: crate::DevicePoolConfig,
        shared_device: Option<crate::SuballocationConfig>,
        priority: crate::MemoryPriorityPolicy,
    ) -> Result<Self> {
        let ctx = Context::new_prioritized(selector, policy, budget, Some(priority))?;
        let device_pool = if let Some(config) = shared_device {
            crate::device_pool::DevicePool::new_suballocated(ctx.clone(), config)?
        } else {
            crate::device_pool::DevicePool::new(ctx.clone(), device_config)
        };
        Ok(Self {
            staging_pool: crate::staging_pool::StagingPool::new(ctx.clone(), staging_config),
            device_pool,
            ctx,
            pipelines: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Stats::default()),
            cross_pool_pressure: false,
        })
    }
    pub fn memory_priority_policy(&self) -> Option<crate::MemoryPriorityPolicy> {
        self.ctx.memory_priority
    }
    /// Open an opt-in native shared-memory suballocator. Every device buffer
    /// remains a distinct VkBuffer with a compatible aligned binding. The
    /// staging cache is independent; whole-device buffer caching is disabled.
    pub fn open_with_suballocation(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
        staging_config: crate::StagingPoolConfig,
        config: crate::SuballocationConfig,
    ) -> Result<Self> {
        config.check()?;
        let ctx = Context::new(selector, policy, budget)?;
        Ok(Self {
            staging_pool: crate::staging_pool::StagingPool::new(ctx.clone(), staging_config),
            device_pool: crate::device_pool::DevicePool::new_suballocated(ctx.clone(), config)?,
            ctx,
            pipelines: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Stats::default()),
            cross_pool_pressure: false,
        })
    }
    /// Opt-in segregated best-fit and independently adaptive compatible
    /// memory-type/category groups. The fixed original path remains the
    /// default. Actual allocations stay bounded by the same context ledger.
    pub fn open_with_suballocation_policy(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
        staging_config: crate::StagingPoolConfig,
        config: crate::SuballocationConfig,
        allocator_policy: crate::SuballocationPolicy,
    ) -> Result<Self> {
        let ctx = Context::new(selector, policy, budget)?;
        Ok(Self {
            staging_pool: crate::staging_pool::StagingPool::new(ctx.clone(), staging_config),
            device_pool: crate::device_pool::DevicePool::new_suballocated_with_policy(
                ctx.clone(),
                config,
                allocator_policy,
            )?,
            ctx,
            pipelines: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Stats::default()),
            cross_pool_pressure: false,
        })
    }
    /// Opt-in host-visible shared staging blocks, persistently mapped once.
    /// Native device allocations retain the independent whole-buffer policy.
    /// Staging requests larger than a block or driver-dedicated requirements
    /// use explicit transiently mapped dedicated allocations instead.
    pub fn open_with_mapped_staging(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
        staging_config: crate::SuballocationConfig,
        device_config: crate::DevicePoolConfig,
    ) -> Result<Self> {
        let ctx = Context::new(selector, policy, budget)?;
        Ok(Self {
            staging_pool: crate::staging_pool::StagingPool::new_mapped(
                ctx.clone(),
                staging_config,
            )?,
            device_pool: crate::device_pool::DevicePool::new(ctx.clone(), device_config),
            ctx,
            pipelines: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Stats::default()),
            cross_pool_pressure: false,
        })
    }
    /// Separately bounded host-mapped and device-local shared native blocks.
    /// They share the exact context memory ledger, never a memory range.
    pub fn open_with_mapped_shared_pools(
        selector: AdapterSelector,
        policy: AdapterPolicy,
        budget: crate::MemoryBudget,
        staging_config: crate::SuballocationConfig,
        device_config: crate::SuballocationConfig,
    ) -> Result<Self> {
        let ctx = Context::new(selector, policy, budget)?;
        Ok(Self {
            staging_pool: crate::staging_pool::StagingPool::new_mapped(
                ctx.clone(),
                staging_config,
            )?,
            device_pool: crate::device_pool::DevicePool::new_suballocated(
                ctx.clone(),
                device_config,
            )?,
            ctx,
            pipelines: Arc::new(Mutex::new(HashMap::new())),
            stats: Arc::new(Stats::default()),
            cross_pool_pressure: false,
        })
    }
    pub fn mapped_staging_usage(&self) -> Option<crate::SuballocationUsage> {
        self.staging_pool.mapped_usage()
    }
    /// Free idle mapped blocks; live ranges remain mapped and retired until
    /// all native transfers that retained them have actually completed.
    pub fn purge_mapped_staging(&self) -> Option<crate::SuballocationPurge> {
        self.staging_pool.purge_mapped()
    }
    /// Shared native block/range usage, or None for the default mode.
    pub fn suballocation_usage(&self) -> Option<crate::SuballocationUsage> {
        self.device_pool.suballocation_usage()
    }
    /// Free idle shared blocks, retire active blocks without invalidating
    /// in-use buffers. Retired block backing is released at the last lease.
    pub fn purge_suballocation(&self) -> Option<crate::SuballocationPurge> {
        self.device_pool.purge_suballocation()
    }
    pub fn new_by_uuid(uuid: [u8; vk::UUID_SIZE], policy: AdapterPolicy) -> Result<Self> {
        Self::open(AdapterSelector::Uuid(uuid), policy)
    }
    pub fn new_expected_uuid(
        index: usize,
        uuid: [u8; vk::UUID_SIZE],
        policy: AdapterPolicy,
    ) -> Result<Self> {
        Self::open(AdapterSelector::ExpectedUuid { index, uuid }, policy)
    }
    /// Stable process-local identity shared by clones, not a Vulkan handle.
    pub fn session_id(&self) -> u64 {
        self.ctx.session_id
    }
    /// Clones share the same native device, queue, cache and cumulative counters.
    pub fn same_session(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ctx, &other.ctx)
    }
    /// Reports terminal failures already observed by this session; not a probe.
    pub fn check_health(&self) -> Result<()> {
        self.ctx.check_health()
    }
    pub fn info(&self) -> &DeviceInfo {
        &self.ctx.info
    }
    /// Consistent snapshot of native VkBuffer memory allocations and reservations.
    pub fn allocation_inventory(&self) -> crate::AllocationInventory {
        self.ctx.ledger.inventory(self.session_id())
    }
    pub fn memory_usage(&self) -> crate::MemoryUsage {
        self.ctx.ledger.snapshot()
    }
    /// Driver extension capability, independently of exact application budget.
    pub fn supports_driver_memory_budget(&self) -> bool {
        self.ctx.memory_budget_extension
    }
    /// Refresh advisory heap budget/usage from VK_EXT_memory_budget.
    /// Unsupported adapters fail explicitly; static heap size is not a substitute.
    pub fn driver_memory_budget(&self) -> Result<crate::DriverBudgetSnapshot> {
        self.ctx.query_driver_budget()
    }
    /// Real staging allocation cache and cumulative activity.
    pub fn staging_pool_usage(&self) -> crate::StagingPoolUsage {
        self.staging_pool.snapshot()
    }
    /// Remove idle staging cache entries; older in-flight leases will not recycle.
    pub fn purge_staging_pool(&self) -> crate::StagingPoolPurge {
        self.staging_pool.purge()
    }
    /// Current device-local idle/leased backing and cumulative activity.
    pub fn device_pool_usage(&self) -> crate::DevicePoolUsage {
        self.device_pool.snapshot()
    }
    /// Remove idle device-local entries; live handles remain valid and old
    /// leases cannot repopulate the cache after this explicit purge.
    pub fn purge_device_pool(&self) -> crate::DevicePoolPurge {
        self.device_pool.purge()
    }
    /// Opt-in bounded native command/fence and descriptor pool reuse.
    /// Configuring a smaller cap immediately retires surplus idle objects;
    /// in-flight owners are unchanged until their actual fence completes.
    pub fn configure_transient_pool(&self, config: crate::TransientPoolConfig) -> Result<()> {
        self.check_health()?;
        self.ctx
            .transient
            .lock()
            .map_err(|_| Error::Internal("transient pool poisoned".into()))?
            .configure(&self.ctx, config)
    }
    pub fn transient_pool_stats(&self) -> crate::TransientPoolStats {
        self.ctx
            .transient
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .stats()
    }
    pub fn stats(&self) -> ExecutionStats {
        self.stats.snapshot()
    }
    /// Opt in to bounded reclamation of otherwise-idle staging or device
    /// backing when the shared total-byte/allocation-count budget is exhausted.
    /// The default preserves legacy independent cache admission. Existing
    /// leases, native submissions, strict placement and category ceilings are
    /// never changed by this policy. Cloning this backend preserves its policy.
    pub fn with_cross_pool_pressure(mut self, enabled: bool) -> Self {
        self.cross_pool_pressure = enabled;
        self
    }
    pub fn pressure_reclaim_stats(&self) -> PressureReclaimStats {
        PressureReclaimStats {
            retries_reclaiming_device_idle: self.stats.pressure_from_device.load(Ordering::Relaxed),
            retries_reclaiming_staging_idle: self
                .stats
                .pressure_from_staging
                .load(Ordering::Relaxed),
            retries_succeeded: self
                .stats
                .pressure_retries_succeeded
                .load(Ordering::Relaxed),
            retries_failed: self.stats.pressure_retries_failed.load(Ordering::Relaxed),
        }
    }
    fn pressure_attempt<T>(&self, result: &Result<T>, from_staging: bool) {
        add_counter(
            if from_staging {
                &self.stats.pressure_from_staging
            } else {
                &self.stats.pressure_from_device
            },
            1,
        );
        add_counter(
            if result.is_ok() {
                &self.stats.pressure_retries_succeeded
            } else {
                &self.stats.pressure_retries_failed
            },
            1,
        );
    }
    fn acquire_device(&self, bytes: u64, kind: DeviceKind) -> Result<DeviceLease> {
        let mut result = self.device_pool.acquire(bytes, kind);
        if self.cross_pool_pressure
            && result.as_ref().is_err_and(shared_pressure)
            && self.staging_pool.evict_idle_for_pressure()
        {
            // Exactly one cross-pool retry. The original allocator enforces
            // the same real ledger/category/shape caps on the retry.
            result = self.device_pool.acquire(bytes, kind);
            self.pressure_attempt(&result, true);
        }
        result
    }
    fn acquire_staging(
        &self,
        bytes: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<crate::staging_pool::StagingLease> {
        let mut result = self.staging_pool.acquire(bytes, usage);
        if self.cross_pool_pressure {
            if result.as_ref().is_err_and(|e| {
                shared_pressure(e)
                    || matches!(
                        e,
                        Error::Limit {
                            name: "staging memory budget",
                            ..
                        }
                    )
            }) && self.staging_pool.evict_idle_for_pressure()
            {
                result = self.staging_pool.acquire(bytes, usage);
                self.pressure_attempt(&result, true);
            }
            if result.as_ref().is_err_and(shared_pressure)
                && self.device_pool.evict_idle_for_pressure()
            {
                result = self.staging_pool.acquire(bytes, usage);
                self.pressure_attempt(&result, false);
            }
        }
        result
    }
    fn check(&self, buffer: &GpuBuffer) -> Result<()> {
        if !Arc::ptr_eq(&buffer.allocation.ctx, &self.ctx) {
            return Err(Error::ForeignBuffer);
        }
        self.ctx.check_health()
    }
    fn empty_or_output(&self, elements: usize) -> Result<GpuBuffer> {
        let bytes = memory::f32_buffer_bytes(elements, self.info().max_storage_buffer_range)?;
        let allocation = Arc::new(self.acquire_device(bytes, DeviceKind::Tensor)?);
        Ok(GpuBuffer {
            allocation,
            elements,
        })
    }

    /// Upload contiguous values into a device-local storage allocation.
    /// The result is ready after the transfer fence; no host slice is retained.
    pub fn upload(&self, values: &[f32]) -> Result<GpuBuffer> {
        let output = self.empty_or_output(values.len())?;
        self.upload_values(&output, values)?;
        Ok(output)
    }
    fn upload_values(&self, output: &GpuBuffer, values: &[f32]) -> Result<()> {
        self.check(output)?;
        if output.len() != values.len() {
            return Err(Error::InvalidShape("upload staging size mismatch".into()));
        }
        if !values.is_empty() {
            let bytes = output.logical_bytes();
            let mut staging = self.acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_f32(values)?;
            self.copy_upload(&staging, &output.allocation, bytes)?;
            staging.finish();
            add_counter(&self.stats.tensor_upload_bytes, bytes);
        }
        Ok(())
    }

    /// Download explicitly; no device selection or hidden conversion is made.
    pub fn download(&self, input: &GpuBuffer) -> Result<Vec<f32>> {
        let region = crate::transfer::TransferRegion::new(
            input.len(),
            0..input.len(),
            crate::TransferBudget::UNLIMITED,
        )?;
        self.download_region(input, region)
    }
    fn download_region(
        &self,
        input: &GpuBuffer,
        region: crate::transfer::TransferRegion,
    ) -> Result<Vec<f32>> {
        self.check(input)?;
        if region.bytes == 0 {
            return Ok(Vec::new());
        }
        let mut staging = self.acquire_staging(region.bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
        let duration = self.ctx.submit(|command| unsafe {
            self.ctx.device.cmd_copy_buffer(
                command,
                input.allocation.buffer,
                staging.buffer,
                &[vk::BufferCopy::default()
                    .src_offset(region.offset)
                    .size(region.bytes)],
            );
            barrier(
                &self.ctx,
                command,
                staging.buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_READ,
            );
        })?;
        self.stats.completed(duration);
        let result = staging.read_f32(region.elements)?;
        staging.finish();
        add_counter(&self.stats.download_bytes, region.bytes);
        Ok(result)
    }

    /// Explicit same-context native buffer copy of a checked contiguous
    /// F32 element range. The new allocation contains the exact raw bits;
    /// neither a compute shader nor host staging is used.
    pub fn copy_device_buffer(
        &self,
        input: &GpuBuffer,
        range: std::ops::Range<usize>,
        budget: crate::TransferBudget,
    ) -> Result<(GpuBuffer, crate::TransferReport)> {
        self.check(input)?;
        let region = crate::transfer::TransferRegion::new(input.len(), range, budget)?;
        let output = self.empty_or_output(region.elements)?;
        if region.bytes != 0 {
            // The input is immutable and each producer's terminal barrier
            // makes writes visible to subsequent transfer readers. All
            // submissions are ordered on this context's synchronized queue.
            let duration = self.ctx.submit(|command| unsafe {
                self.ctx.device.cmd_copy_buffer(
                    command,
                    input.allocation.buffer,
                    output.allocation.buffer,
                    &[vk::BufferCopy::default()
                        .src_offset(region.offset)
                        .size(region.bytes)],
                );
                barrier(
                    &self.ctx,
                    command,
                    output.allocation.buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
                );
            })?;
            self.stats.completed(duration);
            add_counter(&self.stats.device_copy_bytes, region.bytes);
        }
        let report = region.report(
            crate::TransferPath::SameContextDeviceCopy,
            self.info(),
            self.info(),
            self.session_id(),
            self.session_id(),
        );
        Ok((output, report))
    }

    /// Pack immutable native allocations consecutively into one new buffer.
    /// All source ranges are checked before allocation; one transfer command
    /// submission owns all copies, with no shader dispatch or host staging.
    pub fn stack_device_buffers(
        &self,
        inputs: &[&GpuBuffer],
        budget: crate::TransferBudget,
    ) -> Result<GpuBuffer> {
        if inputs.is_empty() || inputs.len() > 4096 {
            return Err(Error::InvalidShape("native stack input count".into()));
        }
        let mut count = 0usize;
        for input in inputs {
            self.check(input)?;
            count = count.checked_add(input.len()).ok_or(Error::Overflow)?;
        }
        let bytes = u64::try_from(count)
            .map_err(|_| Error::Overflow)?
            .checked_mul(4)
            .ok_or(Error::Overflow)?;
        if bytes > budget.max_payload_bytes {
            return Err(Error::Limit {
                name: "native stack payload",
                requested: bytes,
                maximum: budget.max_payload_bytes,
            });
        }
        let output = self.empty_or_output(count)?;
        if bytes == 0 {
            return Ok(output);
        }
        let duration = self.ctx.submit(|command| unsafe {
            let mut dst_offset = 0;
            for input in inputs {
                let size = input.logical_bytes();
                if size != 0 {
                    self.ctx.device.cmd_copy_buffer(
                        command,
                        input.allocation.buffer,
                        output.allocation.buffer,
                        &[vk::BufferCopy::default().dst_offset(dst_offset).size(size)],
                    );
                    dst_offset += size;
                }
            }
            barrier(
                &self.ctx,
                command,
                output.allocation.buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            );
        })?;
        self.stats.completed(duration);
        add_counter(&self.stats.device_copy_bytes, bytes);
        Ok(output)
    }
    /// Split equal rows into independent native immutable allocations. One
    /// transfer fence covers every result; no row is published on failure.
    pub fn split_device_rows(
        &self,
        input: &GpuBuffer,
        rows: usize,
        width: usize,
        budget: crate::TransferBudget,
    ) -> Result<Vec<GpuBuffer>> {
        self.check(input)?;
        if rows == 0
            || rows > 4096
            || rows.checked_mul(width).ok_or(Error::Overflow)? != input.len()
        {
            return Err(Error::InvalidShape("native split rows".into()));
        }
        let bytes = input.logical_bytes();
        if bytes > budget.max_payload_bytes {
            return Err(Error::Limit {
                name: "native split payload",
                requested: bytes,
                maximum: budget.max_payload_bytes,
            });
        }
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(rows)
            .map_err(|_| Error::Overflow)?;
        for _ in 0..rows {
            outputs.push(self.empty_or_output(width)?);
        }
        if bytes == 0 {
            return Ok(outputs);
        }
        let row_bytes = u64::try_from(width)
            .map_err(|_| Error::Overflow)?
            .checked_mul(4)
            .ok_or(Error::Overflow)?;
        let duration = self.ctx.submit(|command| unsafe {
            for (i, out) in outputs.iter().enumerate() {
                self.ctx.device.cmd_copy_buffer(
                    command,
                    input.allocation.buffer,
                    out.allocation.buffer,
                    &[vk::BufferCopy::default()
                        .src_offset(i as u64 * row_bytes)
                        .size(row_bytes)],
                );
                barrier(
                    &self.ctx,
                    command,
                    out.allocation.buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
                );
            }
        })?;
        self.stats.completed(duration);
        add_counter(&self.stats.device_copy_bytes, bytes);
        Ok(outputs)
    }

    /// Explicit blocking copy between distinct logical contexts, through
    /// an ordinary host F32 staging vector. Even equal physical UUIDs do
    /// not imply shared VkDevice ownership. No peer-to-peer or external
    /// memory path is claimed. Each successfully completed leg is counted.
    pub fn copy_host_staged_from(
        &self,
        source: &VulkanBackend,
        input: &GpuBuffer,
        range: std::ops::Range<usize>,
        budget: crate::TransferBudget,
    ) -> Result<(GpuBuffer, crate::TransferReport)> {
        if self.same_session(source) {
            return Err(Error::TransferPathMismatch);
        }
        source.check(input)?;
        self.check_health()?;
        let region = crate::transfer::TransferRegion::new(input.len(), range, budget)?;
        // Allocate destination before any source transfer; invalid ranges,
        // budgets and destination buffer limits fail without traffic.
        let output = self.empty_or_output(region.elements)?;
        if region.bytes != 0 {
            let values = source.download_region(input, region)?;
            add_counter(&source.stats.host_staged_download_bytes, region.bytes);
            self.upload_values(&output, &values)?;
            add_counter(&self.stats.host_staged_upload_bytes, region.bytes);
        }
        let report = region.report(
            crate::TransferPath::DistinctContextHostStaged,
            source.info(),
            self.info(),
            source.session_id(),
            self.session_id(),
        );
        Ok((output, report))
    }

    fn copy_upload(&self, source: &Allocation, dest: &Allocation, bytes: u64) -> Result<()> {
        let duration = self.ctx.submit(|command| unsafe {
            barrier(
                &self.ctx,
                command,
                source.buffer,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::HOST_WRITE,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            );
            self.ctx.device.cmd_copy_buffer(
                command,
                source.buffer,
                dest.buffer,
                &[vk::BufferCopy::default().size(bytes)],
            );
            // A later submission may read this allocation from a compute shader
            // or copy it back to host. The barrier scopes cover both readers.
            barrier(
                &self.ctx,
                command,
                dest.buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            );
        })?;
        self.stats.completed(duration);
        Ok(())
    }
    fn upload_params(&self, params: &[u32]) -> Result<DeviceLease> {
        if params.is_empty() {
            return Err(Error::Internal("empty kernel parameters".into()));
        }
        let bytes = memory::f32_buffer_bytes(params.len(), self.info().max_storage_buffer_range)?;
        let dest = self.acquire_device(bytes, DeviceKind::Parameter)?;
        let mut staging = self.acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
        staging.write_u32(params)?;
        self.copy_upload(&staging, &dest, bytes)?;
        staging.finish();
        add_counter(&self.stats.parameter_upload_bytes, bytes);
        Ok(dest)
    }
    /// Enable a native driver cache before the first ordinary pipeline creation.
    /// Initial data must originate from a trusted producer, not an arbitrary file.
    pub fn enable_pipeline_cache(
        &self,
        initial: Option<&[u8]>,
        max_bytes: usize,
    ) -> Result<crate::PipelineCacheInfo> {
        self.check_health()?;
        let pipelines = self
            .pipelines
            .lock()
            .map_err(|_| Error::Internal("pipeline mutex poisoned".into()))?;
        let mut cache = self
            .ctx
            .native_cache
            .lock()
            .map_err(|_| Error::Internal("native cache mutex poisoned".into()))?;
        if !pipelines.is_empty() || cache.is_some() {
            return Err(Error::Unsupported(
                "pipeline cache must be configured once before creating pipelines".into(),
            ));
        }
        let created =
            crate::pipeline_cache::NativePipelineCache::create(&self.ctx, initial, max_bytes)?;
        let info = created.info();
        *cache = Some(created);
        Ok(info)
    }
    pub fn load_pipeline_cache(
        &self,
        path: &std::path::Path,
        max_bytes: usize,
    ) -> Result<crate::PipelineCacheInfo> {
        let data = crate::pipeline_cache::read_file(path, max_bytes)?;
        self.enable_pipeline_cache(Some(&data), max_bytes)
    }
    /// Export a checked packet and provenance; malformed data emitted by
    /// the driver is discarded and only a cold-cache packet is persisted.
    pub fn pipeline_cache_export(&self) -> Result<crate::PipelineCacheExport> {
        self.check_health()?;
        let cache = self
            .ctx
            .native_cache
            .lock()
            .map_err(|_| Error::Internal("native cache mutex poisoned".into()))?;
        cache
            .as_ref()
            .ok_or_else(|| Error::Unsupported("pipeline cache disabled".into()))?
            .data(&self.ctx)
    }
    pub fn pipeline_cache_bytes(&self) -> Result<Vec<u8>> {
        Ok(self.pipeline_cache_export()?.packet)
    }
    pub fn save_pipeline_cache_new_report(
        &self,
        path: &std::path::Path,
    ) -> Result<crate::PipelineCacheExport> {
        let export = self.pipeline_cache_export()?;
        crate::pipeline_cache::write_new(path, &export.packet)?;
        Ok(export)
    }
    pub fn save_pipeline_cache_new(&self, path: &std::path::Path) -> Result<()> {
        self.save_pipeline_cache_new_report(path).map(|_| ())
    }
    fn pipeline(&self, kernel: Kernel) -> Result<Arc<Pipeline>> {
        let mut cache = self
            .pipelines
            .lock()
            .map_err(|_| Error::Internal("pipeline cache mutex poisoned".into()))?;
        if let Some(existing) = cache.get(&kernel) {
            return Ok(existing.clone());
        }
        let created = Arc::new(Pipeline::new(self.ctx.clone(), kernel)?);
        cache.insert(kernel, created.clone());
        Ok(created)
    }
    fn dispatch(
        &self,
        kernel: Kernel,
        a: &GpuBuffer,
        b: &GpuBuffer,
        output: &GpuBuffer,
        params: [u32; 4],
        groups: [u32; 3],
    ) -> Result<()> {
        self.check(a)?;
        self.check(b)?;
        self.dispatch_allocations(
            kernel,
            &[&a.allocation, &b.allocation],
            output,
            &params,
            groups,
        )
    }
    fn dispatch_allocations(
        &self,
        kernel: Kernel,
        inputs: &[&Allocation],
        output: &GpuBuffer,
        params: &[u32],
        groups: [u32; 3],
    ) -> Result<()> {
        for input in inputs {
            if !Arc::ptr_eq(&input.ctx, &self.ctx) {
                return Err(Error::ForeignBuffer);
            }
        }
        self.check(output)?;
        if output.is_empty() {
            return Ok(());
        }
        kernel.check_descriptor_limits(&self.ctx)?;
        if inputs.len() + 2 != kernel.binding_count() as usize {
            return Err(Error::Internal("kernel input count mismatch".into()));
        }
        check_dispatch(groups, self.info().max_compute_work_group_count)?;
        let params_allocation = self.upload_params(params)?;
        let pipeline = self.pipeline(kernel)?;
        let mut allocations = Vec::with_capacity(inputs.len() + 2);
        allocations.extend_from_slice(inputs);
        allocations.push(&output.allocation);
        allocations.push(&params_allocation);
        let descriptors = pipeline.descriptors(&allocations)?;
        let probe = self.dispatch_probe(kernel.name(), groups)?;
        let duration = self.ctx.submit(|command| unsafe {
            probe.start(command);
            self.ctx.device.cmd_bind_pipeline(
                command,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[descriptors.set],
                &[],
            );
            self.ctx
                .device
                .cmd_dispatch(command, groups[0], groups[1], groups[2]);
            barrier(
                &self.ctx,
                command,
                output.allocation.buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            );
            probe.end(command);
        })?;
        self.stats.completed(duration);
        add_counter(&self.stats.dispatches, 1);
        probe.complete(duration)?;
        Ok(())
    }

    /// Equal-length contiguous elementwise arithmetic. General broadcasting is
    /// not provided by this backend wave, except the documented bias operation.
    pub fn binary_buffers(&self, op: BinaryOp, a: &GpuBuffer, b: &GpuBuffer) -> Result<GpuBuffer> {
        self.check(a)?;
        self.check(b)?;
        if a.len() != b.len() {
            return Err(Error::InvalidShape(format!(
                "elementwise lengths {} and {} differ",
                a.len(),
                b.len()
            )));
        }
        let count = u32::try_from(a.len()).map_err(|_| Error::Overflow)?;
        let groups = [groups_for(count, 64), 1, 1];
        if count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(a.len())?;
        self.dispatch(Kernel::Binary, a, b, &out, [count, op as u32, 0, 0], groups)?;
        Ok(out)
    }
    pub fn unary_buffer(&self, op: UnaryOp, input: &GpuBuffer) -> Result<GpuBuffer> {
        self.check(input)?;
        let count = u32::try_from(input.len()).map_err(|_| Error::Overflow)?;
        let groups = [groups_for(count, 64), 1, 1];
        if count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(input.len())?;
        // Second binding is unused by the shader, but a valid storage buffer
        // is bound so the descriptor layout remains uniform.
        self.dispatch(
            Kernel::Unary,
            input,
            input,
            &out,
            [count, op as u32, 0, 0],
            groups,
        )?;
        Ok(out)
    }

    /// Native F32 clamp with inclusive bounds, matching core's F64 bound
    /// validation before conversion to F32. NaN/reversed bounds fail even
    /// for an empty input; infinities are valid interval endpoints.
    pub fn clamp_buffer(&self, input: &GpuBuffer, lo: f64, hi: f64) -> Result<GpuBuffer> {
        self.check(input)?;
        let (lo_bits, hi_bits) = clamp_bounds(lo, hi)?;
        let count = u32::try_from(input.len()).map_err(|_| Error::Overflow)?;
        let groups = [groups_for(count, 64), 1, 1];
        if count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(input.len())?;
        self.dispatch(
            Kernel::Unary,
            input,
            input,
            &out,
            [count, 9, lo_bits, hi_bits],
            groups,
        )?;
        Ok(out)
    }

    /// Explicit host convenience wrapper; validation precedes upload.
    pub fn clamp(&self, values: &[f32], lo: f64, hi: f64) -> Result<Vec<f32>> {
        clamp_bounds(lo, hi)?;
        let input = self.upload(values)?;
        let output = self.clamp_buffer(&input, lo, hi)?;
        self.download(&output)
    }

    /// Native contiguous NCHW/OIHW grouped Conv2D (cross-correlation).
    /// Returns F32 resident output and checked NCHW output shape.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_buffers(
        &self,
        input: &GpuBuffer,
        weights: &GpuBuffer,
        input_shape: [usize; 4],
        weight_shape: [usize; 4],
        bias: Option<&GpuBuffer>,
        options: crate::Conv2dOptions,
        limit: crate::SpatialWorkLimit,
    ) -> Result<(GpuBuffer, [usize; 4])> {
        self.check(input)?;
        self.check(weights)?;
        if let Some(b) = bias {
            self.check(b)?;
        }
        let plan = crate::spatial::ConvPlan::new(
            input_shape,
            weight_shape,
            input.len(),
            weights.len(),
            bias.map(GpuBuffer::len),
            options,
            limit,
        )?;
        let groups = [groups_for(plan.output_count as u32, 64), 1, 1];
        if plan.output_count != 0 {
            Kernel::Conv2d.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let result = self.empty_or_output(plan.output_count)?;
        self.dispatch_allocations(
            Kernel::Conv2d,
            &[
                &input.allocation,
                &weights.allocation,
                &bias.unwrap_or(input).allocation,
            ],
            &result,
            &plan.params,
            groups,
        )?;
        Ok((result, plan.output_shape))
    }

    /// Explicit native implicit-GEMM grouped/depthwise route. Tile-local
    /// patch/weight storage; no device im2col workspace. Strict scalar K
    /// accumulation order and masked-padding behavior match direct Conv2D.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_implicit_gemm_buffers(
        &self,
        input: &GpuBuffer,
        weights: &GpuBuffer,
        input_shape: [usize; 4],
        weight_shape: [usize; 4],
        bias: Option<&GpuBuffer>,
        options: crate::Conv2dOptions,
        limit: crate::SpatialWorkLimit,
    ) -> Result<(GpuBuffer, [usize; 4])> {
        self.check(input)?;
        self.check(weights)?;
        if let Some(b) = bias {
            self.check(b)?;
        }
        let plan = crate::spatial::ConvPlan::new(
            input_shape,
            weight_shape,
            input.len(),
            weights.len(),
            bias.map(GpuBuffer::len),
            options,
            limit,
        )?;
        let spatial = plan.output_shape[2]
            .checked_mul(plan.output_shape[3])
            .ok_or(Error::Overflow)?;
        let batch_groups = input_shape[0]
            .checked_mul(options.groups)
            .ok_or(Error::Overflow)?;
        let groups = [
            groups_for(u32::try_from(spatial).map_err(|_| Error::Overflow)?, 8),
            groups_for(plan.params[8], 8),
            u32::try_from(batch_groups).map_err(|_| Error::Overflow)?,
        ];
        if plan.output_count != 0 {
            Kernel::Conv2dImplicitGemm.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(plan.output_count)?;
        self.dispatch_allocations(
            Kernel::Conv2dImplicitGemm,
            &[
                &input.allocation,
                &weights.allocation,
                &bias.unwrap_or(input).allocation,
            ],
            &out,
            &plan.params,
            groups,
        )?;
        Ok((out, plan.output_shape))
    }

    /// Native contiguous NCHW maximum/average pooling. Explicit floor
    /// extents, asymmetric padding and dilation follow aixr-core.
    pub fn pool2d_buffer(
        &self,
        input: &GpuBuffer,
        shape: [usize; 4],
        options: crate::Pool2dOptions,
        kind: crate::PoolKind,
        limit: crate::SpatialWorkLimit,
    ) -> Result<(GpuBuffer, [usize; 4])> {
        self.check(input)?;
        let plan = crate::spatial::PoolPlan::new(shape, input.len(), options, kind, limit)?;
        let groups = [groups_for(plan.output_count as u32, 64), 1, 1];
        if plan.output_count != 0 {
            Kernel::Pool2d.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let output = self.empty_or_output(plan.output_count)?;
        self.dispatch_allocations(
            Kernel::Pool2d,
            &[&input.allocation, &input.allocation],
            &output,
            &plan.params,
            groups,
        )?;
        Ok((output, plan.output_shape))
    }

    /// Row-major, rank-2 F32 matmul: A[rows,inner] * B[inner,cols].
    /// Tiled compute shader handles odd and edge dimensions. No batching or
    /// strided views are silently accepted; those require separate semantics.
    pub fn matmul_buffers(
        &self,
        a: &GpuBuffer,
        b: &GpuBuffer,
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.check(a)?;
        self.check(b)?;
        let shape = MatmulShape::new(a.len(), b.len(), rows, inner, cols)?;
        let groups = [groups_for(shape.cols, 8), groups_for(shape.rows, 8), 1];
        if shape.output_count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(shape.output_count)?;
        self.dispatch(
            Kernel::Matmul,
            a,
            b,
            &out,
            [shape.rows, shape.inner, shape.cols, 0],
            groups,
        )?;
        Ok(out)
    }

    /// Native tiled batched matrix multiply with independent contiguous
    /// matrices A[batches,rows,inner] and B[batches,inner,cols]. Leading
    /// batches must match exactly; flatten equal contiguous leading dims at
    /// the caller. Result is [batches,rows,cols]. No CPU fallback or per-batch
    /// readback/host reconstruction is performed.
    pub fn batched_matmul_buffers(
        &self,
        a: &GpuBuffer,
        b: &GpuBuffer,
        batches: usize,
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.check(a)?;
        self.check(b)?;
        let shape = BatchedMatmulShape::new(a.len(), b.len(), batches, rows, inner, cols)?;
        let groups = [
            groups_for(shape.cols, 8),
            groups_for(shape.rows, 8),
            shape.batches,
        ];
        if shape.output_count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(shape.output_count)?;
        self.dispatch(
            Kernel::BatchedMatmul,
            a,
            b,
            &out,
            [shape.rows, shape.inner, shape.cols, shape.batches],
            groups,
        )?;
        Ok(out)
    }

    /// Upload exact integer indices as resident u32 words. The target axis
    /// extent is checked by each indexing operation; no float conversion.
    pub fn upload_indices(&self, indices: &[usize]) -> Result<crate::GpuIndices> {
        let bytes = memory::f32_buffer_bytes(indices.len(), self.info().max_storage_buffer_range)?;
        let words = crate::indexing::integer_words(indices)?;
        let allocation = Arc::new(self.acquire_device(bytes, DeviceKind::Tensor)?);
        if !words.is_empty() {
            let mut staging = self.acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_u32(&words)?;
            self.copy_upload(&staging, &allocation, bytes)?;
            staging.finish();
            add_counter(&self.stats.tensor_upload_bytes, bytes);
        }
        Ok(crate::GpuIndices {
            allocation,
            elements: indices.len(),
        })
    }

    fn validate_indices(&self, indices: &crate::GpuIndices, extent: u32) -> Result<()> {
        if !Arc::ptr_eq(&indices.allocation.ctx, &self.ctx) {
            return Err(Error::ForeignBuffer);
        }
        self.check_health()?;
        if indices.is_empty() {
            return Ok(());
        }
        let flag = self.empty_or_output(1)?;
        let count = u32::try_from(indices.len()).map_err(|_| Error::Overflow)?;
        self.dispatch_allocations(
            Kernel::CheckIndices,
            &[&indices.allocation, &indices.allocation],
            &flag,
            &[count, extent, 0, 0],
            [1, 1, 1],
        )?;
        let value = self.download(&flag)?;
        add_counter(&self.stats.validation_download_bytes, 4);
        if value == [0.0] {
            Ok(())
        } else if value == [1.0] {
            Err(Error::IndexOutOfBounds {
                extent: extent as usize,
            })
        } else {
            Err(Error::Internal("invalid index-check flag".into()))
        }
    }

    fn copy_axis_kernel(
        &self,
        a: &Allocation,
        b: &Allocation,
        count: usize,
        parameters: [u32; 8],
    ) -> Result<GpuBuffer> {
        let count32 = u32::try_from(count).map_err(|_| Error::Overflow)?;
        let groups = [groups_for(count32, 64), 1, 1];
        if count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let output = self.empty_or_output(count)?;
        self.dispatch_allocations(Kernel::Indexing, &[a, b], &output, &parameters, groups)?;
        Ok(output)
    }

    /// Gather individual elements along an explicit flattened selected
    /// axis. Index tensor shape is [outer,index_axis,inner]; other extents
    /// match the input. Output is bit-preserving F32 storage of that shape.
    pub fn gather_buffers(
        &self,
        input: &GpuBuffer,
        indices: &crate::GpuIndices,
        source: crate::AxisShape,
        index_axis: usize,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        let src = crate::indexing::AxisDimensions::new(source)?;
        src.check_len(input.len())?;
        let out = src.with_axis(index_axis)?;
        out.check_len(indices.len())?;
        // Check output size and dispatch before native bounds validation.
        memory::f32_buffer_bytes(out.count, self.info().max_storage_buffer_range)?;
        if out.count != 0 {
            check_dispatch(
                [groups_for(out.count as u32, 64), 1, 1],
                self.info().max_compute_work_group_count,
            )?;
        }
        self.validate_indices(indices, src.axis)?;
        self.copy_axis_kernel(
            &input.allocation,
            &indices.allocation,
            out.count,
            [out.count as u32, 0, src.axis, out.axis, src.inner, 0, 0, 0],
        )
    }

    /// Select slices by one shared rank-one index list, including repeated
    /// values. Bounds are checked even if outer/inner makes output empty.
    pub fn index_select_buffers(
        &self,
        input: &GpuBuffer,
        indices: &crate::GpuIndices,
        source: crate::AxisShape,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        let src = crate::indexing::AxisDimensions::new(source)?;
        src.check_len(input.len())?;
        let out = src.with_axis(indices.len())?;
        memory::f32_buffer_bytes(out.count, self.info().max_storage_buffer_range)?;
        if out.count != 0 {
            check_dispatch(
                [groups_for(out.count as u32, 64), 1, 1],
                self.info().max_compute_work_group_count,
            )?;
        }
        self.validate_indices(indices, src.axis)?;
        self.copy_axis_kernel(
            &input.allocation,
            &indices.allocation,
            out.count,
            [out.count as u32, 1, src.axis, out.axis, src.inner, 0, 0, 0],
        )
    }

    /// Nonmutating deterministic scatter-add, base [outer,axis,inner],
    /// indices/updates [outer,index_axis,inner]. Every output invocation
    /// accumulates duplicate updates in ascending input-axis order.
    pub fn scatter_add_buffers(
        &self,
        base: &GpuBuffer,
        indices: &crate::GpuIndices,
        updates: &GpuBuffer,
        destination: crate::AxisShape,
        index_axis: usize,
    ) -> Result<GpuBuffer> {
        self.check(base)?;
        self.check(updates)?;
        let dest = crate::indexing::AxisDimensions::new(destination)?;
        let src = dest.with_axis(index_axis)?;
        dest.check_len(base.len())?;
        src.check_len(indices.len())?;
        src.check_len(updates.len())?;
        let groups = [groups_for(dest.count as u32, 64), 1, 1];
        if dest.count != 0 {
            Kernel::ScatterAdd.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        self.validate_indices(indices, dest.axis)?;
        let output = self.empty_or_output(dest.count)?;
        self.dispatch_allocations(
            Kernel::ScatterAdd,
            &[&base.allocation, &indices.allocation, &updates.allocation],
            &output,
            &[dest.count as u32, dest.axis, src.axis, dest.inner],
            groups,
        )?;
        Ok(output)
    }

    /// Concatenate two contiguous tensors along one explicit axis. Both
    /// use equal outer/inner flattened dimensions; right_axis may differ.
    pub fn concat_axis_buffers(
        &self,
        left: &GpuBuffer,
        right: &GpuBuffer,
        left_shape: crate::AxisShape,
        right_axis: usize,
    ) -> Result<GpuBuffer> {
        self.check(left)?;
        self.check(right)?;
        let a = crate::indexing::AxisDimensions::new(left_shape)?;
        let b = a.with_axis(right_axis)?;
        a.check_len(left.len())?;
        b.check_len(right.len())?;
        let combined = left_shape
            .axis
            .checked_add(right_axis)
            .ok_or(Error::Overflow)?;
        let out = a.with_axis(combined)?;
        self.copy_axis_kernel(
            &left.allocation,
            &right.allocation,
            out.count,
            [out.count as u32, 2, a.axis, out.axis, a.inner, b.axis, 0, 0],
        )
    }

    /// Positive-step contiguous output slice of one selected axis. The
    /// source can be flattened from an arbitrary contiguous logical rank.
    pub fn slice_axis_buffer(
        &self,
        input: &GpuBuffer,
        source: crate::AxisShape,
        start: usize,
        end: usize,
        step: usize,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        let src = crate::indexing::AxisDimensions::new(source)?;
        src.check_len(input.len())?;
        if step == 0 || start > end || end > source.axis {
            return Err(Error::InvalidShape(
                "invalid positive-step axis slice".into(),
            ));
        }
        let step32 = u32::try_from(step).map_err(|_| Error::Overflow)?;
        let start32 = u32::try_from(start).map_err(|_| Error::Overflow)?;
        let out = src.with_axis((end - start).div_ceil(step))?;
        self.copy_axis_kernel(
            &input.allocation,
            &input.allocation,
            out.count,
            [
                out.count as u32,
                3,
                src.axis,
                out.axis,
                src.inner,
                start32,
                step32,
                0,
            ],
        )
    }

    /// Materialize the transposed contiguous matrix [cols,rows], preserving
    /// raw F32 bits. No host-side rearrangement or buffer readback.
    pub fn transpose_matrix_buffer(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        let r = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let c = u32::try_from(cols).map_err(|_| Error::Overflow)?;
        let count = checked_count(r, c)?;
        if input.len() != count {
            return Err(Error::InvalidShape(
                "transpose matrix length mismatch".into(),
            ));
        }
        self.copy_axis_kernel(
            &input.allocation,
            &input.allocation,
            count,
            [count as u32, 4, r, c, 1, 0, 0, 0],
        )
    }

    /// Upload canonical rank-one/two compact F16/BF16 input bits. Reject
    /// nonfinite encodings and BF16 subnormal values before device upload.
    pub fn upload_compact_tensor(
        &self,
        tensor: &aixr_precision::CompactTensor,
    ) -> Result<crate::GpuCompactTensor> {
        use crate::compact::{packed_words, validate_compact};
        validate_compact(tensor)?;
        let bytes = memory::f32_buffer_bytes(
            tensor.numel().div_ceil(2),
            self.info().max_storage_buffer_range,
        )?;
        let allocation = Arc::new(self.acquire_device(bytes, DeviceKind::Tensor)?);
        if !tensor.is_empty() {
            let words = packed_words(tensor.bits())?;
            let mut staging = self.acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_u32(&words)?;
            self.copy_upload(&staging, &allocation, bytes)?;
            staging.finish();
            add_counter(&self.stats.tensor_upload_bytes, bytes);
        }
        Ok(crate::GpuCompactTensor {
            allocation,
            shape: tensor.shape().to_vec(),
            elements: tensor.numel(),
            format: tensor.format(),
        })
    }

    /// Same-context immutable compact reshape. Rank one or two and exact
    /// logical count are required; no payload or padding is modified.
    pub fn compact_reshape(
        &self,
        input: &crate::GpuCompactTensor,
        shape: &[usize],
    ) -> Result<crate::GpuCompactTensor> {
        self.check_health()?;
        if !Arc::ptr_eq(&input.allocation.ctx, &self.ctx) {
            return Err(Error::ForeignBuffer);
        }
        if !matches!(shape.len(), 1 | 2)
            || shape
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b).ok_or(Error::Overflow))?
                != input.len()
        {
            return Err(Error::InvalidShape(
                "compact reshape requires rank one or two and equal element count".into(),
            ));
        }
        Ok(crate::GpuCompactTensor {
            allocation: input.allocation.clone(),
            shape: shape.to_vec(),
            elements: input.len(),
            format: input.format(),
        })
    }

    /// Explicit same-context native copy of canonical packed payload words.
    /// Returns independent storage; no unpacking or host transfer.
    pub fn copy_compact_tensor(
        &self,
        input: &crate::GpuCompactTensor,
    ) -> Result<crate::GpuCompactTensor> {
        let packed = GpuBuffer {
            allocation: input.allocation.clone(),
            elements: input.len().div_ceil(2),
        };
        let (copy, _) =
            self.copy_device_buffer(&packed, 0..packed.len(), crate::TransferBudget::UNLIMITED)?;
        Ok(crate::GpuCompactTensor {
            allocation: copy.allocation,
            shape: input.shape().to_vec(),
            elements: input.len(),
            format: input.format(),
        })
    }

    /// Equal-shape native compact binary arithmetic. Each word owner
    /// widens two lane pairs to F32, computes the operation, and writes
    /// directly packed explicit output precision using integer RNE.
    /// Nonfinite, compact overflow and BF16 subnormal results reject.
    /// No broadcast or implicit host/device widening occurs.
    pub fn compact_binary_buffers(
        &self,
        op: BinaryOp,
        lhs: &crate::GpuCompactTensor,
        rhs: &crate::GpuCompactTensor,
        format: aixr_precision::FloatFormat,
    ) -> Result<crate::GpuCompactTensor> {
        if matches!(op, BinaryOp::Equal | BinaryOp::Greater) {
            return Err(Error::Unsupported(
                "compact comparison requires Bool result".into(),
            ));
        }
        self.compact_elementwise(lhs, rhs, format, op as u32, false)
    }

    /// Native packed unary activation/elementwise math with explicit
    /// output rounding. Invalid logarithm/square-root domains reject.
    pub fn compact_unary_buffer(
        &self,
        op: UnaryOp,
        input: &crate::GpuCompactTensor,
        format: aixr_precision::FloatFormat,
    ) -> Result<crate::GpuCompactTensor> {
        self.compact_elementwise(input, input, format, op as u32, true)
    }

    fn compact_elementwise(
        &self,
        lhs: &crate::GpuCompactTensor,
        rhs: &crate::GpuCompactTensor,
        format: aixr_precision::FloatFormat,
        op: u32,
        unary: bool,
    ) -> Result<crate::GpuCompactTensor> {
        self.check_health()?;
        if !Arc::ptr_eq(&lhs.allocation.ctx, &self.ctx)
            || !Arc::ptr_eq(&rhs.allocation.ctx, &self.ctx)
        {
            return Err(Error::ForeignBuffer);
        }
        if lhs.shape() != rhs.shape() || lhs.len() != rhs.len() {
            return Err(Error::InvalidShape(
                "compact binary requires equal shape".into(),
            ));
        }
        let n = u32::try_from(lhs.len()).map_err(|_| Error::Overflow)?;
        let words = n.div_ceil(2);
        let groups = [groups_for(words, 64), 1, 1];
        if words != 0 {
            Kernel::CompactElementwise.check_descriptor_limits(&self.ctx)?;
            Kernel::CompactValidate.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let output = self.empty_or_output(words as usize)?;
        let atag = compact_format_tag(lhs.format());
        let btag = compact_format_tag(rhs.format());
        let outtag = compact_format_tag(format);
        self.dispatch_allocations(
            Kernel::CompactElementwise,
            &[&lhs.allocation, &rhs.allocation],
            &output,
            &[n, atag, btag, outtag, op, u32::from(unary), 0, 0],
            groups,
        )?;
        // A second native pass scans packed bits. No expanded allocation
        // or tensor readback is required for output validation.
        if n != 0 {
            let flag = self.empty_or_output(1)?;
            self.dispatch(
                Kernel::CompactValidate,
                &output,
                &output,
                &flag,
                [n, outtag, 0, 0],
                [1, 1, 1],
            )?;
            let checked = self.download(&flag)?;
            add_counter(&self.stats.validation_download_bytes, 4);
            match checked.as_slice() {
                [0.0] => (),
                [1.0] => {
                    return Err(Error::Unsupported(
                        "compact result outside finite supported encoding domain".into(),
                    ))
                }
                _ => return Err(Error::Internal("invalid compact validation flag".into())),
            }
        }
        Ok(crate::GpuCompactTensor {
            allocation: output.allocation,
            shape: lhs.shape().to_vec(),
            elements: lhs.len(),
            format,
        })
    }

    /// Contiguous native compact row reduction with F32 output/accumulation.
    /// The requested geometry may flatten rank-one or rank-two storage.
    /// Sum/mean/min/max/logsumexp share the ordinary resident reduction
    /// empty-row and exceptional-output policy; no dense widened input.
    pub fn compact_reduce_rows_buffer(
        &self,
        op: RowReduction,
        input: &crate::GpuCompactTensor,
        rows: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.check_health()?;
        if !Arc::ptr_eq(&input.allocation.ctx, &self.ctx) {
            return Err(Error::ForeignBuffer);
        }
        let shape = RowShape::new(input.len(), rows, cols)?;
        let groups = [shape.rows, 1, 1];
        if rows != 0 {
            Kernel::CompactReduceRows.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(rows)?;
        self.dispatch_allocations(
            Kernel::CompactReduceRows,
            &[&input.allocation, &input.allocation],
            &out,
            &[
                shape.rows,
                shape.cols,
                op as u32,
                compact_format_tag(input.format()),
            ],
            groups,
        )?;
        Ok(out)
    }

    /// Native compact row sums with F32 accumulation. Whole tensor sum is
    /// obtained with rows=1 and cols=input.len(), including empty input.
    pub fn compact_sum_rows_buffer(
        &self,
        input: &crate::GpuCompactTensor,
        rows: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.compact_reduce_rows_buffer(RowReduction::Sum, input, rows, cols)
    }

    /// Direct packed-input unweighted layer/RMS normalization with F32
    /// output. The resident shader decodes only individual accessed lanes;
    /// no widened input buffer is materialized.
    pub fn compact_norm_rows_buffer(
        &self,
        input: &crate::GpuCompactTensor,
        rows: usize,
        cols: usize,
        epsilon: f32,
        rms: bool,
    ) -> Result<GpuBuffer> {
        self.check_health()?;
        if !Arc::ptr_eq(&input.allocation.ctx, &self.ctx) {
            return Err(Error::ForeignBuffer);
        }
        if epsilon <= 0.0 || !epsilon.is_normal() {
            return Err(Error::InvalidShape(
                "compact norm epsilon must be positive normal F32".into(),
            ));
        }
        let shape = RowShape::new(input.len(), rows, cols)?;
        if rows != 0 && cols == 0 {
            return Err(Error::InvalidShape("cannot normalize an empty row".into()));
        }
        let groups = [shape.rows, 1, 1];
        if shape.count != 0 {
            Kernel::CompactNormRows.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(shape.count)?;
        self.dispatch_allocations(
            Kernel::CompactNormRows,
            &[&input.allocation, &input.allocation],
            &out,
            &[
                shape.rows,
                shape.cols,
                u32::from(rms),
                epsilon.to_bits(),
                compact_format_tag(input.format()),
                0,
                0,
                0,
            ],
            groups,
        )?;
        Ok(out)
    }

    /// Native pack of an F32 resident buffer. Reject rounded overflow and
    /// unsupported BF16 subnormals using a native unpack/finite flag.
    pub fn compact_from_f32(
        &self,
        input: &GpuBuffer,
        shape: &[usize],
        format: aixr_precision::FloatFormat,
    ) -> Result<crate::GpuCompactTensor> {
        self.check(input)?;
        if !matches!(shape.len(), 1 | 2)
            || shape
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .ok_or(Error::Overflow)?
                != input.len()
        {
            return Err(Error::InvalidShape("compact cast shape".into()));
        }
        self.require_finite(input, "compact cast source")?;
        let n = u32::try_from(input.len()).map_err(|_| Error::Overflow)?;
        let words = self.empty_or_output(input.len().div_ceil(2))?;
        let tag = match format {
            aixr_precision::FloatFormat::F16 => 1,
            aixr_precision::FloatFormat::Bf16 => 2,
        };
        self.dispatch(
            Kernel::CompactCast,
            input,
            input,
            &words,
            [n, tag, 0, 0],
            [groups_for(n.div_ceil(2), 64), 1, 1],
        )?;
        let compact = crate::GpuCompactTensor {
            allocation: words.allocation.clone(),
            shape: shape.to_vec(),
            elements: input.len(),
            format,
        };
        self.f32_from_compact(&compact)?;
        Ok(compact)
    }
    pub fn f32_from_compact(&self, input: &crate::GpuCompactTensor) -> Result<GpuBuffer> {
        if !Arc::ptr_eq(&input.allocation.ctx, &self.ctx) {
            return Err(Error::ForeignBuffer);
        }
        let n = u32::try_from(input.len()).map_err(|_| Error::Overflow)?;
        let tag = match input.format() {
            aixr_precision::FloatFormat::F16 => 1,
            aixr_precision::FloatFormat::Bf16 => 2,
        };
        let words = GpuBuffer {
            allocation: input.allocation.clone(),
            elements: input.len().div_ceil(2),
        };
        let out = self.empty_or_output(input.len())?;
        self.dispatch(
            Kernel::CompactCast,
            &words,
            &words,
            &out,
            [n, tag, 1, 0],
            [groups_for(n, 64), 1, 1],
        )?;
        self.require_finite(&out, "compact cast rounded value")?;
        Ok(out)
    }

    /// Compact/mixed rank-2 matmul: A[M,K] × B[K,N] -> F32 [M,N].
    /// At least one operand is compact. Compact shape metadata must match;
    /// dense operand shape is determined by explicit dimensions and length.
    pub fn compact_matmul_buffers(
        &self,
        lhs: crate::GpuCompactOperand<'_>,
        rhs: crate::GpuCompactOperand<'_>,
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.compact_product(lhs, rhs, rows, inner, cols, false)
    }

    /// Mixed/compact A[M,K] × vector[K] -> F32 [M]. Compact vector
    /// metadata must be rank one (not silently reshaped).
    pub fn compact_matvec_buffers(
        &self,
        lhs: crate::GpuCompactOperand<'_>,
        rhs: crate::GpuCompactOperand<'_>,
        rows: usize,
        inner: usize,
    ) -> Result<GpuBuffer> {
        self.compact_product(lhs, rhs, rows, inner, 1, true)
    }

    fn compact_product(
        &self,
        lhs: crate::GpuCompactOperand<'_>,
        rhs: crate::GpuCompactOperand<'_>,
        rows: usize,
        inner: usize,
        cols: usize,
        vector: bool,
    ) -> Result<GpuBuffer> {
        use crate::GpuCompactOperand;
        self.check_health()?;
        for operand in [lhs, rhs] {
            if !Arc::ptr_eq(&operand.allocation().ctx, &self.ctx) {
                return Err(Error::ForeignBuffer);
            }
        }
        if lhs.tag() == 0 && rhs.tag() == 0 {
            return Err(Error::Unsupported(
                "compact execution requires at least one compact operand".into(),
            ));
        }
        let m = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let k = u32::try_from(inner).map_err(|_| Error::Overflow)?;
        let n = u32::try_from(cols).map_err(|_| Error::Overflow)?;
        lhs.check_shape(&[rows, inner], checked_count(m, k)?)?;
        if vector {
            rhs.check_shape(&[inner], checked_count(k, n)?)?;
        } else {
            rhs.check_shape(&[inner, cols], checked_count(k, n)?)?;
        }
        let count = checked_count(m, n)?;
        memory::f32_buffer_bytes(count, self.info().max_storage_buffer_range)?;
        let groups = [groups_for(n, 8), groups_for(m, 8), 1];
        if count != 0 {
            Kernel::CompactMatmul.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        // Compact handles already prove finiteness. Dense resident inputs
        // are checked using GPU flag scans, even when output is empty.
        for operand in [lhs, rhs] {
            if let GpuCompactOperand::F32(input) = operand {
                self.require_finite(input, "compact dense operand")?;
            }
        }
        let output = self.empty_or_output(count)?;
        self.dispatch_allocations(
            Kernel::CompactMatmul,
            &[lhs.allocation(), rhs.allocation()],
            &output,
            &[m, k, n, lhs.tag(), rhs.tag(), 0, 0, 0],
            groups,
        )?;
        self.require_finite(&output, "compact accumulation")?;
        Ok(output)
    }

    /// Upload canonical packed [N,K] weights once into compact device storage.
    /// This accepts only already validated aixr-quant::PackedWeights.
    pub fn upload_quantized_weights(
        &self,
        weights: &aixr_quant::PackedWeights,
    ) -> Result<crate::GpuQuantizedWeights> {
        use crate::quantized::{payload_words, QuantLayout};
        let layout = QuantLayout::new(weights)?;
        let payload_bytes = weights.packed_bytes().len();
        let bytes = memory::f32_buffer_bytes(
            payload_bytes.div_ceil(4),
            self.info().max_storage_buffer_range,
        )?;
        memory::f32_buffer_bytes(weights.scales().len(), self.info().max_storage_buffer_range)?;
        let allocation = Arc::new(self.acquire_device(bytes, DeviceKind::Tensor)?);
        if payload_bytes != 0 {
            let words = payload_words(weights.packed_bytes())?;
            let mut staging = self.acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_u32(&words)?;
            self.copy_upload(&staging, &allocation, bytes)?;
            staging.finish();
            add_counter(&self.stats.tensor_upload_bytes, bytes);
        }
        let scales = self.upload(weights.scales())?;
        Ok(crate::GpuQuantizedWeights {
            payload: allocation,
            scales,
            layout,
            payload_bytes,
        })
    }

    /// Strict finite check of a resident F32 tensor. Only a 4-byte flag
    /// is read back; no tensor data is copied to host for validation.
    fn require_finite(&self, input: &GpuBuffer, operation: &'static str) -> Result<()> {
        self.check(input)?;
        if input.is_empty() {
            return Ok(());
        }
        let flag = self.empty_or_output(1)?;
        self.dispatch(
            Kernel::CheckFinite,
            input,
            input,
            &flag,
            [
                u32::try_from(input.len()).map_err(|_| Error::Overflow)?,
                0,
                0,
                0,
            ],
            [1, 1, 1],
        )?;
        let value = self.download(&flag)?;
        add_counter(&self.stats.validation_download_bytes, 4);
        if value == [0.0] {
            Ok(())
        } else if value == [1.0] {
            Err(Error::NonFinite { operation })
        } else {
            Err(Error::Internal("invalid finite-check flag".into()))
        }
    }

    /// Packed F32 matrix multiplication: activation [M,K], weights [N,K],
    /// output [M,N]. A vector is M=1. Input and output finiteness are
    /// validated with native GPU scans, each transferring only a scalar
    /// flag. No full dequantized matrix or activation readback is used.
    pub fn quantized_matmul_buffers(
        &self,
        input: &GpuBuffer,
        weights: &crate::GpuQuantizedWeights,
        rows: usize,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        self.check(&weights.scales)?;
        if !Arc::ptr_eq(&weights.payload.ctx, &self.ctx) {
            return Err(Error::ForeignBuffer);
        }
        let m = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let l = weights.layout;
        let expected_input = checked_count(m, l.columns)?;
        if input.len() != expected_input {
            return Err(Error::InvalidShape(format!(
                "quantized activation len {}, expected {expected_input}",
                input.len()
            )));
        }
        let out_count = checked_count(m, l.rows)?;
        let groups = [groups_for(l.rows, 8), groups_for(m, 8), 1];
        memory::f32_buffer_bytes(out_count, self.info().max_storage_buffer_range)?;
        if out_count != 0 {
            Kernel::QuantizedMatmul.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        // Even if N=0, the CPU strict contract rejects nonfinite inputs.
        self.require_finite(input, "quantized activation")?;
        let result = self.empty_or_output(out_count)?;
        self.dispatch_allocations(
            Kernel::QuantizedMatmul,
            &[
                &input.allocation,
                &weights.payload,
                &weights.scales.allocation,
            ],
            &result,
            &[
                m,
                l.columns,
                l.rows,
                l.block_size,
                l.blocks_per_row,
                l.row_bytes,
                l.full_block_bytes,
                l.bits,
            ],
            groups,
        )?;
        self.require_finite(&result, "quantized accumulation")?;
        Ok(result)
    }

    /// Strict vector variant: input length K, output length N.
    pub fn quantized_matvec_buffer(
        &self,
        input: &GpuBuffer,
        weights: &crate::GpuQuantizedWeights,
    ) -> Result<GpuBuffer> {
        self.quantized_matmul_buffers(input, weights, 1)
    }

    /// Upload a dense boolean allow-mask as device-resident u32 words.
    /// Only an explicitly requested mask is uploaded; pure causal attention
    /// does not allocate or materialize a query × key mask or score matrix.
    pub fn upload_attention_mask(&self, values: &[bool]) -> Result<GpuMask> {
        let bytes = memory::f32_buffer_bytes(values.len(), self.info().max_storage_buffer_range)?;
        let allocation = Arc::new(self.acquire_device(bytes, DeviceKind::Tensor)?);
        if !values.is_empty() {
            let mut encoded = Vec::new();
            encoded
                .try_reserve_exact(values.len())
                .map_err(|e| Error::Internal(format!("host mask allocation: {e}")))?;
            encoded.extend(values.iter().map(|&v| u32::from(v)));
            let mut staging = self.acquire_staging(bytes, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_u32(&encoded)?;
            self.copy_upload(&staging, &allocation, bytes)?;
            staging.finish();
            add_counter(&self.stats.tensor_upload_bytes, bytes);
        }
        Ok(GpuMask {
            allocation,
            elements: values.len(),
        })
    }

    /// Native streaming scaled dot-product attention for equal contiguous
    /// batch/head dimensions. Each workgroup owns a query and at most 64
    /// output columns. Online normalized weighted averaging avoids a dense
    /// attention-score allocation; score work is repeated for value tiles.
    /// Explicit masks permit only requested keys; masked K/V values are never
    /// read. All-masked rows and empty key sequences yield +0; NaN scores
    /// contaminate the row, all allowed -Inf scores yield NaN, and +Inf scores
    /// share equal weight. F32 rounding is not a cross-device bitwise promise.
    pub fn scaled_dot_product_attention_buffers(
        &self,
        query: &GpuBuffer,
        key: &GpuBuffer,
        value: &GpuBuffer,
        shape: AttentionShape,
        options: AttentionOptions<'_>,
    ) -> Result<GpuBuffer> {
        self.check(query)?;
        self.check(key)?;
        self.check(value)?;
        let dimensions = AttentionDimensions::new(shape, query.len(), key.len(), value.len())?;
        let scale = options
            .scale
            .unwrap_or_else(|| (1.0 / (f64::from(dimensions.depth)).sqrt()) as f32);
        if !scale.is_finite() || scale < 0.0 || (scale != 0.0 && !scale.is_normal()) {
            return Err(Error::InvalidShape(
                "attention scale must be zero or positive normal F32".into(),
            ));
        }
        let mut flags = u32::from(options.causal);
        let mask_alloc = if let Some(mask) = options.mask {
            if !Arc::ptr_eq(&mask.buffer.allocation.ctx, &self.ctx) {
                return Err(Error::ForeignBuffer);
            }
            let expected = match mask.layout {
                AttentionMaskLayout::Shared => checked_count(dimensions.q_len, dimensions.k_len)?,
                AttentionMaskLayout::PerBatch => {
                    checked_count3(dimensions.batches, dimensions.q_len, dimensions.k_len)?
                }
            };
            if mask.buffer.len() != expected {
                return Err(Error::InvalidShape(format!(
                    "attention mask len {}, expected {expected}",
                    mask.buffer.len()
                )));
            }
            flags |= 2;
            if mask.layout == AttentionMaskLayout::PerBatch {
                flags |= 4;
            }
            &mask.buffer.allocation
        } else {
            // Binding 3 receives a valid read-only descriptor. In the unmasked
            // branch shader code does not access it, so no dummy mask allocation.
            &query.allocation
        };
        let groups = [
            dimensions.q_len,
            dimensions.batches,
            groups_for(dimensions.value_width, 64),
        ];
        if dimensions.output_count != 0 {
            Kernel::Attention.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let output = self.empty_or_output(dimensions.output_count)?;
        self.dispatch_allocations(
            Kernel::Attention,
            &[
                &query.allocation,
                &key.allocation,
                &value.allocation,
                mask_alloc,
            ],
            &output,
            &[
                dimensions.batches,
                dimensions.q_len,
                dimensions.k_len,
                dimensions.depth,
                dimensions.value_width,
                scale.to_bits(),
                flags,
                0,
            ],
            groups,
        )?;
        Ok(output)
    }

    /// Native mixed F32/F16/BF16 streaming grouped-query attention, returning
    /// a resident F32 buffer. Compact operands carry rank-two metadata:
    /// [Q groups * Q rows, depth], [KV groups * K rows, depth],
    /// [KV groups * K rows, value width]. Adjacent query groups share one KV
    /// group. The shader directly reads packed u32 words and widens only
    /// individual lanes; no full dequantization or score allocation.
    /// Uses the ordinary attention mask and scale semantics.
    #[allow(clippy::too_many_arguments)]
    pub fn compact_attention_buffers(
        &self,
        query: crate::GpuCompactOperand<'_>,
        key: crate::GpuCompactOperand<'_>,
        value: crate::GpuCompactOperand<'_>,
        shape: AttentionShape,
        kv_batches: usize,
        options: AttentionOptions<'_>,
    ) -> Result<GpuBuffer> {
        self.check_health()?;
        for operand in [query, key, value] {
            if !Arc::ptr_eq(&operand.allocation().ctx, &self.ctx) {
                return Err(Error::ForeignBuffer);
            }
        }
        if query.tag() == 0 && key.tag() == 0 && value.tag() == 0 {
            return Err(Error::Unsupported(
                "compact attention requires a compact operand".into(),
            ));
        }
        let q_batches = u32::try_from(shape.batches).map_err(|_| Error::Overflow)?;
        let kv_batches = u32::try_from(kv_batches).map_err(|_| Error::Overflow)?;
        let q_len = u32::try_from(shape.query_rows).map_err(|_| Error::Overflow)?;
        let k_len = u32::try_from(shape.key_rows).map_err(|_| Error::Overflow)?;
        let depth = u32::try_from(shape.head_width).map_err(|_| Error::Overflow)?;
        let width = u32::try_from(shape.value_width).map_err(|_| Error::Overflow)?;
        if depth == 0 || q_batches == 0 || kv_batches == 0 || !q_batches.is_multiple_of(kv_batches)
        {
            return Err(Error::InvalidShape(
                "compact GQA requires positive head width and integral positive Q/KV group ratio"
                    .into(),
            ));
        }
        let qr = checked_count(q_batches, q_len)?;
        let kr = checked_count(kv_batches, k_len)?;
        query.check_shape(
            &[qr, shape.head_width],
            checked_count3(q_batches, q_len, depth)?,
        )?;
        key.check_shape(
            &[kr, shape.head_width],
            checked_count3(kv_batches, k_len, depth)?,
        )?;
        value.check_shape(
            &[kr, shape.value_width],
            checked_count3(kv_batches, k_len, width)?,
        )?;
        let count = checked_count3(q_batches, q_len, width)?;
        let scale = options
            .scale
            .unwrap_or_else(|| (1.0 / f64::from(depth).sqrt()) as f32);
        if !scale.is_finite() || scale < 0.0 || (scale != 0.0 && !scale.is_normal()) {
            return Err(Error::InvalidShape(
                "attention scale must be zero or positive normal F32".into(),
            ));
        }
        let mut flags = u32::from(options.causal)
            | (query.tag() << 8)
            | (key.tag() << 10)
            | (value.tag() << 12);
        let mask_alloc = if let Some(mask) = options.mask {
            if !Arc::ptr_eq(&mask.buffer.allocation.ctx, &self.ctx) {
                return Err(Error::ForeignBuffer);
            }
            let expected = match mask.layout {
                AttentionMaskLayout::Shared => checked_count(q_len, k_len)?,
                AttentionMaskLayout::PerBatch => checked_count3(q_batches, q_len, k_len)?,
            };
            if mask.buffer.len() != expected {
                return Err(Error::InvalidShape(
                    "compact attention mask length mismatch".into(),
                ));
            }
            flags |= 2 | if mask.layout == AttentionMaskLayout::PerBatch {
                4
            } else {
                0
            };
            &*mask.buffer.allocation
        } else {
            query.allocation()
        };
        let groups = [q_len, q_batches, groups_for(width, 64)];
        if count != 0 {
            Kernel::CompactAttention.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let output = self.empty_or_output(count)?;
        self.dispatch_allocations(
            Kernel::CompactAttention,
            &[
                query.allocation(),
                key.allocation(),
                value.allocation(),
                mask_alloc,
            ],
            &output,
            &[
                q_batches,
                q_len,
                k_len,
                depth,
                width,
                scale.to_bits(),
                flags,
                q_batches / kv_batches,
            ],
            groups,
        )?;
        Ok(output)
    }

    /// Native finite-input grouped-query attention derivative. Inputs may be
    /// F32 or packed F16/BF16; grad_out and each returned gradient are F32.
    /// One row-statistics pass computes max, mass and E_p[dP], then three
    /// scalar-owner passes recompute probabilities without a Q×K matrix.
    /// Shared KV gradients reduce adjacent query groups in fixed order.
    /// Explicit resident validation scans read only scalar error flags;
    /// no tensor is read back or numerically evaluated on the host.
    /// This bounded reference path is not a performance-optimized backward.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_backward_buffers(
        &self,
        query: crate::GpuCompactOperand<'_>,
        key: crate::GpuCompactOperand<'_>,
        value: crate::GpuCompactOperand<'_>,
        grad_out: &GpuBuffer,
        shape: AttentionShape,
        kv_batches: usize,
        options: AttentionOptions<'_>,
        limits: AttentionBackwardLimits,
    ) -> Result<AttentionBackwardResult> {
        self.check_health()?;
        self.check(grad_out)?;
        for operand in [query, key, value] {
            if !Arc::ptr_eq(&operand.allocation().ctx, &self.ctx) {
                return Err(Error::ForeignBuffer);
            }
        }
        let qb = u32::try_from(shape.batches).map_err(|_| Error::Overflow)?;
        let kb = u32::try_from(kv_batches).map_err(|_| Error::Overflow)?;
        let qn = u32::try_from(shape.query_rows).map_err(|_| Error::Overflow)?;
        let kn = u32::try_from(shape.key_rows).map_err(|_| Error::Overflow)?;
        let d = u32::try_from(shape.head_width).map_err(|_| Error::Overflow)?;
        let w = u32::try_from(shape.value_width).map_err(|_| Error::Overflow)?;
        if qb == 0 || kb == 0 || !qb.is_multiple_of(kb) || d == 0 || w == 0 {
            return Err(Error::InvalidShape(
                "backward requires positive depths and integral positive Q/KV group ratio".into(),
            ));
        }
        let qr = checked_count(qb, qn)?;
        let kr = checked_count(kb, kn)?;
        let qc = checked_count3(qb, qn, d)?;
        let kc = checked_count3(kb, kn, d)?;
        let vc = checked_count3(kb, kn, w)?;
        let gc = checked_count3(qb, qn, w)?;
        query.check_shape(&[qr, shape.head_width], qc)?;
        key.check_shape(&[kr, shape.head_width], kc)?;
        value.check_shape(&[kr, shape.value_width], vc)?;
        if grad_out.len() != gc {
            return Err(Error::InvalidShape(
                "attention grad_out length mismatch".into(),
            ));
        }
        let scale = options
            .scale
            .unwrap_or_else(|| (1.0 / f64::from(d).sqrt()) as f32);
        if !scale.is_finite() || scale < 0.0 || (scale != 0.0 && !scale.is_normal()) {
            return Err(Error::InvalidShape(
                "attention scale must be zero or positive normal F32".into(),
            ));
        }
        let mut flags = u32::from(options.causal)
            | (query.tag() << 8)
            | (key.tag() << 10)
            | (value.tag() << 12);
        let mask_alloc = if let Some(mask) = options.mask {
            if !Arc::ptr_eq(&mask.buffer.allocation.ctx, &self.ctx) {
                return Err(Error::ForeignBuffer);
            }
            let expected = match mask.layout {
                AttentionMaskLayout::Shared => checked_count(qn, kn)?,
                AttentionMaskLayout::PerBatch => checked_count3(qb, qn, kn)?,
            };
            if mask.buffer.len() != expected {
                return Err(Error::InvalidShape("backward mask length mismatch".into()));
            }
            flags |= 2 | if mask.layout == AttentionMaskLayout::PerBatch {
                4
            } else {
                0
            };
            &*mask.buffer.allocation
        } else {
            query.allocation()
        };
        let scratch = checked_count3(qb, qn, 3)?;
        let scratch_bytes =
            memory::f32_buffer_bytes(scratch, self.info().max_storage_buffer_range)?;
        let scratch_bytes = if scratch == 0 { 0 } else { scratch_bytes };
        if scratch_bytes > limits.max_scratch_bytes {
            return Err(Error::Limit {
                name: "attention backward scratch bytes",
                requested: scratch_bytes,
                maximum: limits.max_scratch_bytes,
            });
        }
        // Each score/dP dot is recomputed independently by scalar owners.
        // Charge upper bound even if the mask removes all pairs.
        let dd = u64::from(d);
        let ww = u64::from(w);
        let cost = (dd + ww + 16)
            .checked_mul(1 + 2 * dd + ww)
            .ok_or(Error::Overflow)?;
        let pairs = u64::from(qb)
            .checked_mul(u64::from(qn))
            .and_then(|n| n.checked_mul(u64::from(kn)))
            .ok_or(Error::Overflow)?;
        let work_terms = pairs
            .checked_mul(cost)
            .and_then(|n| n.checked_add((qc as u64 + kc as u64 + vc as u64 + gc as u64) * 4))
            .ok_or(Error::Overflow)?;
        if work_terms > limits.max_work_terms {
            return Err(Error::Limit {
                name: "attention backward work terms",
                requested: work_terms,
                maximum: limits.max_work_terms,
            });
        }
        for (count, kernel) in [
            (qr, Kernel::AttentionBackwardStats),
            (qc, Kernel::AttentionBackwardGrad),
            (kc, Kernel::AttentionBackwardGrad),
            (vc, Kernel::AttentionBackwardGrad),
        ] {
            if count != 0 {
                kernel.check_descriptor_limits(&self.ctx)?;
                check_dispatch(
                    [
                        groups_for(u32::try_from(count).map_err(|_| Error::Overflow)?, 64),
                        1,
                        1,
                    ],
                    self.info().max_compute_work_group_count,
                )?;
            }
        }
        for count in [qc, kc, vc] {
            memory::f32_buffer_bytes(count, self.info().max_storage_buffer_range)?;
        }
        // Compact upload/packing validates its finite domain. Raw dense
        // operands must pass a native validation scan before derivative work.
        for operand in [query, key, value] {
            if let crate::GpuCompactOperand::F32(input) = operand {
                self.require_finite(input, "attention backward input")?;
            }
        }
        self.require_finite(grad_out, "attention backward upstream gradient")?;
        let stats = self.empty_or_output(scratch)?;
        let params = [qb, qn, kn, d, w, scale.to_bits(), flags, qb / kb];
        let inputs = [
            query.allocation(),
            key.allocation(),
            value.allocation(),
            &*grad_out.allocation,
            mask_alloc,
        ];
        if qr != 0 {
            self.dispatch_allocations(
                Kernel::AttentionBackwardStats,
                &inputs,
                &stats,
                &params,
                [groups_for(qr as u32, 64), 1, 1],
            )?;
            self.require_finite(&stats, "attention backward row statistics")?;
        }
        let dq = self.empty_or_output(qc)?;
        let dk = self.empty_or_output(kc)?;
        let dv = self.empty_or_output(vc)?;
        let inputs = [
            inputs[0],
            inputs[1],
            inputs[2],
            inputs[3],
            inputs[4],
            &*stats.allocation,
        ];
        for (mode, output) in [(0, &dq), (1, &dk), (2, &dv)] {
            if output.is_empty() {
                continue;
            }
            let mut p = params.to_vec();
            p.push(mode);
            self.dispatch_allocations(
                Kernel::AttentionBackwardGrad,
                &inputs,
                output,
                &p,
                [groups_for(output.len() as u32, 64), 1, 1],
            )?;
            self.require_finite(output, "attention backward gradient result")?;
        }
        Ok(AttentionBackwardResult {
            dq,
            dk,
            dv,
            scratch_bytes,
            work_terms,
        })
    }

    /// Partition key rows into disjoint native summaries and merge on-device.
    /// No score matrix or host tensor readback. This opt-in route changes
    /// floating-point association, retaining the existing strict mask and
    /// NaN/Inf rules. Max scratch is checked before allocation.
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_dot_product_attention_partitioned(
        &self,
        query: &GpuBuffer,
        key: &GpuBuffer,
        value: &GpuBuffer,
        shape: AttentionShape,
        options: AttentionOptions<'_>,
        partitions: u32,
        max_scratch_bytes: u64,
    ) -> Result<PartitionedAttentionResult> {
        if shape.batches == 0 {
            self.check(query)?;
            self.check(key)?;
            self.check(value)?;
            let dimensions = AttentionDimensions::new(shape, query.len(), key.len(), value.len())?;
            if partitions == 0 || partitions > dimensions.k_len.max(1) {
                return Err(Error::InvalidShape(
                    "invalid attention partition count".into(),
                ));
            }
            if let Some(scale) = options.scale {
                if !scale.is_finite() || scale < 0. || (scale != 0. && !scale.is_normal()) {
                    return Err(Error::InvalidShape("invalid attention scale".into()));
                }
            }
            if let Some(mask) = options.mask {
                if !Arc::ptr_eq(&mask.buffer.allocation.ctx, &self.ctx) {
                    return Err(Error::ForeignBuffer);
                }
                let count = match mask.layout {
                    AttentionMaskLayout::Shared => {
                        checked_count(dimensions.q_len, dimensions.k_len)?
                    }
                    AttentionMaskLayout::PerBatch => 0,
                };
                if mask.buffer.len() != count {
                    return Err(Error::InvalidShape("attention mask length mismatch".into()));
                }
            }
            return Ok(PartitionedAttentionResult {
                output: self.empty_or_output(0)?,
                partitions,
                scratch_bytes: 0,
            });
        }
        self.scaled_dot_product_attention_gqa_partitioned(
            query,
            key,
            value,
            shape,
            shape.batches,
            options,
            partitions,
            max_scratch_bytes,
        )
    }

    /// Native dense grouped-query attention with explicitly flattened batch x
    /// head counts. Adjacent Q heads share each KV head; mask PerBatch means
    /// per flattened Q head. K/V are never replicated to match Q head count.
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_dot_product_attention_gqa_partitioned(
        &self,
        query: &GpuBuffer,
        key: &GpuBuffer,
        value: &GpuBuffer,
        shape: AttentionShape,
        kv_batches: usize,
        options: AttentionOptions<'_>,
        partitions: u32,
        max_scratch_bytes: u64,
    ) -> Result<PartitionedAttentionResult> {
        self.gqa_partitioned_impl(
            query,
            key,
            value,
            shape,
            kv_batches,
            options,
            partitions,
            max_scratch_bytes,
            false,
        )
    }
    /// Two query rows per native workgroup. The 64x2 tile uses independent
    /// shared reductions and uniform barriers even for divergent masks.
    #[allow(clippy::too_many_arguments)]
    pub fn scaled_dot_product_attention_gqa_partitioned_tiled(
        &self,
        query: &GpuBuffer,
        key: &GpuBuffer,
        value: &GpuBuffer,
        shape: AttentionShape,
        kv_batches: usize,
        options: AttentionOptions<'_>,
        partitions: u32,
        max_scratch_bytes: u64,
    ) -> Result<PartitionedAttentionResult> {
        self.gqa_partitioned_impl(
            query,
            key,
            value,
            shape,
            kv_batches,
            options,
            partitions,
            max_scratch_bytes,
            true,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn gqa_partitioned_impl(
        &self,
        query: &GpuBuffer,
        key: &GpuBuffer,
        value: &GpuBuffer,
        shape: AttentionShape,
        kv_batches: usize,
        options: AttentionOptions<'_>,
        partitions: u32,
        max_scratch_bytes: u64,
        tiled: bool,
    ) -> Result<PartitionedAttentionResult> {
        self.check(query)?;
        self.check(key)?;
        self.check(value)?;
        let q_batches = u32::try_from(shape.batches).map_err(|_| Error::Overflow)?;
        let kv_batches = u32::try_from(kv_batches).map_err(|_| Error::Overflow)?;
        if kv_batches == 0 || q_batches == 0 || !q_batches.is_multiple_of(kv_batches) {
            return Err(Error::InvalidShape(
                "GQA query groups must be a positive multiple of KV groups".into(),
            ));
        }
        let ratio = q_batches / kv_batches;
        let q_rows = u32::try_from(shape.query_rows).map_err(|_| Error::Overflow)?;
        let k_rows = u32::try_from(shape.key_rows).map_err(|_| Error::Overflow)?;
        let depth = u32::try_from(shape.head_width).map_err(|_| Error::Overflow)?;
        let width = u32::try_from(shape.value_width).map_err(|_| Error::Overflow)?;
        if depth == 0
            || query.len() != checked_count3(q_batches, q_rows, depth)?
            || key.len() != checked_count3(kv_batches, k_rows, depth)?
            || value.len() != checked_count3(kv_batches, k_rows, width)?
        {
            return Err(Error::InvalidShape("GQA Q/K/V shape mismatch".into()));
        }
        let dimensions = AttentionDimensions {
            batches: q_batches,
            q_len: q_rows,
            k_len: k_rows,
            depth,
            value_width: width,
            output_count: checked_count3(q_batches, q_rows, width)?,
        };
        let scale = options
            .scale
            .unwrap_or_else(|| (1.0 / (f64::from(dimensions.depth)).sqrt()) as f32);
        if !scale.is_finite() || scale < 0.0 || (scale != 0.0 && !scale.is_normal()) {
            return Err(Error::InvalidShape(
                "attention scale must be zero or positive normal F32".into(),
            ));
        }
        let mut flags = u32::from(options.causal);
        let mask_alloc = if let Some(mask) = options.mask {
            if !Arc::ptr_eq(&mask.buffer.allocation.ctx, &self.ctx) {
                return Err(Error::ForeignBuffer);
            }
            let expected = match mask.layout {
                AttentionMaskLayout::Shared => checked_count(dimensions.q_len, dimensions.k_len)?,
                AttentionMaskLayout::PerBatch => {
                    checked_count3(dimensions.batches, dimensions.q_len, dimensions.k_len)?
                }
            };
            if mask.buffer.len() != expected {
                return Err(Error::InvalidShape(format!(
                    "attention mask len {}, expected {expected}",
                    mask.buffer.len()
                )));
            }
            flags |= 2;
            if mask.layout == AttentionMaskLayout::PerBatch {
                flags |= 4;
            }
            &mask.buffer.allocation
        } else {
            // Binding 3 receives a valid read-only descriptor. In the unmasked
            // branch shader code does not access it, so no dummy mask allocation.
            &query.allocation
        };

        if partitions == 0 || partitions > dimensions.k_len.max(1) {
            return Err(Error::InvalidShape(
                "attention partitions must be within 1..=max(1,K)".into(),
            ));
        }
        let rows = dimensions
            .batches
            .checked_mul(dimensions.q_len)
            .ok_or(Error::Overflow)?;
        let stride = dimensions
            .value_width
            .checked_add(5)
            .ok_or(Error::Overflow)?;
        let scratch_elements = usize::try_from(
            rows.checked_mul(stride)
                .and_then(|v| v.checked_mul(partitions))
                .ok_or(Error::Overflow)?,
        )
        .map_err(|_| Error::Overflow)?;
        let scratch_bytes = if dimensions.output_count == 0 {
            0
        } else {
            memory::f32_buffer_bytes(scratch_elements, self.info().max_storage_buffer_range)?
        };
        if scratch_bytes > max_scratch_bytes {
            return Err(Error::Limit {
                name: "attention partition scratch bytes",
                requested: scratch_bytes,
                maximum: max_scratch_bytes,
            });
        }
        let kernel = if tiled {
            Kernel::AttentionPartitionTiled
        } else {
            Kernel::AttentionPartition
        };
        if tiled
            && dimensions.output_count != 0
            && (self.info().max_compute_work_group_invocations < 128
                || self.info().max_compute_work_group_size[1] < 2
                || self.info().max_compute_shared_memory_size < 1024)
        {
            return Err(Error::Unsupported(
                "two-query attention tile requires 128 invocations and 1024 bytes shared memory"
                    .into(),
            ));
        }
        let pg = [
            if tiled {
                groups_for(dimensions.q_len, 2)
            } else {
                dimensions.q_len
            },
            dimensions.batches,
            groups_for(dimensions.value_width, 64)
                .checked_mul(partitions)
                .ok_or(Error::Overflow)?,
        ];
        let count = u32::try_from(dimensions.output_count).map_err(|_| Error::Overflow)?;
        let mg = [groups_for(count, 64), 1, 1];
        if count != 0 {
            kernel.check_descriptor_limits(&self.ctx)?;
            Kernel::AttentionPartitionMerge.check_descriptor_limits(&self.ctx)?;
            check_dispatch(pg, self.info().max_compute_work_group_count)?;
            check_dispatch(mg, self.info().max_compute_work_group_count)?;
        }
        let output = self.empty_or_output(dimensions.output_count)?;
        if count != 0 {
            let scratch = self.empty_or_output(scratch_elements)?;
            self.dispatch_allocations(
                kernel,
                &[
                    &query.allocation,
                    &key.allocation,
                    &value.allocation,
                    mask_alloc,
                ],
                &scratch,
                &[
                    dimensions.batches,
                    dimensions.q_len,
                    dimensions.k_len,
                    dimensions.depth,
                    dimensions.value_width,
                    scale.to_bits(),
                    flags,
                    partitions,
                    ratio,
                ],
                pg,
            )?;
            self.dispatch(
                Kernel::AttentionPartitionMerge,
                &scratch,
                &scratch,
                &output,
                [rows, dimensions.value_width, partitions, count],
                mg,
            )?;
        }
        Ok(PartitionedAttentionResult {
            output,
            partitions,
            scratch_bytes,
        })
    }

    /// Broadcast a rank-1 bias of length cols across the row-major matrix, then
    /// ReLU. Produces one output allocation and never materializes broadcast bias.
    pub fn add_bias_relu_buffers(
        &self,
        input: &GpuBuffer,
        bias: &GpuBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.bias_transform(input, bias, rows, cols, true)
    }
    /// Add a rank-one row bias without activation or host materialization.
    pub fn add_bias_buffers(
        &self,
        input: &GpuBuffer,
        bias: &GpuBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.bias_transform(input, bias, rows, cols, false)
    }
    fn bias_transform(
        &self,
        input: &GpuBuffer,
        bias: &GpuBuffer,
        rows: usize,
        cols: usize,
        relu: bool,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        self.check(bias)?;
        let rows_u = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let cols_u = u32::try_from(cols).map_err(|_| Error::Overflow)?;
        let count = checked_count(rows_u, cols_u)?;
        if input.len() != count || bias.len() != cols {
            return Err(Error::InvalidShape(format!(
                "matrix len {} (expected {count}), bias len {} (expected {cols})",
                input.len(),
                bias.len()
            )));
        }
        let groups = [groups_for(count as u32, 64), 1, 1];
        if count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(count)?;
        self.dispatch(
            Kernel::BiasRelu,
            input,
            bias,
            &out,
            [count as u32, cols_u, u32::from(relu), 0],
            groups,
        )?;
        Ok(out)
    }

    /// Reduce each row of a contiguous F32 matrix to one result. Sum and mean
    /// use scaled compensated accumulation and a fixed workgroup reduction.
    /// NaNs contaminate the lane; mixed infinities in sum/mean give NaN.
    /// Empty sums are +0, empty means NaN, empty log-sum-exp is -Inf; max/min
    /// lanes are invalid. No strided or non-last-axis layout is accepted by
    /// this raw-buffer API; the caller must materialize or reject it explicitly.
    pub fn reduce_rows_buffer(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
        op: RowReduction,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        let shape = RowShape::new(input.len(), rows, cols)?;
        if shape.rows != 0 && shape.cols == 0 && matches!(op, RowReduction::Max | RowReduction::Min)
        {
            return Err(Error::InvalidShape(
                "max/min of an empty row is undefined".into(),
            ));
        }
        let groups = [shape.rows, 1, 1];
        if shape.rows != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(rows)?;
        self.dispatch(
            Kernel::ReduceRows,
            input,
            input,
            &out,
            [shape.rows, shape.cols, op as u32, 0],
            groups,
        )?;
        Ok(out)
    }

    /// Stable last-axis log(sum(exp(x))), including empty rows -> -Inf.
    pub fn logsumexp_rows_buffer(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.reduce_rows_buffer(input, rows, cols, RowReduction::LogSumExp)
    }

    /// Layer normalization with optional resident per-column scale and bias.
    /// Flatten equal trailing normalized axes to cols at the caller; both
    /// affine tensors, when present, must have exactly cols elements.
    pub fn layer_norm_rows_affine_buffer(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
        epsilon: f32,
        scale: Option<&GpuBuffer>,
        bias: Option<&GpuBuffer>,
    ) -> Result<GpuBuffer> {
        self.normalize_rows_affine(input, rows, cols, epsilon, false, scale, bias)
    }

    /// RMS normalization with optional resident per-column scale (no bias).
    pub fn rms_norm_rows_affine_buffer(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
        epsilon: f32,
        scale: Option<&GpuBuffer>,
    ) -> Result<GpuBuffer> {
        self.normalize_rows_affine(input, rows, cols, epsilon, true, scale, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn normalize_rows_affine(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
        epsilon: f32,
        rms: bool,
        scale: Option<&GpuBuffer>,
        bias: Option<&GpuBuffer>,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        if epsilon <= 0.0 || !epsilon.is_normal() {
            return Err(Error::InvalidShape(
                "norm epsilon must be positive normal F32".into(),
            ));
        }
        let shape = RowShape::new(input.len(), rows, cols)?;
        if shape.rows != 0 && shape.cols == 0 {
            return Err(Error::InvalidShape("cannot normalize an empty row".into()));
        }
        for (field, buffer) in [("scale", scale), ("bias", bias)] {
            if let Some(b) = buffer {
                self.check(b)?;
                if b.len() != cols {
                    return Err(Error::InvalidShape(format!(
                        "norm {field} len {}, expected {cols}",
                        b.len()
                    )));
                }
            }
        }
        let groups = [shape.rows, 1, 1];
        if shape.count != 0 {
            Kernel::NormRowsAffine.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let output = self.empty_or_output(shape.count)?;
        let flags = u32::from(scale.is_some()) | (u32::from(bias.is_some()) << 1);
        self.dispatch_allocations(
            Kernel::NormRowsAffine,
            &[
                &input.allocation,
                &scale.unwrap_or(input).allocation,
                &bias.unwrap_or(input).allocation,
            ],
            &output,
            &[
                shape.rows,
                shape.cols,
                u32::from(rms),
                epsilon.to_bits(),
                flags,
                0,
                0,
                0,
            ],
            groups,
        )?;
        Ok(output)
    }

    /// Stable last-dimension softmax. All-negative-infinity and NaN lanes yield
    /// canonical NaN; positive infinities share the total probability equally.
    pub fn softmax_rows_buffer(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.normalize_probabilities(input, rows, cols, false)
    }

    /// Stable last-dimension log-softmax, computed in log space to avoid turning
    /// a finite log-probability into -Inf through exp underflow.
    pub fn log_softmax_rows_buffer(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
    ) -> Result<GpuBuffer> {
        self.normalize_probabilities(input, rows, cols, true)
    }

    fn normalize_probabilities(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
        logarithmic: bool,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        let shape = RowShape::new(input.len(), rows, cols)?;
        let groups = [shape.rows, 1, 1];
        if shape.count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(shape.count)?;
        self.dispatch(
            Kernel::SoftmaxRows,
            input,
            input,
            &out,
            [shape.rows, shape.cols, u32::from(logarithmic), 0],
            groups,
        )?;
        Ok(out)
    }

    /// Unweighted layer normalization over the last dimension; population
    /// variance and epsilon inside the square root. Affine parameters are not
    /// part of this operation. Input must be contiguous F32. Any nonfinite
    /// input value contaminates the row. Epsilon must be positive normal F32.
    pub fn layer_norm_rows_buffer(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
        epsilon: f32,
    ) -> Result<GpuBuffer> {
        self.normalize_rows(input, rows, cols, epsilon, false)
    }

    /// Unweighted RMS normalization over the last dimension (no centering),
    /// with epsilon inside the square root. Same layout and exceptional-value
    /// restrictions as layer_norm_rows_buffer.
    pub fn rms_norm_rows_buffer(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
        epsilon: f32,
    ) -> Result<GpuBuffer> {
        self.normalize_rows(input, rows, cols, epsilon, true)
    }

    fn normalize_rows(
        &self,
        input: &GpuBuffer,
        rows: usize,
        cols: usize,
        epsilon: f32,
        rms: bool,
    ) -> Result<GpuBuffer> {
        self.check(input)?;
        if epsilon <= 0.0 || !epsilon.is_normal() {
            return Err(Error::InvalidShape(
                "norm epsilon must be positive normal F32".into(),
            ));
        }
        let shape = RowShape::new(input.len(), rows, cols)?;
        if shape.rows != 0 && shape.cols == 0 {
            return Err(Error::InvalidShape("cannot normalize an empty row".into()));
        }
        let groups = [shape.rows, 1, 1];
        if shape.count != 0 {
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let out = self.empty_or_output(shape.count)?;
        self.dispatch(
            Kernel::NormRows,
            input,
            input,
            &out,
            [shape.rows, shape.cols, u32::from(rms), epsilon.to_bits()],
            groups,
        )?;
        Ok(out)
    }

    /// Convenience function for standalone contiguous host slices.
    pub fn matmul(
        &self,
        a: &[f32],
        b: &[f32],
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Vec<f32>> {
        let shape = MatmulShape::new(a.len(), b.len(), rows, inner, cols)?;
        memory::f32_buffer_bytes(shape.output_count, self.info().max_storage_buffer_range)?;
        let a_buffer = self.upload(a)?;
        let b_buffer = self.upload(b)?;
        let result = self.matmul_buffers(&a_buffer, &b_buffer, rows, inner, cols)?;
        self.download(&result)
    }
    pub fn binary(&self, op: BinaryOp, a: &[f32], b: &[f32]) -> Result<Vec<f32>> {
        if a.len() != b.len() {
            return Err(Error::InvalidShape("elementwise lengths differ".into()));
        }
        let a = self.upload(a)?;
        let b = self.upload(b)?;
        let output = self.binary_buffers(op, &a, &b)?;
        self.download(&output)
    }
    pub fn unary(&self, op: UnaryOp, a: &[f32]) -> Result<Vec<f32>> {
        let input = self.upload(a)?;
        let output = self.unary_buffer(op, &input)?;
        self.download(&output)
    }
}

fn shared_pressure(error: &Error) -> bool {
    matches!(
        error,
        Error::Limit {
            name: "total memory budget" | "memory allocation count",
            ..
        } | Error::Vulkan {
            code: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            ..
        }
    )
}

fn clamp_bounds(lo: f64, hi: f64) -> Result<(u32, u32)> {
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(Error::InvalidShape("invalid clamp bounds".into()));
    }
    Ok(((lo as f32).to_bits(), (hi as f32).to_bits()))
}
fn compact_format_tag(format: aixr_precision::FloatFormat) -> u32 {
    match format {
        aixr_precision::FloatFormat::F16 => 1,
        aixr_precision::FloatFormat::Bf16 => 2,
    }
}
fn checked_count(a: u32, b: u32) -> Result<usize> {
    let count = a.checked_mul(b).ok_or(Error::Overflow)?;
    usize::try_from(count).map_err(|_| Error::Overflow)
}
fn checked_count3(a: u32, b: u32, c: u32) -> Result<usize> {
    // Check the matrix extent even for a zero batch. This makes the stride
    // and matrix sizes explicit and prevents overflow in device indexing.
    let matrix = b.checked_mul(c).ok_or(Error::Overflow)?;
    checked_count(a, matrix)
}

struct BatchedMatmulShape {
    batches: u32,
    rows: u32,
    inner: u32,
    cols: u32,
    output_count: usize,
}
impl BatchedMatmulShape {
    fn new(
        a_len: usize,
        b_len: usize,
        batches: usize,
        rows: usize,
        inner: usize,
        cols: usize,
    ) -> Result<Self> {
        let batches = u32::try_from(batches).map_err(|_| Error::Overflow)?;
        let rows = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let inner = u32::try_from(inner).map_err(|_| Error::Overflow)?;
        let cols = u32::try_from(cols).map_err(|_| Error::Overflow)?;
        let expected_a = checked_count3(batches, rows, inner)?;
        let expected_b = checked_count3(batches, inner, cols)?;
        if a_len != expected_a || b_len != expected_b {
            return Err(Error::InvalidShape(format!("batched matmul A={a_len} (expected {expected_a}), B={b_len} (expected {expected_b})")));
        }
        let output_count = checked_count3(batches, rows, cols)?;
        Ok(Self {
            batches,
            rows,
            inner,
            cols,
            output_count,
        })
    }
}
struct AttentionDimensions {
    batches: u32,
    q_len: u32,
    k_len: u32,
    depth: u32,
    value_width: u32,
    output_count: usize,
}
impl AttentionDimensions {
    fn new(shape: AttentionShape, q_len: usize, k_len: usize, v_len: usize) -> Result<Self> {
        let batches = u32::try_from(shape.batches).map_err(|_| Error::Overflow)?;
        let query_rows = u32::try_from(shape.query_rows).map_err(|_| Error::Overflow)?;
        let key_rows = u32::try_from(shape.key_rows).map_err(|_| Error::Overflow)?;
        let depth = u32::try_from(shape.head_width).map_err(|_| Error::Overflow)?;
        let value_width = u32::try_from(shape.value_width).map_err(|_| Error::Overflow)?;
        if depth == 0 {
            return Err(Error::InvalidShape(
                "attention head_width must be positive".into(),
            ));
        }
        let expected_q = checked_count3(batches, query_rows, depth)?;
        let expected_k = checked_count3(batches, key_rows, depth)?;
        let expected_v = checked_count3(batches, key_rows, value_width)?;
        if q_len != expected_q || k_len != expected_k || v_len != expected_v {
            return Err(Error::InvalidShape(format!("attention Q={q_len} (expected {expected_q}), K={k_len} (expected {expected_k}), V={v_len} (expected {expected_v})")));
        }
        let output_count = checked_count3(batches, query_rows, value_width)?;
        Ok(Self {
            batches,
            q_len: query_rows,
            k_len: key_rows,
            depth,
            value_width,
            output_count,
        })
    }
}
struct RowShape {
    rows: u32,
    cols: u32,
    count: usize,
}
impl RowShape {
    fn new(input_len: usize, rows: usize, cols: usize) -> Result<Self> {
        let rows = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let cols = u32::try_from(cols).map_err(|_| Error::Overflow)?;
        let count = checked_count(rows, cols)?;
        if input_len != count {
            return Err(Error::InvalidShape(format!(
                "row matrix len {input_len}, expected {count}"
            )));
        }
        Ok(Self { rows, cols, count })
    }
}
struct MatmulShape {
    rows: u32,
    inner: u32,
    cols: u32,
    output_count: usize,
}
impl MatmulShape {
    fn new(a_len: usize, b_len: usize, rows: usize, inner: usize, cols: usize) -> Result<Self> {
        let rows = u32::try_from(rows).map_err(|_| Error::Overflow)?;
        let inner = u32::try_from(inner).map_err(|_| Error::Overflow)?;
        let cols = u32::try_from(cols).map_err(|_| Error::Overflow)?;
        let a_expected = checked_count(rows, inner)?;
        let b_expected = checked_count(inner, cols)?;
        let output_count = checked_count(rows, cols)?;
        if a_len != a_expected || b_len != b_expected {
            return Err(Error::InvalidShape(format!(
                "matmul actual A={a_len}, B={b_len}; expected A={a_expected}, B={b_expected}"
            )));
        }
        Ok(Self {
            rows,
            inner,
            cols,
            output_count,
        })
    }
}
fn groups_for(n: u32, local: u32) -> u32 {
    n.div_ceil(local)
}
fn check_dispatch(groups: [u32; 3], maximum: [u32; 3]) -> Result<()> {
    for axis in 0..3 {
        if groups[axis] == 0 {
            return Err(Error::InvalidShape(
                "zero group count for nonempty operation".into(),
            ));
        }
        if groups[axis] > maximum[axis] {
            return Err(Error::Limit {
                name: "maxComputeWorkGroupCount",
                requested: u64::from(groups[axis]),
                maximum: u64::from(maximum[axis]),
            });
        }
    }
    Ok(())
}

/// A full-buffer memory dependency with no queue-family transfer, since all
/// commands use a single queue family and exclusive resources.
unsafe fn barrier(
    ctx: &Context,
    command: vk::CommandBuffer,
    buffer: vk::Buffer,
    source_stage: vk::PipelineStageFlags,
    source_access: vk::AccessFlags,
    target_stage: vk::PipelineStageFlags,
    target_access: vk::AccessFlags,
) {
    let barriers = [vk::BufferMemoryBarrier::default()
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE)
        .src_access_mask(source_access)
        .dst_access_mask(target_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
    ctx.device.cmd_pipeline_barrier(
        command,
        source_stage,
        target_stage,
        vk::DependencyFlags::empty(),
        &[],
        &barriers,
        &[],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ceil_groups_no_wrap() {
        assert_eq!(groups_for(0, 64), 0);
        assert_eq!(groups_for(64, 64), 1);
        assert_eq!(groups_for(65, 64), 2);
        assert_eq!(groups_for(u32::MAX, 64), 67_108_864);
        assert!(check_dispatch([1, 2, 3], [1, 2, 3]).is_ok());
        assert!(matches!(
            check_dispatch([1, 2, 4], [1, 2, 3]),
            Err(Error::Limit { .. })
        ));
        assert!(check_dispatch([1, 0, 1], [1, 2, 3]).is_err());
    }
    #[test]
    fn shape_checked_before_allocation() {
        assert_eq!(MatmulShape::new(6, 6, 2, 3, 2).unwrap().output_count, 4);
        assert_eq!(MatmulShape::new(0, 0, 2, 0, 3).unwrap().output_count, 6);
        assert!(matches!(
            MatmulShape::new(6, 5, 2, 3, 2),
            Err(Error::InvalidShape(_))
        ));
        assert!(matches!(
            MatmulShape::new(0, 0, u32::MAX as usize, 2, 0),
            Err(Error::Overflow)
        ));
    }

    #[test]
    fn batched_and_attention_extent_validation() {
        let mm = BatchedMatmulShape::new(12, 12, 2, 2, 3, 2).unwrap();
        assert_eq!(mm.output_count, 8);
        assert!(matches!(
            BatchedMatmulShape::new(6, 12, 2, 2, 3, 2),
            Err(Error::InvalidShape(_))
        ));
        assert!(matches!(
            checked_count3(0, u32::MAX, 2),
            Err(Error::Overflow)
        ));
        assert!(matches!(
            checked_count3(u32::MAX, 2, 2),
            Err(Error::Overflow)
        ));
        let shape = AttentionShape {
            batches: 2,
            query_rows: 3,
            key_rows: 5,
            head_width: 7,
            value_width: 11,
        };
        let dims = AttentionDimensions::new(shape, 42, 70, 110).unwrap();
        assert_eq!(dims.output_count, 66);
        assert!(matches!(
            AttentionDimensions::new(shape, 42, 69, 110),
            Err(Error::InvalidShape(_))
        ));
        let no_head = AttentionShape {
            head_width: 0,
            batches: 0,
            ..shape
        };
        assert!(matches!(
            AttentionDimensions::new(no_head, 0, 0, 0),
            Err(Error::InvalidShape(_))
        ));
        assert_eq!(
            AttentionDimensions::new(
                AttentionShape {
                    key_rows: 0,
                    ..shape
                },
                42,
                0,
                0
            )
            .unwrap()
            .output_count,
            66
        );
    }
}

#[cfg(test)]
mod staging_pool_lifetime_tests {
    use super::*;
    #[test]
    #[ignore = "requires real Vulkan ICD"]
    fn unfinished_and_pre_purge_lease_never_recycle() {
        let gpu = VulkanBackend::open_with_staging_pool(
            AdapterSelector::Index(0),
            AdapterPolicy::AnyVulkan,
            crate::MemoryBudget::UNLIMITED,
            crate::StagingPoolConfig {
                max_cached_bytes: 4096,
                max_cached_allocations: 2,
            },
        )
        .unwrap();
        let mut lease = gpu
            .staging_pool
            .acquire(4, vk::BufferUsageFlags::TRANSFER_SRC)
            .unwrap();
        lease.write_f32(&[1.]).unwrap();
        // No transfer submitted; dropping this early path must not recycle.
        drop(lease);
        let usage = gpu.staging_pool_usage();
        assert_eq!(
            (usage.cached_allocations, usage.unfinished_discarded),
            (0, 1)
        );
        assert_eq!(gpu.memory_usage().staging.live_bytes, 0);
        let mut lease = gpu
            .staging_pool
            .acquire(4, vk::BufferUsageFlags::TRANSFER_SRC)
            .unwrap();
        lease.write_f32(&[7.]).unwrap();
        let dest = gpu.empty_or_output(1).unwrap();
        // Actual transfer and successful fence, but an intervening purge
        // invalidates this generation before the owner returns its lease.
        gpu.copy_upload(&lease, &dest.allocation, 4).unwrap();
        assert_eq!(gpu.staging_pool_usage().checked_out_allocations, 1);
        assert_eq!(gpu.purge_staging_pool().removed_allocations, 0);
        lease.finish();
        let usage = gpu.staging_pool_usage();
        assert_eq!(
            (usage.cached_allocations, usage.checked_out_allocations),
            (0, 0)
        );
        assert_eq!(usage.discarded, 2);
        assert_eq!(gpu.memory_usage().staging.live_bytes, 0);
        assert_eq!(gpu.download(&dest).unwrap(), [7.]);
    }
}
