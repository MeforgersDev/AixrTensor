//! Native Vulkan compute for AixrTensor. No external tensor engine or CPU
//! fallback is used. This backend provides contiguous
//! F32 device buffers, elementwise arithmetic, tiled rank-2 matmul and fused
//! row bias/ReLU. Row reductions, stable softmax/log-softmax, and unweighted
//! layer/RMS normalization run via native workgroup reductions. Device
//! capabilities are enumerated from the Vulkan driver. Opt-in native fence DAG
//! execution and persistently mapped host staging do not change the default
//! synchronous API. Native batched matmul,
//! streaming attention and compact Q4/Q8 linear products are also available.

mod backend;
mod compact;
mod context;
mod device_pool;
mod driver_budget;
mod error;
mod indexing;
mod instance;
mod ledger;
mod memory;
mod pipeline;
mod pipeline_cache;
mod priority;
pub use backend::F32FusionOp;
pub use backend::{
    AffineMap2, StencilTerm, StructuredTilePlan, StructuredTileProgram, StructuredTileResult,
    StructuredTileShader, TileGeometry, TileLimits,
};
pub use backend::{
    ArgsortPlan, ArgsortResult, SplitKPlan, SplitKResult, StreamKResult, TopKPlan, TopKResult,
};
pub use backend::{
    BarrierProof, BarrierScope, SimtExpr, SimtPredicate, SimtProgram, SimtStatement, UniformResult,
    UniformShader, Uniformity, UniformityReport,
};
pub use backend::{
    GpuConvTranspose2dOptions, GpuGridInterpolation, GpuGridOptions, GpuGridPadding,
    GpuResizeCoordinate, GpuResizeInterpolation, GpuResizeNearest,
};
pub use backend::{
    LocalExpr, LocalMode, LocalProgram, LocalResult, LocalShader, LocalSsaStats, LocalStatement,
};
pub use backend::{PackedGpuAlgorithm, PackedGpuOptimizer, PackedGpuSlot, PackedGpuStep};
pub use pipeline_cache::{PipelineCacheDisposition, PipelineCacheExport, PipelineCacheInfo};
pub use priority::MemoryPriorityPolicy;
mod quantized;
mod relocatable;
mod spatial;
mod staging_pool;
mod suballocation;
mod transfer;
mod transient_pool;
pub use transient_pool::{TransientPoolConfig, TransientPoolStats};

pub use backend::{
    validate_packed_kv_bytes, GpuPackedKv, GpuPagedPackedKv, PackedArenaAttentionReport,
    PackedArenaPage, PackedArenaStats, PackedKvArena, PackedKvFormat, PackedPageAttentionReport,
};
pub use backend::{
    AddressXorKernel, IndirectPrefixResult, RecordedAddressStats, RecordedAddressXor,
};
pub use backend::{AddressableBuffer, NativeExternalReport, NativeMemoryCapabilities};
pub use backend::{
    AsyncEvent, AsyncEventInfo, AsyncEventKind, AsyncEventStatus, AsyncExecution, AsyncLimits,
    AsyncStats, AttentionBackwardLimits, AttentionBackwardResult, AttentionMask,
    AttentionMaskLayout, AttentionOptions, AttentionShape, BinaryOp, ExecutionStats,
    GpuTypedTensor, GpuTypedView, PartitionedAttentionResult, PressureReclaimStats, RowReduction,
    TypedArithmetic, TypedCompare, TypedDType, TypedHostData, TypedLayout, TypedLogical,
    TypedMatmulAccumulator, TypedMatmulAlgorithm, TypedOverflow, TypedPackedStrategy,
    TypedReduction, TypedReductionAlgorithm, TypedReductionLimits, TypedReductionPreference,
    TypedReuse, TypedScatter, TypedUnary, TypedValues, TypedViewDescriptor, UnaryOp, VulkanBackend,
};
pub use backend::{ComputeObservation, ComputeProfile, TimestampCapability, TimestampObservation};
#[cfg(target_os = "linux")]
pub use backend::{
    ExternalMemoryTicket, ExternalStreamLimits, ExternalStreamOp, ExternalStreamPlanSummary,
    ExternalStreamReport, ForeignVulkanImportReport, ForeignVulkanMemory, PendingExternalStream,
    PendingResidentExternal, ResidentExternalReport, ResidentExternalStream,
};
pub use backend::{
    GeneratedCompiler, GeneratedCompilerStats, GeneratedGraph, GeneratedLimits, GeneratedNode,
    GeneratedOp, GraphShape, RecordedGraph, RecordedGraphStats,
};
pub use backend::{GgmlWorkLimit, GpuGgmlMatrix};
pub use backend::{
    GpuSparseMatrix, GpuSparseSequence, SparseFormat, SparseMatrixSpec, SparsePayload,
    SparseSequenceLimits, SparseSequencePreflight, SparseWorkLimits,
};
pub use backend::{
    GuardedMappedArena, GuardedMappedInfo, HostMemoryTypeInfo, MappedGuardViolation,
    NativeMappedQualification, NativeMappedRequirements,
};
pub use backend::{ImageArenaInfo, ImageWords, NativeImageArena, ResourceRange};
pub use backend::{
    NativeCollectiveKind, NativeCollectiveLimits, NativeCollectiveOutcome, NativeCollectiveReport,
    NativeCollectiveRoute, NativeRankGroup, NativeRankTransfer,
};
pub use backend::{
    RaggedAlibiDistance, RaggedAttentionBackwardResult, RaggedAttentionLayout,
    RaggedAttentionLimits, RaggedAttentionOptions, RaggedAttentionResult, RaggedAttentionShape,
    RaggedBlockCsr,
};
pub use backend::{
    SignedFenceDType, SignedFenceEvent, SignedFenceEventInfo, SignedFenceExecution,
    SignedFenceStatus, SignedFenceValues,
};
pub use compact::{GpuCompactOperand, GpuCompactTensor};
pub use device_pool::{DevicePoolConfig, DevicePoolPurge, DevicePoolUsage};
pub use driver_budget::{
    DriverBudgetPolicy, DriverBudgetSnapshot, DriverHeapBudget, DriverPressureDecision,
};
pub use error::{Error, Result};
pub use indexing::{AxisShape, GpuIndices};
pub use instance::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, DeviceInfo, MemoryHeap,
};
pub use ledger::{
    AllocationAttribution, AllocationCategory, AllocationInventory, AllocationStatus, MemoryBudget,
    MemoryCategoryUsage, MemoryUsage, ResourceAttribution, ResourceStatus,
};
pub use memory::{GpuBuffer, GpuMask};
pub use memory::{
    MemoryCandidateStatus, NativeAttemptStatus, NativeMemoryAttempt, RankedAllocationReport,
    RankedMemoryCandidate, RankedMemoryPlan, RankedMemoryPolicy,
};
pub use quantized::GpuQuantizedWeights;
pub use relocatable::{
    RelocatableStore, RelocationHandle, RelocationLimits, RelocationReport, RelocationState,
};
pub use spatial::{
    preflight_conv2d, preflight_pool2d, Conv2dOptions, Pool2dOptions, PoolKind, SpatialWorkLimit,
};
pub use staging_pool::{StagingPoolConfig, StagingPoolPurge, StagingPoolUsage};
pub use suballocation::{
    SuballocationConfig, SuballocationFit, SuballocationGrowth, SuballocationPolicy,
    SuballocationPurge, SuballocationUsage,
};
pub use transfer::{TransferAdapter, TransferBudget, TransferPath, TransferReport};
