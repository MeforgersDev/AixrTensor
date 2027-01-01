//! Optimized native CPU matrix products. A portable scalar path is always
//! available. On x86/x86-64, AVX2 and optional FMA paths are selected only
//! after runtime feature detection. Worker partitions own disjoint output
//! rows and every dot product visits K in ascending order.
//!
//! Strict (non-FMA) paths preserve multiply-then-add rounding. Explicit
//! AVX2+FMA is opt-in and can produce different floating-point rounding.

mod affine;
mod caps;
mod dot_isa;
mod error;
mod gemm;
mod host_primitive;
mod isa_portfolio;
mod layout;
mod mixed_graph;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod packed_simd;
mod packing;
mod persistent_tune;
mod resident;
mod resident_blocked;
mod resident_compressed;
mod resident_hierarchical;
mod resident_parallel;
mod resident_tune;
mod resident_views;
mod scalar;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod simd;
mod weight_cache;
mod weight_view;

pub use affine::{AffineCalibration, AffineWeights};
pub use caps::{CpuCapabilities, KernelPolicy, ResolvedKernel};
pub use dot_isa::{
    AffineDotOutcome, AffineDotRhs, Bf16DotRhs, BlockDotLimits, BlockDotOutcome, BlockDotReport,
    BlockDotRhs, ByteDotLhs, CompactDotCapabilities, CompactDotKernel, CompactDotLimits,
    CompactDotOutcome, CompactDotReport, VnniDotRhs,
};
pub use error::{CpuError, Result};
pub use gemm::{
    matmul, matmul_with_report, Activation, Epilogue, GemmConfig, GemmOutcome, GemmReport,
};
pub use host_primitive::{
    NativeAlgorithm, NativeHostConfig, NativePrimitiveReport, PrimitiveCache, PrimitiveCacheStats,
    PrimitiveLease, PrimitiveShape, WorkerScratchSet,
};
pub use isa_portfolio::{
    isa_gemm_f32, isa_gemm_f64, IsaCapabilities, IsaGemmLimits, IsaGemmOutcome, IsaGemmReport,
    IsaGemmShape, IsaKernel,
};
pub use mixed_graph::{
    CompiledGraphExecution, GraphStorage, GraphValue, GraphWeight, LinearPostOp, MixedEvidence,
    MixedGraph, MixedLimits, MixedOp, MixedOutput, MixedRun, MixedSession, MixedSessionStats,
};
pub use packing::{
    matmul_packed, matmul_packed_with_report, PackedOutcome, PackingConfig, PackingReport,
};
pub use persistent_tune::{
    PersistentResidentTuner, PersistentTuneContext, PersistentTuneOrigin, PersistentTuneOutcome,
};
pub use resident::{ResidentRhs, ResidentTileStats};
pub use resident_blocked::ResidentAlgorithm;
pub use resident_compressed::{
    CompressedFormat, CompressedLeft, CompressedTileStats, ResidentCompressedRhs,
};
pub use resident_hierarchical::{HierarchicalConfig, HierarchicalEvidence, HierarchicalScratch};
pub use resident_parallel::{
    CpuLocation, CpuTopology, ResidentParallelConfig, ResidentParallelRun, TopologyPolicy,
    WorkerEvidence, WorkerPlacement,
};
pub use resident_tune::{
    CandidateTiming, ResidentTuneConfig, ResidentTuneDecision, ResidentTuneKey, ResidentTuneReport,
    ResidentTuneStats, ResidentTuner,
};
pub use resident_views::StridedTileEvidence;
pub use weight_cache::{
    WeightCache, WeightCacheLimits, WeightCacheStats, WeightFormat, WeightHandle, WeightLease,
    WeightLeft, WeightSource, WeightTileEvidence,
};
pub use weight_view::{ViewElement, ViewRoute, WeightByteView, WeightViewEvidence};
