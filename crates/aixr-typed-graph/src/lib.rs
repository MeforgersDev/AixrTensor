//! Explicit typed native CPU and optional strict typed Vulkan DAG dialect.
#![forbid(unsafe_code)]
mod binary;
mod execute;
mod linear_quant;
pub use binary::{decode_binary, encode_binary, BinaryLiteral, BinaryTensorSet};
mod schema;
mod session;
pub use aixr_cpu_executor::{CancellationToken, PoolConfig as WorkerConfig};
pub use session::{
    reservation, JobReport, LogicalReservation, SessionConfig, SessionError, SessionResult,
    SessionStats, TypedSession,
};
#[cfg(feature = "vulkan")]
mod native_fence;
mod validate;
#[cfg(feature = "vulkan")]
mod vulkan;
#[cfg(feature = "vulkan")]
pub use native_fence::{
    execute_vulkan_fence, execute_vulkan_fence_windowed, validate_vulkan_fence,
    validate_vulkan_fence_windowed, TypedFenceEvent, TypedFenceEvidence, TypedFenceStatistics,
    WindowedFencePlan,
};
mod work;
pub use execute::functional;
pub use execute::{
    execute, execute_binary, execute_binary_validated, execute_observed, execute_validated,
    ExecutionProgress, ExecutionReport, NodeEvent, ObservedExecution,
};
pub use schema::*;
use std::fmt;
pub use validate::{infer_native_value, native_value_info, validate, ValidatedGraph, ValueInfo};
#[cfg(feature = "vulkan")]
pub use vulkan::{
    download_vulkan_binary, execute_vulkan, execute_vulkan_cancelled,
    execute_vulkan_fused_validated, execute_vulkan_resident, execute_vulkan_validated,
    upload_vulkan_binary, validate_vulkan, FusionReport, ResidentVulkanReport, TypedVulkanReport,
    TypedVulkanStats,
};
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphError(String);
impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for GraphError {}
impl From<aixr_core::Error> for GraphError {
    fn from(e: aixr_core::Error) -> Self {
        Self(e.to_string())
    }
}
pub type Result<T> = std::result::Result<T, GraphError>;
fn bad(s: impl Into<String>) -> GraphError {
    GraphError(s.into())
}

#[cfg(feature = "vulkan")]
pub mod resident;

// Exact shape metadata shared by importers and native range execution.
pub use aixr_core::ops::{f32_range_len, f64_range_len, integer_range_len};
