#![forbid(unsafe_code)]
//! Native CPU job/session runtime. Graph calculation uses aixr-graph/aixr-core.
//! Actual staged input/output bytes are owned by aixr-memory. Working graph
//! bytes are an admission reservation estimate, not a measured hard cap on
//! all native arithmetic or process allocations.
mod backend;
mod data;
pub mod mixed_cpu;
mod prepared_cpu;
mod runtime;
mod typed;
mod typed_executor;
mod types;
pub use aixr_graph::schema::TensorSet;
pub use aixr_graph::{Graph, Limits, TensorData};
pub use aixr_typed_graph as typed_graph;
pub use backend::enumerate_vulkan_adapters;
pub use data::PooledTensor;
pub use runtime::Runtime;
pub use typed::{
    TypedCancelResult, TypedJobId, TypedJobPhase, TypedJobStatus, TypedJobTrace,
    TypedRuntimeReport, TypedRuntimeStats, TypedVulkanTrace,
};
pub use types::*;
