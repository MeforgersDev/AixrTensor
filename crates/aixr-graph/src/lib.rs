//! Strict, bounded graph schema, CPU execution, and independent scalar verification.
pub mod capability;
pub mod device_pool;
pub mod error;
pub mod execute;
pub mod io;
pub mod oracle;
pub mod schema;
pub mod staging;
pub mod suballocation;
pub mod validate;
pub use error::{GraphError, Result};
pub use execute::{execute, RunReport};
pub use schema::{Graph, Limits, TensorData};
pub use validate::{validate, ValidatedGraph};
pub mod quant_graph;
#[cfg(feature = "vulkan")]
pub mod vulkan;
#[cfg(feature = "vulkan")]
pub mod vulkan_bench;
