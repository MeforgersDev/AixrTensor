//! Persistent, bounded CPU worker execution. No external scheduler dependency.
mod layout;
pub use layout::{reduce_lane_f32, reduce_lane_f64, MatmulLayout, Reduction, ReductionLayout};
mod pool;
mod tensor;
pub use pool::{CancellationToken, CpuPool, PoolConfig, PoolStats, Tile};
use std::fmt;
pub use tensor::{matmul, reduce, sum_rows};
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecutorError {
    InvalidConfig(String),
    Overflow,
    Allocation { elements: usize },
    Cancelled,
    NestedSubmission,
    Closed,
    WorkerSpawn(String),
    WorkerPanic,
    TaskPanicked { tile: usize },
    Task(String),
    Core(aixr_core::Error),
}
pub type Result<T> = std::result::Result<T, ExecutorError>;
impl From<aixr_core::Error> for ExecutorError {
    fn from(e: aixr_core::Error) -> Self {
        Self::Core(e)
    }
}
impl fmt::Display for ExecutorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(s) => write!(f, "invalid executor configuration: {s}"),
            Self::Overflow => f.write_str("executor size arithmetic overflow"),
            Self::Allocation { elements } => write!(f, "could not reserve {elements} elements"),
            Self::Cancelled => f.write_str("operation cancelled"),
            Self::NestedSubmission => {
                f.write_str("nested synchronous CPU worker submission is prohibited")
            }
            Self::Closed => f.write_str("executor closed"),
            Self::WorkerSpawn(s) => write!(f, "worker spawn failed: {s}"),
            Self::WorkerPanic => f.write_str("worker terminated unexpectedly"),
            Self::TaskPanicked { tile } => write!(f, "tile {tile} panicked"),
            Self::Task(s) => write!(f, "tile error: {s}"),
            Self::Core(e) => write!(f, "tensor error: {e}"),
        }
    }
}
impl std::error::Error for ExecutorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Core(e) = self {
            Some(e)
        } else {
            None
        }
    }
}
fn reserved<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| ExecutorError::Allocation { elements: n })?;
    Ok(v)
}
