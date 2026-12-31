//! Deterministic, bounded, native tensor conformance and benchmark harness.
//!
//! Every timed case first compares actual CPU output against independent
//! scalar F64 arithmetic on the same typed input values. Timing reports
//! distinguish F64 reference from candidate precision and memory estimates
//! from real allocation measurements. No GPU performance is inferred.
mod case;
mod compare;
mod measure;
mod oracle;
mod profile;
mod report;

pub use case::{Config, PreparedCase, Workload};
pub use compare::{compare, Comparison};
pub use measure::{run_benchmark, run_conformance, TimingStats};
pub use oracle::{elementwise_chain_f64, matmul_f64, row_sum_f64};
pub use profile::{measure_cpu_profile, CpuProfileObservation, ProfileConfig};
pub use report::{BenchmarkReport, ConformanceReport, MemoryEstimate};

use std::fmt;

#[derive(Debug)]
pub enum BenchError {
    InvalidConfig(String),
    ArithmeticOverflow,
    Allocation(String),
    Core(aixr_core::Error),
    ConformanceFailed(Comparison),
    Format(serde_json::Error),
}

pub type Result<T> = std::result::Result<T, BenchError>;

impl fmt::Display for BenchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid benchmark: {message}"),
            Self::ArithmeticOverflow => f.write_str("benchmark arithmetic overflow"),
            Self::Allocation(message) => write!(f, "benchmark allocation failed: {message}"),
            Self::Core(error) => write!(f, "tensor execution failed: {error}"),
            Self::ConformanceFailed(c) => write!(
                f,
                "conformance failed: {}/{} values outside tolerance (maximum absolute error {:.6e})",
                c.violations, c.elements, c.max_abs_error
            ),
            Self::Format(error) => write!(f, "report formatting failed: {error}"),
        }
    }
}

impl std::error::Error for BenchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Core(error) => Some(error),
            Self::Format(error) => Some(error),
            _ => None,
        }
    }
}

impl From<aixr_core::Error> for BenchError {
    fn from(error: aixr_core::Error) -> Self {
        Self::Core(error)
    }
}

impl From<serde_json::Error> for BenchError {
    fn from(error: serde_json::Error) -> Self {
        Self::Format(error)
    }
}

pub(crate) fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(BenchError::ArithmeticOverflow)
}

pub(crate) fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(BenchError::ArithmeticOverflow)
}

pub(crate) fn reserve<T>(elements: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(elements)
        .map_err(|error| BenchError::Allocation(error.to_string()))?;
    Ok(data)
}
