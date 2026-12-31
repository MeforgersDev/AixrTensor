use crate::{
    reserve, BenchError, BenchmarkReport, Config, ConformanceReport, PreparedCase, Result,
};
use serde::Serialize;
use std::hint::black_box;
use std::time::Instant;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TimingStats {
    pub samples_ns: Vec<u64>,
    pub min_ns: u64,
    pub median_ns: f64,
    /// Nearest-rank 95th percentile from the sorted samples.
    pub p95_ns: u64,
    pub max_ns: u64,
    pub mean_ns: f64,
    pub population_stddev_ns: f64,
}

impl TimingStats {
    /// Keep original-order samples in the report, sort a separate copy
    /// for order statistics. Even-size median is the mean of two middles.
    pub fn from_samples(samples: Vec<u64>) -> Result<Self> {
        if samples.is_empty() {
            return Err(BenchError::InvalidConfig("no timing samples".into()));
        }
        let mut sorted = samples.clone();
        sorted.sort_unstable();
        let size = sorted.len();
        let mid = size / 2;
        let median_ns = if size.is_multiple_of(2) {
            (sorted[mid - 1] as f64 + sorted[mid] as f64) / 2.0
        } else {
            sorted[mid] as f64
        };
        // ceil(0.95*n) = n - floor(n/20), no intermediate multiplication.
        let rank95 = size - size / 20;
        let mean_ns = samples.iter().map(|&v| v as f64).sum::<f64>() / size as f64;
        let population_stddev_ns = (samples
            .iter()
            .map(|&v| {
                let diff = v as f64 - mean_ns;
                diff * diff
            })
            .sum::<f64>()
            / size as f64)
            .sqrt();
        Ok(Self {
            samples_ns: samples,
            min_ns: sorted[0],
            median_ns,
            p95_ns: sorted[rank95 - 1],
            max_ns: sorted[size - 1],
            mean_ns,
            population_stddev_ns,
        })
    }
}

fn conformance_for(prepared: &PreparedCase) -> Result<ConformanceReport> {
    let comparison = prepared.conformance()?;
    Ok(ConformanceReport::new(
        prepared.config(),
        prepared.input_fingerprint(),
        comparison,
        prepared.memory_estimate().clone(),
    ))
}

/// Run one actual native CPU computation and independent F64 reference.
/// No timing samples are collected.
pub fn run_conformance(config: Config) -> Result<ConformanceReport> {
    conformance_for(&PreparedCase::new(config)?)
}

fn elapsed<T>(run: impl FnOnce() -> Result<T>) -> Result<u64> {
    let start = Instant::now();
    let output = black_box(run()?);
    let nanos = start.elapsed().as_nanos();
    // Output is observable during timing. Its destruction is deliberately
    // outside this interval for both engines.
    drop(output);
    u64::try_from(nanos).map_err(|_| BenchError::ArithmeticOverflow)
}

/// Validate before timing. Prepared input allocation, independent
/// conformance, report formatting and final result destruction are excluded
/// from the measured interval. The CPU engines execute synchronously.
pub fn run_benchmark(config: Config) -> Result<BenchmarkReport> {
    let prepared = PreparedCase::new(config)?;
    let conformance = conformance_for(&prepared)?;
    if !conformance.comparison.passed {
        return Err(BenchError::ConformanceFailed(conformance.comparison));
    }
    for i in 0..prepared.config().warmup {
        if i.is_multiple_of(2) {
            drop(black_box(prepared.execute_reference()?));
            drop(black_box(prepared.execute_candidate()?));
        } else {
            drop(black_box(prepared.execute_candidate()?));
            drop(black_box(prepared.execute_reference()?));
        }
    }
    let mut reference = reserve(prepared.config().samples)?;
    let mut candidate = reserve(prepared.config().samples)?;
    // Alternate ordering to reduce systematic first-engine timing bias.
    for i in 0..prepared.config().samples {
        if i.is_multiple_of(2) {
            reference.push(elapsed(|| prepared.execute_reference())?);
            candidate.push(elapsed(|| prepared.execute_candidate())?);
        } else {
            candidate.push(elapsed(|| prepared.execute_candidate())?);
            reference.push(elapsed(|| prepared.execute_reference())?);
        }
    }
    Ok(BenchmarkReport {
        conformance,
        warmup_per_engine: prepared.config().warmup,
        samples_per_engine: prepared.config().samples,
        timing_unit: "nanoseconds",
        timing_scope: "Native synchronous CPU operation wall time; includes internal allocations/copies, excludes prepared input allocation, conformance, formatting and output destruction.",
        timing_order: "alternating_reference_candidate_then_candidate_reference",
        percentile_policy: "median of sorted samples; p95 nearest rank ceil(0.95*n); population standard deviation",
        reference: TimingStats::from_samples(reference)?,
        candidate: TimingStats::from_samples(candidate)?,
    })
}
