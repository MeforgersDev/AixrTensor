use crate::{checked_add, checked_mul, Comparison, Config, Result, TimingStats, Workload};
use aixr_core::DType;
use serde::Serialize;
use std::fmt::Write;

const MEMORY_CAVEAT: &str = "Logical input/output payload lower bounds only. Not measured peak allocation, RSS, cache, allocator overhead, intermediate buffers, or device memory.";

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MemoryEstimate {
    pub method: &'static str,
    pub candidate_input_bytes: usize,
    pub candidate_output_bytes: usize,
    pub candidate_io_lower_bound_bytes: usize,
    pub reference_input_f64_bytes: usize,
    pub reference_output_f64_bytes: usize,
    pub reference_io_lower_bound_bytes: usize,
}

impl MemoryEstimate {
    pub fn for_workload(workload: &Workload, dtype: DType) -> Result<Self> {
        let input = workload.input_elements()?;
        let output = workload.output_elements()?;
        let ci = checked_mul(input, dtype.size_bytes())?;
        let co = checked_mul(output, dtype.size_bytes())?;
        let ri = checked_mul(input, std::mem::size_of::<f64>())?;
        let ro = checked_mul(output, std::mem::size_of::<f64>())?;
        Ok(Self {
            method: MEMORY_CAVEAT,
            candidate_input_bytes: ci,
            candidate_output_bytes: co,
            candidate_io_lower_bound_bytes: checked_add(ci, co)?,
            reference_input_f64_bytes: ri,
            reference_output_f64_bytes: ro,
            reference_io_lower_bound_bytes: checked_add(ri, ro)?,
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ConformanceReport {
    pub schema_version: u32,
    pub workload: Workload,
    pub input_shapes: Vec<Vec<usize>>,
    pub output_shape: Vec<usize>,
    pub candidate_engine: &'static str,
    pub candidate_dtype: String,
    pub reference_engine: &'static str,
    pub reference_dtype: &'static str,
    pub seed: u64,
    pub rng: &'static str,
    pub input_fingerprint: String,
    pub platform_os: &'static str,
    pub platform_arch: &'static str,
    pub tolerance_policy: &'static str,
    pub comparison: Comparison,
    pub memory_estimate: MemoryEstimate,
}

impl ConformanceReport {
    pub(crate) fn new(
        config: &Config,
        fingerprint: &str,
        comparison: Comparison,
        memory_estimate: MemoryEstimate,
    ) -> Self {
        Self {
            schema_version: 1,
            input_shapes: config.workload.input_shapes(),
            output_shape: config.workload.output_shape(),
            workload: config.workload.clone(),
            candidate_engine: "aixr-core-native-cpu",
            candidate_dtype: config.dtype.to_string(),
            reference_engine: "independent-scalar-cpu",
            reference_dtype: "f64",
            seed: config.seed,
            rng: "splitmix64-upper53-to-minus1plus1",
            input_fingerprint: fingerprint.into(),
            platform_os: std::env::consts::OS,
            platform_arch: std::env::consts::ARCH,
            tolerance_policy: "2*(gamma(candidate)+gamma(reference))*sum_abs_terms + 8*(u_candidate+u_reference); gamma(q,u)=q*u/(1-q*u)",
            comparison,
            memory_estimate,
        }
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Summary CSV uses fixed identifiers and numeric values; the full JSON
    /// report carries the policy description and structured dimensions.
    pub fn to_csv(&self) -> String {
        let mut out = String::from("workload,dimensions,candidate_dtype,seed,input_fingerprint,passed,elements,violations,max_abs_error,max_relative_error_floor_1e_12,relative_l2_error,max_allowed_abs_error,candidate_io_lower_bound_bytes,reference_io_lower_bound_bytes\n");
        writeln!(
            out,
            "{},{},{},{},{},{},{},{},{:.17e},{:.17e},{:.17e},{:.17e},{},{}",
            self.workload.name(),
            self.workload.dimensions(),
            self.candidate_dtype,
            self.seed,
            self.input_fingerprint,
            self.comparison.passed,
            self.comparison.elements,
            self.comparison.violations,
            self.comparison.max_abs_error,
            self.comparison.max_relative_error_floor_1e_12,
            self.comparison.relative_l2_error,
            self.comparison.max_allowed_abs_error,
            self.memory_estimate.candidate_io_lower_bound_bytes,
            self.memory_estimate.reference_io_lower_bound_bytes
        )
        .expect("writing to String is infallible");
        out
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkReport {
    pub conformance: ConformanceReport,
    pub warmup_per_engine: usize,
    pub samples_per_engine: usize,
    pub timing_unit: &'static str,
    pub timing_scope: &'static str,
    pub timing_order: &'static str,
    pub percentile_policy: &'static str,
    pub reference: TimingStats,
    pub candidate: TimingStats,
}

impl BenchmarkReport {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// One row per actually measured engine. No speedup number is generated:
    /// the F64 scalar oracle and candidate may use different precision.
    pub fn to_csv(&self) -> String {
        let c = &self.conformance;
        let mut out = String::from("workload,dimensions,engine,dtype,seed,input_fingerprint,samples,warmup,min_ns,median_ns,p95_ns,max_ns,mean_ns,population_stddev_ns,conformance_passed,violations,max_abs_error,relative_l2_error,io_lower_bound_bytes\n");
        for (engine, dtype, stats, bytes) in [
            (
                c.reference_engine,
                c.reference_dtype,
                &self.reference,
                c.memory_estimate.reference_io_lower_bound_bytes,
            ),
            (
                c.candidate_engine,
                c.candidate_dtype.as_str(),
                &self.candidate,
                c.memory_estimate.candidate_io_lower_bound_bytes,
            ),
        ] {
            writeln!(
                out,
                "{},{},{},{},{},{},{},{},{},{:.3},{},{},{:.3},{:.3},{},{},{:.17e},{:.17e},{}",
                c.workload.name(),
                c.workload.dimensions(),
                engine,
                dtype,
                c.seed,
                c.input_fingerprint,
                self.samples_per_engine,
                self.warmup_per_engine,
                stats.min_ns,
                stats.median_ns,
                stats.p95_ns,
                stats.max_ns,
                stats.mean_ns,
                stats.population_stddev_ns,
                c.comparison.passed,
                c.comparison.violations,
                c.comparison.max_abs_error,
                c.comparison.relative_l2_error,
                bytes
            )
            .expect("writing to String is infallible");
        }
        out
    }
}
