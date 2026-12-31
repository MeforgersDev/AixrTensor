//! Conformance-gated CPU observations converted into the topology planner's
//! actual measurement record. Fresh-input timings are not hardware cold-cache
//! measurements. The caller supplies the device fingerprint and conservative
//! scratch admission budget; neither is inferred from allocation estimates.
use crate::{
    checked_add, checked_mul, reserve, BenchError, Comparison, Config, PreparedCase, Result,
    TimingStats,
};
use aixr_core::{DType, Tensor};
use aixr_plan::topology::{DType as PlanDType, Evidence, KernelKey, KernelProfile, Layout};
use std::{
    hint::black_box,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const MAX_FRESH_INPUT_ELEMENTS: usize = 8_000_000;
const MAX_FINGERPRINT_BYTES: usize = 256;
const SCOPE: &str = "native synchronous core CPU; inputs prepared before measurement; cold=fresh-input first call, not a hardware-cache flush; output validation and destruction outside timer";

#[derive(Debug, Clone)]
pub struct ProfileConfig {
    pub case: Config,
    /// Exact machine/backend fingerprint expected by the planner's policy.
    pub device_fingerprint: String,
    /// Conservative caller-selected scratch reservation, not an RSS measurement.
    /// The planner adds its output/input budget separately.
    pub scratch_budget_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct CpuProfileObservation {
    pub key: KernelKey,
    pub profile: KernelProfile,
    pub candidate_conformance: Comparison,
    pub warm: TimingStats,
    pub fresh: TimingStats,
    pub input_fingerprint: String,
    pub measurement_scope: &'static str,
}

fn invalid(message: impl Into<String>) -> BenchError {
    BenchError::InvalidConfig(message.into())
}

fn validate(config: &ProfileConfig) -> Result<()> {
    let f = &config.device_fingerprint;
    if f.trim().is_empty() || f.len() > MAX_FINGERPRINT_BYTES || f.chars().any(char::is_control) {
        return Err(invalid("invalid device measurement fingerprint"));
    }
    if config.case.warmup == 0 {
        return Err(invalid(
            "at least one warmup required for a warm observation",
        ));
    }
    // Reuse ordinary benchmark limits with a conservative doubled invocation
    // allowance; additionally bound the repeated fresh input preparation.
    let expanded = Config {
        samples: checked_mul(config.case.samples, 2)?,
        ..config.case.clone()
    };
    expanded.validate()?;
    let visits = checked_mul(
        config.case.workload.input_elements()?,
        checked_add(config.case.samples, 1)?,
    )?;
    if visits > MAX_FRESH_INPUT_ELEMENTS {
        return Err(invalid("fresh-input preparation exceeds profile budget"));
    }
    Ok(())
}

fn ceil_median(samples: &[u64]) -> Result<u64> {
    if samples.is_empty() {
        return Err(invalid("no measurement samples"));
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        let a = sorted[mid - 1];
        let b = sorted[mid];
        // ceil((a+b)/2) without overflowing or floating conversion.
        Ok(a + (b - a) / 2 + (b - a) % 2)
    } else {
        Ok(sorted[mid])
    }
}

fn verify_output(actual: &Tensor, baseline: &Tensor, bits: &[u64]) -> Result<()> {
    if actual.dtype() != baseline.dtype() || actual.shape() != baseline.shape() {
        return Err(invalid("profile execution shape or dtype changed"));
    }
    let values = actual.to_vec_f64()?;
    if values.len() != bits.len() || values.iter().zip(bits).any(|(a, b)| a.to_bits() != *b) {
        return Err(invalid(
            "profile execution diverged from qualified native output",
        ));
    }
    Ok(())
}

fn execute_sample(prepared: &PreparedCase, baseline: &Tensor, bits: &[u64]) -> Result<u64> {
    let start = Instant::now();
    let output = black_box(prepared.execute_candidate()?);
    let elapsed =
        u64::try_from(start.elapsed().as_nanos()).map_err(|_| BenchError::ArithmeticOverflow)?;
    verify_output(&output, baseline, bits)?;
    drop(output);
    Ok(elapsed)
}

/// Build measured evidence only by actually running the independent-verified
/// native CPU workload. All warm/fresh samples are checked bitwise after
/// timing against the qualified native output. Synthetic observations must
/// use the planner's separate Synthetic evidence path.
pub fn measure_cpu_profile(config: ProfileConfig) -> Result<CpuProfileObservation> {
    validate(&config)?;
    let prepared = PreparedCase::new(config.case.clone())?;
    let comparison = prepared.conformance()?;
    if !comparison.passed {
        return Err(BenchError::ConformanceFailed(comparison));
    }
    let baseline = prepared.execute_candidate()?;
    let values = baseline.to_vec_f64()?;
    let mut bits = reserve(values.len())?;
    bits.extend(values.iter().map(|v| v.to_bits()));
    for _ in 0..config.case.warmup {
        let output = black_box(prepared.execute_candidate()?);
        verify_output(&output, &baseline, &bits)?;
    }
    let mut warm = reserve(config.case.samples)?;
    let mut fresh = reserve(config.case.samples)?;
    for i in 0..config.case.samples {
        // Alternate order; the fresh case is constructed immediately before
        // its first actual execution. No artificial cache flush is claimed.
        let first_call = || -> Result<u64> {
            let case = PreparedCase::new(config.case.clone())?;
            if case.input_fingerprint() != prepared.input_fingerprint() {
                return Err(invalid("fresh input identity changed"));
            }
            execute_sample(&case, &baseline, &bits)
        };
        if i.is_multiple_of(2) {
            warm.push(execute_sample(&prepared, &baseline, &bits)?);
            fresh.push(first_call()?);
        } else {
            fresh.push(first_call()?);
            warm.push(execute_sample(&prepared, &baseline, &bits)?);
        }
    }
    let warm_p50_ns = ceil_median(&warm)?;
    let cold_p50_ns = ceil_median(&fresh)?;
    let warm = TimingStats::from_samples(warm)?;
    let fresh = TimingStats::from_samples(fresh)?;
    let captured = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| invalid("system clock before unix epoch"))?
        .as_secs();
    if captured == 0 {
        return Err(invalid("invalid capture timestamp"));
    }
    let samples = u32::try_from(config.case.samples).map_err(|_| BenchError::ArithmeticOverflow)?;
    let shape = config
        .case
        .workload
        .input_shapes()
        .into_iter()
        .map(|dims| {
            dims.into_iter()
                .map(|d| u64::try_from(d).map_err(|_| BenchError::ArithmeticOverflow))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let dtype = match config.case.dtype {
        DType::F32 => PlanDType::F32,
        DType::F64 => PlanDType::F64,
    };
    Ok(CpuProfileObservation {
        key: KernelKey {
            op: config.case.workload.name().into(),
            dtype,
            layout: Layout::Contiguous,
            input_shapes: shape,
            variant: "native_core_prepared".into(),
        },
        profile: KernelProfile {
            evidence: Evidence::Measured {
                captured_unix_s: captured,
                samples,
                fingerprint: config.device_fingerprint,
            },
            warm_p50_ns,
            warm_p95_ns: warm.p95_ns,
            cold_p50_ns,
            cold_p95_ns: fresh.p95_ns,
            scratch_bytes: config.scratch_budget_bytes,
            conversion_ns: 0,
        },
        candidate_conformance: comparison,
        warm,
        fresh,
        input_fingerprint: prepared.input_fingerprint().into(),
        measurement_scope: SCOPE,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn integer_percentile_rounding_is_overflow_safe() {
        assert_eq!(ceil_median(&[9, 3, 7]).unwrap(), 7);
        assert_eq!(ceil_median(&[1, 2]).unwrap(), 2);
        assert_eq!(ceil_median(&[u64::MAX - 1, u64::MAX]).unwrap(), u64::MAX);
        assert_eq!(ceil_median(&[0, u64::MAX]).unwrap(), 1 << 63);
        assert!(ceil_median(&[]).is_err());
    }
}
