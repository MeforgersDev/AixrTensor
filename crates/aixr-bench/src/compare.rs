use crate::{BenchError, Result};
use serde::Serialize;

/// Independent per-element numerical comparison. All input values must be
/// finite in this benchmark domain; nonfinite values are rejected rather
/// than silently omitted.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Comparison {
    pub elements: usize,
    pub violations: usize,
    pub passed: bool,
    pub max_abs_error: f64,
    /// Maximum relative error using max(abs(reference), 1e-12).
    pub max_relative_error_floor_1e_12: f64,
    pub relative_l2_error: f64,
    pub max_allowed_abs_error: f64,
    pub worst_abs_index: Option<usize>,
    pub first_violation_index: Option<usize>,
}

/// Scaled norm avoids overflow/underflow while accumulating squared terms.
/// It represents scale * sqrt(sumsq), like a BLAS nrm2 implementation.
#[derive(Default)]
struct ScaledNorm {
    scale: f64,
    sumsq: f64,
}

impl ScaledNorm {
    fn add(&mut self, x: f64) {
        let magnitude = x.abs();
        if magnitude == 0.0 {
            return;
        }
        if self.scale < magnitude {
            let ratio = self.scale / magnitude;
            self.sumsq = 1.0 + self.sumsq * ratio * ratio;
            self.scale = magnitude;
        } else {
            let ratio = magnitude / self.scale;
            self.sumsq += ratio * ratio;
        }
    }

    fn ratio(&self, other: &Self) -> f64 {
        if self.scale == 0.0 {
            return 0.0;
        }
        // Avoid producing an overflowing norm just to divide it again.
        if other.scale == 0.0 || other.scale < 1e-12 / other.sumsq.sqrt() {
            (self.scale / 1e-12) * self.sumsq.sqrt()
        } else {
            (self.scale / other.scale) * (self.sumsq.sqrt() / other.sumsq.sqrt())
        }
    }
}

/// Compare output with a predeclared nonnegative absolute tolerance for each
/// element. Bounds must be computed from the reference operation and input
/// data before observing candidate output.
pub fn compare(reference: &[f64], candidate: &[f64], allowed: &[f64]) -> Result<Comparison> {
    if reference.len() != candidate.len() || reference.len() != allowed.len() {
        return Err(BenchError::InvalidConfig(
            "comparison arrays have different element counts".into(),
        ));
    }
    let mut out = Comparison {
        elements: reference.len(),
        violations: 0,
        passed: true,
        max_abs_error: 0.0,
        max_relative_error_floor_1e_12: 0.0,
        relative_l2_error: 0.0,
        max_allowed_abs_error: 0.0,
        worst_abs_index: None,
        first_violation_index: None,
    };
    let mut error_norm = ScaledNorm::default();
    let mut reference_norm = ScaledNorm::default();
    for (i, ((&expected, &actual), &tolerance)) in
        reference.iter().zip(candidate).zip(allowed).enumerate()
    {
        if !expected.is_finite() || !actual.is_finite() || !tolerance.is_finite() || tolerance < 0.0
        {
            return Err(BenchError::InvalidConfig(format!(
                "nonfinite value or invalid tolerance at element {i}"
            )));
        }
        let diff = (expected - actual).abs();
        let relative = diff / expected.abs().max(1e-12);
        if !diff.is_finite() || !relative.is_finite() {
            return Err(BenchError::InvalidConfig(format!(
                "comparison metric overflow at element {i}"
            )));
        }
        if out.worst_abs_index.is_none() || diff > out.max_abs_error {
            out.max_abs_error = diff;
            out.worst_abs_index = Some(i);
        }
        out.max_relative_error_floor_1e_12 = out.max_relative_error_floor_1e_12.max(relative);
        out.max_allowed_abs_error = out.max_allowed_abs_error.max(tolerance);
        if diff > tolerance {
            out.violations += 1;
            if out.first_violation_index.is_none() {
                out.first_violation_index = Some(i);
            }
        }
        reference_norm.add(expected);
        error_norm.add(diff);
    }
    out.passed = out.violations == 0;
    out.relative_l2_error = error_norm.ratio(&reference_norm);
    if !out.relative_l2_error.is_finite() {
        return Err(BenchError::InvalidConfig(
            "relative L2 error overflow".into(),
        ));
    }
    Ok(out)
}
