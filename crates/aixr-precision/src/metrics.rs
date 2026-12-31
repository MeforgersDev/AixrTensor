//! Explicit local numerical acceptance rules. Finite error metrics are
//! separated from nonfinite category handling and signed-zero requirements.
use crate::{PrecisionError, Result};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NonfinitePolicy {
    /// Any nonfinite pair fails.
    Reject,
    /// NaN matches NaN; infinities must have the same sign. Such elements
    /// are reported separately and excluded from finite norms.
    MatchCategories,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Tolerance {
    pub atol: f64,
    pub rtol: f64,
    pub max_relative_l2: Option<f64>,
    pub nonfinite: NonfinitePolicy,
    pub require_signed_zero_match: bool,
}

impl Tolerance {
    pub const fn new(atol: f64, rtol: f64) -> Self {
        Self {
            atol,
            rtol,
            max_relative_l2: None,
            nonfinite: NonfinitePolicy::Reject,
            require_signed_zero_match: false,
        }
    }

    pub fn validate(self) -> Result<()> {
        let valid = |v: f64| v.is_finite() && v >= 0.0;
        if !valid(self.atol) || !valid(self.rtol) || self.max_relative_l2.is_some_and(|v| !valid(v))
        {
            return Err(PrecisionError::InvalidArgument(
                "all tolerances must be finite and nonnegative".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ErrorMetrics {
    pub elements: usize,
    pub finite_pairs: usize,
    pub matching_nonfinite_categories: usize,
    pub nonfinite_mismatches: usize,
    pub rejected_matching_nonfinite: usize,
    pub signed_zero_mismatches: usize,
    pub violations: usize,
    pub first_violation: Option<usize>,
    pub worst_finite_absolute_index: Option<usize>,
    pub max_absolute_error: Option<f64>,
    /// Relative error denominator max(abs(reference), 1e-12).
    pub max_relative_error: Option<f64>,
    /// Finite L2 denominator max(norm(reference), 1e-12).
    pub relative_l2_error: Option<f64>,
    pub relative_l2_constraint_passed: Option<bool>,
    pub metric_overflow: bool,
    pub passed: bool,
    pub metric_scope: &'static str,
}

const FLOOR: f64 = 1e-12;

#[derive(Default)]
struct ScaledNorm {
    scale: f64,
    sumsq: f64,
}
impl ScaledNorm {
    fn add(&mut self, value: f64) {
        let x = value.abs();
        if x == 0.0 {
            return;
        }
        if self.scale < x {
            let ratio = self.scale / x;
            self.sumsq = 1.0 + self.sumsq * ratio * ratio;
            self.scale = x;
        } else {
            let ratio = x / self.scale;
            self.sumsq += ratio * ratio;
        }
    }
    fn relative_to(&self, reference: &Self) -> f64 {
        if self.scale == 0.0 {
            return 0.0;
        }
        if reference.scale == 0.0 || reference.scale < FLOOR / reference.sumsq.sqrt() {
            (self.scale / FLOOR) * self.sumsq.sqrt()
        } else {
            (self.scale / reference.scale) * (self.sumsq.sqrt() / reference.sumsq.sqrt())
        }
    }
}

fn same_nonfinite_category(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan())
        || (a.is_infinite() && b.is_infinite() && a.is_sign_negative() == b.is_sign_negative())
}

/// Compare only on the caller-provided outputs, with pointwise rule
/// abs(candidate-reference) <= atol + rtol*abs(reference).
///
/// NaN/Inf policy is explicit; they never disappear from the tested element
/// count. A required L2 constraint cannot pass solely on nonfinite matches
/// with no finite observations (an empty output has exactly zero error).
pub fn compare_outputs(
    reference: &[f64],
    candidate: &[f64],
    tolerance: Tolerance,
) -> Result<ErrorMetrics> {
    tolerance.validate()?;
    if reference.len() != candidate.len() {
        return Err(PrecisionError::Shape(
            "precision comparison lengths differ".into(),
        ));
    }
    let mut result = ErrorMetrics {
        elements: reference.len(),
        finite_pairs: 0,
        matching_nonfinite_categories: 0,
        nonfinite_mismatches: 0,
        rejected_matching_nonfinite: 0,
        signed_zero_mismatches: 0,
        violations: 0,
        first_violation: None,
        worst_finite_absolute_index: None,
        max_absolute_error: None,
        max_relative_error: None,
        relative_l2_error: None,
        relative_l2_constraint_passed: None,
        metric_overflow: false,
        passed: false,
        metric_scope: "Local output comparison only; finite errors exclude separately classified nonfinite pairs. No guarantee for unseen inputs, downstream operations, or a model.",
    };
    let mut norm_ref = ScaledNorm::default();
    let mut norm_error = ScaledNorm::default();
    let mut max_absolute = 0.0_f64;
    let mut max_relative = 0.0_f64;
    let mut absolute_overflow = false;
    let mut relative_overflow = false;
    for (index, (&expected, &actual)) in reference.iter().zip(candidate).enumerate() {
        let violated = if !expected.is_finite() || !actual.is_finite() {
            let same = same_nonfinite_category(expected, actual);
            if same {
                result.matching_nonfinite_categories += 1;
                if tolerance.nonfinite == NonfinitePolicy::Reject {
                    result.rejected_matching_nonfinite += 1;
                    true
                } else {
                    false
                }
            } else {
                result.nonfinite_mismatches += 1;
                true
            }
        } else {
            result.finite_pairs += 1;
            let signed_mismatch = tolerance.require_signed_zero_match
                && expected == 0.0
                && actual == 0.0
                && expected.is_sign_negative() != actual.is_sign_negative();
            if signed_mismatch {
                result.signed_zero_mismatches += 1;
            }
            let allowed = tolerance.atol + tolerance.rtol * expected.abs();
            if !allowed.is_finite() {
                return Err(PrecisionError::InvalidArgument(format!(
                    "pointwise tolerance overflow at element {index}"
                )));
            }
            let absolute = (actual - expected).abs();
            if !absolute.is_finite() {
                absolute_overflow = true;
                relative_overflow = true;
                result.worst_finite_absolute_index = Some(index);
                true
            } else {
                let relative = absolute / expected.abs().max(FLOOR);
                if !relative.is_finite() {
                    relative_overflow = true;
                } else {
                    max_relative = max_relative.max(relative);
                }
                if !absolute_overflow
                    && (result.worst_finite_absolute_index.is_none() || absolute > max_absolute)
                {
                    max_absolute = absolute;
                    result.worst_finite_absolute_index = Some(index);
                }
                norm_ref.add(expected);
                norm_error.add(absolute);
                signed_mismatch || absolute > allowed || !relative.is_finite()
            }
        };
        if violated {
            result.violations += 1;
            if result.first_violation.is_none() {
                result.first_violation = Some(index);
            }
        }
    }
    if result.elements == 0 || result.finite_pairs != 0 {
        if !absolute_overflow {
            result.max_absolute_error = Some(max_absolute);
            let l2 = norm_error.relative_to(&norm_ref);
            if l2.is_finite() {
                result.relative_l2_error = Some(l2);
            } else {
                result.metric_overflow = true;
            }
        }
        if !relative_overflow {
            result.max_relative_error = Some(max_relative);
        }
    }
    result.metric_overflow |= absolute_overflow || relative_overflow;
    result.relative_l2_constraint_passed = tolerance
        .max_relative_l2
        .map(|limit| result.relative_l2_error.is_some_and(|error| error <= limit));
    result.passed = result.violations == 0
        && !result.metric_overflow
        && result.relative_l2_constraint_passed != Some(false);
    Ok(result)
}
