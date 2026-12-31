//! Caller-scoped calibration. Evaluate candidate precision modes in caller
//! order against the independent F64 result on the supplied matrices.
//! Explicit fallback never returns a result which failed the supplied rule.
use crate::{
    compare_outputs,
    error::{add, mul},
    matmul, reference_matmul_f64, CompactTensor, ErrorMetrics, FloatFormat, MatmulConfig,
    MatmulOperand, MatmulReport, MatmulResult, PrecisionError, Result, Tolerance,
};
use aixr_core::{DType, Tensor};
use serde::Serialize;
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum PrecisionMode {
    DenseF32,
    CompactWeights {
        format: FloatFormat,
    },
    CompactActivations {
        format: FloatFormat,
    },
    CompactBoth {
        lhs_format: FloatFormat,
        rhs_format: FloatFormat,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FallbackPolicy {
    Reject,
    /// Try full dense FP32 if not tried already; still enforce tolerance.
    TryDenseF32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Selection {
    Candidate { index: usize, mode: PrecisionMode },
    FallbackDenseF32,
    Rejected,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CalibrationAttempt {
    pub mode: PrecisionMode,
    pub fallback: bool,
    pub metrics: ErrorMetrics,
    pub kernel: MatmulReport,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CalibrationReport {
    pub schema_version: u32,
    pub scope: &'static str,
    pub reference: &'static str,
    pub lhs_shape: [usize; 2],
    pub rhs_shape: [usize; 2],
    pub tolerance: Tolerance,
    pub fallback_policy: FallbackPolicy,
    pub config: MatmulConfig,
    pub requested_modes: Vec<PrecisionMode>,
    pub attempts: Vec<CalibrationAttempt>,
    pub selected: Selection,
    pub reference_input_f64_payload_bytes: usize,
    pub reference_output_f64_payload_bytes: usize,
    pub memory_note: &'static str,
}

#[derive(Debug)]
pub struct CalibrationResult {
    /// None if no candidate satisfied the rule and fallback policy.
    pub output: Option<Tensor>,
    pub report: CalibrationReport,
}

fn execute_mode(
    lhs: &Tensor,
    rhs: &Tensor,
    mode: PrecisionMode,
    config: MatmulConfig,
) -> Result<MatmulResult> {
    match mode {
        PrecisionMode::DenseF32 => matmul(
            MatmulOperand::DenseF32(lhs),
            MatmulOperand::DenseF32(rhs),
            config,
        ),
        PrecisionMode::CompactWeights { format } => {
            let packed_rhs = CompactTensor::from_tensor(format, rhs)?;
            matmul(
                MatmulOperand::DenseF32(lhs),
                MatmulOperand::Compact(&packed_rhs),
                config,
            )
        }
        PrecisionMode::CompactActivations { format } => {
            let packed_lhs = CompactTensor::from_tensor(format, lhs)?;
            matmul(
                MatmulOperand::Compact(&packed_lhs),
                MatmulOperand::DenseF32(rhs),
                config,
            )
        }
        PrecisionMode::CompactBoth {
            lhs_format,
            rhs_format,
        } => {
            let packed_lhs = CompactTensor::from_tensor(lhs_format, lhs)?;
            let packed_rhs = CompactTensor::from_tensor(rhs_format, rhs)?;
            matmul(
                MatmulOperand::Compact(&packed_lhs),
                MatmulOperand::Compact(&packed_rhs),
                config,
            )
        }
    }
}

fn attempt(
    lhs: &Tensor,
    rhs: &Tensor,
    reference: &[f64],
    mode: PrecisionMode,
    fallback: bool,
    tolerance: Tolerance,
    config: MatmulConfig,
) -> Result<(Tensor, CalibrationAttempt)> {
    let result = execute_mode(lhs, rhs, mode, config)?;
    // This conversion exists exclusively for local error evaluation. The
    // compact execution itself never expands the full operand buffers.
    let candidate = result.tensor.to_vec_f64()?;
    let metrics = compare_outputs(reference, &candidate, tolerance)?;
    Ok((
        result.tensor,
        CalibrationAttempt {
            mode,
            fallback,
            metrics,
            kernel: result.report,
        },
    ))
}

/// Calibrate on exactly these input matrices. The first specified mode
/// satisfying the caller's rule is selected; modes are not silently
/// reordered. An optional dense F32 fallback must satisfy the same rule.
/// Errors during allocation or execution surface rather than being masked.
pub fn calibrated_matmul(
    lhs: &Tensor,
    rhs: &Tensor,
    candidates: &[PrecisionMode],
    tolerance: Tolerance,
    fallback: FallbackPolicy,
    config: MatmulConfig,
) -> Result<CalibrationResult> {
    tolerance.validate()?;
    config.validate()?;
    if lhs.dtype() != DType::F32 || rhs.dtype() != DType::F32 {
        return Err(PrecisionError::DType(
            "calibration requires original f32 matrices".into(),
        ));
    }
    let [m, k] = *lhs.shape() else {
        return Err(PrecisionError::Shape(
            "calibration lhs rank must be 2".into(),
        ));
    };
    let [rhs_k, n] = *rhs.shape() else {
        return Err(PrecisionError::Shape(
            "calibration rhs rank must be 2".into(),
        ));
    };
    if k != rhs_k {
        return Err(PrecisionError::Shape(
            "calibration contraction mismatch".into(),
        ));
    }
    if candidates.len() > 64 {
        return Err(PrecisionError::InvalidArgument(
            "at most 64 precision candidates".into(),
        ));
    }
    let mut seen = HashSet::new();
    for &mode in candidates {
        if !seen.insert(mode) {
            return Err(PrecisionError::InvalidArgument(
                "duplicate precision candidate".into(),
            ));
        }
    }
    let reference_inputs = mul(
        add(lhs.numel(), rhs.numel(), "calibration input length")?,
        8,
        "calibration reference input payload",
    )?;
    let reference_output = mul(
        mul(m, n, "calibration output length")?,
        8,
        "calibration reference output payload",
    )?;
    let reference = reference_matmul_f64(&lhs.to_vec_f64()?, &rhs.to_vec_f64()?, m, n, k)?;
    let mut report = CalibrationReport {
        schema_version: 1,
        scope: "Acceptance applies only to the supplied input matrices and local output tolerance. It does not imply accuracy on future inputs, downstream operations or a whole model.",
        reference: "independent_scalar_f64_on_original_f32_inputs",
        lhs_shape: [m, k],
        rhs_shape: [k, n],
        tolerance,
        fallback_policy: fallback,
        config,
        requested_modes: candidates.to_vec(),
        attempts: Vec::new(),
        selected: Selection::Rejected,
        reference_input_f64_payload_bytes: reference_inputs,
        reference_output_f64_payload_bytes: reference_output,
        memory_note: "Reference payload sizes are separate from each kernel's input/output backing payload. Calibration additionally materializes reference and candidate comparison outputs; not an observed memory peak.",
    };
    for (index, &mode) in candidates.iter().enumerate() {
        let (output, detail) = attempt(lhs, rhs, &reference, mode, false, tolerance, config)?;
        let passes = detail.metrics.passed;
        report.attempts.push(detail);
        if passes {
            report.selected = Selection::Candidate { index, mode };
            return Ok(CalibrationResult {
                output: Some(output),
                report,
            });
        }
    }
    if fallback == FallbackPolicy::TryDenseF32 && !seen.contains(&PrecisionMode::DenseF32) {
        let (output, detail) = attempt(
            lhs,
            rhs,
            &reference,
            PrecisionMode::DenseF32,
            true,
            tolerance,
            config,
        )?;
        let passes = detail.metrics.passed;
        report.attempts.push(detail);
        if passes {
            report.selected = Selection::FallbackDenseF32;
            return Ok(CalibrationResult {
                output: Some(output),
                report,
            });
        }
    }
    Ok(CalibrationResult {
        output: None,
        report,
    })
}
