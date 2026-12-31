use aixr_core::Tensor;
use aixr_precision::{
    calibrated_matmul, compare_outputs, FallbackPolicy, FloatFormat, MatmulConfig, NonfinitePolicy,
    PrecisionMode, Selection, Tolerance,
};

fn scalar_matrix(value: f32) -> Tensor {
    Tensor::from_f32(vec![value], &[1, 1]).unwrap()
}

#[test]
fn first_acceptable_candidate_is_chosen_in_caller_order() {
    let lhs = scalar_matrix(1.0 + 1.0 / 1024.0);
    let rhs = scalar_matrix(1.);
    let modes = [
        PrecisionMode::CompactBoth {
            lhs_format: FloatFormat::Bf16,
            rhs_format: FloatFormat::Bf16,
        },
        PrecisionMode::CompactBoth {
            lhs_format: FloatFormat::F16,
            rhs_format: FloatFormat::F16,
        },
        PrecisionMode::DenseF32,
    ];
    let c = calibrated_matmul(
        &lhs,
        &rhs,
        &modes,
        Tolerance::new(1e-5, 0.),
        FallbackPolicy::Reject,
        MatmulConfig::default(),
    )
    .unwrap();
    assert_eq!(
        c.report.selected,
        Selection::Candidate {
            index: 1,
            mode: modes[1]
        }
    );
    assert_eq!(c.report.attempts.len(), 2);
    assert!(!c.report.attempts[0].metrics.passed);
    assert!(c.report.attempts[1].metrics.passed);
    assert_eq!(
        c.output.unwrap().to_vec_f32().unwrap(),
        vec![1.0 + 1.0 / 1024.0]
    );
    assert!(c.report.scope.contains("supplied input matrices"));
    assert_eq!(
        c.report.attempts[1]
            .kernel
            .input_output_backing_payload_bytes,
        8
    );
}

#[test]
fn explicit_dense_fallback_is_only_accepted_if_it_passes_same_rule() {
    let lhs = scalar_matrix(1.000001);
    let rhs = scalar_matrix(1.);
    let modes = [PrecisionMode::CompactActivations {
        format: FloatFormat::F16,
    }];
    let result = calibrated_matmul(
        &lhs,
        &rhs,
        &modes,
        Tolerance::new(0., 0.),
        FallbackPolicy::TryDenseF32,
        MatmulConfig::default(),
    )
    .unwrap();
    assert_eq!(result.report.selected, Selection::FallbackDenseF32);
    assert_eq!(result.report.attempts.len(), 2);
    assert!(!result.report.attempts[0].metrics.passed);
    assert!(result.report.attempts[1].fallback);
    assert!(result.report.attempts[1].metrics.passed);
    assert_eq!(result.output.unwrap().to_vec_f32().unwrap(), vec![1.000001]);

    let rejected = calibrated_matmul(
        &lhs,
        &rhs,
        &modes,
        Tolerance::new(0., 0.),
        FallbackPolicy::Reject,
        MatmulConfig::default(),
    )
    .unwrap();
    assert_eq!(rejected.report.selected, Selection::Rejected);
    assert!(rejected.output.is_none());

    // Even FP32 may not meet a zero-error constraint against FP64.
    let a = scalar_matrix(1.1);
    let declined = calibrated_matmul(
        &a,
        &a,
        &[],
        Tolerance::new(0., 0.),
        FallbackPolicy::TryDenseF32,
        MatmulConfig::default(),
    )
    .unwrap();
    assert_eq!(declined.report.selected, Selection::Rejected);
    assert!(declined.output.is_none());
    assert_eq!(declined.report.attempts.len(), 1);
    assert!(!declined.report.attempts[0].metrics.passed);
}

#[test]
fn nonfinite_and_signed_zero_constraints_are_explicit() {
    let reference = [1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.];
    let candidate = [1., f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.];
    let reject = compare_outputs(&reference, &candidate, Tolerance::new(0., 0.)).unwrap();
    assert_eq!(reject.finite_pairs, 2);
    assert_eq!(reject.matching_nonfinite_categories, 3);
    assert_eq!(reject.rejected_matching_nonfinite, 3);
    assert!(!reject.passed);
    let allow = Tolerance {
        nonfinite: NonfinitePolicy::MatchCategories,
        ..Tolerance::new(0., 0.)
    };
    let matched = compare_outputs(&reference, &candidate, allow).unwrap();
    assert!(matched.passed);
    assert_eq!(matched.relative_l2_error, Some(0.));
    let signs = compare_outputs(
        &reference,
        &candidate,
        Tolerance {
            require_signed_zero_match: true,
            ..allow
        },
    )
    .unwrap();
    assert_eq!(signs.signed_zero_mismatches, 1);
    assert!(!signs.passed);
    let mismatch = compare_outputs(&[f64::INFINITY], &[f64::NEG_INFINITY], allow).unwrap();
    assert_eq!(mismatch.nonfinite_mismatches, 1);
    assert!(!mismatch.passed);
    let all_nonfinite = compare_outputs(
        &[f64::NAN],
        &[f64::NAN],
        Tolerance {
            max_relative_l2: Some(0.),
            ..allow
        },
    )
    .unwrap();
    assert_eq!(all_nonfinite.relative_l2_error, None);
    assert!(!all_nonfinite.passed);
    let empty = compare_outputs(
        &[],
        &[],
        Tolerance {
            max_relative_l2: Some(0.),
            ..allow
        },
    )
    .unwrap();
    assert!(empty.passed);
    assert_eq!(empty.relative_l2_error, Some(0.));
}

#[test]
fn l2_constraint_stable_norm_overflow_and_invalid_tolerance() {
    let result = compare_outputs(
        &[1., 1.],
        &[1.1, 1.1],
        Tolerance {
            max_relative_l2: Some(0.05),
            ..Tolerance::new(0.2, 0.)
        },
    )
    .unwrap();
    assert_eq!(result.violations, 0);
    assert_eq!(result.relative_l2_constraint_passed, Some(false));
    assert!(!result.passed);
    assert!((result.relative_l2_error.unwrap() - 0.1).abs() < 1e-15);
    let huge = compare_outputs(
        &[1e300, -1e300],
        &[1e300 + 1e290, -1e300],
        Tolerance::new(1e291, 0.),
    )
    .unwrap();
    assert!(huge.passed);
    assert!(huge.relative_l2_error.unwrap().is_finite());
    let overflow = compare_outputs(&[f64::MAX], &[-f64::MAX], Tolerance::new(0., 0.)).unwrap();
    assert!(overflow.metric_overflow);
    assert!(!overflow.passed);
    assert_eq!(overflow.max_absolute_error, None);
    assert!(compare_outputs(&[1.], &[1.], Tolerance::new(-1., 0.)).is_err());
    assert!(compare_outputs(&[1.], &[1.], Tolerance::new(0., f64::NAN)).is_err());
    assert!(compare_outputs(&[2.], &[2.], Tolerance::new(0., f64::MAX)).is_err());
    assert!(compare_outputs(&[1.], &[], Tolerance::new(0., 0.)).is_err());
}

#[test]
fn calibration_report_is_deterministic_and_duplicate_modes_rejected() {
    let lhs = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2]).unwrap();
    let rhs = Tensor::from_f32(vec![2., 0., 1., -1.], &[2, 2]).unwrap();
    let modes = [PrecisionMode::CompactWeights {
        format: FloatFormat::Bf16,
    }];
    let run = || {
        calibrated_matmul(
            &lhs,
            &rhs,
            &modes,
            Tolerance::new(0., 0.),
            FallbackPolicy::Reject,
            MatmulConfig::default(),
        )
        .unwrap()
    };
    let first = run();
    let second = run();
    assert_eq!(first.report, second.report);
    assert_eq!(
        serde_json::to_string(&first.report).unwrap(),
        serde_json::to_string(&second.report).unwrap()
    );
    assert_eq!(
        first.output.unwrap().to_vec_f32().unwrap(),
        vec![4., -2., 10., -4.]
    );
    assert_eq!(first.report.reference_input_f64_payload_bytes, 64);
    assert_eq!(first.report.reference_output_f64_payload_bytes, 32);
    assert!(calibrated_matmul(
        &lhs,
        &rhs,
        &[modes[0], modes[0]],
        Tolerance::new(0., 0.),
        FallbackPolicy::Reject,
        MatmulConfig::default()
    )
    .is_err());
}

#[test]
fn overflowed_fp32_candidate_cannot_pass_finite_reference() {
    let big = scalar_matrix(f32::MAX);
    let modes = [PrecisionMode::CompactBoth {
        lhs_format: FloatFormat::Bf16,
        rhs_format: FloatFormat::Bf16,
    }];
    let result = calibrated_matmul(
        &big,
        &big,
        &modes,
        Tolerance {
            nonfinite: NonfinitePolicy::MatchCategories,
            ..Tolerance::new(0., 0.01)
        },
        FallbackPolicy::TryDenseF32,
        MatmulConfig::default(),
    )
    .unwrap();
    assert_eq!(result.report.selected, Selection::Rejected);
    assert!(result.output.is_none());
    assert_eq!(result.report.attempts.len(), 2);
    assert!(result
        .report
        .attempts
        .iter()
        .all(|a| a.metrics.nonfinite_mismatches == 1));
}
