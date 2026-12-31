use aixr_bench::{
    compare, elementwise_chain_f64, matmul_f64, row_sum_f64, run_benchmark, run_conformance,
    BenchError, Config, MemoryEstimate, PreparedCase, TimingStats, Workload,
};
use aixr_core::{DType, Tensor};

fn config(workload: Workload, dtype: DType) -> Config {
    Config {
        workload,
        dtype,
        seed: 42,
        warmup: 0,
        samples: 2,
    }
}

#[test]
fn independent_oracles_known_math_fixtures() {
    assert_eq!(
        matmul_f64(
            &[1., 2., 3., -1., 0., 2.],
            &[2., -1., 0., 3., -2., 1.],
            2,
            2,
            3
        )
        .unwrap(),
        vec![-4., 8., -6., 3.]
    );
    assert_eq!(
        row_sum_f64(&[1., -2., 3., 0., 0., 1.], 2, 3).unwrap(),
        vec![2., 1.]
    );
    assert_eq!(
        elementwise_chain_f64(&[1., -2., 0.5], &[2., 1., -0.5], &[-1., -2., 4.]).unwrap(),
        vec![0., 2., 0.]
    );
    assert_eq!(matmul_f64(&[], &[], 2, 3, 0).unwrap(), vec![0.; 6]);
    assert_eq!(row_sum_f64(&[], 3, 0).unwrap(), vec![0.; 3]);
    assert!(elementwise_chain_f64(&[f64::NAN], &[1.], &[1.]).unwrap()[0].is_nan());
    assert!(matmul_f64(&[1.], &[2.], 2, 2, 2).is_err());
    assert!(row_sum_f64(&[1.], 2, 2).is_err());
    assert!(elementwise_chain_f64(&[1.], &[], &[0.]).is_err());
}

#[test]
fn reproducible_inputs_and_fingerprint() {
    let c = config(Workload::Matmul { m: 5, n: 3, k: 7 }, DType::F32);
    let a = PreparedCase::new(c.clone()).unwrap();
    let b = PreparedCase::new(c.clone()).unwrap();
    assert_eq!(a.input_fingerprint(), b.input_fingerprint());
    assert_eq!(
        a.execute_reference().unwrap(),
        b.execute_reference().unwrap()
    );
    for (a, b) in a.input_tensors().zip(b.input_tensors()) {
        assert_eq!(a.to_vec_f32().unwrap(), b.to_vec_f32().unwrap());
        for value in a.to_vec_f64().unwrap() {
            assert!((-1.0..=1.0).contains(&value));
            assert_eq!(value, f64::from(value as f32));
        }
    }
    let changed = PreparedCase::new(Config { seed: 43, ..c }).unwrap();
    assert_ne!(a.input_fingerprint(), changed.input_fingerprint());
}

#[test]
fn both_dtypes_conform_for_odd_rectangular_and_empty_shapes() {
    let workloads = [
        Workload::Matmul { m: 1, n: 3, k: 5 },
        Workload::Matmul {
            m: 33,
            n: 35,
            k: 31,
        },
        Workload::Matmul { m: 3, n: 7, k: 0 },
        Workload::Matmul { m: 0, n: 7, k: 4 },
        Workload::Matmul { m: 3, n: 0, k: 4 },
        Workload::ReduceRows { rows: 7, cols: 129 },
        Workload::ReduceRows { rows: 3, cols: 0 },
        Workload::ReduceRows { rows: 0, cols: 3 },
        Workload::Elementwise { elements: 1027 },
        Workload::Elementwise { elements: 0 },
    ];
    for dtype in [DType::F32, DType::F64] {
        for workload in &workloads {
            let report = run_conformance(config(workload.clone(), dtype)).unwrap();
            assert!(
                report.comparison.passed,
                "{dtype:?}, {workload:?}: {:?}",
                report.comparison
            );
            assert_eq!(report.comparison.violations, 0);
            assert_eq!(
                report.comparison.elements,
                workload.output_elements().unwrap()
            );
            assert_eq!(report.candidate_dtype, dtype.to_string());
            assert_eq!(report.reference_dtype, "f64");
        }
    }
}

#[test]
fn precomputed_tolerance_rejects_corrupted_output() {
    let case =
        PreparedCase::new(config(Workload::Matmul { m: 2, n: 3, k: 5 }, DType::F32)).unwrap();
    assert!(case.conformance().unwrap().passed);
    let wrong = Tensor::full(&[2, 3], DType::F32, 10_000.0).unwrap();
    let c = case.compare_output(&wrong).unwrap();
    assert!(!c.passed);
    assert_eq!(c.violations, 6);
    assert_eq!(c.first_violation_index, Some(0));
    assert!(case
        .compare_output(&Tensor::ones(&[6], DType::F32).unwrap())
        .is_err());
    assert!(case
        .compare_output(&Tensor::ones(&[2, 3], DType::F64).unwrap())
        .is_err());
}

#[test]
fn comparison_metrics_and_limits() {
    let result = compare(&[1., 2., 3.], &[1., 2.125, 2.75], &[0., 0.125, 0.2]).unwrap();
    assert!(!result.passed);
    assert_eq!(result.violations, 1);
    assert_eq!(result.worst_abs_index, Some(2));
    assert_eq!(result.first_violation_index, Some(2));
    assert_eq!(result.max_abs_error, 0.25);
    assert!(
        (result.relative_l2_error - (0.125_f64.powi(2) + 0.25_f64.powi(2)).sqrt() / 14_f64.sqrt())
            .abs()
            < 1e-15
    );
    assert!(compare(&[1.], &[1., 2.], &[0.]).is_err());
    assert!(compare(&[1.], &[f64::NAN], &[0.]).is_err());
    assert!(compare(&[1.], &[1.], &[-1.]).is_err());
    assert!(
        compare(&[1e200, -1e200], &[1e200 + 1e190, -1e200], &[2e190, 0.])
            .unwrap()
            .relative_l2_error
            .is_finite()
    );
    let empty = compare(&[], &[], &[]).unwrap();
    assert!(empty.passed);
    assert_eq!(empty.elements, 0);
    assert_eq!(empty.worst_abs_index, None);
}

#[test]
fn stats_even_odd_median_nearest_rank_and_overflow_safety() {
    let s = TimingStats::from_samples(vec![10, 2, 8, 4]).unwrap();
    assert_eq!(s.samples_ns, vec![10, 2, 8, 4]);
    assert_eq!(s.min_ns, 2);
    assert_eq!(s.max_ns, 10);
    assert_eq!(s.median_ns, 6.0);
    assert_eq!(s.p95_ns, 10);
    assert_eq!(s.mean_ns, 6.0);
    assert!((s.population_stddev_ns - 10.0_f64.sqrt()).abs() < 1e-15);
    let s = TimingStats::from_samples((1..=20).rev().collect()).unwrap();
    assert_eq!(s.p95_ns, 19);
    assert_eq!(s.median_ns, 10.5);
    let s = TimingStats::from_samples(vec![9, 0, 4]).unwrap();
    assert_eq!(s.median_ns, 4.0);
    let s = TimingStats::from_samples(vec![u64::MAX - 1, u64::MAX]).unwrap();
    assert!(s.median_ns.is_finite());
    assert!(TimingStats::from_samples(vec![]).is_err());
}

#[test]
fn payload_lower_bound_memory_estimates() {
    let case = Workload::Matmul { m: 2, n: 4, k: 3 };
    let mem = MemoryEstimate::for_workload(&case, DType::F32).unwrap();
    assert_eq!(mem.candidate_input_bytes, 18 * 4);
    assert_eq!(mem.candidate_output_bytes, 8 * 4);
    assert_eq!(mem.candidate_io_lower_bound_bytes, 26 * 4);
    assert_eq!(mem.reference_input_f64_bytes, 18 * 8);
    assert_eq!(mem.reference_output_f64_bytes, 8 * 8);
    assert_eq!(mem.reference_io_lower_bound_bytes, 26 * 8);
    assert!(mem.method.contains("Not measured peak"));
    assert!(MemoryEstimate::for_workload(
        &Workload::Elementwise {
            elements: usize::MAX
        },
        DType::F64
    )
    .is_err());
}

#[test]
fn resource_bounds_reject_before_fixture_allocation() {
    let c = Config::default();
    assert!(matches!(
        Config {
            samples: 0,
            ..c.clone()
        }
        .validate(),
        Err(BenchError::InvalidConfig(_))
    ));
    assert!(Config {
        samples: 1001,
        ..c.clone()
    }
    .validate()
    .is_err());
    assert!(Config {
        warmup: 101,
        ..c.clone()
    }
    .validate()
    .is_err());
    assert!(Config {
        workload: Workload::ReduceRows {
            rows: usize::MAX,
            cols: 0
        },
        ..c.clone()
    }
    .validate()
    .is_err());
    assert!(Config {
        workload: Workload::Elementwise { elements: 1000001 },
        ..c.clone()
    }
    .validate()
    .is_err());
    assert!(Config {
        workload: Workload::Matmul {
            m: 512,
            n: 512,
            k: 512
        },
        ..c
    }
    .validate()
    .is_err());
}

#[test]
fn native_cpu_benchmark_collected_real_samples_and_serializes() {
    for workload in [
        Workload::Matmul { m: 4, n: 5, k: 3 },
        Workload::ReduceRows { rows: 4, cols: 9 },
        Workload::Elementwise { elements: 53 },
    ] {
        let c = Config {
            warmup: 1,
            samples: 3,
            ..config(workload, DType::F32)
        };
        let report = run_benchmark(c).unwrap();
        assert!(report.conformance.comparison.passed);
        assert_eq!(report.reference.samples_ns.len(), 3);
        assert_eq!(report.candidate.samples_ns.len(), 3);
        assert!(report.reference.min_ns <= report.reference.p95_ns);
        assert!(report.candidate.max_ns >= report.candidate.p95_ns);
        assert_eq!(report.timing_unit, "nanoseconds");
        let json: serde_json::Value = serde_json::from_str(&report.to_json().unwrap()).unwrap();
        assert_eq!(
            json["conformance"]["candidate_engine"],
            "aixr-core-native-cpu"
        );
        assert_eq!(json["conformance"]["reference_dtype"], "f64");
        assert_eq!(json["samples_per_engine"], 3);
        assert_eq!(json["candidate"]["samples_ns"].as_array().unwrap().len(), 3);
        let csv = report.to_csv();
        let mut lines = csv.lines();
        let columns = lines.next().unwrap().split(',').count();
        let rows: Vec<_> = lines.collect();
        assert_eq!(rows.len(), 2);
        for row in rows {
            assert_eq!(row.split(',').count(), columns);
        }
    }
}
