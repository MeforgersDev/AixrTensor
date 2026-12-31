//! Actual Vulkan row operations. These cases are ignored by ordinary CPU-only
//! cargo test; run them explicitly with a selected ICD. Software Vulkan is
//! useful correctness evidence, not physical GPU qualification.
use aixr_vulkan::{AdapterKind, AdapterPolicy, Error, RowReduction, VulkanBackend};

fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().expect("invalid AIXR_VULKAN_DEVICE"))
        .unwrap_or(0);
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new(index, policy).expect("real Vulkan device required");
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "row kernels on {} ({:?}), vendor={:#x}, device={:#x}, uuid={:02x?}",
        gpu.info().name,
        gpu.info().kind,
        gpu.info().vendor_id,
        gpu.info().device_id,
        gpu.info().uuid
    );
    gpu
}

fn values_match(actual: &[f32], expected: &[f64], atol: f64, rtol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let rounded = e as f32;
        if rounded.is_nan() {
            assert!(a.is_nan(), "entry {i}: expected NaN, got {a}");
        } else if rounded.is_infinite() {
            assert_eq!(a, rounded, "entry {i}: infinity classification");
        } else {
            let err = (f64::from(a) - e).abs();
            assert!(
                err <= atol + rtol * e.abs(),
                "entry {i}: actual {a}, expected {e}, abs error {err}, tolerance {}",
                atol + rtol * e.abs()
            );
        }
    }
}

fn finite_fixture(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| ((i * 31 % 65) as f32 - 32.0) / 8.0)
        .collect()
}

fn reduce_oracle(row: &[f32], op: RowReduction) -> f64 {
    match op {
        RowReduction::Sum => row.iter().map(|&x| f64::from(x)).sum(),
        RowReduction::Mean => row.iter().map(|&x| f64::from(x)).sum::<f64>() / row.len() as f64,
        RowReduction::Max => row
            .iter()
            .map(|&x| f64::from(x))
            .fold(f64::NEG_INFINITY, f64::max),
        RowReduction::Min => row
            .iter()
            .map(|&x| f64::from(x))
            .fold(f64::INFINITY, f64::min),
        RowReduction::LogSumExp => {
            let m = row
                .iter()
                .map(|&x| f64::from(x))
                .fold(f64::NEG_INFINITY, f64::max);
            if m.is_infinite() {
                m
            } else {
                m + row
                    .iter()
                    .map(|&x| (f64::from(x) - m).exp())
                    .sum::<f64>()
                    .ln()
            }
        }
    }
}
fn probability_oracle(row: &[f32], logarithmic: bool) -> Vec<f64> {
    if row.iter().any(|v| v.is_nan()) {
        return vec![f64::NAN; row.len()];
    }
    let maximum = row
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    if maximum == f64::NEG_INFINITY {
        return vec![f64::NAN; row.len()];
    }
    if maximum == f64::INFINITY {
        let count = row.iter().filter(|&&v| v == f32::INFINITY).count() as f64;
        return row
            .iter()
            .map(|&v| match (v == f32::INFINITY, logarithmic) {
                (true, true) => -count.ln(),
                (true, false) => 1.0 / count,
                (false, true) => f64::NEG_INFINITY,
                (false, false) => 0.0,
            })
            .collect();
    }
    let shifted = row.iter().map(|&x| f64::from(x) - maximum);
    let denom: f64 = shifted.clone().map(f64::exp).sum();
    shifted
        .map(|v| {
            if logarithmic {
                v - denom.ln()
            } else {
                v.exp() / denom
            }
        })
        .collect()
}
fn norm_oracle(row: &[f32], epsilon: f32, rms: bool) -> Vec<f64> {
    if row.iter().any(|x| !x.is_finite()) {
        return vec![f64::NAN; row.len()];
    }
    // Independent direct two-pass F64 reference. F64 can square every finite
    // F32 value without overflow, so no GPU scaling logic is shared.
    let mean = if rms {
        0.0
    } else {
        row.iter().map(|&x| f64::from(x)).sum::<f64>() / row.len() as f64
    };
    let variance = row
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / row.len() as f64;
    let denom = (variance + f64::from(epsilon)).sqrt();
    row.iter().map(|&x| (f64::from(x) - mean) / denom).collect()
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn reduction_varied_shapes_and_multi_iteration_lanes() {
    let gpu = backend();
    for cols in [1, 3, 63, 64, 65, 129, 257, 1025, 4097] {
        let rows = 3;
        let data = finite_fixture(rows, cols);
        let input = gpu.upload(&data).unwrap();
        for op in [
            RowReduction::Sum,
            RowReduction::Mean,
            RowReduction::Max,
            RowReduction::Min,
            RowReduction::LogSumExp,
        ] {
            let output = gpu.reduce_rows_buffer(&input, rows, cols, op).unwrap();
            let expected = data
                .chunks_exact(cols)
                .map(|row| reduce_oracle(row, op))
                .collect::<Vec<_>>();
            values_match(&gpu.download(&output).unwrap(), &expected, 2e-4, 3e-6);
        }
    }
    assert_eq!(gpu.stats().dispatches, 45);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn reduction_nonfinite_signed_zero_and_large_finite_contract() {
    let gpu = backend();
    let data = [
        1.0,
        f32::NAN,
        2.0,
        f32::INFINITY,
        3.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        1.0,
        2.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        1.0,
        -0.0,
        0.0,
        -0.0,
        f32::MAX,
        f32::MAX,
        f32::MAX,
    ];
    let input = gpu.upload(&data).unwrap();
    let sum = gpu
        .download(
            &gpu.reduce_rows_buffer(&input, 6, 3, RowReduction::Sum)
                .unwrap(),
        )
        .unwrap();
    values_match(
        &sum,
        &[
            f64::NAN,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            f64::INFINITY,
        ],
        0.0,
        0.0,
    );
    assert_eq!(sum[0].to_bits(), 0x7fc00000);
    assert_eq!(sum[1].to_bits(), 0x7fc00000);
    let mean = gpu
        .download(
            &gpu.reduce_rows_buffer(&input, 6, 3, RowReduction::Mean)
                .unwrap(),
        )
        .unwrap();
    values_match(
        &mean,
        &[
            f64::NAN,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            f64::from(f32::MAX),
        ],
        0.0,
        0.0,
    );
    let max = gpu
        .download(
            &gpu.reduce_rows_buffer(&input, 6, 3, RowReduction::Max)
                .unwrap(),
        )
        .unwrap();
    let min = gpu
        .download(
            &gpu.reduce_rows_buffer(&input, 6, 3, RowReduction::Min)
                .unwrap(),
        )
        .unwrap();
    values_match(
        &max,
        &[
            f64::NAN,
            f64::INFINITY,
            f64::INFINITY,
            1.0,
            0.0,
            f64::from(f32::MAX),
        ],
        0.0,
        0.0,
    );
    values_match(
        &min,
        &[
            f64::NAN,
            f64::NEG_INFINITY,
            1.0,
            f64::NEG_INFINITY,
            -0.0,
            f64::from(f32::MAX),
        ],
        0.0,
        0.0,
    );
    assert_eq!(max[4].to_bits(), 0.0f32.to_bits());
    assert_eq!(min[4].to_bits(), (-0.0f32).to_bits());
    let cancelled = gpu
        .upload(&[f32::MAX, f32::MAX, -f32::MAX, -f32::MAX])
        .unwrap();
    assert_eq!(
        gpu.download(
            &gpu.reduce_rows_buffer(&cancelled, 1, 4, RowReduction::Sum)
                .unwrap()
        )
        .unwrap(),
        [0.0]
    );
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn softmax_log_softmax_varied_widths_stable_probability() {
    let gpu = backend();
    for cols in [1, 3, 63, 64, 65, 129, 257, 1025, 4097] {
        let rows = 3;
        let data = finite_fixture(rows, cols);
        let input = gpu.upload(&data).unwrap();
        let probabilities = gpu.softmax_rows_buffer(&input, rows, cols).unwrap();
        let log_probabilities = gpu.log_softmax_rows_buffer(&input, rows, cols).unwrap();
        // Keep normalized values resident and reduce probability rows without
        // readback or host reconstruction.
        let row_sums = gpu
            .reduce_rows_buffer(&probabilities, rows, cols, RowReduction::Sum)
            .unwrap();
        values_match(
            &gpu.download(&row_sums).unwrap(),
            &vec![1.0; rows],
            2e-6,
            2e-6,
        );
        let expected = data
            .chunks_exact(cols)
            .flat_map(|row| probability_oracle(row, false))
            .collect::<Vec<_>>();
        let expected_log = data
            .chunks_exact(cols)
            .flat_map(|row| probability_oracle(row, true))
            .collect::<Vec<_>>();
        values_match(
            &gpu.download(&probabilities).unwrap(),
            &expected,
            2e-7,
            5e-6,
        );
        values_match(
            &gpu.download(&log_probabilities).unwrap(),
            &expected_log,
            2e-5,
            3e-6,
        );
    }
    let data = [
        10_000.0,
        10_001.0,
        9_998.0,
        f32::MAX,
        -f32::MAX,
        f32::MAX,
        -1000.0,
        0.0,
        1.0,
        -1000.0,
        -1001.0,
        -999.0,
        f32::MAX,
        f32::MAX,
        f32::MAX,
    ];
    let input = gpu.upload(&data).unwrap();
    let p = gpu
        .download(&gpu.softmax_rows_buffer(&input, 5, 3).unwrap())
        .unwrap();
    let logs = gpu
        .download(&gpu.log_softmax_rows_buffer(&input, 5, 3).unwrap())
        .unwrap();
    let expected = data
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|row| probability_oracle(row, false))
        .collect::<Vec<_>>();
    let expected_log = data
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|row| probability_oracle(row, true))
        .collect::<Vec<_>>();
    values_match(&p, &expected, 1e-6, 3e-6);
    values_match(&logs, &expected_log, 2e-5, 3e-6);
    assert!(logs[6].is_finite() && logs[6] < -1000.0);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn softmax_nonfinite_policy_matches_reference() {
    let gpu = backend();
    let data = [
        f32::NAN,
        0.0,
        f32::INFINITY,
        f32::INFINITY,
        2.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        -3.0,
        0.0,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let input = gpu.upload(&data).unwrap();
    let p = gpu
        .download(&gpu.softmax_rows_buffer(&input, 5, 3).unwrap())
        .unwrap();
    let logs = gpu
        .download(&gpu.log_softmax_rows_buffer(&input, 5, 3).unwrap())
        .unwrap();
    let expected = data
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|row| probability_oracle(row, false))
        .collect::<Vec<_>>();
    let expected_log = data
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|row| probability_oracle(row, true))
        .collect::<Vec<_>>();
    values_match(&p, &expected, 2e-7, 3e-6);
    values_match(&logs, &expected_log, 2e-6, 3e-6);
    assert_eq!(&p[3..6], &[0.5, 0.0, 0.5]);
    assert_eq!(logs[4], f32::NEG_INFINITY);
    for value in p[..3].iter().chain(p[6..9].iter()) {
        assert_eq!(value.to_bits(), 0x7fc00000);
    }
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn layer_and_rms_norm_match_two_pass_f64() {
    let gpu = backend();
    for cols in [1, 3, 63, 64, 65, 129, 257, 1025] {
        let rows = 3;
        let data = finite_fixture(rows, cols);
        let input = gpu.upload(&data).unwrap();
        for epsilon in [1e-5f32, 1e-10f32, 1.0f32] {
            for rms in [false, true] {
                let output = if rms {
                    gpu.rms_norm_rows_buffer(&input, rows, cols, epsilon)
                } else {
                    gpu.layer_norm_rows_buffer(&input, rows, cols, epsilon)
                }
                .unwrap();
                let expected = data
                    .chunks_exact(cols)
                    .flat_map(|row| norm_oracle(row, epsilon, rms))
                    .collect::<Vec<_>>();
                values_match(&gpu.download(&output).unwrap(), &expected, 1e-5, 1e-5);
            }
        }
    }
    let data = [
        f32::MAX,
        -f32::MAX,
        f32::MAX,
        -f32::MAX,
        f32::MAX,
        f32::MAX,
        f32::MAX,
        f32::MAX,
        1.0e20f32,
        1.000001e20f32,
        1.000002e20f32,
        1.000003e20f32,
        0.0,
        -0.0,
        0.0,
        -0.0,
        f32::NAN,
        0.0,
        1.0,
        2.0,
        f32::INFINITY,
        0.0,
        -1.0,
        f32::NEG_INFINITY,
    ];
    let input = gpu.upload(&data).unwrap();
    for epsilon in [1e-5f32, f32::MIN_POSITIVE] {
        for rms in [false, true] {
            let output = if rms {
                gpu.rms_norm_rows_buffer(&input, 6, 4, epsilon)
            } else {
                gpu.layer_norm_rows_buffer(&input, 6, 4, epsilon)
            }
            .unwrap();
            let expected = data
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|row| norm_oracle(row, epsilon, rms))
                .collect::<Vec<_>>();
            values_match(&gpu.download(&output).unwrap(), &expected, 1e-5, 1e-5);
        }
    }
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn row_shapes_empty_lanes_and_typed_errors() {
    let gpu = backend();
    let empty = gpu.upload(&[]).unwrap();
    let before = gpu.stats();
    let sums = gpu
        .reduce_rows_buffer(&empty, 3, 0, RowReduction::Sum)
        .unwrap();
    let means = gpu
        .reduce_rows_buffer(&empty, 3, 0, RowReduction::Mean)
        .unwrap();
    assert_eq!(gpu.download(&sums).unwrap(), [0.0; 3]);
    assert!(gpu.download(&means).unwrap().iter().all(|v| v.is_nan()));
    assert!(matches!(
        gpu.reduce_rows_buffer(&empty, 3, 0, RowReduction::Max),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        gpu.reduce_rows_buffer(&empty, 3, 0, RowReduction::Min),
        Err(Error::InvalidShape(_))
    ));
    assert!(gpu.softmax_rows_buffer(&empty, 3, 0).unwrap().is_empty());
    assert!(gpu
        .log_softmax_rows_buffer(&empty, 0, 7)
        .unwrap()
        .is_empty());
    assert!(gpu
        .reduce_rows_buffer(&empty, 0, 0, RowReduction::Max)
        .unwrap()
        .is_empty());
    assert!(gpu
        .layer_norm_rows_buffer(&empty, 0, 0, 1e-5)
        .unwrap()
        .is_empty());
    assert!(matches!(
        gpu.layer_norm_rows_buffer(&empty, 3, 0, 1e-5),
        Err(Error::InvalidShape(_))
    ));
    let data = gpu.upload(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    assert!(matches!(
        gpu.softmax_rows_buffer(&data, 2, 3),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        gpu.reduce_rows_buffer(&data, u32::MAX as usize, 2, RowReduction::Sum),
        Err(Error::Overflow)
    ));
    for epsilon in [0.0, -1.0, f32::INFINITY, f32::NAN, f32::from_bits(1)] {
        assert!(matches!(
            gpu.rms_norm_rows_buffer(&data, 2, 2, epsilon),
            Err(Error::InvalidShape(_))
        ));
    }
    assert_eq!(gpu.stats().dispatches - before.dispatches, 2);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn full_device_resident_row_pipeline_has_measured_transfers() {
    let gpu = backend();
    let input = gpu.upload(&[-4.0, 2.0, 0.0, 7.0, 3.0, -2.0]).unwrap();
    let normalized = gpu.layer_norm_rows_buffer(&input, 2, 3, 1e-5).unwrap();
    let probabilities = gpu.softmax_rows_buffer(&normalized, 2, 3).unwrap();
    let sums = gpu
        .reduce_rows_buffer(&probabilities, 2, 3, RowReduction::Sum)
        .unwrap();
    let before = gpu.stats();
    assert_eq!(before.tensor_upload_bytes, 24);
    assert_eq!(before.parameter_upload_bytes, 48);
    assert_eq!(before.dispatches, 3);
    assert_eq!(before.download_bytes, 0);
    assert_eq!(before.submissions, 7);
    values_match(&gpu.download(&sums).unwrap(), &[1.0, 1.0], 2e-6, 2e-6);
    assert_eq!(gpu.stats().download_bytes, 8);
    eprintln!("row pipeline stats={:#?}", gpu.stats());
}
