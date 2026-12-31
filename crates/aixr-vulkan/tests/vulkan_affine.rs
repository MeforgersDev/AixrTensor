//! Actual native Vulkan stable logsumexp and affine normalization tests.
use aixr_core::{ops, Tensor};
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, Error, RowReduction, VulkanBackend,
};
fn backend() -> VulkanBackend {
    let i = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|x| x.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devices = enumerate_devices().unwrap();
    let dev = &devices[i];
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(i, dev.uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "native adapter {} {:?} uuid={:02x?}",
        gpu.info().name,
        gpu.info().kind,
        gpu.info().uuid
    );
    gpu
}
fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 17 + seed * 29) % 127) as f32 - 63.) / 23.)
        .collect()
}
fn lse_ref(row: &[f32]) -> f64 {
    if row.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let m = row
        .iter()
        .map(|v| f64::from(*v))
        .fold(f64::NEG_INFINITY, f64::max);
    if m.is_infinite() {
        m
    } else {
        m + row
            .iter()
            .map(|v| (f64::from(*v) - m).exp())
            .sum::<f64>()
            .ln()
    }
}
fn near(actual: &[f32], expected: &[f64], atol: f64, rtol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "index {i}: expected NaN, got {a}");
        } else if (e as f32).is_infinite() {
            assert_eq!(a, e as f32, "index {i}");
        } else {
            assert!(
                a.is_finite() && (f64::from(a) - e).abs() <= atol + rtol * e.abs(),
                "index {i}: {a} vs {e}"
            );
        }
    }
}
fn exact(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan());
        } else {
            assert_eq!(a.to_bits(), e.to_bits(), "index {i}: {a} vs {e}");
        }
    }
}
/// Independent F64 two-pass normalization, not GPU's scaled Welford.
fn norm_ref(
    x: &[f32],
    epsilon: f32,
    rms: bool,
    scale: Option<&[f32]>,
    bias: Option<&[f32]>,
) -> Vec<f64> {
    if x.iter().any(|v| !v.is_finite()) {
        return vec![f64::NAN; x.len()];
    }
    let mean = if rms {
        0.
    } else {
        x.iter().map(|&v| f64::from(v)).sum::<f64>() / x.len() as f64
    };
    let variance = x
        .iter()
        .map(|v| (f64::from(*v) - mean).powi(2))
        .sum::<f64>()
        / x.len() as f64;
    let denom = (variance + f64::from(epsilon)).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let mut y = (f64::from(v) - mean) / denom;
            if let Some(s) = scale {
                y *= f64::from(s[i]);
            }
            if let Some(b) = bias {
                y += f64::from(b[i]);
            }
            y
        })
        .collect()
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn logsumexp_varied_widths_and_extreme_logits_match_independent_and_core() {
    let gpu = backend();
    for cols in [1, 3, 17, 65, 129, 4097] {
        let rows = 3;
        let mut a = data(rows * cols, 3);
        for v in &mut a[0..cols] {
            *v += 1000.;
        }
        for v in &mut a[cols..2 * cols] {
            *v -= 1000.;
        }
        let input = gpu.upload(&a).unwrap();
        let out = gpu.logsumexp_rows_buffer(&input, rows, cols).unwrap();
        let actual = gpu.download(&out).unwrap();
        let expected = a.chunks_exact(cols).map(lse_ref).collect::<Vec<_>>();
        near(&actual, &expected, 2e-5, 2e-6);
        let cpu = ops::logsumexp(&Tensor::from_f32(a, &[rows, cols]).unwrap(), &[1], false)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        near(
            &actual,
            &cpu.into_iter().map(f64::from).collect::<Vec<_>>(),
            3e-5,
            2e-6,
        );
    }
    let extremes = [
        -f32::MAX,
        f32::MAX,
        f32::MAX,
        -f32::MAX,
        -f32::MAX,
        -f32::MAX,
    ];
    let input = gpu.upload(&extremes).unwrap();
    let out = gpu
        .reduce_rows_buffer(&input, 2, 3, RowReduction::LogSumExp)
        .unwrap();
    exact(&gpu.download(&out).unwrap(), &[f32::MAX, -f32::MAX]);
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn logsumexp_nonfinite_zero_singletons_and_empty() {
    let gpu = backend();
    let a = [
        f32::NAN,
        f32::INFINITY,
        0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        -0.,
        -0.,
        f32::NEG_INFINITY,
    ];
    let input = gpu.upload(&a).unwrap();
    let actual = gpu
        .download(&gpu.logsumexp_rows_buffer(&input, 4, 3).unwrap())
        .unwrap();
    near(
        &actual,
        &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 2f64.ln()],
        1e-6,
        1e-6,
    );
    assert_eq!(actual[0].to_bits(), 0x7fc00000);
    let a = [
        -0.,
        0.,
        f32::from_bits(1),
        f32::from_bits(0x80000001),
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::NAN,
    ];
    let input = gpu.upload(&a).unwrap();
    let actual = gpu
        .download(&gpu.logsumexp_rows_buffer(&input, 7, 1).unwrap())
        .unwrap();
    exact(&actual, &[0., 0., a[2], a[3], a[4], a[5], a[6]]);
    let empty = gpu.upload(&[]).unwrap();
    exact(
        &gpu.download(&gpu.logsumexp_rows_buffer(&empty, 3, 0).unwrap())
            .unwrap(),
        &[f32::NEG_INFINITY; 3],
    );
    assert!(gpu.logsumexp_rows_buffer(&empty, 0, 7).unwrap().is_empty());
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn affine_layer_rms_varied_widths_and_optional_operands_match_math() {
    let gpu = backend();
    let eps = 1e-5f32;
    for cols in [1, 3, 17, 65, 129, 4097] {
        let rows = 3;
        let a = data(rows * cols, 1);
        let s = data(cols, 2);
        let b = data(cols, 3);
        let ag = gpu.upload(&a).unwrap();
        let sg = gpu.upload(&s).unwrap();
        let bg = gpu.upload(&b).unwrap();
        let cpu_a = Tensor::from_f32(a.clone(), &[rows, cols]).unwrap();
        let cpu_s = Tensor::from_f32(s.clone(), &[cols]).unwrap();
        let cpu_b = Tensor::from_f32(b.clone(), &[cols]).unwrap();
        for (scale, bias) in [(true, true), (true, false), (false, true), (false, false)] {
            let out = gpu
                .layer_norm_rows_affine_buffer(
                    &ag,
                    rows,
                    cols,
                    eps,
                    scale.then_some(&sg),
                    bias.then_some(&bg),
                )
                .unwrap();
            let actual = gpu.download(&out).unwrap();
            let expected = a
                .chunks_exact(cols)
                .flat_map(|r| {
                    norm_ref(
                        r,
                        eps,
                        false,
                        scale.then_some(s.as_slice()),
                        bias.then_some(b.as_slice()),
                    )
                })
                .collect::<Vec<_>>();
            near(&actual, &expected, 2e-5, 2e-5);
            let cpu = ops::layer_norm(
                &cpu_a,
                1,
                f64::from(eps),
                scale.then_some(&cpu_s),
                bias.then_some(&cpu_b),
            )
            .unwrap();
            near(
                &actual,
                &cpu.to_vec_f32()
                    .unwrap()
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>(),
                2e-5,
                3e-5,
            );
        }
        for scale in [true, false] {
            let out = gpu
                .rms_norm_rows_affine_buffer(&ag, rows, cols, eps, scale.then_some(&sg))
                .unwrap();
            let actual = gpu.download(&out).unwrap();
            let expected = a
                .chunks_exact(cols)
                .flat_map(|r| norm_ref(r, eps, true, scale.then_some(s.as_slice()), None))
                .collect::<Vec<_>>();
            near(&actual, &expected, 2e-5, 2e-5);
            let cpu = ops::rms_norm(&cpu_a, 1, f64::from(eps), scale.then_some(&cpu_s)).unwrap();
            near(
                &actual,
                &cpu.to_vec_f32()
                    .unwrap()
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>(),
                2e-5,
                3e-5,
            );
        }
    }
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn affine_special_values_and_constant_large_rows() {
    let gpu = backend();
    let a = [
        0.,
        -0.,
        1.,
        -1.,
        f32::NAN,
        4.,
        5.,
        6.,
        f32::MAX,
        f32::MAX,
        f32::MAX,
        f32::MAX,
    ];
    let s = [f32::INFINITY, -2., 0., -1.];
    let b = [0., -0., f32::NEG_INFINITY, 3.];
    let ag = gpu.upload(&a).unwrap();
    let sg = gpu.upload(&s).unwrap();
    let bg = gpu.upload(&b).unwrap();
    let cpu_a = Tensor::from_f32(a.to_vec(), &[3, 4]).unwrap();
    let cpu_s = Tensor::from_f32(s.to_vec(), &[4]).unwrap();
    let cpu_b = Tensor::from_f32(b.to_vec(), &[4]).unwrap();
    let eps = 1e-5f32;
    let out = gpu
        .layer_norm_rows_affine_buffer(&ag, 3, 4, eps, Some(&sg), Some(&bg))
        .unwrap();
    let actual = gpu.download(&out).unwrap();
    let cpu = ops::layer_norm(&cpu_a, 1, f64::from(eps), Some(&cpu_s), Some(&cpu_b))
        .unwrap()
        .to_vec_f32()
        .unwrap();
    near(
        &actual,
        &cpu.iter().copied().map(f64::from).collect::<Vec<_>>(),
        2e-6,
        2e-6,
    );
    assert!(actual[4..8].iter().all(|v| v.is_nan()));
    exact(&actual[8..], &cpu[8..]);
    let a = [-0., 0., -1., 1.];
    let s = [1., -2., f32::INFINITY, f32::NEG_INFINITY];
    let ag = gpu.upload(&a).unwrap();
    let sg = gpu.upload(&s).unwrap();
    let out = gpu
        .rms_norm_rows_affine_buffer(&ag, 1, 4, eps, Some(&sg))
        .unwrap();
    exact(
        &gpu.download(&out).unwrap(),
        &[-0., -0., f32::NEG_INFINITY, f32::NEG_INFINITY],
    );
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn affine_limits_empty_context_and_resident_chain() {
    let gpu = backend();
    let a = gpu.upload(&[1., 2., 3., 4., 5., 6.]).unwrap();
    let s = gpu.upload(&[2., 1., -1.]).unwrap();
    let b = gpu.upload(&[1., 0., -2.]).unwrap();
    let before = gpu.stats();
    let y = gpu
        .layer_norm_rows_affine_buffer(&a, 2, 3, 1e-5, Some(&s), Some(&b))
        .unwrap();
    let z = gpu.logsumexp_rows_buffer(&y, 2, 3).unwrap();
    let after = gpu.stats();
    assert_eq!(after.dispatches - before.dispatches, 2);
    assert_eq!(
        after.parameter_upload_bytes - before.parameter_upload_bytes,
        48
    );
    assert_eq!(after.download_bytes, before.download_bytes);
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    let actual = gpu.download(&z).unwrap();
    let core_x = Tensor::from_f32(vec![1., 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
    let core_s = Tensor::from_f32(vec![2., 1., -1.], &[3]).unwrap();
    let core_b = Tensor::from_f32(vec![1., 0., -2.], &[3]).unwrap();
    let core =
        ops::layer_norm(&core_x, 1, f64::from(1e-5f32), Some(&core_s), Some(&core_b)).unwrap();
    let expected = ops::logsumexp(&core, &[1], false)
        .unwrap()
        .to_vec_f64()
        .unwrap();
    near(&actual, &expected, 2e-6, 2e-6);
    let empty = gpu.upload(&[]).unwrap();
    assert!(gpu
        .layer_norm_rows_affine_buffer(&empty, 0, 3, 1e-5, Some(&s), Some(&b))
        .unwrap()
        .is_empty());
    assert!(matches!(
        gpu.rms_norm_rows_affine_buffer(&empty, 0, 3, 1e-5, Some(&empty)),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        gpu.layer_norm_rows_affine_buffer(&empty, 2, 0, 1e-5, None, None),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        gpu.layer_norm_rows_affine_buffer(&a, 2, 3, 0., Some(&s), Some(&b)),
        Err(Error::InvalidShape(_))
    ));
    let other = backend();
    let foreign = other.upload(&[1., 1., 1.]).unwrap();
    assert!(matches!(
        gpu.layer_norm_rows_affine_buffer(&a, 2, 3, 1e-5, Some(&foreign), None),
        Err(Error::ForeignBuffer)
    ));
    eprintln!("resident affine/lse before={before:?} after={after:?}");
}
