//! Actual native Vulkan IEEE compact storage and F32 matmul tests.
use aixr_core::Tensor;
use aixr_precision::{matmul, CompactTensor, FloatFormat, MatmulConfig, MatmulOperand};
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, Error, GpuCompactOperand, VulkanBackend,
};
fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devices = enumerate_devices().unwrap();
    let dev = &devices[index];
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, dev.uuid, policy).unwrap();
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
        .map(|i| (((i * 17 + seed * 29) % 127) as f32 - 63.) / 31.)
        .collect()
}
// Independent mathematical decoder (finite domain), no precision codec calls.
fn decode(bits: u16, format: FloatFormat) -> f64 {
    let (f, bias) = match format {
        FloatFormat::F16 => (10, 15),
        FloatFormat::Bf16 => (7, 127),
    };
    let sign = if bits & 0x8000 != 0 { -1. } else { 1. };
    let frac = bits & ((1 << f) - 1);
    let exp = (bits & 0x7fff) >> f;
    if exp == 0 {
        sign * f64::from(frac) * 2f64.powi(1 - bias - f)
    } else {
        sign * (1. + f64::from(frac) * 2f64.powi(-f)) * 2f64.powi(i32::from(exp) - bias)
    }
}
fn values(t: &CompactTensor) -> Vec<f64> {
    t.bits().iter().map(|&v| decode(v, t.format())).collect()
}
fn oracle(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.; m * n];
    for i in 0..m {
        for j in 0..n {
            for d in 0..k {
                c[i * n + j] += a[i * k + d] * b[d * n + j];
            }
        }
    }
    c
}
fn near(actual: &[f32], expected: &[f64], atol: f64, rtol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (f64::from(a) - e).abs() <= atol + rtol * e.abs(),
            "index {i}: {a} vs {e}"
        );
    }
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn rectangular_formats_odd_tails_match_independent_f64_and_cpu_f32() {
    let gpu = backend();
    for a_format in [FloatFormat::F16, FloatFormat::Bf16] {
        for b_format in [FloatFormat::F16, FloatFormat::Bf16] {
            for (m, k, n) in [
                (1, 1, 1),
                (3, 5, 7),
                (9, 17, 11),
                (2, 65, 9),
                (13, 31, 3),
                (1, 129, 1),
            ] {
                let a = CompactTensor::from_f32(a_format, &[m, k], &data(m * k, 1)).unwrap();
                let b = CompactTensor::from_f32(b_format, &[k, n], &data(k * n, 2)).unwrap();
                let da = gpu.upload_compact_tensor(&a).unwrap();
                let db = gpu.upload_compact_tensor(&b).unwrap();
                assert_eq!(da.packed_word_bytes(), (m * k).div_ceil(2) as u64 * 4);
                assert_eq!(db.payload_bytes(), (k * n * 2) as u64);
                let output = gpu
                    .compact_matmul_buffers(
                        GpuCompactOperand::Compact(&da),
                        GpuCompactOperand::Compact(&db),
                        m,
                        k,
                        n,
                    )
                    .unwrap();
                let result = gpu.download(&output).unwrap();
                near(
                    &result,
                    &oracle(&values(&a), &values(&b), m, k, n),
                    5e-5,
                    4e-6,
                );
                let cpu = matmul(
                    MatmulOperand::Compact(&a),
                    MatmulOperand::Compact(&b),
                    MatmulConfig::default(),
                )
                .unwrap()
                .tensor
                .to_vec_f32()
                .unwrap();
                assert_eq!(result, cpu);
            }
        }
    }
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn mixed_dense_compact_both_directions_and_vector() {
    let gpu = backend();
    let m = 3;
    let k = 5;
    let n = 7;
    let a = data(m * k, 3);
    let b = data(k * n, 4);
    let ac = CompactTensor::from_f32(FloatFormat::Bf16, &[m, k], &a).unwrap();
    let bc = CompactTensor::from_f32(FloatFormat::F16, &[k, n], &b).unwrap();
    let ad = gpu.upload(&a).unwrap();
    let bd = gpu.upload(&b).unwrap();
    let ag = gpu.upload_compact_tensor(&ac).unwrap();
    let bg = gpu.upload_compact_tensor(&bc).unwrap();
    for (lhs, rhs, expected) in [
        (
            GpuCompactOperand::F32(&ad),
            GpuCompactOperand::Compact(&bg),
            oracle(
                &a.iter().copied().map(f64::from).collect::<Vec<_>>(),
                &values(&bc),
                m,
                k,
                n,
            ),
        ),
        (
            GpuCompactOperand::Compact(&ag),
            GpuCompactOperand::F32(&bd),
            oracle(
                &values(&ac),
                &b.iter().copied().map(f64::from).collect::<Vec<_>>(),
                m,
                k,
                n,
            ),
        ),
    ] {
        near(
            &gpu.download(&gpu.compact_matmul_buffers(lhs, rhs, m, k, n).unwrap())
                .unwrap(),
            &expected,
            1e-5,
            2e-6,
        );
    }
    let vector = CompactTensor::from_f32(FloatFormat::F16, &[k], &b[..k]).unwrap();
    let vg = gpu.upload_compact_tensor(&vector).unwrap();
    let result = gpu
        .download(
            &gpu.compact_matvec_buffers(
                GpuCompactOperand::Compact(&ag),
                GpuCompactOperand::Compact(&vg),
                m,
                k,
            )
            .unwrap(),
        )
        .unwrap();
    near(
        &result,
        &oracle(&values(&ac), &values(&vector), m, k, 1),
        1e-6,
        1e-6,
    );
    let dense_cpu = Tensor::from_f32(a, &[m, k]).unwrap();
    let cpu = matmul(
        MatmulOperand::DenseF32(&dense_cpu),
        MatmulOperand::Compact(&bc),
        MatmulConfig::default(),
    )
    .unwrap();
    let result = gpu
        .download(
            &gpu.compact_matmul_buffers(
                GpuCompactOperand::F32(&ad),
                GpuCompactOperand::Compact(&bg),
                m,
                k,
                n,
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(result, cpu.tensor.to_vec_f32().unwrap());
}

#[test]
#[ignore = "requires native Vulkan ICD"]
fn exact_subnormal_half_and_large_finite_bfloat() {
    let gpu = backend();
    // F16 minimum and maximum subnormal, minimum normal, signed extremes.
    let a = CompactTensor::from_bits(
        FloatFormat::F16,
        &[5, 1],
        vec![0x0001, 0x03ff, 0x0400, 0x7bff, 0xfbff],
    )
    .unwrap();
    let b = CompactTensor::from_bits(FloatFormat::Bf16, &[1, 1], vec![0x3f80]).unwrap();
    let da = gpu.upload_compact_tensor(&a).unwrap();
    let db = gpu.upload_compact_tensor(&b).unwrap();
    near(
        &gpu.download(
            &gpu.compact_matmul_buffers(
                GpuCompactOperand::Compact(&da),
                GpuCompactOperand::Compact(&db),
                5,
                1,
                1,
            )
            .unwrap(),
        )
        .unwrap(),
        &values(&a),
        0.,
        0.,
    );
    let bf =
        CompactTensor::from_bits(FloatFormat::Bf16, &[3, 1], vec![0x0080, 0x7f7f, 0xff7f]).unwrap();
    let f16 = CompactTensor::from_bits(FloatFormat::F16, &[1, 1], vec![0x3c00]).unwrap();
    let bf = gpu.upload_compact_tensor(&bf).unwrap();
    let f16 = gpu.upload_compact_tensor(&f16).unwrap();
    let actual = gpu
        .download(
            &gpu.compact_matmul_buffers(
                GpuCompactOperand::Compact(&bf),
                GpuCompactOperand::Compact(&f16),
                3,
                1,
                1,
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(
        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0x00800000, 0x7f7f0000, 0xff7f0000]
    );
}

#[test]
#[ignore = "requires native Vulkan ICD"]
fn compact_resident_storage_and_scalar_flag_accounting() {
    let gpu = backend();
    let m = 3;
    let k = 65;
    let n = 5;
    let a = CompactTensor::from_f32(FloatFormat::F16, &[m, k], &data(m * k, 5)).unwrap();
    let b = CompactTensor::from_f32(FloatFormat::Bf16, &[k, n], &data(k * n, 6)).unwrap();
    let da = gpu.upload_compact_tensor(&a).unwrap();
    let db = gpu.upload_compact_tensor(&b).unwrap();
    assert_eq!(da.packed_word_bytes(), 392);
    assert_eq!(db.packed_word_bytes(), 652);
    assert!(da.allocation_bytes() >= 392 && db.allocation_bytes() >= 652);
    let before = gpu.stats();
    let first = gpu
        .compact_matmul_buffers(
            GpuCompactOperand::Compact(&da),
            GpuCompactOperand::Compact(&db),
            m,
            k,
            n,
        )
        .unwrap();
    let second = gpu
        .clone()
        .compact_matmul_buffers(
            GpuCompactOperand::Compact(&da.clone()),
            GpuCompactOperand::Compact(&db),
            m,
            k,
            n,
        )
        .unwrap();
    let after = gpu.stats();
    assert_eq!(before.tensor_upload_bytes, 1044);
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    assert_eq!(after.dispatches - before.dispatches, 4);
    assert_eq!(
        after.parameter_upload_bytes - before.parameter_upload_bytes,
        96
    );
    assert_eq!(after.download_bytes - before.download_bytes, 8);
    assert_eq!(
        after.validation_download_bytes - before.validation_download_bytes,
        8
    );
    assert_eq!(
        gpu.download(&first).unwrap(),
        gpu.download(&second).unwrap()
    );
    assert_eq!(gpu.stats().download_bytes - after.download_bytes, 120);
    eprintln!("compact payload transfer=1044 vs dense=2080; before={before:?}; after={after:?}");
}

#[test]
#[ignore = "requires native Vulkan ICD"]
fn shape_zero_and_strict_errors() {
    let gpu = backend();
    let other = backend();
    let compact =
        |format, shape: &[usize], bits| CompactTensor::from_bits(format, shape, bits).unwrap();
    for (format, bits) in [
        (FloatFormat::F16, 0x7c00),
        (FloatFormat::F16, 0x7e01),
        (FloatFormat::Bf16, 0x7f80),
        (FloatFormat::Bf16, 0x7f81),
        (FloatFormat::Bf16, 0xffc1),
    ] {
        assert!(matches!(
            gpu.upload_compact_tensor(&compact(format, &[1], vec![bits])),
            Err(Error::NonFinite { .. })
        ));
    }
    assert!(matches!(
        gpu.upload_compact_tensor(&compact(FloatFormat::Bf16, &[1], vec![1])),
        Err(Error::Unsupported(_))
    ));
    let a = gpu
        .upload_compact_tensor(&compact(FloatFormat::F16, &[2, 0], vec![]))
        .unwrap();
    let b = gpu
        .upload_compact_tensor(&compact(FloatFormat::Bf16, &[0, 3], vec![]))
        .unwrap();
    let output = gpu
        .compact_matmul_buffers(
            GpuCompactOperand::Compact(&a),
            GpuCompactOperand::Compact(&b),
            2,
            0,
            3,
        )
        .unwrap();
    assert_eq!(gpu.download(&output).unwrap(), vec![0.; 6]);
    let a = gpu
        .upload_compact_tensor(&compact(FloatFormat::F16, &[0, 1], vec![]))
        .unwrap();
    let b = gpu.upload(&[f32::NAN]).unwrap();
    assert!(matches!(
        gpu.compact_matmul_buffers(
            GpuCompactOperand::Compact(&a),
            GpuCompactOperand::F32(&b),
            0,
            1,
            1
        ),
        Err(Error::NonFinite { .. })
    ));
    let a = gpu
        .upload_compact_tensor(&compact(FloatFormat::Bf16, &[1, 1], vec![0x7f7f]))
        .unwrap();
    let b = gpu
        .upload_compact_tensor(&compact(FloatFormat::F16, &[1, 1], vec![0x4000]))
        .unwrap();
    assert!(matches!(
        gpu.compact_matmul_buffers(
            GpuCompactOperand::Compact(&a),
            GpuCompactOperand::Compact(&b),
            1,
            1,
            1
        ),
        Err(Error::NonFinite { .. })
    ));
    assert!(matches!(
        gpu.compact_matvec_buffers(
            GpuCompactOperand::Compact(&a),
            GpuCompactOperand::Compact(&b),
            1,
            1
        ),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        other.compact_matmul_buffers(
            GpuCompactOperand::Compact(&a),
            GpuCompactOperand::Compact(&b),
            1,
            1,
            1
        ),
        Err(Error::ForeignBuffer)
    ));
    let d = gpu.upload(&[1.]).unwrap();
    assert!(matches!(
        gpu.compact_matmul_buffers(
            GpuCompactOperand::F32(&d),
            GpuCompactOperand::F32(&d),
            1,
            1,
            1
        ),
        Err(Error::Unsupported(_))
    ));
    let empty = gpu
        .upload_compact_tensor(&compact(FloatFormat::F16, &[1, 0], vec![]))
        .unwrap();
    let empty_b = gpu
        .upload_compact_tensor(&compact(FloatFormat::Bf16, &[0, 0], vec![]))
        .unwrap();
    assert!(gpu
        .compact_matmul_buffers(
            GpuCompactOperand::Compact(&empty),
            GpuCompactOperand::Compact(&empty_b),
            1,
            0,
            0
        )
        .unwrap()
        .is_empty());
}
