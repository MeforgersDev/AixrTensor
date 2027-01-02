//! Native packed arithmetic/rounding and row computation fixtures.
use aixr_precision::{CompactTensor, FloatFormat};
use aixr_vulkan::{AdapterKind, AdapterPolicy, BinaryOp, RowReduction, UnaryOp, VulkanBackend};

fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(0);
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new(index, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    gpu
}
fn decode(t: &CompactTensor) -> Vec<f64> {
    let (f, bias) = match t.format() {
        FloatFormat::F16 => (10, 15),
        FloatFormat::Bf16 => (7, 127),
    };
    t.bits()
        .iter()
        .map(|&x| {
            let sign = if x & 0x8000 != 0 { -1.0 } else { 1.0 };
            let frac = f64::from(x & ((1 << f) - 1));
            let exp = i32::from((x & 0x7fff) >> f);
            if exp == 0 {
                sign * frac * 2f64.powi(1 - bias - f)
            } else {
                sign * (1.0 + frac * 2f64.powi(-f)) * 2f64.powi(exp - bias)
            }
        })
        .collect()
}
#[test]
#[ignore = "requires actual Vulkan ICD"]
fn packed_binary_and_unary_rounding_are_direct_and_checked() {
    let gpu = backend();
    let mut checked = 0;
    for af in [FloatFormat::F16, FloatFormat::Bf16] {
        for bf in [FloatFormat::F16, FloatFormat::Bf16] {
            let x = (0..135)
                .map(|i| ((i * 19 % 97) as f32 - 48.0) / 13.)
                .collect::<Vec<_>>();
            let y = (0..135)
                .map(|i| ((i * 7 % 61) as f32 + 1.0) / 17.)
                .collect::<Vec<_>>();
            let a = CompactTensor::from_f32(af, &[3, 45], &x).unwrap();
            let b = CompactTensor::from_f32(bf, &[3, 45], &y).unwrap();
            let da = gpu.upload_compact_tensor(&a).unwrap();
            let db = gpu.upload_compact_tensor(&b).unwrap();
            for outfmt in [FloatFormat::F16, FloatFormat::Bf16] {
                for op in [
                    BinaryOp::Add,
                    BinaryOp::Sub,
                    BinaryOp::Mul,
                    BinaryOp::Div,
                    BinaryOp::Maximum,
                    BinaryOp::Minimum,
                ] {
                    let before = gpu.stats();
                    let out = gpu.compact_binary_buffers(op, &da, &db, outfmt).unwrap();
                    let after = gpu.stats();
                    assert_eq!(after.dispatches - before.dispatches, 2);
                    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                    assert_eq!(after.download_bytes - before.download_bytes, 4);
                    assert_eq!(
                        after.validation_download_bytes - before.validation_download_bytes,
                        4
                    );
                    let actual = gpu.download_compact_tensor(&out).unwrap();
                    let vals = decode(&a)
                        .iter()
                        .zip(decode(&b))
                        .map(|(&x, y)| {
                            let (x, y) = (x as f32, y as f32);
                            match op {
                                BinaryOp::Add => x + y,
                                BinaryOp::Sub => x - y,
                                BinaryOp::Mul => x * y,
                                BinaryOp::Div => x / y,
                                BinaryOp::Maximum => x.max(y),
                                BinaryOp::Minimum => x.min(y),
                                _ => unreachable!(),
                            }
                        })
                        .collect::<Vec<_>>();
                    let expected = CompactTensor::from_f32(outfmt, &[3, 45], &vals).unwrap();
                    assert_eq!(actual.bits(), expected.bits());
                    checked += vals.len();
                }
                for op in [UnaryOp::Neg, UnaryOp::Abs, UnaryOp::Relu] {
                    let actual = gpu
                        .download_compact_tensor(
                            &gpu.compact_unary_buffer(op, &da, outfmt).unwrap(),
                        )
                        .unwrap();
                    let vals = decode(&a)
                        .iter()
                        .map(|&x| match op {
                            UnaryOp::Neg => -(x as f32),
                            UnaryOp::Abs => (x as f32).abs(),
                            UnaryOp::Relu => (x as f32).max(0.),
                            _ => unreachable!(),
                        })
                        .collect::<Vec<_>>();
                    let expected = CompactTensor::from_f32(outfmt, &[3, 45], &vals).unwrap();
                    assert_eq!(actual.bits(), expected.bits());
                    checked += vals.len();
                }
            }
        }
    }
    for (format, one, tie, odd) in [
        (FloatFormat::F16, 0x3c00, 0x1000, 0x3c01),
        (FloatFormat::Bf16, 0x3f80, 0x3b80, 0x3f81),
    ] {
        let a = CompactTensor::from_bits(format, &[3], vec![one, odd, one]).unwrap();
        let b = CompactTensor::from_bits(format, &[3], vec![tie, tie, tie]).unwrap();
        let a = gpu.upload_compact_tensor(&a).unwrap();
        let b = gpu.upload_compact_tensor(&b).unwrap();
        let out = gpu
            .compact_binary_buffers(BinaryOp::Add, &a, &b, format)
            .unwrap();
        assert_eq!(
            gpu.download_compact_tensor(&out).unwrap().bits(),
            [one, odd + 1, one]
        );
        checked += 3;
    }
    let zero = gpu
        .upload_compact_tensor(&CompactTensor::from_f32(FloatFormat::F16, &[1], &[0.]).unwrap())
        .unwrap();
    let large = gpu
        .upload_compact_tensor(&CompactTensor::from_f32(FloatFormat::F16, &[1], &[65504.]).unwrap())
        .unwrap();
    assert!(gpu
        .compact_binary_buffers(BinaryOp::Div, &large, &zero, FloatFormat::F16)
        .is_err());
    assert!(gpu
        .compact_binary_buffers(BinaryOp::Add, &large, &large, FloatFormat::F16)
        .is_err());
    let before = gpu.stats();
    assert!(gpu
        .compact_binary_buffers(BinaryOp::Equal, &large, &zero, FloatFormat::F16)
        .is_err());
    assert_eq!(gpu.stats(), before);
    println!("{checked} packed arithmetic bit comparisons");
}
#[test]
#[ignore = "requires actual Vulkan ICD"]
fn stable_compact_rows_and_norms_match_independent_f64() {
    let gpu = backend();
    let mut count = 0;
    for fmt in [FloatFormat::F16, FloatFormat::Bf16] {
        for (rows, cols) in [(1, 1), (3, 5), (2, 129), (1, 513)] {
            let raw = (0..rows * cols)
                .map(|i| ((i * 7 % 127) as f32 - 63.) / 17.)
                .collect::<Vec<_>>();
            let t = CompactTensor::from_f32(fmt, &[rows, cols], &raw).unwrap();
            let data = decode(&t);
            let native = gpu.upload_compact_tensor(&t).unwrap();
            for op in [
                RowReduction::Sum,
                RowReduction::Mean,
                RowReduction::Min,
                RowReduction::Max,
                RowReduction::LogSumExp,
            ] {
                let before = gpu.stats();
                let result = gpu
                    .compact_reduce_rows_buffer(op, &native, rows, cols)
                    .unwrap();
                let after = gpu.stats();
                assert_eq!(after.dispatches - before.dispatches, 1);
                assert_eq!(after.download_bytes, before.download_bytes);
                assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                let result = gpu.download(&result).unwrap();
                for (a, row) in result.iter().zip(data.chunks(cols)) {
                    let expect = match op {
                        RowReduction::Sum => row.iter().sum(),
                        RowReduction::Mean => row.iter().sum::<f64>() / cols as f64,
                        RowReduction::Min => row.iter().copied().fold(f64::INFINITY, f64::min),
                        RowReduction::Max => row.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        RowReduction::LogSumExp => row.iter().map(|x| x.exp()).sum::<f64>().ln(),
                    };
                    assert!(
                        (f64::from(*a) - expect).abs() < 3e-5 + 3e-5 * expect.abs(),
                        "{a} vs {expect}"
                    );
                    count += 1;
                }
            }
            for rms in [false, true] {
                let epsilon = 1e-5f32;
                let res = gpu
                    .compact_norm_rows_buffer(&native, rows, cols, epsilon, rms)
                    .unwrap();
                let actual = gpu.download(&res).unwrap();
                for (got, row) in actual.chunks(cols).zip(data.chunks(cols)) {
                    let mean = if rms {
                        0.0
                    } else {
                        row.iter().sum::<f64>() / cols as f64
                    };
                    let den = (row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / cols as f64
                        + f64::from(epsilon))
                    .sqrt();
                    for (&x, y) in got.iter().zip(row.iter().map(|v| (v - mean) / den)) {
                        assert!(
                            (f64::from(x) - y).abs() < 1e-4 + 1e-4 * y.abs(),
                            "{x} vs {y}"
                        );
                        count += 1;
                    }
                }
            }
        }
        let empty = CompactTensor::from_bits(fmt, &[0], vec![]).unwrap();
        let empty = gpu.upload_compact_tensor(&empty).unwrap();
        assert_eq!(
            gpu.download(&gpu.compact_sum_rows_buffer(&empty, 1, 0).unwrap())
                .unwrap(),
            [0.0]
        );
    }
    println!("{count} packed row and norm F64 comparisons");
}
