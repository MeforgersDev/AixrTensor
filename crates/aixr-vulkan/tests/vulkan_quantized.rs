//! Native compact packed weight dispatch. Tests require a real Vulkan ICD;
//! software Vulkan correctness is not physical GPU qualification.
use aixr_core::Tensor;
use aixr_quant::{Accumulation, Granularity, PackedWeights, QuantFormat};
use aixr_vulkan::{AdapterKind, AdapterPolicy, Error, VulkanBackend};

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
    let gpu = VulkanBackend::new(index, policy).expect("actual Vulkan adapter required");
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "device={} ({:?}), vendor={:#x}, device={:#x}, uuid={:02x?}",
        gpu.info().name,
        gpu.info().kind,
        gpu.info().vendor_id,
        gpu.info().device_id,
        gpu.info().uuid
    );
    gpu
}

fn data(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (((i * 13 + seed * 29) % 79) as f32 - 39.0) / 23.0)
        .collect()
}

// Deliberately independent scalar F64 decode from byte sequence: advance
// block offset after each actual block, including each odd Q4 padding nibble.
fn oracle(input: &[f32], m: usize, weights: &PackedWeights) -> Vec<f64> {
    let k = weights.columns();
    let n = weights.rows();
    let block_size = weights.block_size();
    let bytes = weights.packed_bytes();
    let scales = weights.scales();
    let mut dense = vec![0f64; n * k];
    let mut byte_offset = 0;
    let mut scale_offset = 0;
    for wrow in 0..n {
        for start in (0..k).step_by(block_size) {
            let len = block_size.min(k - start);
            for pos in 0..len {
                let code = match weights.format() {
                    QuantFormat::Q8 => i32::from(bytes[byte_offset + pos] as i8),
                    QuantFormat::Q4 => {
                        let nibble = (bytes[byte_offset + pos / 2] >> (4 * (pos % 2))) & 15;
                        if nibble >= 8 {
                            i32::from(nibble) - 16
                        } else {
                            i32::from(nibble)
                        }
                    }
                };
                dense[wrow * k + start + pos] = f64::from(code) * f64::from(scales[scale_offset]);
            }
            byte_offset += match weights.format() {
                QuantFormat::Q8 => len,
                QuantFormat::Q4 => len.div_ceil(2),
            };
            scale_offset += 1;
        }
    }
    assert_eq!(byte_offset, bytes.len());
    assert_eq!(scale_offset, scales.len());
    let mut result = vec![0.0; m * n];
    for row in 0..m {
        for col in 0..n {
            for i in 0..k {
                result[row * n + col] += f64::from(input[row * k + i]) * dense[col * k + i];
            }
        }
    }
    result
}
fn near(actual: &[f32], expected: &[f64], atol: f64, rtol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (f64::from(a) - e).abs() <= atol + rtol * e.abs(),
            "element {i}: actual {a} expected {e}"
        );
    }
}

#[test]
#[ignore = "requires a Vulkan ICD"]
fn exact_odd_q4_blocks_cross_word_boundaries() {
    let gpu = backend();
    // N=2, K=5, blocks 3/2 => 3 bytes per row, so row 1 starts in word 0.
    // W0=[1,7,-7]*.5, [2,1]*2; W1=[7,-7,7]*1, [3,1]*.25
    let packed = PackedWeights::from_packed(
        &[2, 5],
        QuantFormat::Q4,
        Granularity::PerBlock { block_size: 3 },
        vec![0.5, 2., 1., 0.25],
        vec![0x71, 0x09, 0x12, 0x97, 0x07, 0x13],
    )
    .unwrap();
    let weights = gpu.upload_quantized_weights(&packed).unwrap();
    assert_eq!(
        (
            weights.payload_bytes(),
            weights.packed_word_bytes(),
            weights.scale_bytes()
        ),
        (6, 8, 16)
    );
    assert_eq!(weights.storage_bytes(), 24);
    assert!(weights.allocation_bytes() >= 24);
    let input = gpu.upload(&[1., 2., 3., 4., 5.]).unwrap();
    let out = gpu.quantized_matvec_buffer(&input, &weights).unwrap();
    let result = gpu.download(&out).unwrap();
    assert_eq!(result, [23., 18.25]);
    near(&result, &oracle(&[1., 2., 3., 4., 5.], 1, &packed), 0., 0.);
}

#[test]
#[ignore = "requires a Vulkan ICD"]
fn rectangular_q4_q8_matches_independent_f64_and_cpu() {
    let gpu = backend();
    for format in [QuantFormat::Q4, QuantFormat::Q8] {
        for (m, k, n, granularity) in [
            (1, 1, 1, Granularity::PerRow),
            (3, 17, 5, Granularity::PerBlock { block_size: 3 }),
            (9, 33, 11, Granularity::PerBlock { block_size: 7 }),
            (2, 65, 17, Granularity::PerBlock { block_size: 16 }),
            (7, 19, 3, Granularity::PerRow),
            (1, 5, 13, Granularity::PerBlock { block_size: 64 }),
            (11, 129, 9, Granularity::PerBlock { block_size: 1 }),
        ] {
            let a = data(m * k, 7);
            let dense: Vec<f64> = data(n * k, 3).into_iter().map(f64::from).collect();
            let packed = PackedWeights::quantize_f64(&dense, &[n, k], format, granularity).unwrap();
            // Exercise the actual wire roundtrip before native GPU upload.
            let packed = PackedWeights::from_bytes(&packed.to_bytes().unwrap()).unwrap();
            let resident = gpu.upload_quantized_weights(&packed).unwrap();
            let input = gpu.upload(&a).unwrap();
            let result = gpu
                .download(&gpu.quantized_matmul_buffers(&input, &resident, m).unwrap())
                .unwrap();
            let expected = oracle(&a, m, &packed);
            near(&result, &expected, 5e-5, 3e-6);
            let cpu = packed
                .matmul(&Tensor::from_f32(a, &[m, k]).unwrap(), Accumulation::F32)
                .unwrap()
                .to_vec_f32()
                .unwrap();
            near(
                &result,
                &cpu.into_iter().map(f64::from).collect::<Vec<_>>(),
                1e-6,
                1e-6,
            );
        }
    }
}

#[test]
#[ignore = "requires a Vulkan ICD"]
fn resident_compact_storage_and_transfer_accounting() {
    let gpu = backend();
    let packed = PackedWeights::quantize_f64(
        &data(13 * 65, 2)
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>(),
        &[13, 65],
        QuantFormat::Q4,
        Granularity::PerBlock { block_size: 7 },
    )
    .unwrap();
    let weights = gpu.upload_quantized_weights(&packed).unwrap();
    assert_eq!(weights.payload_bytes(), 13 * 37);
    assert_eq!(weights.packed_word_bytes(), 484);
    assert_eq!(weights.scale_bytes(), 13 * 10 * 4);
    assert!(weights.storage_bytes() < 13 * 65 * 4);
    let a = data(3 * 65, 4);
    let input = gpu.upload(&a).unwrap();
    let before = gpu.stats();
    let first = gpu.quantized_matmul_buffers(&input, &weights, 3).unwrap();
    let second = gpu
        .quantized_matmul_buffers(&input, &weights.clone(), 3)
        .unwrap();
    let after = gpu.stats();
    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
    assert_eq!(after.dispatches - before.dispatches, 6);
    assert_eq!(
        after.parameter_upload_bytes - before.parameter_upload_bytes,
        128
    );
    assert_eq!(after.download_bytes - before.download_bytes, 16); // 4 flags, no tensor data
    assert_eq!(
        after.validation_download_bytes - before.validation_download_bytes,
        16
    );
    let result = gpu.download(&second).unwrap();
    near(&result, &oracle(&a, 3, &packed), 2e-5, 3e-6);
    assert_eq!(gpu.download(&first).unwrap(), result);
    assert_eq!(
        gpu.stats().download_bytes - after.download_bytes,
        2 * 3 * 13 * 4
    );
    eprintln!(
        "packed storage={}, dense equivalent={}, before={before:?}, after={after:?}",
        weights.storage_bytes(),
        13 * 65 * 4
    );
}

#[test]
#[ignore = "requires a Vulkan ICD"]
fn zero_shapes_and_strict_nonfinite_errors() {
    let gpu = backend();
    for format in [QuantFormat::Q4, QuantFormat::Q8] {
        let zero = PackedWeights::quantize_f64(&[], &[4, 0], format, Granularity::PerRow).unwrap();
        let weights = gpu.upload_quantized_weights(&zero).unwrap();
        assert_eq!(weights.storage_bytes(), 0);
        let input = gpu.upload(&[]).unwrap();
        let before = gpu.stats();
        let output = gpu.quantized_matmul_buffers(&input, &weights, 3).unwrap();
        assert_eq!(gpu.download(&output).unwrap(), vec![0.; 12]);
        assert_eq!(gpu.stats().dispatches - before.dispatches, 2);
        let empty = PackedWeights::quantize_f64(&[], &[0, 3], format, Granularity::PerRow).unwrap();
        let empty = gpu.upload_quantized_weights(&empty).unwrap();
        assert!(gpu
            .quantized_matmul_buffers(&gpu.upload(&[1., 2., 3.]).unwrap(), &empty, 1)
            .unwrap()
            .is_empty());
        assert!(matches!(
            gpu.quantized_matmul_buffers(&gpu.upload(&[1., f32::NAN, 3.]).unwrap(), &empty, 1),
            Err(Error::NonFinite { .. })
        ));
        let one = PackedWeights::quantize_f64(&[1., 2., 3.], &[1, 3], format, Granularity::PerRow)
            .unwrap();
        let one = gpu.upload_quantized_weights(&one).unwrap();
        assert!(gpu
            .quantized_matmul_buffers(&input, &one, 0)
            .unwrap()
            .is_empty());
        assert!(matches!(
            gpu.quantized_matmul_buffers(&input, &one, 1),
            Err(Error::InvalidShape(_))
        ));
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                gpu.quantized_matvec_buffer(&gpu.upload(&[invalid, 1., 1.]).unwrap(), &one),
                Err(Error::NonFinite { .. })
            ));
        }
        assert!(matches!(
            gpu.quantized_matvec_buffer(&gpu.upload(&[f32::MAX; 3]).unwrap(), &one),
            Err(Error::NonFinite { .. })
        ));
    }
}

#[test]
#[ignore = "requires a Vulkan ICD"]
fn import_decode_precision_and_context_rejected() {
    let gpu = backend();
    let other = backend();
    let rank1 =
        PackedWeights::quantize_f64(&[1.], &[1], QuantFormat::Q8, Granularity::PerRow).unwrap();
    assert!(matches!(
        gpu.upload_quantized_weights(&rank1),
        Err(Error::InvalidShape(_))
    ));
    let overflow = PackedWeights::from_packed(
        &[1, 1],
        QuantFormat::Q8,
        Granularity::PerRow,
        vec![f32::MAX],
        vec![2],
    )
    .unwrap();
    assert!(matches!(
        gpu.upload_quantized_weights(&overflow),
        Err(Error::NonFinite { .. })
    ));
    let tiny = PackedWeights::from_packed(
        &[1, 1],
        QuantFormat::Q4,
        Granularity::PerRow,
        vec![f32::from_bits(1)],
        vec![1],
    )
    .unwrap();
    assert!(matches!(
        gpu.upload_quantized_weights(&tiny),
        Err(Error::Unsupported(_))
    ));
    let one =
        PackedWeights::quantize_f64(&[1.], &[1, 1], QuantFormat::Q8, Granularity::PerRow).unwrap();
    let weights = gpu.upload_quantized_weights(&one).unwrap();
    let input = other.upload(&[1.]).unwrap();
    assert!(matches!(
        other.quantized_matvec_buffer(&input, &weights),
        Err(Error::ForeignBuffer)
    ));
    assert!(matches!(
        gpu.quantized_matvec_buffer(&input, &weights),
        Err(Error::ForeignBuffer)
    ));
}

#[test]
#[ignore = "requires a Vulkan ICD"]
fn exact_q8_signed_endpoints_and_zero_scale_block() {
    let gpu = backend();
    // Two rows, each three 1-byte codes. First has endpoint signs and
    // negative/positive codes; second all zeros with canonical +0 scale.
    let packed = PackedWeights::from_packed(
        &[2, 3],
        QuantFormat::Q8,
        Granularity::PerRow,
        vec![0.5, 0.],
        vec![0x81, 0x7f, 0xff, 0, 0, 0],
    )
    .unwrap();
    let weights = gpu.upload_quantized_weights(&packed).unwrap();
    let input = gpu.upload(&[1., 2., 3., -2., 1., -4.]).unwrap();
    let result = gpu
        .download(&gpu.quantized_matmul_buffers(&input, &weights, 2).unwrap())
        .unwrap();
    assert_eq!(result, [62., 0., 192.5, 0.]);
    near(
        &result,
        &oracle(&[1., 2., 3., -2., 1., -4.], 2, &packed),
        0.,
        0.,
    );
}
