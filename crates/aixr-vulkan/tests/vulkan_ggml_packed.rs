#[path = "../../aixr-gguf-matmul/tests/support/kblock_fixture.rs"]
mod kblock_fixture;
use aixr_gguf::Type;
use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, GgmlWorkLimit, VulkanBackend};
fn gpu() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE").map_or(0, |v| v.parse().unwrap());
    let devices = enumerate_devices().unwrap();
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let g = VulkanBackend::new_expected_uuid(index, devices[index].uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(g.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!("GGML native adapter {} {:?}", g.info().name, g.info().kind);
    g
}
fn fixture(dtype: Type, seed: usize) -> (Vec<u8>, Vec<f64>) {
    if dtype.is_k_quantized() {
        return kblock_fixture::make(dtype, seed);
    }
    let mut raw = vec![0; dtype.block().1];
    let scale = if seed.is_multiple_of(2) {
        0.125
    } else {
        -0.125
    };
    raw[..2].copy_from_slice(&(if scale > 0. { 0x3000u16 } else { 0xb000 }).to_le_bytes());
    let mut decoded = Vec::new();
    for i in 0..32 {
        let q = if dtype == Type::Q4_0 {
            ((i * 7 + seed * 13) % 16) as i32 - 8
        } else {
            ((i * 47 + seed * 29) % 256) as i32 - 128
        };
        if dtype == Type::Q4_0 {
            raw[2 + i % 16] |= ((q + 8) as u8) << ((i / 16) * 4);
        } else {
            raw[2 + i] = q as i8 as u8;
        }
        decoded.push(scale * f64::from(q));
    }
    (raw, decoded)
}
const FORMATS: [Type; 8] = [
    Type::Q4_0,
    Type::Q8_0,
    Type::Q2K,
    Type::Q3K,
    Type::Q4K,
    Type::Q5K,
    Type::Q6K,
    Type::Q8K,
];
#[test]
#[ignore = "requires native Vulkan ICD"]
fn native_ggml_exact_rows_and_tiled_matmul_no_weight_reupload() {
    let gpu = gpu();
    let mut decoded = 0usize;
    let mut products = 0;
    let mut max = 0f64;
    for dtype in FORMATS {
        let block = dtype.block().0;
        for rows in [1, 3, 9] {
            for cols in [block, block * 3] {
                let mut raw = Vec::new();
                let mut expected = Vec::new();
                for b in 0..rows * cols / block {
                    let (a, v) = fixture(dtype, b + rows + cols);
                    raw.extend(a);
                    expected.extend(v);
                }
                let before = gpu.stats();
                let matrix = gpu
                    .upload_ggml_matrix(dtype, rows, cols, &raw, GgmlWorkLimit::default())
                    .unwrap();
                assert_eq!(matrix.shape(), [rows, cols]);
                assert_eq!(matrix.dtype(), dtype);
                assert_eq!(matrix.encoded_payload_bytes(), raw.len());
                assert_eq!(matrix.packed_word_bytes(), raw.len().div_ceil(4) * 4);
                assert_eq!(
                    gpu.stats().tensor_upload_bytes - before.tensor_upload_bytes,
                    matrix.packed_word_bytes() as u64
                );
                for row in 0..rows {
                    let got = gpu.ggml_row_buffer(&matrix, row).unwrap();
                    let values = gpu.download(&got).unwrap();
                    for (&a, &b) in values.iter().zip(&expected[row * cols..(row + 1) * cols]) {
                        assert_eq!(f64::from(a), b, "{dtype:?}");
                        decoded += 1;
                    }
                }
                assert!(gpu.ggml_row_buffer(&matrix, rows).is_err());
                for batch in [1, 5, 9] {
                    let x = (0..batch * cols)
                        .map(|i| ((i * 11 % 43) as f32 - 21.) / 64.)
                        .collect::<Vec<_>>();
                    let input = gpu.upload(&x).unwrap();
                    let before = gpu.stats();
                    let result = gpu
                        .ggml_matmul_buffers(&input, &matrix, batch, GgmlWorkLimit::default())
                        .unwrap();
                    let after = gpu.stats();
                    assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                    assert_eq!(after.download_bytes - before.download_bytes, 8);
                    let values = gpu.download(&result).unwrap();
                    for b in 0..batch {
                        for r in 0..rows {
                            let pairs = x[b * cols..(b + 1) * cols]
                                .iter()
                                .zip(&expected[r * cols..(r + 1) * cols]);
                            let exact32 = pairs.clone().fold(0f32, |s, (&a, &w)| s + a * w as f32);
                            let exact64 =
                                pairs.clone().map(|(&a, &w)| f64::from(a) * w).sum::<f64>();
                            let abs = pairs.map(|(&a, &w)| (f64::from(a) * w).abs()).sum::<f64>();
                            let actual = values[b * rows + r];
                            assert_eq!(
                                actual.to_bits(),
                                exact32.to_bits(),
                                "{dtype:?} batch={b} row={r}"
                            );
                            let e = (f64::from(actual) - exact64).abs();
                            assert!(e <= 1e-5 + 2e-5 * abs);
                            max = max.max(e);
                            products += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(gpu.memory_usage().device.live_bytes, 0);
    eprintln!("GGML 8 native formats: {decoded} exact row values, {products} bit-identical ordered F32+independent F64 products, max_abs={max:.12e}");
}
#[test]
#[ignore = "requires native Vulkan ICD"]
fn rejects_invalid_packed_data_context_and_work_without_native_fallback() {
    let gpu = gpu();
    let (mut raw, _) = fixture(Type::Q8K, 1);
    raw[260] ^= 0x10;
    let before = gpu.stats();
    assert!(gpu
        .upload_ggml_matrix(Type::Q8K, 1, 256, &raw, GgmlWorkLimit::default())
        .is_err());
    assert_eq!(gpu.stats(), before);
    let (mut raw, _) = fixture(Type::Q4_0, 2);
    raw[0] = 0;
    raw[1] = 0x7c;
    assert!(gpu
        .upload_ggml_matrix(Type::Q4_0, 1, 32, &raw, GgmlWorkLimit::default())
        .is_err());
    assert_eq!(gpu.stats(), before);
    let (raw, _) = fixture(Type::Q4_0, 2);
    assert!(gpu
        .upload_ggml_matrix(Type::Q4_0, 1, 31, &raw, GgmlWorkLimit::default())
        .is_err());
    assert!(gpu
        .upload_ggml_matrix(Type::Q4_0, 1, 32, &raw[..17], GgmlWorkLimit::default())
        .is_err());
    assert!(gpu
        .upload_ggml_matrix(
            Type::Q4_0,
            1,
            32,
            &raw,
            GgmlWorkLimit {
                max_encoded_bytes: 1,
                ..Default::default()
            }
        )
        .is_err());
    assert_eq!(gpu.stats(), before);
    let matrix = gpu
        .upload_ggml_matrix(Type::Q4_0, 1, 32, &raw, GgmlWorkLimit::default())
        .unwrap();
    let input = gpu.upload(&[1.; 32]).unwrap();
    let before = gpu.stats();
    assert!(gpu
        .ggml_matmul_buffers(
            &input,
            &matrix,
            1,
            GgmlWorkLimit {
                max_dot_terms: 1,
                ..Default::default()
            }
        )
        .is_err());
    assert_eq!(gpu.stats(), before);
    let other = VulkanBackend::new_by_uuid(gpu.info().uuid, AdapterPolicy::AnyVulkan).unwrap();
    assert!(other.ggml_row_buffer(&matrix, 0).is_err());
    let foreign = other.upload(&[1.; 32]).unwrap();
    assert!(gpu
        .ggml_matmul_buffers(&foreign, &matrix, 1, GgmlWorkLimit::default())
        .is_err());
    let input = gpu.upload(&[f32::NAN; 32]).unwrap();
    assert!(gpu
        .ggml_matmul_buffers(&input, &matrix, 1, GgmlWorkLimit::default())
        .is_err());
}
