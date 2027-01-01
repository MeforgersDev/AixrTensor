use aixr_vulkan::*;

fn open() -> VulkanBackend {
    let devices = enumerate_devices().unwrap();
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(devices[index].kind, AdapterKind::SoftwareCpu);
    }
    VulkanBackend::new_expected_uuid(index, devices[index].uuid, AdapterPolicy::AnyVulkan).unwrap()
}

fn reference(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    (0..m)
        .flat_map(|i| {
            (0..n).map(move |j| {
                (0..k)
                    .map(|p| a[i * k + p] as f64 * b[p * n + j] as f64)
                    .sum()
            })
        })
        .collect()
}

#[test]
#[ignore = "real native Vulkan"]
fn actual_split_k_ragged_partition_planes_and_f64_oracle() {
    let backend = open();
    let mut cases = 0usize;
    let mut checked = 0usize;
    let mut max_error = 0f64;
    for (m, k, n) in [
        (0, 0, 0),
        (3, 0, 7),
        (0, 5, 3),
        (3, 5, 0),
        (1, 1, 1),
        (7, 9, 13),
        (9, 31, 17),
        (17, 65, 3),
        (3, 129, 15),
        (11, 257, 9),
        (3, 1025, 11),
    ] {
        let a: Vec<_> = (0..m * k)
            .map(|i| ((i * 19 % 113) as f32 - 56.) / 31.)
            .collect();
        let b: Vec<_> = (0..k * n)
            .map(|i| ((i * 13 % 103) as f32 - 51.) / 37.)
            .collect();
        let expected = reference(&a, &b, m, k, n);
        let resident_a = backend.upload(&a).unwrap();
        let resident_b = backend.upload(&b).unwrap();
        let mut partitions = vec![1, 2, 3, 4, 7, 11, 19, 32, k as u32];
        partitions.retain(|p| *p > 0 && *p <= k.max(1) as u32);
        partitions.sort_unstable();
        partitions.dedup();
        for p in partitions {
            let before = backend.stats();
            let result = backend
                .matmul_split_k_buffers(&resident_a, &resident_b, m, k, n, p, 32 * 1024 * 1024)
                .unwrap();
            let after = backend.stats();
            assert_eq!(after.download_bytes, before.download_bytes);
            assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
            assert_eq!(result.plan.scratch_elements, m * n * p as usize);
            let empty = m * n == 0;
            assert_eq!(
                after.dispatches - before.dispatches,
                if empty { 0 } else { 2 }
            );
            assert_eq!(
                result.plan.scratch_bytes,
                if empty {
                    0
                } else {
                    (4 * m * n * p as usize) as u64
                }
            );
            let v = backend.download(&result.output).unwrap();
            assert_eq!(v.len(), expected.len());
            for (actual, wanted) in v.iter().zip(&expected) {
                let error = (*actual as f64 - wanted).abs();
                max_error = max_error.max(error);
                assert!(
                    error <= 1e-4 + 2e-5 * wanted.abs(),
                    "m={m} k={k} n={n} p={p}: {actual} != {wanted}"
                );
                checked += 1;
            }
            cases += 1;
        }
    }
    println!("actual split-K native: {cases} cases, {checked} F64 comparisons, max_abs_error={max_error:e}, bounded resident scratch");
}

#[test]
#[ignore = "real native Vulkan"]
fn actual_split_k_shape_capacity_foreign_and_strict_unchanged() {
    let backend = open();
    let foreign = open();
    let a = backend.upload(&[1., 2., 3., 4., 5., 6.]).unwrap();
    let b = backend.upload(&[7., 8., 9., 10., 11., 12.]).unwrap();
    let bad = foreign.upload(&[7., 8., 9., 10., 11., 12.]).unwrap();
    let before = backend.stats();
    assert!(backend
        .matmul_split_k_buffers(&a, &b, 2, 3, 2, 0, usize::MAX as u64)
        .is_err());
    assert!(backend
        .matmul_split_k_buffers(&a, &b, 2, 3, 2, 4, usize::MAX as u64)
        .is_err());
    assert!(backend
        .matmul_split_k_buffers(&a, &b, 2, 3, 2, 3, 47)
        .is_err());
    assert!(backend
        .matmul_split_k_buffers(&a, &b, 2, 2, 2, 1, 100)
        .is_err());
    assert!(backend
        .matmul_split_k_buffers(&a, &bad, 2, 3, 2, 1, 100)
        .is_err());
    assert_eq!(backend.stats(), before);
    let strict = backend.matmul_buffers(&a, &b, 2, 3, 2).unwrap();
    let result = backend
        .matmul_split_k_buffers(&a, &b, 2, 3, 2, 3, 48)
        .unwrap();
    assert_eq!(
        backend.download(&strict).unwrap(),
        vec![58., 64., 139., 154.]
    );
    assert_eq!(
        backend.download(&result.output).unwrap(),
        vec![58., 64., 139., 154.]
    );
}

#[test]
#[ignore = "actual software Vulkan"]
fn actual_stream_k_persistent_workers_schedule_all_tiles_exact() {
    let gpu = open();
    let mut checks = 0usize;
    let mut cases = 0usize;
    for (m, k, n, parts) in [
        (3, 0, 5, 1),
        (1, 1, 1, 1),
        (9, 33, 17, 5),
        (23, 129, 7, 7),
        (3, 1025, 11, 13),
    ] {
        let a = (0..m * k)
            .map(|i| ((i * 17 % 53) as f32 - 26.) / 31.)
            .collect::<Vec<_>>();
        let b = (0..k * n)
            .map(|i| ((i * 29 % 61) as f32 - 30.) / 37.)
            .collect::<Vec<_>>();
        let oracle = reference(&a, &b, m, k, n);
        let da = gpu.upload(&a).unwrap();
        let db = gpu.upload(&b).unwrap();
        let static_out = gpu
            .matmul_split_k_buffers(&da, &db, m, k, n, parts, 16 * 1024 * 1024)
            .unwrap();
        let expected = gpu.download(&static_out.output).unwrap();
        let before = gpu.stats();
        assert!(gpu
            .matmul_stream_k_buffers(&da, &db, m, k, n, parts, 0, 1)
            .is_err());
        assert!(gpu
            .matmul_stream_k_buffers(&da, &db, m, k, n, parts, 1, static_out.plan.scratch_bytes)
            .is_err());
        assert_eq!(gpu.stats(), before);
        for workers in [1, 2, 3, 7, 31] {
            let before = gpu.stats();
            let actual = gpu
                .matmul_stream_k_buffers(&da, &db, m, k, n, parts, workers, 16 * 1024 * 1024)
                .unwrap();
            let after = gpu.stats();
            assert_eq!(after.download_bytes, before.download_bytes);
            assert_eq!(after.tensor_upload_bytes - before.tensor_upload_bytes, 4);
            assert_eq!(after.dispatches - before.dispatches, 2);
            assert_eq!(actual.scratch_bytes, static_out.plan.scratch_bytes + 4);
            assert_eq!(actual.persistent_groups, workers.min(actual.tile_tasks));
            let result = gpu.download(&actual.output).unwrap();
            assert_eq!(
                result.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
            for (x, y) in result.iter().zip(&oracle) {
                assert!((f64::from(*x) - y).abs() <= 1e-4 + 2e-5 * y.abs());
                checks += 1;
            }
            cases += 1;
        }
    }
    println!("native persistent Stream-K: {cases} cases, {checks} independent F64 and bit-exact static-panel comparisons");
}
