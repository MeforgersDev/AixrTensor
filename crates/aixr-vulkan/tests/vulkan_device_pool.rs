//! Real Vulkan allocation reuse: native dispatch/readback, immutable handle
//! lifetime and actual VkDeviceMemory budget accounting. These tests never
//! construct a fake adapter or simulate a GPU operation.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, AxisShape, DevicePoolConfig,
    Error, MemoryBudget, StagingPoolConfig, TransferBudget, UnaryOp, VulkanBackend,
};

fn backend(budget: MemoryBudget, cache: DevicePoolConfig) -> VulkanBackend {
    backend_with_staging(budget, cache, StagingPoolConfig::DISABLED)
}
fn backend_with_staging(
    budget: MemoryBudget,
    cache: DevicePoolConfig,
    staging: StagingPoolConfig,
) -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devices = enumerate_devices().unwrap();
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::open_with_allocation_pools(
        AdapterSelector::ExpectedUuid {
            index,
            uuid: devices[index].uuid,
        },
        policy,
        budget,
        staging,
        cache,
    )
    .unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    eprintln!(
        "native adapter {} {:?}, session {}",
        gpu.info().name,
        gpu.info().kind,
        gpu.session_id()
    );
    gpu
}
fn config(bytes: u64, count: u64) -> DevicePoolConfig {
    DevicePoolConfig {
        max_cached_bytes: bytes,
        max_cached_allocations: count,
    }
}
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
fn cycle(gpu: &VulkanBackend, values: &[f32]) {
    let x = gpu.upload(values).unwrap();
    let y = gpu.unary_buffer(UnaryOp::Neg, &x).unwrap();
    let z = gpu
        .copy_device_buffer(&y, 0..y.len(), TransferBudget::UNLIMITED)
        .unwrap()
        .0;
    assert_eq!(
        bits(&gpu.download(&z).unwrap()),
        bits(&values.iter().map(|v| -v).collect::<Vec<_>>())
    );
    assert_eq!(bits(&gpu.download(&x).unwrap()), bits(values));
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn disabled_keeps_existing_lifetime_and_allocation_behavior() {
    let gpu = backend(MemoryBudget::UNLIMITED, DevicePoolConfig::DISABLED);
    for i in 0..3 {
        cycle(&gpu, &[i as f32, -2., 3., 4.]);
    }
    let usage = gpu.device_pool_usage();
    // Three tensor buffers and one parameter buffer per real cycle.
    assert_eq!(usage.hits, 0);
    assert_eq!(usage.misses, 12);
    assert_eq!(usage.new_allocations, 12);
    assert_eq!(usage.allocation_attempts, 12);
    assert_eq!(usage.discarded, 12);
    assert_eq!(usage.checked_out_allocations, 0);
    assert_eq!(usage.cached_allocations, 0);
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn exact_size_reuse_across_dispatch_and_copy_reduces_native_allocations() {
    let gpu = backend(MemoryBudget::UNLIMITED, config(65536, 4));
    let data = [1.0, -2.5, -0.0, 17.0];
    cycle(&gpu, &data);
    let warm = gpu.device_pool_usage();
    assert_eq!(warm.new_allocations, 4);
    assert_eq!(warm.cached_allocations, 4);
    assert_eq!(warm.cached_tensor_allocations, 3);
    assert_eq!(warm.cached_parameter_allocations, 1);
    assert_eq!(warm.checked_out_allocations, 0);
    let memory = gpu.memory_usage();
    assert_eq!(memory.device.live_bytes, warm.cached_bytes);
    assert_eq!(memory.tensor.live_allocations, 3);
    assert_eq!(memory.parameter.live_allocations, 1);
    let stats_before = gpu.stats();
    let alias = gpu.clone();
    for i in 0..12 {
        let data = [i as f32, -(i as f32) * 0.25, (i + 17) as f32, -0.0];
        cycle(&alias, &data);
    }
    let reused = gpu.device_pool_usage();
    assert_eq!(reused.new_allocations, 4);
    assert_eq!(reused.allocation_attempts, 4);
    assert_eq!(reused.hits - warm.hits, 48);
    assert_eq!(reused.tensor_hits - warm.tensor_hits, 36);
    assert_eq!(reused.parameter_hits - warm.parameter_hits, 12);
    assert_eq!(reused.cached_bytes, warm.cached_bytes);
    assert_eq!(reused.checked_out_allocations, 0);
    assert_eq!(gpu.memory_usage().device.live_bytes, warm.cached_bytes);
    let stats_after = gpu.stats();
    assert_eq!(stats_after.dispatches - stats_before.dispatches, 12);
    assert_eq!(
        stats_after.tensor_upload_bytes - stats_before.tensor_upload_bytes,
        12 * 16
    );
    assert_eq!(
        stats_after.parameter_upload_bytes - stats_before.parameter_upload_bytes,
        12 * 16
    );
    assert_eq!(
        stats_after.device_copy_bytes - stats_before.device_copy_bytes,
        12 * 16
    );
    assert_eq!(
        stats_after.download_bytes - stats_before.download_bytes,
        12 * 32
    );
    let report = alias.purge_device_pool();
    assert_eq!(report.removed_bytes, warm.cached_bytes);
    assert_eq!(report.removed_allocations, 4);
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);
    assert_eq!(gpu.device_pool_usage().cached_allocations, 0);
    eprintln!("warm {warm:?}; after twelve real cycles {reused:?}; purge {report:?}");
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn last_clone_and_explicit_purge_generation_prevent_buffer_aliases() {
    let gpu = backend(MemoryBudget::UNLIMITED, config(65536, 8));
    let raw = [0x80000000, 0x7fc12345, 0x7fa00001, 0x00000001].map(f32::from_bits);
    let original = gpu.upload(&raw).unwrap();
    let alias = original.clone();
    drop(original);
    assert_eq!(gpu.device_pool_usage().checked_out_allocations, 1);
    assert_eq!(gpu.device_pool_usage().cached_allocations, 0);

    // Same exact size cannot hit while any immutable handle survives.
    let unrelated = gpu.upload(&[9., 8., 7., 6.]).unwrap();
    assert_eq!(gpu.device_pool_usage().new_allocations, 2);
    assert_eq!(gpu.device_pool_usage().hits, 0);
    assert_eq!(bits(&gpu.download(&alias).unwrap()), bits(&raw));
    drop(unrelated);
    assert_eq!(gpu.device_pool_usage().cached_allocations, 1);
    assert_eq!(gpu.purge_device_pool().removed_allocations, 1);
    // The live pre-purge lease is valid, but must not repopulate the cache.
    assert_eq!(bits(&gpu.download(&alias).unwrap()), bits(&raw));
    let fresh = gpu.upload(&[51., 52., 53., 54.]).unwrap();
    drop(fresh);
    assert_eq!(gpu.device_pool_usage().cached_allocations, 1);
    drop(alias);
    assert_eq!(gpu.device_pool_usage().cached_allocations, 1);
    assert_eq!(gpu.device_pool_usage().discarded, 1);
    assert_eq!(gpu.device_pool_usage().checked_out_allocations, 0);
    let result = gpu.upload(&[20., 21., 22., 23.]).unwrap();
    assert_eq!(gpu.device_pool_usage().hits, 1);
    assert_eq!(gpu.download(&result).unwrap(), [20., 21., 22., 23.]);
    drop(result);
    gpu.purge_device_pool();
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn cache_pressure_reclaims_idle_only_and_retries_bounded_admission() {
    let probe = backend(MemoryBudget::UNLIMITED, DevicePoolConfig::DISABLED);
    let small = probe.upload(&[1.; 17]).unwrap();
    let small_cost = small.allocation_bytes();
    drop(small);
    let large = probe.upload(&[2.; 513]).unwrap();
    let large_cost = large.allocation_bytes();
    drop(large);
    drop(probe);
    assert!(small_cost > 0 && large_cost >= small_cost);
    let gpu = backend(
        MemoryBudget {
            max_device_bytes: large_cost,
            ..MemoryBudget::UNLIMITED
        },
        config(large_cost, 3),
    );
    let small = gpu.upload(&[3.; 17]).unwrap();
    drop(small);
    assert_eq!(gpu.device_pool_usage().cached_bytes, small_cost);
    let large = gpu.upload(&[4.; 513]).unwrap();
    assert_eq!(gpu.download(&large).unwrap(), vec![4.; 513]);
    let usage = gpu.device_pool_usage();
    assert_eq!(usage.misses, 2);
    assert_eq!(usage.allocation_attempts, 3);
    assert_eq!(usage.new_allocations, 2);
    assert_eq!(usage.pressure_retries, 1);
    assert_eq!(usage.pressure_evicted_allocations, 1);
    assert_eq!(usage.pressure_evicted_bytes, small_cost);
    assert_eq!(usage.failed_allocations, 0);
    assert_eq!(usage.cached_bytes, 0);
    assert_eq!(gpu.memory_usage().device.live_bytes, large_cost);
    let saved = large.clone();
    drop(large);
    // No idle resources exist: requesting even a small allocation cannot evict
    // a live alias and may not silently bypass the ledger.
    assert!(matches!(
        gpu.upload(&[5.; 17]),
        Err(Error::Limit {
            name: "device memory budget",
            ..
        })
    ));
    let rejected = gpu.device_pool_usage();
    assert_eq!(rejected.failed_allocations, 1);
    assert_eq!(rejected.pressure_retries, 1);
    assert_eq!(rejected.allocation_attempts, 4);
    assert_eq!(rejected.checked_out_bytes, large_cost);
    assert_eq!(gpu.memory_usage().total.pending_bytes, 0);
    assert_eq!(gpu.download(&saved).unwrap(), vec![4.; 513]);
    drop(saved);
    assert_eq!(gpu.device_pool_usage().cached_bytes, large_cost);
    assert_eq!(gpu.purge_device_pool().removed_bytes, large_cost);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn hard_allocation_count_and_independent_cache_caps() {
    let gpu = backend(
        MemoryBudget {
            max_allocations: 2,
            ..MemoryBudget::UNLIMITED
        },
        config(65536, 1),
    );
    let input = gpu.upload(&[1., 2., 3., 4.]).unwrap();
    let copied = gpu
        .copy_device_buffer(&input, 0..4, TransferBudget::UNLIMITED)
        .unwrap()
        .0;
    assert_eq!(gpu.memory_usage().total.live_allocations, 2);
    // Can't allocate a staging buffer while both native tensor buffers live.
    assert!(matches!(
        gpu.download(&input),
        Err(Error::Limit {
            name: "memory allocation count",
            ..
        })
    ));
    drop(copied);
    assert_eq!(gpu.device_pool_usage().cached_allocations, 1);
    // Explicit purge only removes idle device resources. Staging can now
    // succeed while the prior immutable input remains valid.
    assert_eq!(gpu.purge_device_pool().removed_allocations, 1);
    assert_eq!(gpu.download(&input).unwrap(), [1., 2., 3., 4.]);
    drop(input);
    assert_eq!(gpu.device_pool_usage().cached_allocations, 0);
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);

    // Native byte caps use VkMemoryRequirements.size rather than requested bytes.
    let small = backend(MemoryBudget::UNLIMITED, config(1, 100));
    let x = small.upload(&[1.; 17]).unwrap();
    assert!(x.allocation_bytes() > 1);
    drop(x);
    assert_eq!(small.device_pool_usage().cached_allocations, 0);
    assert_eq!(small.device_pool_usage().discarded, 1);
    assert_eq!(small.memory_usage().total.live_allocations, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn shared_pool_reuses_word_storage_but_uses_fresh_exact_indices_and_empty_outputs() {
    let gpu = backend(MemoryBudget::UNLIMITED, config(65536, 16));
    // Seed same-size tensor entries with arbitrary raw words; a later index
    // upload must overwrite every logical word, and no stale payload may leak.
    let seed = gpu.upload(&[f32::NAN, -1234.]).unwrap();
    drop(seed);
    let input = gpu.upload(&[100., 101., 200., 201., 300., 301.]).unwrap();
    let indices = gpu.upload_indices(&[2, 0]).unwrap();
    assert_eq!(gpu.device_pool_usage().tensor_hits, 1);
    let selected = gpu
        .index_select_buffers(
            &input,
            &indices,
            AxisShape {
                outer: 1,
                axis: 3,
                inner: 2,
            },
        )
        .unwrap();
    assert_eq!(gpu.download(&selected).unwrap(), [300., 301., 100., 101.]);
    drop(selected);
    drop(indices);
    // Reuse the same u32 buffer size for logically different exact indices.
    let indices = gpu.upload_indices(&[1, 1]).unwrap();
    let selected = gpu
        .index_select_buffers(
            &input,
            &indices,
            AxisShape {
                outer: 1,
                axis: 3,
                inner: 2,
            },
        )
        .unwrap();
    assert_eq!(gpu.download(&selected).unwrap(), [200., 201., 200., 201.]);
    drop(selected);
    drop(indices);
    drop(input);
    // Prime the four-byte sentinel size with NaN and the output size with
    // nonzero stale data. Empty contraction is computed natively as all zeros.
    let one = gpu.upload(&[f32::NAN]).unwrap();
    drop(one);
    let fill = gpu.upload(&[99.; 6]).unwrap();
    drop(fill);
    let a = gpu.upload(&[]).unwrap();
    let b = gpu.upload(&[]).unwrap();
    assert!(gpu.download(&a).unwrap().is_empty());
    assert!(gpu.download(&b).unwrap().is_empty());
    let c = gpu.matmul_buffers(&a, &b, 2, 0, 3).unwrap();
    assert_eq!(bits(&gpu.download(&c).unwrap()), vec![0; 6]);
    drop(c);
    drop(a);
    drop(b);
    assert_eq!(gpu.device_pool_usage().checked_out_allocations, 0);
    gpu.purge_device_pool();
    assert_eq!(gpu.memory_usage().total.live_allocations, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn concurrent_clones_cross_context_and_separate_staging_cache() {
    let gpu = backend_with_staging(
        MemoryBudget::UNLIMITED,
        config(65536, 7),
        StagingPoolConfig {
            max_cached_bytes: 65536,
            max_cached_allocations: 8,
        },
    );
    let other = backend(MemoryBudget::UNLIMITED, config(65536, 7));
    let foreign = other.upload(&[1.; 4]).unwrap();
    let before = gpu.device_pool_usage();
    assert!(matches!(gpu.download(&foreign), Err(Error::ForeignBuffer)));
    assert_eq!(gpu.device_pool_usage(), before);
    let gate = std::sync::Arc::new(std::sync::Barrier::new(4));
    let workers: Vec<_> = (0..4)
        .map(|worker| {
            let gpu = gpu.clone();
            let gate = gate.clone();
            std::thread::spawn(move || {
                gate.wait();
                for step in 0..8 {
                    let input: Vec<f32> = (0..17)
                        .map(|i| (worker * 1000 + step * 100 + i) as f32)
                        .collect();
                    cycle(&gpu, &input);
                }
            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
    let usage = gpu.device_pool_usage();
    assert_eq!(usage.hits + usage.misses, 4 * 8 * 4);
    assert_eq!(usage.misses, usage.new_allocations);
    assert_eq!(usage.recycled + usage.discarded, 4 * 8 * 4);
    assert_eq!(usage.checked_out_allocations, 0);
    assert!(usage.hits > 0);
    assert!(usage.cached_allocations <= 7);
    assert!(usage.cached_bytes <= 65536);
    assert!(usage.peak_cached_allocations <= 7);
    let staging = gpu.staging_pool_usage();
    assert_eq!(staging.checked_out_allocations, 0);
    assert!(staging.hits > 0);
    assert_eq!(gpu.memory_usage().device.live_bytes, usage.cached_bytes);
    assert_eq!(gpu.memory_usage().staging.live_bytes, staging.cached_bytes);
    gpu.purge_device_pool();
    assert_eq!(gpu.memory_usage().device.live_bytes, 0);
    assert_eq!(gpu.memory_usage().staging.live_bytes, staging.cached_bytes);
    gpu.purge_staging_pool();
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    assert_eq!(other.download(&foreign).unwrap(), [1.; 4]);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn permuted_matmul_shapes_reuse_payloads_and_parameters_against_f64_oracle() {
    let gpu = backend(MemoryBudget::UNLIMITED, config(65536, 7));
    let shapes = [
        (2, 3, 4),
        (3, 2, 4),
        (4, 3, 2),
        (3, 4, 2),
        (5, 7, 3),
        (7, 5, 3),
    ];
    let mut exact_values = 0;
    // The first four permutations require only tensor capacities 6, 8 and 12
    // F32 words. The last two require capacities 15, 21 and 35 words. Every
    // shape uses the same 4-word parameter buffer but different dimensions.
    for round in 0..3 {
        for (variant, (m, k, n)) in shapes.into_iter().enumerate() {
            let seed = round * 31 + variant * 11;
            let a: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + seed) % 37) as f32 - 18.) / 4.)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| (((i * 19 + seed * 5) % 29) as f32 - 14.) / 4.)
                .collect();
            let da = gpu.upload(&a).unwrap();
            let db = gpu.upload(&b).unwrap();
            let dc = gpu.matmul_buffers(&da, &db, m, k, n).unwrap();
            let actual = gpu.download(&dc).unwrap();
            let expected: Vec<f32> = (0..m * n)
                .map(|out| {
                    let row = out / n;
                    let col = out % n;
                    // Inputs are small multiples of 1/4, and all products
                    // and sums here are exactly representable as F32. Compute
                    // the independent scalar contraction in F64 anyway.
                    let value = (0..k).fold(0.0, |acc, inner| {
                        acc + f64::from(a[row * k + inner]) * f64::from(b[inner * n + col])
                    });
                    value as f32
                })
                .collect();
            exact_values += expected.len();
            assert_eq!(bits(&actual), bits(&expected), "{m}x{k}x{n}, round {round}");
            assert_eq!(gpu.download(&da).unwrap(), a);
            assert_eq!(gpu.download(&db).unwrap(), b);
        }
        let usage = gpu.device_pool_usage();
        assert_eq!(usage.new_allocations, 7);
        assert_eq!(usage.allocation_attempts, 7);
        assert_eq!(usage.cached_allocations, 7);
        assert_eq!(usage.cached_tensor_allocations, 6);
        assert_eq!(usage.cached_parameter_allocations, 1);
        assert_eq!(usage.checked_out_allocations, 0);
        assert_eq!(usage.hits, (round as u64 + 1) * 24 - 7);
        assert_eq!(gpu.memory_usage().device.live_bytes, usage.cached_bytes);
    }
    assert_eq!(gpu.stats().dispatches, 18);
    assert_eq!(exact_values, 210);
    eprintln!(
        "18 native matrix multiplications, {exact_values} exact F64-oracle outputs; pool {:?}",
        gpu.device_pool_usage()
    );
    assert_eq!(gpu.purge_device_pool().removed_allocations, 7);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}
