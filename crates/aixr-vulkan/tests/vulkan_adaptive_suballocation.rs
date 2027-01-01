//! Actual native grouped allocations with independent content and telemetry
//! checks. Software Vulkan measurements are not physical VRAM or GPU timings.
use aixr_vulkan::{
    enumerate_devices, AdapterKind, AdapterPolicy, AdapterSelector, BinaryOp, Error, GpuBuffer,
    MemoryBudget, StagingPoolConfig, SuballocationConfig, SuballocationFit, SuballocationGrowth,
    SuballocationPolicy, VulkanBackend,
};
use std::time::{Duration, Instant};
fn open(policy: SuballocationPolicy, max: u64, budget: MemoryBudget) -> VulkanBackend {
    let devices = enumerate_devices().unwrap();
    let i = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let g = VulkanBackend::open_with_suballocation_policy(
        AdapterSelector::ExpectedUuid {
            index: i,
            uuid: devices[i].uuid,
        },
        AdapterPolicy::AnyVulkan,
        budget,
        StagingPoolConfig::DISABLED,
        SuballocationConfig {
            block_bytes: max,
            max_blocks: 64,
            max_idle_blocks: 8,
            max_live_slices: 4096,
        },
        policy,
    )
    .unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(g.info().kind, AdapterKind::SoftwareCpu);
    }
    g
}
fn fixed(fit: SuballocationFit) -> SuballocationPolicy {
    SuballocationPolicy {
        fit,
        growth: SuballocationGrowth::Fixed,
    }
}
fn adaptive() -> SuballocationPolicy {
    SuballocationPolicy {
        fit: SuballocationFit::SegregatedBestFit,
        growth: SuballocationGrowth::Adaptive {
            min_block_bytes: 512,
        },
    }
}
fn validate(g: &VulkanBackend) {
    let s = g.suballocation_usage().unwrap();
    assert_eq!(
        s.backing_bytes,
        s.live_range_bytes + s.available_range_bytes + s.retired_free_bytes
    );
    assert!(s.largest_free_range <= s.available_range_bytes);
    assert_eq!(s.backing_bytes, g.memory_usage().device.live_bytes);
    assert!(s.live_slices <= s.config.max_live_slices);
    if s.blocks > 0 {
        assert!(
            s.smallest_block_bytes <= s.largest_block_bytes
                && s.largest_block_bytes <= s.config.block_bytes
        );
    } else {
        assert_eq!(s.smallest_block_bytes, 0);
        assert_eq!(s.largest_block_bytes, 0);
    }
}
#[test]
#[ignore = "actual Vulkan ICD required"]
fn real_adaptive_groups_reduce_small_working_set_backing_and_match_content() {
    let mut measurements = vec![];
    for policy in [
        fixed(SuballocationFit::SortedBestFit),
        fixed(SuballocationFit::SegregatedBestFit),
        adaptive(),
    ] {
        let g = open(policy, 16384, MemoryBudget::UNLIMITED);
        let mut inputs = Vec::new();
        let mut expected = Vec::new();
        for i in 0..17 {
            let v = (0..(11 + i % 7) * 3)
                .map(|j| ((i * 13 + j * 7) % 83) as f32 / 8.)
                .collect::<Vec<_>>();
            inputs.push(g.upload(&v).unwrap());
            expected.push(v);
            validate(&g);
        }
        let mut n = 0;
        let mut samples = vec![];
        for iteration in 0..8 {
            let start = Instant::now();
            // A separate parameter group must retain its independent native
            // backing; neither group can satisfy the other's bindings.
            for j in 0..inputs.len() {
                let out = g
                    .binary_buffers(BinaryOp::Add, &inputs[j], &inputs[j])
                    .unwrap();
                let result = g.download(&out).unwrap();
                assert_eq!(
                    result,
                    expected[j].iter().map(|v| v + v).collect::<Vec<_>>()
                );
                n += result.len();
            }
            validate(&g);
            if iteration > 0 {
                samples.push(start.elapsed());
            }
        }
        samples.sort_unstable();
        let s = g.suballocation_usage().unwrap();
        assert_eq!(s.policy, policy);
        assert!(s.slices_from_existing_blocks > 100);
        assert!(
            g.memory_usage().parameter.live_bytes > 0 && g.memory_usage().tensor.live_bytes > 0
        );
        measurements.push((
            s.peak_backing_bytes,
            s.native_blocks_allocated,
            s.range_candidates_examined,
            samples[3],
        ));
        println!("native allocator {:?}: exact values={n}, peak backing={}B group size min={} max={}, blocks={} reused_slices={} probes={} warm median {:?}",
            policy,s.peak_backing_bytes,s.smallest_block_bytes,s.largest_block_bytes,s.native_blocks_allocated,s.slices_from_existing_blocks,s.range_candidates_examined,samples[3]);
        drop(inputs);
        validate(&g);
        let report = g.purge_suballocation().unwrap();
        assert_eq!(report.retired_blocks, 0);
        assert!(report.removed_bytes > 0);
        assert_eq!(g.memory_usage().total.live_bytes, 0);
    }
    assert_eq!(measurements[0].0, measurements[1].0);
    assert_eq!(measurements[0].1, measurements[1].1);
    assert!(
        measurements[2].0 < measurements[0].0,
        "adaptive peak did not decrease: {measurements:?}"
    );
}

#[test]
#[ignore = "actual Vulkan ICD required"]
fn actual_adaptive_growth_pressure_retries_minimum_without_dedicated_fallback() {
    let g = open(
        adaptive(),
        8192,
        MemoryBudget {
            max_device_bytes: 1024,
            max_staging_bytes: 4096,
            max_total_bytes: 8192,
            max_allocations: 32,
        },
    );
    let x = vec![1.25; 128];
    let y = vec![-2.5; 128];
    let a = g.upload(&x).unwrap();
    validate(&g);
    let s = g.suballocation_usage().unwrap();
    assert_eq!(s.backing_bytes, 512);
    let b = g.upload(&y).unwrap();
    validate(&g);
    let s = g.suballocation_usage().unwrap();
    assert_eq!(s.backing_bytes, 1024);
    assert_eq!(s.blocks, 2);
    assert_eq!(s.adaptive_minimum_retries, 1);
    assert_eq!(s.oversized_requests, 0);
    assert_eq!(s.largest_block_bytes, 512);
    assert_eq!(g.download(&a).unwrap(), x);
    assert_eq!(g.download(&b).unwrap(), y);
    assert!(matches!(g.upload(&[3.]), Err(Error::Limit { .. })));
    assert_eq!(g.suballocation_usage().unwrap().backing_bytes, 1024);
    assert_eq!(g.memory_usage().total.pending_bytes, 0);
    let p = g.purge_suballocation().unwrap();
    assert_eq!(p.retired_blocks, 2);
    assert_eq!(p.retired_bytes, 1024);
    assert_eq!(p.removed_bytes, 0);
    assert_eq!(g.download(&a).unwrap(), x);
    assert_eq!(g.download(&b).unwrap(), y);
    drop((a, b));
    assert_eq!(g.memory_usage().total.live_bytes, 0);
    assert_eq!(g.suballocation_usage().unwrap().blocks, 0);

    let g = open(adaptive(), 1024, MemoryBudget::UNLIMITED);
    let v = (0..513).map(|i| i as f32 - 19.).collect::<Vec<_>>();
    let a = g.upload(&v).unwrap();
    let s = g.suballocation_usage().unwrap();
    assert_eq!(s.oversized_requests, 1);
    assert_eq!(s.blocks, 0);
    assert!(g.memory_usage().device.live_bytes >= v.len() as u64 * 4);
    assert_eq!(g.download(&a).unwrap(), v);
    drop(a);
    assert_eq!(g.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "actual Vulkan ICD required"]
fn seeded_actual_fragmentation_and_content_across_allocation_modes() {
    let mut counts = Vec::new();
    for policy in [
        fixed(SuballocationFit::SortedBestFit),
        fixed(SuballocationFit::SegregatedBestFit),
        adaptive(),
    ] {
        let g = open(policy, 8192, MemoryBudget::UNLIMITED);
        let mut active: Vec<(GpuBuffer, Vec<f32>)> = vec![];
        let mut seed = 0xfe94_bda6_d730_8bc1_u64;
        let mut exact = 0;
        let mut durations = Vec::new();
        for i in 0..300 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if !active.is_empty() && ((seed >> 60) < 7 || active.len() > 40) {
                let (x, want) = active.swap_remove(seed as usize % active.len());
                assert_eq!(g.download(&x).unwrap(), want);
                exact += want.len();
                drop(x);
            } else {
                let n = (seed >> 21) as usize % 137 + 1;
                let want = (0..n)
                    .map(|j| ((i * 131 + j * 67) % 491) as f32 / 16. - 15.)
                    .collect::<Vec<_>>();
                let time = Instant::now();
                let x = g.upload(&want).unwrap();
                durations.push(time.elapsed());
                active.push((x, want));
            }
            validate(&g);
        }
        for (x, want) in active {
            assert_eq!(g.download(&x).unwrap(), want);
            exact += want.len();
        }
        durations.sort_unstable();
        let s = g.suballocation_usage().unwrap();
        counts.push((exact, s.peak_backing_bytes, s.range_candidates_examined));
        println!("seeded native policy {policy:?}: exact {exact} scalar readbacks, peak={}B, {} candidate checks, native same-input upload median {:?}",
          s.peak_backing_bytes,s.range_candidates_examined,durations.get(durations.len()/2).unwrap_or(&Duration::ZERO));
        g.purge_suballocation();
        assert_eq!(g.memory_usage().total.live_bytes, 0);
        assert_eq!(
            g.suballocation_usage().unwrap().range_candidates_examined,
            s.range_candidates_examined
        );
    }
    assert_eq!(counts[0].0, counts[1].0);
    assert_eq!(counts[1].0, counts[2].0);
    assert_eq!(counts[0].1, counts[1].1);
    assert!(counts[1].2 <= counts[0].2);
}
