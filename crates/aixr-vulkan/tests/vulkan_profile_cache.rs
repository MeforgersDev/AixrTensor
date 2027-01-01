//! Native driver execution and persisted cache conformance.
use aixr_vulkan::*;
use std::{fs, sync::Arc, time::Instant};
fn open() -> VulkanBackend {
    let infos = enumerate_devices().unwrap();
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(infos[index].kind, AdapterKind::SoftwareCpu);
    }
    VulkanBackend::new_expected_uuid(index, infos[index].uuid, AdapterPolicy::AnyVulkan).unwrap()
}
fn execute(b: &VulkanBackend) -> usize {
    let mut checked = 0;
    for n in [1, 17, 64, 65, 129, 511, 2048] {
        let x: Vec<f32> = (0..n).map(|i| (i % 31) as f32 - 15.).collect();
        let y: Vec<f32> = (0..n).map(|i| (i % 17) as f32 - 8.).collect();
        let a = b.upload(&x).unwrap();
        let z = b.upload(&y).unwrap();
        let out = b.binary_buffers(BinaryOp::Mul, &a, &z).unwrap();
        assert_eq!(
            b.download(&out).unwrap(),
            x.iter().zip(&y).map(|(x, y)| x * y).collect::<Vec<_>>()
        );
        let neg = b.unary_buffer(UnaryOp::Neg, &out).unwrap();
        assert_eq!(
            b.download(&neg).unwrap(),
            x.iter().zip(&y).map(|(x, y)| -x * y).collect::<Vec<_>>()
        );
        checked += 2 * n;
    }
    checked
}
#[test]
#[ignore = "real Vulkan ICD required"]
fn actual_driver_pipeline_cache_fresh_reopen() {
    let p = std::env::temp_dir().join(format!("aixr-w20-cache-{}", std::process::id()));
    fs::create_dir(&p).unwrap();
    let file = p.join("cache.bin");
    let b = open();
    let limit = 16 * 1024 * 1024;
    let info = b.enable_pipeline_cache(None, limit).unwrap();
    assert_eq!(info.initial_native_bytes, 0);
    let cold = Instant::now();
    let n = execute(&b);
    let cold = cold.elapsed();
    let export = b.save_pipeline_cache_new_report(&file).unwrap();
    let packet = fs::read(&file).unwrap();
    assert_eq!(packet, export.packet);
    assert_eq!(packet, b.pipeline_cache_bytes().unwrap());
    assert_eq!(export.persisted_native_bytes, packet.len() - 80);
    match export.disposition {
        PipelineCacheDisposition::ValidatedNative => {
            assert_eq!(export.driver_bytes, export.persisted_native_bytes)
        }
        PipelineCacheDisposition::DriverEmpty => assert_eq!(export.driver_bytes, 0),
        PipelineCacheDisposition::DriverMalformedHeader => {
            assert!(export.driver_bytes > 0);
            assert_eq!(export.persisted_native_bytes, 0);
        }
    }
    println!(
        "actual driver export: disposition={:?} driver={} persisted={}",
        export.disposition, export.driver_bytes, export.persisted_native_bytes
    );
    assert!(b.save_pipeline_cache_new(&file).is_err());
    assert_eq!(packet, fs::read(&file).unwrap());
    let uuid = b.info().uuid;
    let first = b.session_id();
    drop(b);
    let b = open();
    let mut corrupt = packet.clone();
    corrupt[48] ^= 1; // check digest even if driver returns no bytes
    assert!(b.enable_pipeline_cache(Some(&corrupt), limit).is_err());
    assert!(b.load_pipeline_cache(&file, 31).is_err());
    let restored = b.load_pipeline_cache(&file, limit).unwrap();
    assert_eq!(info.key, restored.key);
    assert_eq!(restored.initial_native_bytes, packet.len() - 80);
    if restored.initial_native_bytes == 0 {
        println!(
            "no valid native cache payload persisted; reopened native empty cache, no warm-cache claim"
        );
    }
    assert_eq!(restored.pipeline_cache_uuid, info.pipeline_cache_uuid);
    assert_eq!(b.info().uuid, uuid);
    assert_ne!(b.session_id(), first);
    let warm = Instant::now();
    let n2 = execute(&b);
    let warm = warm.elapsed();
    assert_eq!(n, n2);
    assert!(b.enable_pipeline_cache(None, limit).is_err());
    println!(
        "W20 native cache payload={} bytes exact={} cold={cold:?} restored={warm:?} UUID={:?}",
        restored.initial_native_bytes,
        n + n2,
        restored.pipeline_cache_uuid
    );
    fs::remove_dir_all(p).unwrap();
}
#[test]
#[ignore = "real Vulkan ICD required"]
fn bounded_actual_dispatch_timestamps_with_concurrent_clones() {
    let b = Arc::new(open());
    assert!(b.enable_compute_profile(0).is_err());
    b.enable_compute_profile(19).unwrap();
    assert!(b.enable_compute_profile(19).is_err());
    let mut joins = Vec::new();
    for _ in 0..4 {
        let b = b.clone();
        joins.push(std::thread::spawn(move || execute(&b)));
    }
    let checked: usize = joins.into_iter().map(|j| j.join().unwrap()).sum();
    let logs = b.compute_profile().unwrap();
    assert_eq!(logs.issued, 56);
    assert_eq!(logs.evicted, 37);
    assert_eq!(logs.failed, 0);
    assert_eq!(logs.observations.len(), 19);
    for (i, r) in logs.observations.iter().enumerate() {
        assert_eq!(r.capture_id, logs.capture_id);
        assert_eq!(r.dispatch_id, 38 + i as u64);
        assert_eq!(r.session_id, b.session_id());
        assert_eq!(r.device_uuid, b.info().uuid);
        assert!(["Binary", "Unary"].contains(&r.kernel));
        assert!(r.host_end_ns >= r.host_start_ns);
        assert!(r.elapsed_device_ns.is_finite() && r.elapsed_device_ns >= 0.);
        let mask = if r.capability.valid_bits == 64 {
            u64::MAX
        } else {
            (1 << r.capability.valid_bits) - 1
        };
        assert_eq!(
            r.elapsed_ticks,
            r.end_ticks.wrapping_sub(r.start_ticks) & mask
        );
        assert_eq!(
            r.elapsed_device_ns,
            r.elapsed_ticks as f64 * r.capability.period_ns
        );
        if i > 0 {
            assert!(r.host_start_ns >= logs.observations[i - 1].host_end_ns);
        }
    }
    println!(
        "W20 compute observations={} evicted={} exact={} cap={:?}",
        logs.issued, logs.evicted, checked, logs.observations[0].capability
    );
    b.disable_compute_profile().unwrap();
    assert!(b.compute_profile().is_err());
    b.enable_compute_profile(1).unwrap();
    execute(&b);
    assert_ne!(b.compute_profile().unwrap().capture_id, logs.capture_id);
    assert_eq!(b.compute_profile().unwrap().observations[0].dispatch_id, 14);
    b.disable_compute_profile().unwrap();
}

#[test]
#[ignore = "real Vulkan ICD required"]
fn actual_typed_dispatch_timestamp_and_backing_inventory() {
    let base = open();
    let b = VulkanBackend::open_with_suballocation(
        AdapterSelector::Uuid(base.info().uuid),
        AdapterPolicy::AnyVulkan,
        MemoryBudget::UNLIMITED,
        StagingPoolConfig::DISABLED,
        SuballocationConfig {
            block_bytes: 65536,
            max_blocks: 8,
            max_idle_blocks: 2,
            max_live_slices: 128,
        },
    )
    .unwrap();
    b.enable_compute_profile(8).unwrap();
    fn verify(b: &VulkanBackend) {
        let inv = b.allocation_inventory();
        assert_eq!(inv.session_id, b.session_id());
        let mut byte = 0;
        let mut count = 0;
        for a in &inv.entries {
            assert_eq!(a.status, AllocationStatus::Live);
            assert_ne!(a.id, 0);
            assert!(!a.name.is_empty());
            assert!((a.heap_index as usize) < b.info().memory_heaps.len());
            byte += a.bytes;
            count += 1;
        }
        assert_eq!(byte, inv.usage.total.live_bytes);
        assert_eq!(count, inv.usage.total.live_allocations);
    }
    let mut values = 0;
    for i in 0..32 {
        let x = (0..137).map(|j| j - i).collect::<Vec<i32>>();
        let y = (0..137).map(|j| j % 17 - 8).collect::<Vec<i32>>();
        let a = b.upload_typed(TypedHostData::I32(&x), &[137]).unwrap();
        let z = b.upload_typed(TypedHostData::I32(&y), &[137]).unwrap();
        let c = b
            .typed_arithmetic(TypedArithmetic::Mul, TypedOverflow::Checked, &a, &z)
            .unwrap();
        let result = b.download_typed(&c).unwrap();
        assert_eq!(
            result,
            TypedValues::I32(x.iter().zip(y).map(|(x, y)| x * y).collect())
        );
        verify(&b);
        values += 137;
    }
    let p = b.compute_profile().unwrap();
    assert_eq!(p.issued, 32);
    assert_eq!(p.evicted, 24);
    assert_eq!(p.observations.len(), 8);
    assert!(p.observations.iter().all(|x| x.kernel == "TypedWords"));
    b.purge_suballocation().unwrap();
    verify(&b);
    assert!(b.allocation_inventory().entries.is_empty());
    println!("W20 native typed profile: {values} exact I32 values, {} observations, zero live backing after purge",p.issued);
}

#[test]
#[ignore = "real Vulkan ICD required"]
fn actual_memory_priority_feature_gated() {
    let base = open();
    let selector = AdapterSelector::Uuid(base.info().uuid);
    let p = MemoryPriorityPolicy {
        tensor: 0.75,
        parameter: 1.,
        staging: 0.25,
    };
    for sub in [
        None,
        Some(SuballocationConfig {
            block_bytes: 65536,
            max_blocks: 8,
            max_idle_blocks: 2,
            max_live_slices: 128,
        }),
    ] {
        let b = VulkanBackend::open_with_memory_priority(
            selector,
            AdapterPolicy::AnyVulkan,
            MemoryBudget::UNLIMITED,
            StagingPoolConfig::DISABLED,
            DevicePoolConfig::DISABLED,
            sub,
            p,
        );
        match b {
            Ok(b) => {
                assert_eq!(b.memory_priority_policy(), Some(p));
                let n = execute(&b);
                println!("W20 priority native supported exact={n}, policy={p:?}");
            }
            Err(Error::Unsupported(e)) => {
                assert!(e.contains("memory_priority") || e.contains("memoryPriority"));
                println!("W20 priority UNSUPPORTED_CAPABILITY: {e}");
            }
            Err(e) => panic!("unexpected priority initialization error: {e}"),
        }
    }
    assert!(VulkanBackend::open_with_memory_priority(
        selector,
        AdapterPolicy::AnyVulkan,
        MemoryBudget::UNLIMITED,
        StagingPoolConfig::DISABLED,
        DevicePoolConfig::DISABLED,
        None,
        MemoryPriorityPolicy {
            tensor: f32::NAN,
            ..p
        }
    )
    .is_err());
}

#[test]
#[ignore = "real Vulkan ICD required"]
fn once_recorded_late_bound_native_addresses_and_retained_results() {
    let b = open();
    b.enable_compute_profile(4).unwrap();
    let x = b.upload_addressable(&[1., 2.]).unwrap();
    let k = b.prepare_address_xor().unwrap();
    let y = b.address_xor(&k, &x, 0..2, 0x80000000).unwrap();
    assert_eq!(b.download(&y).unwrap(), [-1., -2.]);
    assert_eq!(
        b.compute_profile().unwrap().observations[0].kernel,
        "AddressXor"
    );
    b.disable_compute_profile().unwrap();
    let mut plan = b.prepare_recorded_address_xor(512).unwrap();
    let foreign = open();
    let bad = foreign.upload_addressable(&[1.]).unwrap();
    assert!(plan.execute(&bad, 0..1, 1).is_err());
    let mut old_outputs = Vec::new();
    let mut terms = 0;
    let before = b.stats();
    for i in 0..48u32 {
        let v = (0..(600 + i as usize))
            .map(|j| f32::from_bits((j as u32).wrapping_mul(0x7cad_9f13).wrapping_add(i)))
            .collect::<Vec<_>>();
        let n = 1 + ((i * 127) % 512) as usize;
        let offset = (i % 61) as usize;
        let mask = i.wrapping_mul(0x5bd1_e995);
        let a = b.upload_addressable(&v).unwrap();
        assert!(plan.execute(&a, 0..513, mask).is_err());
        let z = plan.execute(&a, offset..offset + n, mask).unwrap();
        let want = v[offset..offset + n]
            .iter()
            .map(|x| x.to_bits() ^ mask)
            .collect::<Vec<_>>();
        assert_eq!(
            b.download_addressable(&z)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            want
        );
        terms += n as u64;
        old_outputs.push((z, want));
    }
    for (z, want) in old_outputs {
        assert_eq!(
            b.download_addressable(&z)
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            want
        );
    }
    let end = b.stats();
    let s = plan.stats();
    assert_eq!(s.recordings, 1);
    assert_eq!(s.replays, 48);
    assert_eq!(s.address_table_bytes, 48 * 24);
    assert_eq!(s.payload_copy_bytes, 0);
    assert_eq!(s.logical_words, terms);
    assert_eq!(end.dispatches - before.dispatches, 48);
    println!(
        "W20 actual address replay: {s:?}, {} exact scalar checks",
        2 * terms
    );
}

#[test]
#[ignore = "real Vulkan ICD required"]
fn actual_allocation_names_aliases_backing_offsets_cache_generations() {
    let base = open();
    for shared in [false, true] {
        let selector = AdapterSelector::Uuid(base.info().uuid);
        let b = if shared {
            VulkanBackend::open_with_suballocation(
                selector,
                AdapterPolicy::AnyVulkan,
                MemoryBudget::UNLIMITED,
                StagingPoolConfig::DISABLED,
                SuballocationConfig {
                    block_bytes: 65536,
                    max_blocks: 8,
                    max_idle_blocks: 2,
                    max_live_slices: 128,
                },
            )
            .unwrap()
        } else {
            VulkanBackend::open_with_allocation_pools(
                selector,
                AdapterPolicy::AnyVulkan,
                MemoryBudget::UNLIMITED,
                StagingPoolConfig::DISABLED,
                DevicePoolConfig {
                    max_cached_bytes: 65536,
                    max_cached_allocations: 64,
                },
            )
            .unwrap()
        };
        let mut last = None;
        for n in 0..256 {
            let a = b.upload(&[n as f32; 17]).unwrap();
            let clone = a.clone();
            let a0 = a.allocation_attribution();
            assert!(a.name_allocation(&"x".repeat(129)).is_err());
            a.name_allocation("custom-weight").unwrap();
            assert_eq!(a.allocation_attribution(), clone.allocation_attribution());
            assert_eq!(clone.allocation_attribution().name, "custom-weight");
            if let Some((id, generation)) = last {
                if !shared && id == a0.id {
                    assert!(a0.checkout_generation > generation);
                }
            }
            last = Some((a0.id, a0.checkout_generation));
            let z = b.upload(&[2.; 7]).unwrap();
            let q = b.allocation_inventory();
            for r in &q.resources {
                let parent = q.entries.iter().find(|p| p.id == r.backing_id).unwrap();
                assert!(r.offset + r.reserved_bytes <= parent.bytes);
                assert!(r.bytes <= r.reserved_bytes);
            }
            let z0 = z.allocation_attribution();
            if a0.backing_id == z0.backing_id {
                assert!(
                    a0.offset + a0.reserved_bytes <= z0.offset
                        || z0.offset + z0.reserved_bytes <= a0.offset
                );
            }
            drop(a);
            assert_eq!(
                clone.allocation_attribution().status,
                ResourceStatus::Active
            );
            drop(clone);
            let q = b.allocation_inventory();
            if shared {
                assert!(!q.resources.iter().any(|r| r.id == a0.id));
            } else {
                assert!(q.resources.iter().any(|r| r.id == a0.id
                    && r.status == ResourceStatus::Cached
                    && r.name == "cached-buffer"));
            }
        }
        if shared {
            let a = b.upload(&[1.; 37]).unwrap();
            let id = a.allocation_attribution().backing_id;
            b.purge_suballocation().unwrap();
            let q = b.allocation_inventory();
            assert!(q.entries.iter().any(|e| e.id == id && e.retired));
            drop(a);
        } else {
            b.purge_device_pool();
        }
        assert!(b.allocation_inventory().resources.is_empty());
        assert!(b.allocation_inventory().entries.is_empty());
    }
    println!("W20 native allocation inventory exact: 512 two-buffer/alias lifecycle rounds, zero live resources after purge");
}

#[test]
#[ignore = "real Vulkan ICD required"]
fn actual_empty_native_cache_import_does_not_fabricate_header() {
    use sha2::{Digest, Sha256};
    let b = open();
    let limit = 16 * 1024 * 1024;
    let info = b.enable_pipeline_cache(None, limit).unwrap();
    // Explicit test fixture for an empty export envelope, not claim that
    // the current software driver actually returned an empty payload.
    let envelope = |payload: &[u8]| {
        let mut packet = Vec::new();
        packet.extend_from_slice(b"AXVKPC01");
        packet.extend_from_slice(&info.key);
        packet.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        packet.extend_from_slice(&Sha256::digest(payload));
        packet.extend_from_slice(payload);
        packet
    };
    let original = execute(&b);
    drop(b);
    let b = open();
    for len in 1..32 {
        assert!(b
            .enable_pipeline_cache(Some(&envelope(&vec![0; len])), limit)
            .is_err());
    }
    let empty = envelope(&[]);
    assert_eq!(empty.len(), 80);
    let restored = b.enable_pipeline_cache(Some(&empty), limit).unwrap();
    assert_eq!(restored.key, info.key);
    assert_eq!(restored.initial_native_bytes, 0);
    let reopened = execute(&b);
    assert_eq!(original, reopened);
    let actual = b.pipeline_cache_export().unwrap();
    assert_eq!(actual.packet.len(), 80 + actual.persisted_native_bytes);
    println!("explicit empty-envelope native import: {} exact scalars, initial 0 bytes, actual driver {} bytes, persisted {} bytes, {:?}; 31 nonzero short envelopes rejected",original+reopened,actual.driver_bytes,actual.persisted_native_bytes,actual.disposition);
}
