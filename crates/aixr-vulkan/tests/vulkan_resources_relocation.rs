//! Native mixed resource allocation and quiescent registry relocation.
//! The real software ICD is not evidence of physical hardware qualification.
use aixr_vulkan::*;
use std::sync::{Arc, Barrier};

fn selection() -> AdapterSelector {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let infos = enumerate_devices().unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(infos[index].kind, AdapterKind::SoftwareCpu);
    }
    AdapterSelector::ExpectedUuid {
        index,
        uuid: infos[index].uuid,
    }
}

#[test]
#[ignore = "real Vulkan ICD required"]
fn native_buffer_image_granularity_and_exact_roundtrips() {
    let backend = VulkanBackend::open(selection(), AdapterPolicy::AnyVulkan).unwrap();
    let mut total = 0;
    for format in [ImageWords::Unsigned32, ImageWords::Float32] {
        for (w, h) in [(1, 1), (3, 5), (17, 21), (64, 9), (63, 65)] {
            let mut arena = backend.image_arena(w, h, format).unwrap();
            let info = arena.info();
            assert_eq!(info.source.offset % info.source.alignment, 0);
            assert_eq!(info.image.offset % info.image.alignment, 0);
            assert_eq!(info.destination.offset % info.destination.alignment, 0);
            for (a, b) in [(info.source, info.image), (info.image, info.destination)] {
                assert!(
                    (a.offset + a.requirement_bytes - 1) / info.granularity
                        < b.offset / info.granularity
                );
            }
            assert_eq!(backend.memory_usage().device.live_allocations, 1);
            assert_eq!(
                backend.memory_usage().device.live_bytes,
                info.allocation_bytes
            );
            assert!(arena.roundtrip(&[]).is_err());
            let mut seed = 0xace0_2795u32;
            for round in 0..3 {
                let values = (0..w * h)
                    .map(|index| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        if format == ImageWords::Float32 {
                            match index % 11 {
                                0 => 0x8000_0000,
                                1 => 0x7fc0_0021 + round,
                                2 => 0xff80_0000,
                                3 => 0x7f80_0000,
                                4 => 1,
                                _ => seed,
                            }
                        } else {
                            seed
                        }
                    })
                    .collect::<Vec<_>>();
                assert_eq!(arena.roundtrip(&values).unwrap(), values);
                total += values.len();
            }
            println!(
                "native image {format:?} {w}x{h} page={} backing={} ranges={:?}/{:?}/{:?}",
                info.granularity, info.allocation_bytes, info.source, info.image, info.destination
            );
            drop(arena);
            assert_eq!(backend.memory_usage().total.live_bytes, 0);
        }
    }
    assert!(backend.image_arena(0, 1, ImageWords::Unsigned32).is_err());
    println!(
        "actual mixed native buffer/image exact words={total}, stats={:?}",
        backend.stats()
    );
}

#[test]
#[ignore = "real Vulkan ICD required"]
fn mixed_resource_budget_failure_rolls_back_and_does_not_leak() {
    let b = VulkanBackend::open_with_memory_budget(
        selection(),
        AdapterPolicy::AnyVulkan,
        MemoryBudget {
            max_device_bytes: 128,
            max_staging_bytes: 4096,
            max_total_bytes: 4224,
            max_allocations: 8,
        },
    )
    .unwrap();
    let before = b.memory_usage();
    assert!(b.image_arena(64, 64, ImageWords::Unsigned32).is_err());
    let after = b.memory_usage();
    assert_eq!(after.total.live_bytes, 0);
    assert_eq!(after.total.pending_bytes, 0);
    assert!(after.denied_reservations > before.denied_reservations);
}

fn store(device_bytes: u64, max_copy: u64) -> RelocatableStore {
    RelocatableStore::open(
        selection(),
        AdapterPolicy::AnyVulkan,
        MemoryBudget {
            max_device_bytes: device_bytes,
            max_staging_bytes: 1 << 20,
            max_total_bytes: device_bytes + (1 << 20),
            max_allocations: 64,
        },
        SuballocationConfig {
            block_bytes: 4096,
            max_blocks: 64,
            max_idle_blocks: 0,
            max_live_slices: 2048,
        },
        SuballocationPolicy {
            fit: SuballocationFit::SegregatedBestFit,
            growth: SuballocationGrowth::Fixed,
        },
        RelocationLimits {
            max_tensors: 128,
            max_logical_bytes: 1 << 20,
            max_copy_bytes_per_pass: max_copy,
        },
    )
    .unwrap()
}

#[test]
#[ignore = "real Vulkan ICD required"]
fn relocation_reclaims_actual_fragmented_backing_preserves_owners_and_compute() {
    let s = Arc::new(store(1 << 20, 1 << 20));
    assert!(s.adapter().uuid.iter().any(|v| *v != 0));
    let mut handles = vec![];
    let mut values = vec![];
    // Four 1KiB allocations fit in each 4KiB block. Retaining one per
    // block produces six real partially occupied blocks and 75% holes.
    for i in 0..24 {
        let a = (0..256)
            .map(|j| (i * 31 + j) as f32 / 8.)
            .collect::<Vec<_>>();
        handles.push(s.upload(&a).unwrap());
        values.push(a);
    }
    for (i, &h) in handles.iter().enumerate() {
        if i % 4 != 0 {
            s.remove(h).unwrap();
            assert!(s.download(h).is_err());
        }
    }
    let before = s.snapshot().unwrap();
    assert_eq!(before.live_tensors, 6);
    assert_eq!(before.allocation.blocks, 6);
    assert_eq!(before.allocation.backing_bytes, 6 * 4096);
    let sync = Arc::new(Barrier::new(3));
    let live = handles[0];
    let expected = values[0].clone();
    let mut readers = vec![];
    for _ in 0..2 {
        let s = s.clone();
        let sync = sync.clone();
        let expected = expected.clone();
        readers.push(std::thread::spawn(move || {
            sync.wait();
            for _ in 0..10 {
                assert_eq!(s.download(live).unwrap(), expected);
            }
        }));
    }
    sync.wait();
    let r = s.compact().unwrap();
    for reader in readers {
        reader.join().unwrap();
    }
    assert_eq!(r.native_copy_bytes, 6 * 1024);
    assert_eq!(r.moved_tensors, 6);
    assert_eq!(r.after.epoch, 1);
    assert_eq!(r.old_blocks.retired_blocks, 6);
    assert_eq!(r.after.allocation.retired_blocks, 0);
    assert_eq!(r.after.allocation.backing_bytes, 2 * 4096);
    assert_eq!(
        r.after.execution.tensor_upload_bytes,
        r.before.execution.tensor_upload_bytes
    );
    assert_eq!(
        r.after.execution.download_bytes,
        r.before.execution.download_bytes
    );
    assert_eq!(
        r.after.execution.device_copy_bytes - r.before.execution.device_copy_bytes,
        r.native_copy_bytes
    );
    let mut total = 0;
    for i in (0..24).step_by(4) {
        assert_eq!(s.download(handles[i]).unwrap(), values[i]);
        let result = s.binary(BinaryOp::Add, handles[i], handles[i]).unwrap();
        assert_eq!(
            s.download(result).unwrap(),
            values[i].iter().map(|v| v + v).collect::<Vec<_>>()
        );
        total += 512;
        s.remove(result).unwrap();
    }
    let a = s.upload(&[1., 2., 3., 4., 5., 6.]).unwrap();
    let b = s.upload(&[7., 8., 9., 10., 11., 12.]).unwrap();
    let c = s.matmul(a, b, 2, 3, 2).unwrap();
    assert_eq!(s.download(c).unwrap(), vec![58., 64., 139., 154.]);
    let d = s.unary(UnaryOp::Neg, c).unwrap();
    assert_eq!(s.download(d).unwrap(), vec![-58., -64., -139., -154.]);
    for h in [a, b, c, d] {
        s.remove(h).unwrap();
    }
    let e = s
        .upload(&[
            f32::from_bits(0x7fc0_1234),
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ])
        .unwrap();
    s.compact().unwrap();
    assert_eq!(
        s.download(e)
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        vec![0x7fc0_1234, 0x8000_0000, 0x7f80_0000, 0xff80_0000]
    );
    s.remove(e).unwrap();
    for i in (0..24).step_by(4) {
        s.remove(handles[i]).unwrap();
    }
    assert_eq!(s.snapshot().unwrap().native.device.live_bytes, 0);
    println!("relocation exact compute+copy scalars={total}, real backing {} -> {} B; native copies={} B",r.before.allocation.backing_bytes,r.after.allocation.backing_bytes,r.native_copy_bytes);
}

#[test]
#[ignore = "real Vulkan ICD required"]
fn relocation_failure_is_atomic_and_foreign_stale_handles_reject() {
    let s = store(8192, 8192);
    let other = store(1 << 20, 1 << 20);
    let a = s.upload(&vec![3.; 768]).unwrap(); // 3KiB first block
    let b = s.upload(&vec![7.; 768]).unwrap(); // 3KiB second block
    let c = other.upload(&[1.]).unwrap();
    assert!(matches!(s.download(c), Err(Error::ForeignBuffer)));
    let before = s.snapshot().unwrap();
    assert!(s.compact().is_err());
    assert_eq!(s.download(a).unwrap(), vec![3.; 768]);
    assert_eq!(s.download(b).unwrap(), vec![7.; 768]);
    let after = s.snapshot().unwrap();
    assert_eq!(after.epoch, before.epoch);
    assert_eq!(after.live_tensors, before.live_tensors);
    assert_eq!(
        after.native.device.live_bytes,
        before.native.device.live_bytes
    );
    s.remove(a).unwrap();
    let report = s.compact().unwrap();
    assert_eq!(report.after.epoch, 1);
    assert_eq!(s.download(b).unwrap(), vec![7.; 768]);
    let d = s.upload(&[1.]).unwrap();
    assert_ne!(d, a);
    assert!(s.download(a).is_err());
    let bounded = store(1 << 20, 7);
    let x = bounded.upload(&[1., 2.]).unwrap();
    let b1 = bounded.snapshot().unwrap();
    assert!(bounded.compact().is_err());
    assert_eq!(bounded.snapshot().unwrap(), b1);
    assert_eq!(bounded.download(x).unwrap(), vec![1., 2.]);
}
