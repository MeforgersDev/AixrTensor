use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, PackedKvFormat, VulkanBackend};
fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_TEST_DEVICE").map_or(0, |s| s.parse().unwrap());
    let devices = enumerate_devices().unwrap();
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, devices[index].uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    gpu
}
fn quant_reference(values: &[f32], width: usize, format: PackedKvFormat) -> Vec<f64> {
    let bound = if format == PackedKvFormat::Q8 {
        127.
    } else {
        7.
    };
    values
        .chunks_exact(width)
        .flat_map(|row| {
            let abs = row.iter().map(|v| v.abs()).fold(0f32, f32::max);
            let scale = if abs == 0. {
                1.
            } else {
                (abs / bound).max(f32::MIN_POSITIVE)
            };
            row.iter().map(move |&v| {
                f64::from((v / scale).clamp(-bound, bound).round_ties_even()) * f64::from(scale)
            })
        })
        .collect()
}
fn reference(q: &[f32], k: &[f64], v: &[f64], width: usize, scale: f32) -> Vec<f64> {
    q.chunks_exact(width)
        .flat_map(|row| {
            let scores = k
                .chunks_exact(width)
                .map(|krow| {
                    row.iter()
                        .zip(krow)
                        .map(|(&q, &k)| f64::from(q) * k)
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights = scores
                .iter()
                .map(|s| (s - maximum).exp())
                .collect::<Vec<_>>();
            let denom = weights.iter().sum::<f64>();
            (0..width).map(move |c| {
                weights
                    .iter()
                    .zip(v.chunks_exact(width))
                    .map(|(w, v)| w * v[c])
                    .sum::<f64>()
                    / denom
            })
        })
        .collect()
}
#[test]
#[ignore = "requires actual Vulkan compute"]
fn actual_packed_q4_q8_head_rows_native_attention_and_prefix() {
    let gpu = backend();
    let mut count = 0;
    let mut max = 0f64;
    let mut payload = 0;
    let mut dense_payload = 0;
    for format in [PackedKvFormat::Q8, PackedKvFormat::Q4] {
        for width in [1usize, 4, 7, 33, 65, 129] {
            let rows = 7;
            let queries = 3;
            let k = (0..rows * width)
                .map(|i| {
                    if i / width == 2 {
                        0.
                    } else {
                        ((i * 17 + 5) % 113) as f32 / 32. - 1.75
                    }
                })
                .collect::<Vec<_>>();
            let v = (0..rows * width)
                .map(|i| {
                    if i / width == 3 {
                        0.
                    } else {
                        ((i * 31 + 7) % 127) as f32 / 64. - 0.98
                    }
                })
                .collect::<Vec<_>>();
            let q = (0..queries * width)
                .map(|i| ((i * 13 + 1) % 61) as f32 / 64. - 0.5)
                .collect::<Vec<_>>();
            let kref = quant_reference(&k, width, format);
            let vref = quant_reference(&v, width, format);
            let kd = gpu.upload(&k).unwrap();
            let vd = gpu.upload(&v).unwrap();
            let qd = gpu.upload(&q).unwrap();
            let before = gpu.stats();
            let key = gpu.pack_kv_rows(&kd, rows, width, format).unwrap();
            let value = gpu.pack_kv_rows(&vd, rows, width, format).unwrap();
            assert_eq!(
                key.payload_bytes(),
                (rows * format.row_bytes(width).unwrap()) as u64
            );
            assert!(key.allocation_bytes() >= key.payload_bytes());
            assert_eq!(gpu.stats().tensor_upload_bytes, before.tensor_upload_bytes);
            payload += key.payload_bytes() + value.payload_bytes();
            dense_payload += kd.logical_bytes() + vd.logical_bytes();
            for rows in [1, 4, 7] {
                let key = gpu.prefix_packed_kv(&key, rows).unwrap();
                let value = gpu.prefix_packed_kv(&value, rows).unwrap();
                for (actual, expected) in [
                    (gpu.decode_packed_kv(&key).unwrap(), &kref),
                    (gpu.decode_packed_kv(&value).unwrap(), &vref),
                ] {
                    let actual = gpu.download(&actual).unwrap();
                    for (&a, &r) in actual.iter().zip(expected) {
                        assert!(
                            (f64::from(a) - r).abs() < 3e-7,
                            "packed {format:?} {width} {a} {r}"
                        );
                        count += 1;
                    }
                }
                let stats = gpu.stats();
                let scale = 1. / (width as f32).sqrt();
                let actual = gpu
                    .packed_kv_attention(&qd, &key, &value, queries, scale)
                    .unwrap();
                let actual = gpu.download(&actual).unwrap();
                let expected = reference(
                    &q,
                    &kref[..rows * width],
                    &vref[..rows * width],
                    width,
                    scale,
                );
                for (&a, r) in actual.iter().zip(expected) {
                    let err = (f64::from(a) - r).abs();
                    max = max.max(err);
                    assert!(
                        err < 4e-6 + 2e-6 * r.abs(),
                        "packed attn {format:?} {width} {rows} {a} {r}"
                    );
                    count += 1;
                }
                assert_eq!(gpu.stats().tensor_upload_bytes, stats.tensor_upload_bytes);
                assert!(gpu.stats().dispatches > stats.dispatches);
            }
            let first = gpu.prefix_packed_kv(&key, 2).unwrap();
            let second = gpu.prefix_packed_kv(&key, 5).unwrap();
            let joined = gpu.concat_packed_kv(&first, &second).unwrap();
            assert_eq!(joined.rows(), 7);
            let actual = gpu
                .download(&gpu.decode_packed_kv(&joined).unwrap())
                .unwrap();
            let expected = kref[..2 * width].iter().chain(&kref[..5 * width]);
            for (&a, &r) in actual.iter().zip(expected) {
                assert!((f64::from(a) - r).abs() < 3e-7);
                count += 1;
            }
            let invalid_before = gpu.stats().dispatches;
            assert!(gpu.prefix_packed_kv(&key, rows + 1).is_err());
            assert!(gpu.pack_kv_rows(&kd, rows, width + 1, format).is_err());
            assert!(gpu
                .packed_kv_attention(&qd, &key, &value, queries + 1, 1.)
                .is_err());
            assert_eq!(gpu.stats().dispatches, invalid_before);
        }
    }
    assert!(payload < dense_payload);
    eprintln!("actual packed KV: {count} independent F64 scalar comparisons; max attention error {max}, logical packed {payload}/{dense_payload} bytes; no native payload upload during pack/attention");
}

#[test]
fn serialized_packed_kv_validation_is_bounded_and_rejects_bad_codes() {
    use aixr_vulkan::validate_packed_kv_bytes;
    for fmt in [PackedKvFormat::Q8, PackedKvFormat::Q4] {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1f32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        assert!(validate_packed_kv_bytes(&bytes, 1, 1, fmt).is_ok());
        assert!(validate_packed_kv_bytes(&bytes, usize::MAX, usize::MAX, fmt).is_err());
        assert!(validate_packed_kv_bytes(&bytes, 0, 1, fmt).is_err());
        assert!(validate_packed_kv_bytes(&bytes[..7], 1, 1, fmt).is_err());
        for bad in [f32::NAN, f32::INFINITY, 0., -1., f32::from_bits(1)] {
            bytes[..4].copy_from_slice(&bad.to_le_bytes());
            assert!(validate_packed_kv_bytes(&bytes, 1, 1, fmt).is_err());
        }
        bytes[..4].copy_from_slice(&1f32.to_le_bytes());
        let reserved = 1u32 << (fmt.bits() - 1);
        bytes[4..].copy_from_slice(&reserved.to_le_bytes());
        assert!(validate_packed_kv_bytes(&bytes, 1, 1, fmt).is_err());
        bytes[4..].copy_from_slice(&(1u32 << fmt.bits()).to_le_bytes());
        assert!(validate_packed_kv_bytes(&bytes, 1, 1, fmt).is_err());
        bytes[..4].copy_from_slice(&f32::MAX.to_le_bytes());
        bytes[4..].copy_from_slice(&3u32.to_le_bytes());
        assert!(validate_packed_kv_bytes(&bytes, 1, 1, fmt).is_err());
    }
}

#[test]
#[ignore = "requires actual Vulkan compute"]
fn actual_partitioned_packed_page_attention_native_merge_and_cow() {
    let gpu = backend();
    let mut compared = 0;
    let mut max = 0.;
    let mut merged_pages = 0;
    for format in [PackedKvFormat::Q8, PackedKvFormat::Q4] {
        for (rows, width, queries, page_rows) in [
            (37usize, 7usize, 3usize, 5usize),
            (71, 65, 2, 16),
            (513, 13, 4, 32),
        ] {
            let k = (0..rows * width)
                .map(|i| ((i * 17 + 5) % 113) as f32 / 32. - 1.75)
                .collect::<Vec<_>>();
            let v = (0..rows * width)
                .map(|i| ((i * 31 + 7) % 127) as f32 / 64. - 0.98)
                .collect::<Vec<_>>();
            let q = (0..queries * width)
                .map(|i| ((i * 13 + 1) % 61) as f32 / 64. - 0.5)
                .collect::<Vec<_>>();
            let kref = quant_reference(&k, width, format);
            let vref = quant_reference(&v, width, format);
            let kd = gpu.upload(&k).unwrap();
            let vd = gpu.upload(&v).unwrap();
            let qd = gpu.upload(&q).unwrap();
            let key = gpu
                .pack_paged_kv_rows(&kd, rows, width, format, page_rows)
                .unwrap();
            let value = gpu
                .pack_paged_kv_rows(&vd, rows, width, format, page_rows)
                .unwrap();
            assert_eq!(key.page_count(), rows.div_ceil(page_rows));
            assert_eq!(
                key.payload_bytes().unwrap(),
                (rows * format.row_bytes(width).unwrap()) as u64
            );
            for n in [page_rows, page_rows + 1, rows - 1, rows] {
                let kp = gpu.prefix_paged_kv(&key, n).unwrap();
                let vp = gpu.prefix_paged_kv(&value, n).unwrap();
                assert!(kp.shared_page_count(&key) >= n / page_rows);
                let before = gpu.stats();
                let scale = 1. / (width as f32).sqrt();
                let (out, report) = gpu
                    .paged_packed_kv_attention(&qd, &kp, &vp, queries, scale)
                    .unwrap();
                let actual = gpu.download(&out).unwrap();
                let expected = reference(&q, &kref[..n * width], &vref[..n * width], width, scale);
                for (&a, r) in actual.iter().zip(expected) {
                    let diff = (f64::from(a) - r).abs();
                    max = f64::max(max, diff);
                    assert!(
                        diff < 5e-6 + 2e-6 * r.abs(),
                        "page {format:?} {rows} {width} {n}, {a} {r}"
                    );
                    compared += 1;
                }
                let expected_pages = n.div_ceil(page_rows);
                assert_eq!(report.pages, expected_pages);
                assert_eq!(
                    report.native_summary_dispatches,
                    if expected_pages > 1 {
                        expected_pages
                    } else {
                        0
                    }
                );
                assert_eq!(
                    report.native_direct_dispatches,
                    usize::from(expected_pages == 1)
                );
                assert_eq!(
                    report.native_merge_dispatches,
                    usize::from(expected_pages > 1)
                );
                assert_eq!(gpu.stats().tensor_upload_bytes, before.tensor_upload_bytes);
                if expected_pages > 1 {
                    merged_pages += expected_pages;
                    assert_eq!(
                        report.summary_payload_bytes,
                        (expected_pages * queries * (width + 2) * 4) as u64
                    );
                    assert_eq!(
                        gpu.stats().device_copy_bytes - before.device_copy_bytes,
                        report.summary_payload_bytes
                    );
                } else {
                    assert_eq!(gpu.stats().device_copy_bytes, before.device_copy_bytes);
                }
            }
            let row = gpu.upload(&k[..width]).unwrap();
            let before = gpu.stats();
            let next = gpu.append_paged_kv_row(&key, &row).unwrap();
            assert_eq!(next.rows(), rows + 1);
            assert_eq!(next.shared_page_count(&key), rows / page_rows);
            // Full prefix pages must not be copied. One partial page concat
            // may transfer its old tail and the newly packed row.
            let expected_copy = if rows.is_multiple_of(page_rows) {
                0
            } else {
                ((rows % page_rows + 1) * format.row_bytes(width).unwrap()) as u64
            };
            assert_eq!(
                gpu.stats().device_copy_bytes - before.device_copy_bytes,
                expected_copy
            );
            let wire = gpu.download_paged_kv_bytes(&next).unwrap();
            let restored = gpu
                .upload_paged_kv_bytes(&wire, rows + 1, width, format, page_rows)
                .unwrap();
            assert_eq!(gpu.download_paged_kv_bytes(&restored).unwrap(), wire);
            assert_eq!(restored.shared_page_count(&next), 0);
        }
    }
    assert!(merged_pages > 0);
    eprintln!("actual paged packed partitioned attention {compared} F64 outputs, max abs {max}, {merged_pages} total page summaries merged, COW full pages shared exact and wire restore exact");
}

#[test]
#[ignore = "actual Vulkan global packed page arena"]
fn resident_global_page_table_attention_and_generation_reuse() {
    let gpu = backend();
    let mut checks = 0;
    for format in [PackedKvFormat::Q4, PackedKvFormat::Q8] {
        for width in [7, 33, 65] {
            let arena = gpu
                .create_packed_kv_arena(3, 2, width, format, 1 << 20)
                .unwrap();
            let make = |seed: usize, rows: usize| {
                let k: Vec<_> = (0..rows * width)
                    .map(|i| ((i * 17 + seed * 5) % 113) as f32 / 32. - 1.75)
                    .collect();
                let v: Vec<_> = (0..rows * width)
                    .map(|i| ((i * 31 + seed * 7) % 127) as f32 / 64. - 0.98)
                    .collect();
                let kg = gpu
                    .pack_kv_rows(&gpu.upload(&k).unwrap(), rows, width, format)
                    .unwrap();
                let vg = gpu
                    .pack_kv_rows(&gpu.upload(&v).unwrap(), rows, width, format)
                    .unwrap();
                (k, v, kg, vg)
            };
            let a = make(1, 2);
            let b = make(2, 2);
            let c = make(3, 2);
            let ap = gpu.insert_packed_arena_page(&arena, &a.2, &a.3).unwrap();
            let bp = gpu.insert_packed_arena_page(&arena, &b.2, &b.3).unwrap();
            let cp = gpu.insert_packed_arena_page(&arena, &c.2, &c.3).unwrap();
            let held = ap.clone();
            drop(ap);
            assert!(gpu.insert_packed_arena_page(&arena, &b.2, &b.3).is_err());
            let prior_slot = bp.slot();
            let prior_gen = bp.generation();
            drop(bp);
            let d = make(11, 1);
            let dp = gpu.insert_packed_arena_page(&arena, &d.2, &d.3).unwrap();
            assert_eq!(dp.slot(), prior_slot);
            assert_eq!(dp.generation(), prior_gen + 1);
            assert_eq!(arena.stats().unwrap().reused_slots, 1);
            let q: Vec<_> = (0..3 * width)
                .map(|i| ((i * 13 + 1) % 61) as f32 / 64. - 0.5)
                .collect();
            let qd = gpu.upload(&q).unwrap();
            let k: Vec<_> = [c.0.clone(), a.0.clone(), d.0.clone()].concat();
            let v: Vec<_> = [c.1.clone(), a.1.clone(), d.1.clone()].concat();
            let scale = 0.25;
            let expected = reference(
                &q,
                &quant_reference(&k, width, format),
                &quant_reference(&v, width, format),
                width,
                scale,
            );
            let before = gpu.stats();
            let (out, report) = gpu
                .packed_arena_attention(
                    &arena,
                    &[cp.clone(), held.clone(), dp.clone()],
                    &qd,
                    3,
                    scale,
                    1 << 24,
                )
                .unwrap();
            let after = gpu.stats();
            assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
            assert_eq!(after.device_copy_bytes, before.device_copy_bytes);
            assert_eq!(report.attention_dispatches, 1);
            assert_eq!(report.table_bytes, 12);
            assert_eq!(report.rows, 5);
            let actual = gpu.download(&out).unwrap();
            for (x, y) in actual.iter().zip(expected) {
                assert!((f64::from(*x) - y).abs() < 3e-6);
                checks += 1;
            }
            let before = gpu.stats();
            assert!(gpu
                .packed_arena_attention(&arena, &[dp.clone(), cp.clone()], &qd, 3, scale, 1 << 24)
                .is_err());
            assert!(gpu
                .packed_arena_attention(&arena, std::slice::from_ref(&held), &qd, 3, scale, 0)
                .is_err());
            assert_eq!(before, gpu.stats());
            let other = gpu
                .create_packed_kv_arena(1, 2, width, format, 1 << 20)
                .unwrap();
            assert!(gpu
                .packed_arena_attention(&other, std::slice::from_ref(&held), &qd, 3, scale, 1 << 24)
                .is_err());
            drop(held);
            drop(cp);
            drop(dp);
            assert_eq!(arena.stats().unwrap().live_pages, 0);
        }
    }
    println!("Global resident KV arena: {checks} independent F64 results, slot reuse and shared prefix leases");
}
