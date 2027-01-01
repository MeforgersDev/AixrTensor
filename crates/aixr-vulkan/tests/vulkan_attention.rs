//! Actual Vulkan dispatch/readback, explicitly selected ICD. This test suite
//! does not qualify Intel Arc or any other physical device when running under
//! software Vulkan.
use aixr_vulkan::{
    AdapterKind, AdapterPolicy, AttentionMask, AttentionMaskLayout, AttentionOptions,
    AttentionShape, Error, VulkanBackend,
};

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
        "device={} ({:?}), vendor={:#x}, device={:#x}, uuid={:02x?}, storage descriptors stage/set={}/{}",
        gpu.info().name, gpu.info().kind, gpu.info().vendor_id, gpu.info().device_id,
        gpu.info().uuid, gpu.info().max_per_stage_descriptor_storage_buffers,
        gpu.info().max_descriptor_set_storage_buffers
    );
    gpu
}

fn near(actual: &[f32], expected: &[f64], atol: f64, rtol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let rounded = e as f32;
        if rounded.is_nan() {
            assert!(a.is_nan(), "entry {i}: expected NaN, got {a}");
        } else if rounded.is_infinite() {
            assert_eq!(a, rounded, "entry {i}: infinity classification");
        } else {
            let err = (f64::from(a) - e).abs();
            assert!(
                err <= atol + rtol * e.abs(),
                "entry {i}: actual {a}, expected {e}, abs error {err}, tolerance {}",
                atol + rtol * e.abs()
            );
        }
    }
}

fn data(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (((i * 17 + seed * 29) % 127) as f32 - 63.0) / 31.0)
        .collect()
}

fn matmul_f64(a: &[f32], b: &[f32], batch: usize, m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut result = vec![0.0; batch * m * n];
    for h in 0..batch {
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for d in 0..k {
                    sum += f64::from(a[(h * m + i) * k + d]) * f64::from(b[(h * k + d) * n + j]);
                }
                result[(h * m + i) * n + j] = sum;
            }
        }
    }
    result
}

/// Independent dense F64 oracle used only by the tests, with ordinary finite
/// Q/K/V values. It materializes per-row scores as a simple reference; the
/// runtime shader does not allocate such storage.
fn attention_f64(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    shape: AttentionShape,
    causal: bool,
    mask: Option<(&[bool], AttentionMaskLayout)>,
    scale: Option<f32>,
) -> Vec<f64> {
    let AttentionShape {
        batches,
        query_rows,
        key_rows,
        head_width,
        value_width,
    } = shape;
    let scale = scale
        .map(f64::from)
        .unwrap_or_else(|| f64::from((1.0 / (head_width as f64).sqrt()) as f32));
    let mut output = vec![0.0; batches * query_rows * value_width];
    for b in 0..batches {
        for qi in 0..query_rows {
            let mut allowed = Vec::new();
            for ki in 0..key_rows {
                if causal && ki > qi {
                    continue;
                }
                if let Some((mask, layout)) = mask {
                    let base = match layout {
                        AttentionMaskLayout::Shared => qi,
                        AttentionMaskLayout::PerBatch => b * query_rows + qi,
                    };
                    if !mask[base * key_rows + ki] {
                        continue;
                    }
                }
                let mut dot = 0.0;
                for d in 0..head_width {
                    dot += f64::from(q[(b * query_rows + qi) * head_width + d])
                        * f64::from(k[(b * key_rows + ki) * head_width + d]);
                }
                allowed.push((ki, dot * scale));
            }
            if allowed.is_empty() {
                continue;
            }
            let maximum = allowed
                .iter()
                .map(|(_, s)| *s)
                .fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = allowed.iter().map(|(_, s)| (*s - maximum).exp()).collect();
            let sum: f64 = weights.iter().sum();
            for d in 0..value_width {
                let mut value = 0.0;
                for ((ki, _), weight) in allowed.iter().zip(&weights) {
                    let weight = *weight / sum;
                    if weight != 0.0 {
                        value += weight * f64::from(v[(b * key_rows + ki) * value_width + d]);
                    }
                }
                output[(b * query_rows + qi) * value_width + d] = value;
            }
        }
    }
    output
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn batched_matmul_varied_batches_and_edge_tiles() {
    let gpu = backend();
    for (batch, m, k, n) in [
        (1, 1, 1, 1),
        (2, 2, 3, 2),
        (3, 9, 11, 17),
        (5, 17, 7, 9),
        (2, 1, 37, 33),
        (2, 16, 16, 16),
        (3, 3, 0, 5),
        (2, 0, 5, 3),
        (2, 2, 5, 0),
        (0, 4, 5, 6),
    ] {
        let a = data(batch * m * k, 3);
        let b = data(batch * k * n, 7);
        let a_buf = gpu.upload(&a).unwrap();
        let b_buf = gpu.upload(&b).unwrap();
        let actual = gpu
            .batched_matmul_buffers(&a_buf, &b_buf, batch, m, k, n)
            .unwrap();
        assert_eq!(actual.len(), batch * m * n);
        near(
            &gpu.download(&actual).unwrap(),
            &matmul_f64(&a, &b, batch, m, k, n),
            2e-5,
            4e-6,
        );
    }
    assert_eq!(gpu.stats().dispatches, 7);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn attention_varied_sequences_heads_and_value_tiles() {
    let gpu = backend();
    for (batches, query_rows, key_rows, head_width, value_width) in [
        (1, 1, 1, 1, 1),
        (2, 3, 5, 7, 3),
        (3, 5, 3, 13, 11),
        (2, 3, 7, 64, 65),
        (1, 7, 9, 65, 64),
        (2, 2, 11, 129, 129),
        (1, 3, 65, 31, 7),
    ] {
        let shape = AttentionShape {
            batches,
            query_rows,
            key_rows,
            head_width,
            value_width,
        };
        let q = data(batches * query_rows * head_width, 11);
        let k = data(batches * key_rows * head_width, 17);
        let v = data(batches * key_rows * value_width, 23);
        let q_buf = gpu.upload(&q).unwrap();
        let k_buf = gpu.upload(&k).unwrap();
        let v_buf = gpu.upload(&v).unwrap();
        for causal in [false, true] {
            for scale in [None, Some(0.0), Some(0.2)] {
                let before = gpu.stats();
                let output = gpu
                    .scaled_dot_product_attention_buffers(
                        &q_buf,
                        &k_buf,
                        &v_buf,
                        shape,
                        AttentionOptions {
                            causal,
                            mask: None,
                            scale,
                        },
                    )
                    .unwrap();
                assert_eq!(output.len(), batches * query_rows * value_width);
                assert_eq!(gpu.stats().download_bytes, before.download_bytes);
                assert_eq!(gpu.stats().tensor_upload_bytes, before.tensor_upload_bytes);
                assert_eq!(gpu.stats().dispatches, before.dispatches + 1);
                near(
                    &gpu.download(&output).unwrap(),
                    &attention_f64(&q, &k, &v, shape, causal, None, scale),
                    2e-5,
                    4e-5,
                );
            }
        }
    }
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn native_attention_explicit_mask_shared_per_batch_and_causal() {
    let gpu = backend();
    let shape = AttentionShape {
        batches: 2,
        query_rows: 3,
        key_rows: 5,
        head_width: 7,
        value_width: 67,
    };
    let q = data(2 * 3 * 7, 3);
    let k = data(2 * 5 * 7, 7);
    let v = data(2 * 5 * 67, 11);
    let q_buf = gpu.upload(&q).unwrap();
    let k_buf = gpu.upload(&k).unwrap();
    let v_buf = gpu.upload(&v).unwrap();
    let shared = [
        true, false, true, false, true, false, false, false, false, false, true, true, false, true,
        false,
    ];
    let per_batch: Vec<bool> = (0..30).map(|i| i % 4 == 0 || i % 7 == 0).collect();
    for (mask, layout) in [
        (shared.as_slice(), AttentionMaskLayout::Shared),
        (per_batch.as_slice(), AttentionMaskLayout::PerBatch),
    ] {
        let mask_gpu = gpu.upload_attention_mask(mask).unwrap();
        assert_eq!(mask_gpu.logical_bytes(), mask.len() as u64 * 4);
        for causal in [false, true] {
            let options = AttentionOptions {
                causal,
                mask: Some(AttentionMask {
                    buffer: &mask_gpu,
                    layout,
                }),
                scale: None,
            };
            let output = gpu
                .scaled_dot_product_attention_buffers(&q_buf, &k_buf, &v_buf, shape, options)
                .unwrap();
            near(
                &gpu.download(&output).unwrap(),
                &attention_f64(&q, &k, &v, shape, causal, Some((mask, layout)), None),
                2e-5,
                4e-5,
            );
        }
    }
    // A masked NaN key/value must not contaminate a row. A NaN query with
    // every key masked likewise remains zero.
    let shape = AttentionShape {
        batches: 1,
        query_rows: 2,
        key_rows: 2,
        head_width: 1,
        value_width: 1,
    };
    let q = gpu.upload(&[1.0, f32::NAN]).unwrap();
    let k = gpu.upload(&[2.0, f32::NAN]).unwrap();
    let v = gpu.upload(&[7.0, f32::NAN]).unwrap();
    let mask = gpu
        .upload_attention_mask(&[true, false, false, false])
        .unwrap();
    let out = gpu
        .scaled_dot_product_attention_buffers(
            &q,
            &k,
            &v,
            shape,
            AttentionOptions {
                mask: Some(AttentionMask {
                    buffer: &mask,
                    layout: AttentionMaskLayout::Shared,
                }),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(gpu.download(&out).unwrap(), [7.0, 0.0]);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn attention_extreme_logits_and_bounded_values() {
    let gpu = backend();
    let shape = AttentionShape {
        batches: 1,
        query_rows: 3,
        key_rows: 4,
        head_width: 2,
        value_width: 3,
    };
    let q = [1000.0, -1000.0, 1.0e4, 1.0e4, -1000.0, 1000.0];
    let k = [1000.0, -1000.0, 1000.0, -1000.0, -1000.0, 1000.0, 1.0, 1.0];
    let v = [
        f32::MAX,
        -f32::MAX,
        2.0,
        f32::MAX,
        -f32::MAX,
        4.0,
        -f32::MAX,
        f32::MAX,
        -1.0,
        3.0,
        4.0,
        5.0,
    ];
    let q_buf = gpu.upload(&q).unwrap();
    let k_buf = gpu.upload(&k).unwrap();
    let v_buf = gpu.upload(&v).unwrap();
    for causal in [false, true] {
        let out = gpu
            .scaled_dot_product_attention_buffers(
                &q_buf,
                &k_buf,
                &v_buf,
                shape,
                AttentionOptions {
                    causal,
                    scale: Some(1.0),
                    mask: None,
                },
            )
            .unwrap();
        near(
            &gpu.download(&out).unwrap(),
            &attention_f64(&q, &k, &v, shape, causal, None, Some(1.0)),
            1e-4,
            4e-5,
        );
    }
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn attention_nonfinite_score_and_zero_weight_value_rules() {
    let gpu = backend();
    // Each tuple is an independent rank-one head with one query.
    type Case<'a> = (&'a [f32], &'a [f32], &'a [f32], Option<f32>, f64);
    let cases: &[Case<'_>] = &[
        (
            &[1.0],
            &[f32::INFINITY, f32::INFINITY, 0.0],
            &[2.0, 4.0, f32::NAN],
            Some(1.0),
            3.0,
        ),
        (
            &[1.0],
            &[0.0, f32::INFINITY],
            &[f32::NAN, 9.0],
            Some(1.0),
            9.0,
        ),
        (
            &[1.0],
            &[f32::NEG_INFINITY, f32::NEG_INFINITY],
            &[1.0, 2.0],
            Some(1.0),
            f64::NAN,
        ),
        (&[f32::INFINITY], &[0.0], &[1.0], Some(1.0), f64::NAN),
        (&[1.0], &[f32::INFINITY], &[1.0], Some(0.0), f64::NAN),
        (
            &[1.0],
            &[0.0, 0.0],
            &[f32::INFINITY, f32::NEG_INFINITY],
            Some(1.0),
            f64::NAN,
        ),
        (
            &[1.0],
            &[0.0, 0.0],
            &[f32::INFINITY, 1.0],
            Some(1.0),
            f64::INFINITY,
        ),
        (&[1.0], &[-1000.0, 0.0], &[f32::NAN, 3.0], Some(1.0), 3.0),
        (&[1.0], &[0.0, -1000.0], &[5.0, f32::NAN], Some(1.0), 5.0),
        (&[1.0], &[0.0, 0.0], &[f32::NAN, 1.0], Some(1.0), f64::NAN),
        (&[f32::NAN], &[1.0], &[1.0], Some(1.0), f64::NAN),
        (&[f32::MAX], &[2.0], &[4.0], Some(1.0), 4.0),
    ];
    for &(q, k, v, scale, expected) in cases {
        let shape = AttentionShape {
            batches: 1,
            query_rows: 1,
            key_rows: k.len(),
            head_width: 1,
            value_width: 1,
        };
        let q_buf = gpu.upload(q).unwrap();
        let k_buf = gpu.upload(k).unwrap();
        let v_buf = gpu.upload(v).unwrap();
        let out = gpu
            .scaled_dot_product_attention_buffers(
                &q_buf,
                &k_buf,
                &v_buf,
                shape,
                AttentionOptions {
                    scale,
                    ..Default::default()
                },
            )
            .unwrap();
        near(&gpu.download(&out).unwrap(), &[expected], 0.0, 2e-6);
    }
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn attention_empty_and_invalid_shapes_foreign_masks() {
    let gpu = backend();
    let empty = gpu.upload(&[]).unwrap();
    let q = gpu.upload(&[1.0, 2.0]).unwrap();
    let no_keys = AttentionShape {
        batches: 1,
        query_rows: 2,
        key_rows: 0,
        head_width: 1,
        value_width: 3,
    };
    let output = gpu
        .scaled_dot_product_attention_buffers(&q, &empty, &empty, no_keys, Default::default())
        .unwrap();
    assert_eq!(gpu.download(&output).unwrap(), [0.0; 6]);
    let zero_batch = AttentionShape {
        batches: 0,
        ..no_keys
    };
    let before = gpu.stats();
    assert!(gpu
        .scaled_dot_product_attention_buffers(
            &empty,
            &empty,
            &empty,
            zero_batch,
            Default::default()
        )
        .unwrap()
        .is_empty());
    assert_eq!(gpu.stats().dispatches, before.dispatches);
    let bad_shape = AttentionShape {
        head_width: 0,
        ..no_keys
    };
    assert!(matches!(
        gpu.scaled_dot_product_attention_buffers(
            &empty,
            &empty,
            &empty,
            bad_shape,
            Default::default()
        ),
        Err(Error::InvalidShape(_))
    ));
    let bad_shape = AttentionShape {
        query_rows: 3,
        ..no_keys
    };
    assert!(matches!(
        gpu.scaled_dot_product_attention_buffers(&q, &empty, &empty, bad_shape, Default::default()),
        Err(Error::InvalidShape(_))
    ));
    assert!(matches!(
        gpu.batched_matmul_buffers(&q, &q, 2, 1, 2, 1),
        Err(Error::InvalidShape(_))
    ));
    for scale in [-1.0, f32::NAN, f32::INFINITY, f32::from_bits(1)] {
        assert!(matches!(
            gpu.scaled_dot_product_attention_buffers(
                &q,
                &empty,
                &empty,
                no_keys,
                AttentionOptions {
                    scale: Some(scale),
                    ..Default::default()
                }
            ),
            Err(Error::InvalidShape(_))
        ));
    }
    let bad_mask = gpu.upload_attention_mask(&[true]).unwrap();
    let options = AttentionOptions {
        mask: Some(AttentionMask {
            buffer: &bad_mask,
            layout: AttentionMaskLayout::Shared,
        }),
        ..Default::default()
    };
    assert!(matches!(
        gpu.scaled_dot_product_attention_buffers(&q, &empty, &empty, no_keys, options),
        Err(Error::InvalidShape(_))
    ));
    let foreign = VulkanBackend::new(gpu.info().index, AdapterPolicy::AnyVulkan).unwrap();
    let foreign_mask = foreign.upload_attention_mask(&[]).unwrap();
    let options = AttentionOptions {
        mask: Some(AttentionMask {
            buffer: &foreign_mask,
            layout: AttentionMaskLayout::Shared,
        }),
        ..Default::default()
    };
    assert!(matches!(
        gpu.scaled_dot_product_attention_buffers(&q, &empty, &empty, no_keys, options),
        Err(Error::ForeignBuffer)
    ));
    assert_eq!(gpu.stats().dispatches, before.dispatches);
}

#[test]
#[ignore = "requires actual Vulkan ICD"]
fn attention_resident_pipeline_no_score_or_probability_readback() {
    let gpu = backend();
    let shape = AttentionShape {
        batches: 2,
        query_rows: 3,
        key_rows: 5,
        head_width: 7,
        value_width: 67,
    };
    let q = gpu.upload(&data(2 * 3 * 7, 3)).unwrap();
    let k = gpu.upload(&data(2 * 5 * 7, 5)).unwrap();
    let v = gpu.upload(&data(2 * 5 * 67, 7)).unwrap();
    let output = gpu
        .scaled_dot_product_attention_buffers(
            &q,
            &k,
            &v,
            shape,
            AttentionOptions {
                causal: true,
                ..Default::default()
            },
        )
        .unwrap();
    let stats = gpu.stats();
    assert_eq!(output.logical_bytes(), 2 * 3 * 67 * 4);
    assert_eq!(
        stats.tensor_upload_bytes,
        (2 * 3 * 7 + 2 * 5 * 7 + 2 * 5 * 67) * 4
    );
    assert_eq!(stats.parameter_upload_bytes, 32);
    assert_eq!(stats.download_bytes, 0);
    assert_eq!(stats.submissions, 5);
    assert_eq!(stats.dispatches, 1);
    let downloaded = gpu.download(&output).unwrap();
    assert_eq!(downloaded.len(), 2 * 3 * 67);
    assert_eq!(gpu.stats().download_bytes, 2 * 3 * 67 * 4);
    eprintln!("resident attention stats={:#?}", gpu.stats());
}

#[test]
#[ignore = "actual software Vulkan"]
fn actual_partitioned_dense_masked_attention_native() {
    let gpu = backend();
    let mut cases = 0usize;
    let mut checked = 0usize;
    for (b, q, k, d, v) in [
        (1, 1, 0, 3, 4),
        (1, 2, 1, 3, 7),
        (2, 5, 17, 9, 13),
        (1, 7, 65, 65, 67),
        (2, 3, 129, 17, 5),
    ] {
        let shape = AttentionShape {
            batches: b,
            query_rows: q,
            key_rows: k,
            head_width: d,
            value_width: v,
        };
        let a = data(b * q * d, 11);
        let keys = data(b * k * d, 13);
        let values = data(b * k * v, 17);
        let aq = gpu.upload(&a).unwrap();
        let ak = gpu.upload(&keys).unwrap();
        let av = gpu.upload(&values).unwrap();
        let mut mask = (0..b * q * k).map(|i| i % 5 != 0).collect::<Vec<_>>();
        if k > 0 {
            mask[..k].fill(false);
        }
        let native_mask = gpu.upload_attention_mask(&mask).unwrap();
        for causal in [false, true] {
            for masked in [false, true] {
                let opts = AttentionOptions {
                    causal,
                    scale: None,
                    mask: masked.then_some(AttentionMask {
                        buffer: &native_mask,
                        layout: AttentionMaskLayout::PerBatch,
                    }),
                };
                let expected = attention_f64(
                    &a,
                    &keys,
                    &values,
                    shape,
                    causal,
                    masked.then_some((mask.as_slice(), AttentionMaskLayout::PerBatch)),
                    None,
                );
                let mut counts = vec![1usize, 2, 3, 7, k.max(1)];
                counts.retain(|x| *x <= k.max(1));
                counts.sort_unstable();
                counts.dedup();
                for part in counts {
                    let stats = gpu.stats();
                    let out = gpu
                        .scaled_dot_product_attention_partitioned(
                            &aq,
                            &ak,
                            &av,
                            shape,
                            opts,
                            part as u32,
                            64 * 1024 * 1024,
                        )
                        .unwrap();
                    let after = gpu.stats();
                    assert_eq!(after.download_bytes, stats.download_bytes);
                    assert_eq!(after.tensor_upload_bytes, stats.tensor_upload_bytes);
                    assert_eq!(after.dispatches - stats.dispatches, 2);
                    assert_eq!(out.scratch_bytes, (b * q * part * (v + 5) * 4) as u64);
                    near(&gpu.download(&out.output).unwrap(), &expected, 2e-4, 1e-4);
                    checked += expected.len();
                    cases += 1;
                }
            }
        }
    }
    println!("actual partitioned masked dense attention: {cases} cases, {checked} F64 oracle scalars, native bounded summary planes");
}

#[test]
#[ignore = "actual software Vulkan"]
fn actual_partitioned_attention_nan_inf_empty_and_rejected_budget() {
    let gpu = backend();
    let q = gpu.upload(&[1., 1., 1.]).unwrap();
    let k = gpu
        .upload(&[f32::INFINITY, 0., f32::INFINITY, f32::NEG_INFINITY])
        .unwrap();
    let v = gpu.upload(&[2., f32::NAN, 6., 100.]).unwrap();
    let shape = AttentionShape {
        batches: 1,
        query_rows: 3,
        key_rows: 4,
        head_width: 1,
        value_width: 1,
    };
    let mask = gpu
        .upload_attention_mask(&[
            true, true, true, true, false, false, false, true, false, false, false, false,
        ])
        .unwrap();
    let opts = AttentionOptions {
        causal: false,
        scale: Some(1.),
        mask: Some(AttentionMask {
            buffer: &mask,
            layout: AttentionMaskLayout::PerBatch,
        }),
    };
    let before = gpu.stats();
    assert!(gpu
        .scaled_dot_product_attention_partitioned(&q, &k, &v, shape, opts, 3, 1)
        .is_err());
    assert!(gpu
        .scaled_dot_product_attention_partitioned(&q, &k, &v, shape, opts, 5, 4096)
        .is_err());
    assert_eq!(before, gpu.stats());
    for part in 1..=4 {
        let result = gpu
            .scaled_dot_product_attention_partitioned(&q, &k, &v, shape, opts, part, 4096)
            .unwrap();
        let values = gpu.download(&result.output).unwrap();
        assert_eq!(values[0], 4.);
        assert!(values[1].is_nan());
        assert_eq!(values[2].to_bits(), 0);
        let tiled = gpu
            .scaled_dot_product_attention_gqa_partitioned_tiled(
                &q, &k, &v, shape, 1, opts, part, 4096,
            )
            .unwrap();
        let values = gpu.download(&tiled.output).unwrap();
        assert_eq!(values[0], 4.);
        assert!(values[1].is_nan());
        assert_eq!(values[2].to_bits(), 0);
    }
}

#[test]
#[ignore = "actual software Vulkan"]
fn actual_dense_partitioned_gqa_shares_native_kv_without_expansion() {
    let gpu = backend();
    let mut cases = 0;
    let mut vals = 0;
    for (b, qh, kvh, qr, kr, d, vw) in [
        (1, 4, 1, 3, 7, 5, 9),
        (2, 6, 2, 4, 65, 7, 67),
        (2, 8, 4, 2, 17, 65, 3),
    ] {
        let q_batch = b * qh;
        let kv_batch = b * kvh;
        let ratio = qh / kvh;
        let shape = AttentionShape {
            batches: q_batch,
            query_rows: qr,
            key_rows: kr,
            head_width: d,
            value_width: vw,
        };
        let q = data(q_batch * qr * d, 21);
        let k = data(kv_batch * kr * d, 31);
        let v = data(kv_batch * kr * vw, 41);
        let mut ek = vec![];
        let mut ev = vec![];
        for head in 0..q_batch {
            let kv = head / ratio;
            ek.extend_from_slice(&k[kv * kr * d..(kv + 1) * kr * d]);
            ev.extend_from_slice(&v[kv * kr * vw..(kv + 1) * kr * vw]);
        }
        let rq = gpu.upload(&q).unwrap();
        let rk = gpu.upload(&k).unwrap();
        let rv = gpu.upload(&v).unwrap();
        let mask = (0..q_batch * qr * kr)
            .map(|i| i % 7 != 0)
            .collect::<Vec<_>>();
        let rm = gpu.upload_attention_mask(&mask).unwrap();
        for causal in [false, true] {
            let opts = AttentionOptions {
                causal,
                mask: Some(AttentionMask {
                    buffer: &rm,
                    layout: AttentionMaskLayout::PerBatch,
                }),
                scale: None,
            };
            let expected = attention_f64(
                &q,
                &ek,
                &ev,
                shape,
                causal,
                Some((mask.as_slice(), AttentionMaskLayout::PerBatch)),
                None,
            );
            for p in [1, 3, 7] {
                let before = gpu.stats();
                let out = gpu
                    .scaled_dot_product_attention_gqa_partitioned(
                        &rq,
                        &rk,
                        &rv,
                        shape,
                        kv_batch,
                        opts,
                        p,
                        64 * 1024 * 1024,
                    )
                    .unwrap();
                let after = gpu.stats();
                assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
                assert_eq!(after.download_bytes, before.download_bytes);
                assert_eq!(after.dispatches - before.dispatches, 2);
                near(&gpu.download(&out.output).unwrap(), &expected, 2e-4, 1e-4);
                let before_tile = gpu.stats();
                let tiled = gpu
                    .scaled_dot_product_attention_gqa_partitioned_tiled(
                        &rq,
                        &rk,
                        &rv,
                        shape,
                        kv_batch,
                        opts,
                        p,
                        64 * 1024 * 1024,
                    )
                    .unwrap();
                let after_tile = gpu.stats();
                assert_eq!(after_tile.download_bytes, before_tile.download_bytes);
                assert_eq!(
                    after_tile.tensor_upload_bytes,
                    before_tile.tensor_upload_bytes
                );
                assert_eq!(after_tile.dispatches - before_tile.dispatches, 2);
                near(&gpu.download(&tiled.output).unwrap(), &expected, 2e-4, 1e-4);

                cases += 1;
                vals += expected.len();
            }
            let before = gpu.stats();
            assert!(gpu
                .scaled_dot_product_attention_gqa_partitioned(
                    &rq,
                    &rk,
                    &rv,
                    shape,
                    kv_batch + 1,
                    opts,
                    1,
                    64 * 1024 * 1024
                )
                .is_err());
            assert_eq!(before, gpu.stats());
        }
    }
    println!("native dense grouped query partition attention: {cases} cases, {vals} F64 scalar comparisons, no native KV replication");
}
