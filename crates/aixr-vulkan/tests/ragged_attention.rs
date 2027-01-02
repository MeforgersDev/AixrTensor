//! Native token-major packed ragged, CSR and score policy reference fixture.
use aixr_vulkan::{
    AdapterKind, AdapterPolicy, RaggedAlibiDistance, RaggedAttentionLayout, RaggedAttentionLimits,
    RaggedAttentionOptions, RaggedAttentionShape, RaggedBlockCsr, VulkanBackend,
};

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 17 + seed * 29) % 127) as f32 / 31. - 2.)
        .collect()
}
#[allow(clippy::too_many_arguments)]
fn oracle(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    shape: RaggedAttentionShape,
    layout: RaggedAttentionLayout<'_>,
    opts: RaggedAttentionOptions<'_>,
) -> Vec<f64> {
    let mut out = vec![0.; q.len() / shape.head_width * shape.value_width];
    let (qh, kh, d, w) = (
        shape.query_heads,
        shape.kv_heads,
        shape.head_width,
        shape.value_width,
    );
    let scale = f64::from(opts.scale.unwrap_or((1.0 / (d as f64).sqrt()) as f32));
    let mut qblock_prefix = 0;
    for i in 0..layout.query_starts.len() {
        let qn = layout.query_offsets[i + 1] - layout.query_offsets[i];
        let kn = layout.key_offsets[i + 1] - layout.key_offsets[i];
        for qi in 0..qn {
            let qt = layout.query_offsets[i] + qi;
            let qp = u64::from(layout.query_starts[i]) + qi as u64;
            for h in 0..qh {
                let kvh = h / (qh / kh);
                let mut scores = vec![];
                for ki in 0..kn {
                    let kp = u64::from(layout.key_starts[i]) + ki as u64;
                    if opts.causal && kp > qp {
                        continue;
                    }
                    if let Some((left, right)) = opts.window {
                        if kp < qp.saturating_sub(u64::from(left)) || kp > qp + u64::from(right) {
                            continue;
                        }
                    }
                    if let Some(csr) = opts.blocks {
                        let row = qblock_prefix + qi / csr.query_block_size as usize;
                        if !csr.key_blocks[csr.row_offsets[row]..csr.row_offsets[row + 1]]
                            .contains(&((ki / csr.key_block_size as usize) as u32))
                        {
                            continue;
                        }
                    }
                    let kt = layout.key_offsets[i] + ki;
                    let qb = (qt * qh + h) * d;
                    let kb = (kt * kh + kvh) * d;
                    let mut s = (0..d)
                        .map(|z| f64::from(q[qb + z]) * f64::from(k[kb + z]))
                        .sum::<f64>()
                        * scale;
                    if let Some(a) = opts.alibi_slopes {
                        let diff = kp as f64 - qp as f64;
                        s += f64::from(a[h])
                            * if opts.alibi_distance == RaggedAlibiDistance::Signed {
                                diff
                            } else {
                                -diff.abs()
                            };
                    }
                    if let Some(values) = opts.key_bias {
                        s += f64::from(values[kt]);
                    }
                    if let Some(cap) = opts.softcap {
                        s = f64::from(cap) * (s / f64::from(cap)).tanh();
                    }
                    scores.push((kt, s));
                }
                if scores.is_empty() {
                    continue;
                }
                let sink = opts.sink_logits.map(|x| f64::from(x[h]));
                let max = scores
                    .iter()
                    .map(|x| x.1)
                    .fold(sink.unwrap_or(f64::NEG_INFINITY), f64::max);
                let den = scores.iter().map(|x| (x.1 - max).exp()).sum::<f64>()
                    + sink.map_or(0.0, |s| (s - max).exp());
                for c in 0..w {
                    out[(qt * qh + h) * w + c] = scores
                        .iter()
                        .map(|&(t, s)| (s - max).exp() * f64::from(v[(t * kh + kvh) * w + c]) / den)
                        .sum();
                }
            }
        }
        if let Some(csr) = opts.blocks {
            qblock_prefix += qn.div_ceil(csr.query_block_size as usize);
        }
    }
    out
}
#[test]
#[ignore = "requires actual Vulkan ICD"]
fn ragged_offsets_csr_and_score_policies_match_dense_f64() {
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
    let qoff = [0, 3, 3, 5, 7];
    let koff = [0, 5, 7, 7, 10];
    // Middle sequence has zero query rows and next has no keys.
    // Last sequence tests exact positions near u32 maximum.
    let qstart = [14, 0, 7, u32::MAX - 1];
    let kstart = [11, 0, 0, u32::MAX - 2];
    let layout = RaggedAttentionLayout {
        query_offsets: &qoff,
        key_offsets: &koff,
        query_starts: &qstart,
        key_starts: &kstart,
    };
    // query-block size 2: two rows in seq0, none in seq1, one
    // empty-key row in seq2, one row in seq3. Local key blocks 2.
    let ptr = [0, 2, 3, 3, 5];
    let cols = [0, 2, 1, 0, 1];
    let csr = RaggedBlockCsr {
        query_block_size: 2,
        key_block_size: 2,
        row_offsets: &ptr,
        key_blocks: &cols,
    };
    let slopes = [0.1f32, -0.15, 0.2, -0.3];
    let mut checks = 0;
    for (d, w) in [(3, 5), (65, 67)] {
        let shape = RaggedAttentionShape {
            query_heads: 4,
            kv_heads: 2,
            head_width: d,
            value_width: w,
        };
        let q = data(7 * 4 * d, 1);
        let k = data(10 * 2 * d, 2);
        let v = data(10 * 2 * w, 3);
        let qg = gpu.upload(&q).unwrap();
        let kg = gpu.upload(&k).unwrap();
        let vg = gpu.upload(&v).unwrap();
        let limits = RaggedAttentionLimits {
            max_metadata_bytes: 1024,
            max_work_terms: 10_000_000,
        };
        for opts in [
            RaggedAttentionOptions::default(),
            RaggedAttentionOptions {
                causal: true,
                window: Some((2, 0)),
                alibi_slopes: Some(&slopes),
                softcap: Some(0.7),
                ..Default::default()
            },
            RaggedAttentionOptions {
                causal: true,
                window: Some((5, 2)),
                blocks: Some(csr),
                alibi_slopes: Some(&slopes),
                softcap: Some(1.5),
                ..Default::default()
            },
            RaggedAttentionOptions {
                blocks: Some(csr),
                ..Default::default()
            },
        ] {
            let before = gpu.stats();
            let result = gpu
                .ragged_attention_buffers(&qg, &kg, &vg, shape, layout, opts, limits)
                .unwrap();
            let after = gpu.stats();
            assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
            assert_eq!(
                after.download_bytes - before.download_bytes,
                after.validation_download_bytes - before.validation_download_bytes
            );
            assert_eq!(
                result.score_pairs_upper,
                if opts.blocks.is_some() { 14 } else { 21 }
            );
            let actual = gpu.download(&result.output).unwrap();
            let expected = oracle(&q, &k, &v, shape, layout, opts);
            for (&x, y) in actual.iter().zip(expected) {
                assert!(
                    (f64::from(x) - y).abs() < 5e-5 + 5e-5 * y.abs(),
                    "{x} != {y} {:?}",
                    opts
                );
                checks += 1;
            }
        }
        let bad_cols = [2, 0, 1, 0, 1];
        let invalid = RaggedAttentionOptions {
            blocks: Some(RaggedBlockCsr {
                key_blocks: &bad_cols,
                ..csr
            }),
            ..Default::default()
        };
        let before = gpu.stats();
        assert!(gpu
            .ragged_attention_buffers(&qg, &kg, &vg, shape, layout, invalid, limits)
            .is_err());
        assert!(gpu
            .ragged_attention_buffers(
                &qg,
                &kg,
                &vg,
                shape,
                layout,
                Default::default(),
                RaggedAttentionLimits {
                    max_metadata_bytes: 0,
                    ..limits
                }
            )
            .is_err());
        assert!(gpu
            .ragged_attention_buffers(
                &qg,
                &kg,
                &vg,
                shape,
                layout,
                Default::default(),
                RaggedAttentionLimits {
                    max_work_terms: 0,
                    ..limits
                }
            )
            .is_err());
        assert_eq!(gpu.stats(), before);
    }
    println!("{checks} ragged F32 vs independent F64 scalar comparisons");
}

/// Independent finite difference of dense F64 materialized reference, with
/// F32 perturbations and their actual represented distance.
#[allow(clippy::too_many_arguments)]
fn finite_grad(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dy: &[f32],
    shape: RaggedAttentionShape,
    layout: RaggedAttentionLayout<'_>,
    opts: RaggedAttentionOptions<'_>,
    which: usize,
) -> Vec<f64> {
    let mut tensors = [q.to_vec(), k.to_vec(), v.to_vec()];
    let count = tensors[which].len();
    let mut out = Vec::with_capacity(count);
    let objective = |a: &[Vec<f32>; 3]| {
        oracle(&a[0], &a[1], &a[2], shape, layout, opts)
            .iter()
            .zip(dy)
            .map(|(&x, &g)| x * f64::from(g))
            .sum::<f64>()
    };
    for i in 0..count {
        let old = tensors[which][i];
        let plus = old + 0.001;
        let minus = old - 0.001;
        tensors[which][i] = plus;
        let high = objective(&tensors);
        tensors[which][i] = minus;
        let low = objective(&tensors);
        tensors[which][i] = old;
        out.push((high - low) / f64::from(plus - minus));
    }
    out
}
#[test]
#[ignore = "requires actual Vulkan ICD"]
fn ragged_backward_csr_constant_scores_and_sink_match_finite_difference() {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|x| x.parse().unwrap())
        .unwrap_or(0);
    let gpu = VulkanBackend::new(
        index,
        if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
            AdapterPolicy::PhysicalGpuOnly
        } else {
            AdapterPolicy::AnyVulkan
        },
    )
    .unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let qoff = [0, 2, 2, 3];
    let koff = [0, 3, 4, 4];
    let starts = [10, 0, u32::MAX];
    let kstarts = [9, 0, 0];
    let layout = RaggedAttentionLayout {
        query_offsets: &qoff,
        key_offsets: &koff,
        query_starts: &starts,
        key_starts: &kstarts,
    };
    let ptr = [0, 1, 3, 3];
    let cols = [0, 0, 1];
    let csr = RaggedBlockCsr {
        query_block_size: 1,
        key_block_size: 2,
        row_offsets: &ptr,
        key_blocks: &cols,
    };
    let slopes = [0.12, 0.25];
    let bias = [0.1, -0.3, 0.25, 0.2];
    let sinks = [-0.7, 0.2];
    let shape = RaggedAttentionShape {
        query_heads: 2,
        kv_heads: 1,
        head_width: 3,
        value_width: 2,
    };
    let q = data(18, 1);
    let k = data(12, 2);
    let v = data(8, 3);
    let dy = data(12, 4);
    let qg = gpu.upload(&q).unwrap();
    let kg = gpu.upload(&k).unwrap();
    let vg = gpu.upload(&v).unwrap();
    let go = gpu.upload(&dy).unwrap();
    let limits = RaggedAttentionLimits {
        max_metadata_bytes: 4096,
        max_work_terms: 10_000_000,
    };
    let mut checked = 0;
    for options in [
        RaggedAttentionOptions::default(),
        RaggedAttentionOptions {
            causal: true,
            window: Some((2, 0)),
            blocks: Some(csr),
            alibi_slopes: Some(&slopes),
            key_bias: Some(&bias),
            sink_logits: Some(&sinks),
            softcap: Some(1.2),
            ..Default::default()
        },
        RaggedAttentionOptions {
            window: Some((1, 2)),
            blocks: Some(csr),
            alibi_slopes: Some(&slopes),
            alibi_distance: RaggedAlibiDistance::Absolute,
            key_bias: Some(&bias),
            sink_logits: Some(&sinks),
            softcap: Some(0.7),
            ..Default::default()
        },
    ] {
        let before = gpu.stats();
        let native = gpu
            .ragged_attention_buffers(&qg, &kg, &vg, shape, layout, options, limits)
            .unwrap();
        let after = gpu.stats();
        assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
        for (&got, want) in gpu
            .download(&native.output)
            .unwrap()
            .iter()
            .zip(oracle(&q, &k, &v, shape, layout, options))
        {
            assert!(
                (f64::from(got) - want).abs() < 6e-5 + 6e-5 * want.abs(),
                "{got} != {want}"
            );
        }
        let before = gpu.stats();
        let grad = gpu
            .ragged_attention_backward_buffers(
                &qg, &kg, &vg, &go, shape, layout, options, limits, 72,
            )
            .unwrap();
        let after = gpu.stats();
        assert_eq!(grad.scratch_bytes, 72);
        assert_eq!(after.tensor_upload_bytes, before.tensor_upload_bytes);
        assert_eq!(
            after.download_bytes - before.download_bytes,
            after.validation_download_bytes - before.validation_download_bytes
        );
        for (which, buf) in [&grad.dq, &grad.dk, &grad.dv].into_iter().enumerate() {
            let got = gpu.download(buf).unwrap();
            let expect = finite_grad(&q, &k, &v, &dy, shape, layout, options, which);
            assert_eq!(got.len(), expect.len());
            for (a, b) in got.into_iter().zip(expect) {
                assert!(
                    (f64::from(a) - b).abs() < 2e-4 + 2e-4 * b.abs(),
                    "{a} != derivative {b}"
                );
                checked += 1;
            }
        }
        let before = gpu.stats();
        assert!(gpu
            .ragged_attention_backward_buffers(
                &qg, &kg, &vg, &go, shape, layout, options, limits, 71
            )
            .is_err());
        assert_eq!(gpu.stats(), before);
    }
    println!("{checked} ragged gradient independent finite differences");
}
