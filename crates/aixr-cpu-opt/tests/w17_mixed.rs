use aixr_cpu_opt::*;
use aixr_precision::FloatFormat;
use aixr_quant::{Granularity, PackedWeights, QuantFormat};
use std::sync::{Arc, Barrier};

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn values(v: &[u8]) -> Vec<f32> {
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect()
}
fn assert_bits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "output {i}: {x} != {y}")
    }
}
fn dot(m: usize, k: usize, n: usize, a: &[f32], b: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let mut out = vec![];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0f32;
            for p in 0..k {
                sum += a[r * k + p] * b(p, c)
            }
            out.push(sum)
        }
    }
    out
}
fn tiny_cache(cap: usize) -> WeightCache {
    WeightCache::new(WeightCacheLimits {
        payload_bytes: cap,
        max_source_bytes: 10000,
        max_axis: 64,
        max_identities: 16,
        max_packs: 8,
    })
    .unwrap()
}

#[test]
fn affine_per_channel_actual_isa_and_error_oracle() {
    let mut total = 0;
    let mut measured_max = 0f64;
    for k in [0, 1, 2, 7, 17, 65] {
        for n in [0, 1, 7, 8, 9, 17] {
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i * 31 % 67) as f32 - 11.0) * ((i / k.max(1) % 4 + 1) as f32) * 0.03125)
                .collect();
            let (affine, report) = AffineWeights::calibrate(n, k, &w, 100_000).unwrap();
            assert_eq!(affine.shape(), [n, k]);
            let decoded: Vec<f32> = (0..n * k)
                .map(|i| {
                    let c = i / k;
                    let q = affine.codes()[i];
                    let z = affine.zero_points()[c];
                    let x = (i16::from(q) - i16::from(z)) as f32 * affine.scales()[c];
                    assert_eq!(affine.get(c, i % k), Some(x));
                    let err = (f64::from(x) - f64::from(w[i])).abs();
                    assert!(err <= f64::from(affine.scales()[c]) * 0.5001 + 1e-6);
                    x
                })
                .collect();
            let max = decoded
                .iter()
                .zip(&w)
                .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
                .fold(0f64, f64::max);
            assert_eq!(report.max_abs_error, max);
            measured_max = measured_max.max(max);
            let packed =
                ResidentCompressedRhs::from_affine(&affine, 100_000, KernelPolicy::Auto).unwrap();
            let scalar =
                ResidentCompressedRhs::from_affine(&affine, 100_000, KernelPolicy::Scalar).unwrap();
            assert_eq!(packed.format(), CompressedFormat::AffineU8);
            let m = 5;
            let a: Vec<_> = (0..m * k)
                .map(|i| ((i * 13 % 37) as f32 - 18.) * 0.125)
                .collect();
            let expected = dot(m, k, n, &a, |p, c| decoded[c * k + p]);
            let left = bytes(&a);
            for pack in [&packed, &scalar] {
                let mut dst = vec![0; m * n * 4];
                let s = pack
                    .multiply_tile(m, CompressedLeft::F32(&left), 0..m * n, &mut dst, || false)
                    .unwrap();
                assert_bits(&values(&dst), &expected);
                assert_eq!(s.dense_conversion_bytes, 0);
                total += expected.len();
                if pack.kernel() == ResolvedKernel::Avx2 && n >= 8 && m >= 4 && k > 0 {
                    assert!(s.multirow_blocks > 0);
                }
                if m * n > 1 {
                    let mut sliced = vec![0; (m * n - 1) * 4];
                    pack.multiply_tile(
                        m,
                        CompressedLeft::F32(&left),
                        1..m * n,
                        &mut sliced,
                        || false,
                    )
                    .unwrap();
                    assert_bits(&values(&sliced), &expected[1..]);
                    total += expected.len() - 1;
                }
            }
        }
    }
    assert!(AffineWeights::from_parts(1, 1, vec![0.0], vec![0], vec![1], 99).is_err());
    assert!(AffineWeights::from_parts(1, 1, vec![f32::MAX], vec![0], vec![255], 99).is_err());
    assert!(AffineWeights::calibrate(1, 1, &[f32::INFINITY], 99).is_err());
    assert!(AffineWeights::calibrate(1, 1, &[1.], 5).is_err());
    println!("native per-channel affine independent exact GEMM outputs={total}, max calibration abs error={measured_max}");
}
#[test]
fn retained_identity_monotonic_and_pressure() {
    // F32 [2,8] requires exactly 64 packed bytes.
    let cache = tiny_cache(128);
    let a = [1.0; 16];
    let b = [2.0; 16];
    let source = |values| WeightSource::F32 { k: 2, n: 8, values };
    let h1 = cache
        .publish(7, 1, source(&a), KernelPolicy::Scalar)
        .unwrap();
    assert_eq!(
        cache
            .publish(7, 1, source(&a), KernelPolicy::Scalar)
            .unwrap(),
        h1
    );
    let l1 = cache.acquire(h1).unwrap();
    let h2 = cache
        .publish(7, 2, source(&a), KernelPolicy::Scalar)
        .unwrap();
    assert!(cache.acquire(h1).is_err());
    assert_eq!(cache.stats().unwrap().repacks, 1);
    let l2 = cache.acquire(h2).unwrap();
    assert_eq!(l1.capacity_bytes(), 64);
    assert_eq!(l2.capacity_bytes(), 64);
    assert!(cache
        .publish(7, 2, source(&b), KernelPolicy::Scalar)
        .is_err());
    assert!(cache
        .publish(7, 1, source(&a), KernelPolicy::Scalar)
        .is_err());
    let h3 = cache
        .publish(7, 3, source(&b), KernelPolicy::Scalar)
        .unwrap();
    let l3 = cache.acquire(h3).unwrap();
    assert_eq!(cache.stats().unwrap().retired_packs, 1);
    assert_eq!(cache.stats().unwrap().leased_bytes, 128);
    assert!(cache
        .publish(8, 1, source(&a), KernelPolicy::Scalar)
        .is_err());
    assert_eq!(cache.stats().unwrap().retained_bytes, 128);
    let lhs = bytes(&[3., 4.]);
    let mut old = [0; 32];
    let mut new = [0; 32];
    l1.multiply_tile(1, WeightLeft::F32(&lhs), 0..8, &mut old, || false)
        .unwrap();
    l3.multiply_tile(1, WeightLeft::F32(&lhs), 0..8, &mut new, || false)
        .unwrap();
    assert_bits(&values(&old), &[7.; 8]);
    assert_bits(&values(&new), &[14.; 8]);
    drop(l1);
    drop(l2);
    assert_eq!(cache.purge_idle().unwrap(), 1);
    assert_eq!(cache.stats().unwrap().retained_bytes, 64);
    drop(l3);
    assert_eq!(cache.purge_idle().unwrap(), 1);
    assert!(cache.acquire(h3).is_err());
    let h4 = cache
        .publish(7, 3, source(&b), KernelPolicy::Scalar)
        .unwrap();
    assert_ne!(h3, h4);
    assert!(cache.acquire(h3).is_err());
    assert!(cache
        .publish(7, 2, source(&a), KernelPolicy::Scalar)
        .is_err());
    assert!(tiny_cache(128).acquire(h4).is_err());
}
#[test]
fn published_pack_is_shared_across_concurrent_sessions() {
    let cache = Arc::new(tiny_cache(512));
    let barrier = Arc::new(Barrier::new(8));
    let mut workers = vec![];
    for _ in 0..8 {
        let c = cache.clone();
        let b = barrier.clone();
        workers.push(std::thread::spawn(move || {
            let raw = [1.; 32];
            let h = c
                .publish(
                    17,
                    1,
                    WeightSource::F32 {
                        k: 4,
                        n: 8,
                        values: &raw,
                    },
                    KernelPolicy::Auto,
                )
                .unwrap();
            let lease = c.acquire(h).unwrap();
            b.wait();
            assert_eq!(c.purge_idle().unwrap(), 0);
            let mut out = vec![0; 32];
            let a = bytes(&[1., 2., 3., 4.]);
            lease
                .multiply_tile(1, WeightLeft::F32(&a), 0..8, &mut out, || false)
                .unwrap();
            assert_bits(&values(&out), &[10.; 8]);
            b.wait();
            h
        }));
    }
    let ids: Vec<_> = workers.into_iter().map(|x| x.join().unwrap()).collect();
    assert!(ids.windows(2).all(|x| x[0] == x[1]));
    let s = cache.stats().unwrap();
    assert_eq!(s.repacks, 1);
    assert_eq!(s.retained_bytes, 128);
    assert_eq!(cache.purge_idle().unwrap(), 1);
}

fn fixture() -> (
    WeightCache,
    [WeightHandle; 3],
    AffineWeights,
    Vec<u16>,
    PackedWeights,
    MixedGraph,
) {
    let cache = WeightCache::new(WeightCacheLimits::default()).unwrap();
    let original: Vec<_> = (0..27)
        .map(|x| ((x * 17 % 31) as f32 - 10.) / 16.)
        .collect();
    let (affine, _) = AffineWeights::calibrate(9, 3, &original, 10_000).unwrap();
    let half: Vec<_> = (0..81)
        .map(|x| FloatFormat::F16.encode_f32(((x * 7 % 23) as f32 - 11.) / 16.))
        .collect();
    let q = PackedWeights::quantize_f64(
        &(0..81)
            .map(|x| ((x * 19 % 37) as f64 - 18.) / 16.)
            .collect::<Vec<_>>(),
        &[9, 9],
        QuantFormat::Q4,
        Granularity::PerBlock { block_size: 5 },
    )
    .unwrap();
    let weights = [
        cache
            .publish(1, 1, WeightSource::Affine(&affine), KernelPolicy::Auto)
            .unwrap(),
        cache
            .publish(
                2,
                1,
                WeightSource::Compact {
                    k: 9,
                    n: 9,
                    format: FloatFormat::F16,
                    bits: &half,
                },
                KernelPolicy::Auto,
            )
            .unwrap(),
        cache
            .publish(3, 1, WeightSource::Symmetric(&q), KernelPolicy::Auto)
            .unwrap(),
    ];
    let graph = MixedGraph {
        inputs: vec![GraphValue {
            width: 3,
            storage: GraphStorage::F32,
        }],
        weights: vec![
            GraphWeight {
                k: 3,
                n: 9,
                format: WeightFormat::AffineU8,
            },
            GraphWeight {
                k: 9,
                n: 9,
                format: WeightFormat::Compact(FloatFormat::F16),
            },
            GraphWeight {
                k: 9,
                n: 9,
                format: WeightFormat::Symmetric(QuantFormat::Q4),
            },
        ],
        nodes: vec![
            MixedOp::Linear {
                input: 0,
                weight: 0,
                post_ops: vec![
                    LinearPostOp::Bias(vec![0.125]),
                    LinearPostOp::Scale(vec![0.5; 9]),
                    LinearPostOp::Relu,
                ],
            },
            MixedOp::CastCompact {
                input: 1,
                format: FloatFormat::Bf16,
            },
            MixedOp::Linear {
                input: 2,
                weight: 1,
                post_ops: vec![],
            },
            MixedOp::Alias { input: 3 },
            MixedOp::Add { left: 1, right: 4 },
            MixedOp::CastCompact {
                input: 5,
                format: FloatFormat::F16,
            },
            MixedOp::Linear {
                input: 6,
                weight: 2,
                post_ops: vec![LinearPostOp::Bias(vec![-0.125; 9])],
            },
        ],
        outputs: vec![4, 7],
    };
    (cache, weights, affine, half, q, graph)
}
#[test]
fn mixed_dag_dynamic_liveness_and_strict_reference() {
    let (cache, h, affine, half, q, graph) = fixture();
    let mut session = MixedSession::new(
        graph,
        MixedLimits {
            max_specializations: 2,
            tile_elements: 29,
            ..Default::default()
        },
    )
    .unwrap();
    let mut total = 0;
    for (index, m) in [0, 1, 5, 5, 7, 1, 5].into_iter().enumerate() {
        let a: Vec<_> = (0..m * 3)
            .map(|i| ((i * 13 % 23) as f32 - 11.) / 8.)
            .collect();
        let a_bytes = bytes(&a);
        let run = session.run(&cache, m, &[&a_bytes], &h, || false).unwrap();
        let y = dot(m, 3, 9, &a, |p, c| {
            affine.scales()[c]
                * (i16::from(affine.codes()[c * 3 + p]) - i16::from(affine.zero_points()[c])) as f32
        })
        .into_iter()
        .map(|v| ((v + 0.125) * 0.5).max(0.))
        .collect::<Vec<_>>();
        let compact: Vec<_> = y
            .iter()
            .map(|&v| FloatFormat::Bf16.decode_f32(FloatFormat::Bf16.encode_f32(v)))
            .collect();
        let z = dot(m, 9, 9, &compact, |p, c| {
            FloatFormat::F16.decode_f32(half[p * 9 + c])
        });
        let combined: Vec<_> = y
            .iter()
            .zip(&z)
            .map(|(&a, &b)| FloatFormat::F16.decode_f32(FloatFormat::F16.encode_f32(a + b)))
            .collect();
        let expected = dot(m, 9, 9, &combined, |p, c| {
            let block = p / 5;
            let scale = q.scales()[c * 2 + block];
            let code = q.block(c, block).unwrap().code(p % 5).unwrap();
            scale * f32::from(code)
        })
        .into_iter()
        .map(|v| v - 0.125)
        .collect::<Vec<_>>();
        assert_bits(&run.outputs[0].f32_values().unwrap(), &z);
        assert_bits(&run.outputs[1].f32_values().unwrap(), &expected);
        total += z.len() + expected.len();
        assert_eq!(run.evidence.aliases, 1);
        assert_eq!(run.evidence.node_dispatches, 6);
        assert_eq!(run.evidence.fused_post_ops, m * 9 * 4);
        assert_eq!(run.evidence.dense_conversion_bytes, 0);
        assert_eq!(run.evidence.compact_cast_elements, m * 9 * 2);
        assert!(run.evidence.allocation_reuse_events >= 1);
        assert!(run.evidence.arena_slots < 6);
        assert!(run.evidence.session.retained_specializations <= 2);
        if index == 3 {
            assert!(run.evidence.arena_reused)
        }
        if m > 0 {
            assert!(run.evidence.compact_left_reads > 0)
        }
    }
    assert_eq!(cache.stats().unwrap().repacks, 3);
    let stats = session.stats();
    assert_eq!(stats.plan_hits, 1);
    assert_eq!(stats.plan_misses, 6);
    assert_eq!(stats.plan_evictions, 4);
    println!("mixed prepared dynamic graph exact outputs={total}, retained arena={}, actual allocations={}, plan hits={}",stats.retained_arena_bytes,stats.actual_slot_allocations,stats.plan_hits);
}
#[test]
fn mixed_preflight_cancel_and_no_stale_weight() {
    let (cache, h, _, _, _, graph) = fixture();
    let mut s = MixedSession::new(
        graph.clone(),
        MixedLimits {
            max_rows: 8,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(s.run(&cache, 9, &[&[]], &h, || false).is_err());
    assert!(s.run(&cache, 1, &[&[]], &h, || false).is_err());
    let input = bytes(&[1., 2., 3.]);
    let other = tiny_cache(999);
    assert!(s.run(&other, 1, &[&input], &h, || false).is_err());
    assert_eq!(s.stats().plan_misses, 0);
    let mut polls = 0;
    assert!(matches!(
        s.run(&cache, 1, &[&input], &h, || {
            polls += 1;
            polls > 5
        }),
        Err(CpuError::Cancelled)
    ));
    let r = s.run(&cache, 1, &[&input], &h, || false).unwrap();
    assert!(r.evidence.arena_reused);
    let mut tight = MixedSession::new(
        graph.clone(),
        MixedLimits {
            arena_capacity_bytes: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(tight.run(&cache, 1, &[&input], &h, || false).is_err());
    let mut invalid = graph.clone();
    invalid.nodes[0] = MixedOp::Alias { input: 9 };
    assert!(MixedSession::new(invalid, MixedLimits::default()).is_err());
    let compact = vec![FloatFormat::F16.encode_f32(0.25); 81];
    let h2 = cache
        .publish(
            2,
            2,
            WeightSource::Compact {
                k: 9,
                n: 9,
                format: FloatFormat::F16,
                bits: &compact,
            },
            KernelPolicy::Auto,
        )
        .unwrap();
    assert!(s.run(&cache, 1, &[&input], &h, || false).is_err());
    let changed = [h[0], h2, h[2]];
    let new = s.run(&cache, 1, &[&input], &changed, || false).unwrap();
    assert_ne!(new.outputs[1].bytes, r.outputs[1].bytes);
    assert!(new.evidence.arena_reused);
}
#[test]
fn f64_dense_and_explicit_compact_decode() {
    let c = tiny_cache(2048);
    let h = c
        .publish(
            1,
            1,
            WeightSource::F64 {
                k: 2,
                n: 2,
                values: &[1., 2., -3., 4.],
            },
            KernelPolicy::Scalar,
        )
        .unwrap();
    let graph = MixedGraph {
        inputs: vec![
            GraphValue {
                width: 2,
                storage: GraphStorage::F64,
            },
            GraphValue {
                width: 2,
                storage: GraphStorage::Compact(FloatFormat::Bf16),
            },
        ],
        weights: vec![GraphWeight {
            k: 2,
            n: 2,
            format: WeightFormat::F64,
        }],
        nodes: vec![
            MixedOp::Linear {
                input: 0,
                weight: 0,
                post_ops: vec![LinearPostOp::Bias(vec![0.5, -0.25])],
            },
            MixedOp::DecodeCompact { input: 1 },
        ],
        outputs: vec![2, 3, 1],
    };
    let mut s = MixedSession::new(graph, MixedLimits::default()).unwrap();
    let a: Vec<_> = [2f64, 4.].into_iter().flat_map(f64::to_le_bytes).collect();
    let words: Vec<_> = [-2f32, 3.]
        .into_iter()
        .flat_map(|v| FloatFormat::Bf16.encode_f32(v).to_le_bytes())
        .collect();
    let o = s.run(&c, 1, &[&a, &words], &[h], || false).unwrap();
    assert_eq!(o.outputs[0].f64_values().unwrap(), [-9.5, 19.75]);
    assert_bits(&o.outputs[1].f32_values().unwrap(), &[-2., 3.]);
    assert_eq!(o.outputs[2].bytes, words);
    assert_eq!(o.evidence.dense_conversion_bytes, 8);
}
#[test]
fn actual_mixed_cli_fixture() {
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-mixed"))
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/fixtures/mixed_v1.json"
        ))
        .arg("scalar")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let results: Vec<serde_json::Value> = String::from_utf8(result.stdout)
        .unwrap()
        .lines()
        .map(|x| serde_json::from_str(x).unwrap())
        .collect();
    assert_eq!(results.len(), 3);
    assert_eq!(
        results[0]["outputs"][0]["values"],
        serde_json::json!([1.0, 1.5, 0.0, 3.5])
    );
    assert_eq!(
        results[0]["outputs"][1]["values"],
        serde_json::json!([-0.5, 3.5, -3.5, 3.5])
    );
    assert_eq!(
        results[0]["outputs"][2]["values"],
        serde_json::json!([0.5, 5.0, -3.5, 7.0])
    );
    assert_eq!(results[0]["evidence"]["arena_reused"], false);
    assert_eq!(results[1]["evidence"]["arena_reused"], true);
    assert_eq!(results[1]["evidence"]["weight_cache"]["repacks"], 2);
    assert_eq!(results[2]["evidence"]["weight_cache"]["repacks"], 3);
    assert_eq!(
        results[2]["outputs"][2]["values"],
        serde_json::json!([2.0, 3.0, 0.0, 7.0])
    );
}
#[test]
fn native_disjoint_worker_streams_and_affinity() {
    use std::sync::atomic::AtomicBool;
    let c = WeightCache::new(WeightCacheLimits::default()).unwrap();
    let (m, k, n) = (17usize, 19usize, 23usize);
    let w: Vec<_> = (0..k * n)
        .map(|i| ((i * 23 % 53) as f32 - 26.) / 16.)
        .collect();
    let a: Vec<_> = (0..m * k)
        .map(|i| ((i * 11 % 43) as f32 - 21.) / 16.)
        .collect();
    let h = c
        .publish(
            1,
            1,
            WeightSource::F32 { k, n, values: &w },
            KernelPolicy::Auto,
        )
        .unwrap();
    let l = c.acquire(h).unwrap();
    let ab = bytes(&a);
    let expected = dot(m, k, n, &a, |p, c| w[p * n + c]);
    let cancel = AtomicBool::new(false);
    let one = l
        .multiply_parallel(
            m,
            WeightLeft::F32(&ab),
            ResidentParallelConfig::default(),
            &cancel,
        )
        .unwrap();
    let multi = l
        .multiply_parallel(
            m,
            WeightLeft::F32(&ab),
            ResidentParallelConfig {
                workers: 4,
                ..Default::default()
            },
            &cancel,
        )
        .unwrap();
    assert_bits(&values(&one.bytes), &expected);
    assert_bits(&values(&multi.bytes), &expected);
    assert_eq!(multi.workers.len(), 4);
    assert_eq!(multi.workers.first().unwrap().first_row, 0);
    assert_eq!(multi.workers.last().unwrap().end_row, m);
    assert!(multi
        .workers
        .windows(2)
        .all(|w| w[0].end_row == w[1].first_row));
    assert_eq!(
        multi.workers.iter().map(|w| w.output_bytes).sum::<usize>(),
        multi.bytes.len()
    );
    assert_eq!(multi.dense_conversion_bytes, 0);
    assert!(l
        .multiply_parallel(
            m,
            WeightLeft::F32(&ab),
            ResidentParallelConfig {
                workers: 4,
                max_worker_output_bytes: 3,
                ..Default::default()
            },
            &cancel
        )
        .is_err());
    cancel.store(true, std::sync::atomic::Ordering::Release);
    assert!(matches!(
        l.multiply_parallel(
            m,
            WeightLeft::F32(&ab),
            ResidentParallelConfig::default(),
            &cancel
        ),
        Err(CpuError::Cancelled)
    ));
    cancel.store(false, std::sync::atomic::Ordering::Release);
    println!(
        "actual native 1/4 workers exact {} values each; elapsed_ns one={} four={}",
        expected.len(),
        one.elapsed_ns,
        multi.elapsed_ns
    );
    #[cfg(target_os = "linux")]
    {
        // This test explicitly qualifies the actual host mask and worker
        // binding when Linux exposes/supports it. A denied sandbox pin is
        // reported as NOT_RUN, not a successful hardware topology claim.
        match CpuTopology::discover() {
            Ok(top) => {
                let count = top.allowed.len().min(4);
                let ids = top
                    .allowed
                    .iter()
                    .take(count)
                    .map(|x| x.logical_cpu)
                    .collect::<Vec<_>>();
                let result = l.multiply_parallel(
                    m,
                    WeightLeft::F32(&ab),
                    ResidentParallelConfig {
                        workers: count,
                        placement: WorkerPlacement::Pinned(ids.clone()),
                        ..Default::default()
                    },
                    &cancel,
                );
                match result {
                    Ok(pinned) => {
                        assert_bits(&values(&pinned.bytes), &expected);
                        assert!(pinned.workers.iter().zip(&ids).all(|(w, id)| w.pinned_cpu
                            == Some(*id)
                            && w.observed_cpu == Some(*id)));
                        assert_eq!(
                            CpuTopology::discover().unwrap(),
                            top,
                            "caller affinity unchanged"
                        );
                        println!("actual pinned worker CPUs={ids:?}, observed identical; topology metadata {:?}",top.allowed.iter().take(count).collect::<Vec<_>>());
                    }
                    Err(CpuError::InvalidConfig(s)) if s.contains("sched_setaffinity") => {
                        println!("PINNED NOT_RUN: {s}")
                    }
                    Err(e) => panic!("actual affinity {e}"),
                }
            }
            Err(CpuError::InvalidConfig(s)) if s.contains("sched_getaffinity") => {
                println!("AFFINITY NOT_RUN: {s}")
            }
            Err(e) => panic!("actual topology {e}"),
        }
    }
}
#[test]
fn signed_strided_direct_and_materialized_native_views() {
    let c = WeightCache::new(WeightCacheLimits::default()).unwrap();
    let n = 9;
    let k = 3;
    let m = 4;
    let w: Vec<_> = (0..k * n)
        .map(|i| ((i * 7 % 23) as f32 - 11.) / 8.)
        .collect();
    let h = c
        .publish(
            1,
            1,
            WeightSource::F32 { k, n, values: &w },
            KernelPolicy::Auto,
        )
        .unwrap();
    let q = PackedWeights::quantize_f64(
        &(0..n * k)
            .map(|i| ((i * 13 % 37) as f64 - 15.) / 8.)
            .collect::<Vec<_>>(),
        &[n, k],
        QuantFormat::Q8,
        Granularity::PerBlock { block_size: 2 },
    )
    .unwrap();
    let hq = c
        .publish(2, 1, WeightSource::Symmetric(&q), KernelPolicy::Auto)
        .unwrap();
    let data: Vec<_> = (0..18).map(|i| i as f32 / 4. - 2.).collect();
    let mut backing = vec![0xFFu8];
    backing.extend(bytes(&data));
    // Offset at element 9, row stride -3, column stride 2. Includes
    // non-aligned offset, reverse rows, overlapping read-only columns.
    let view = WeightByteView::new(&backing, [m, k], ViewElement::F32, 1 + 9 * 4, -3, 2).unwrap();
    let logical: Vec<f32> = (0..m * k)
        .map(|i| data[9 - (i / k) * 3 + (i % k) * 2])
        .collect();
    let mut got = vec![0; m * n * 4];
    let mut converted = vec![0; m * n * 4];
    for handle in [h, hq] {
        let lease = c.acquire(handle).unwrap();
        let expected = if handle == h {
            dot(m, k, n, &logical, |p, c| w[p * n + c])
        } else {
            dot(m, k, n, &logical, |p, c| {
                q.block(c, p / 2).unwrap().scale() * f32::from(q.code(c, p).unwrap())
            })
        };
        let d = lease
            .multiply_view_tile(view, ViewRoute::Direct, 0..m * n, &mut got, || false)
            .unwrap();
        let copy = lease
            .multiply_view_tile(
                view,
                ViewRoute::Materialize {
                    max_capacity_bytes: m * k * 4,
                },
                0..m * n,
                &mut converted,
                || false,
            )
            .unwrap();
        assert_bits(&values(&got), &expected);
        assert_bits(&values(&converted), &expected);
        assert_eq!(d.materialized_capacity_bytes, 0);
        assert_eq!(copy.materialized_capacity_bytes, m * k * 4);
        assert!(!d.source_contiguous);
        assert!(lease
            .multiply_view_tile(
                view,
                ViewRoute::Materialize {
                    max_capacity_bytes: 1
                },
                0..m * n,
                &mut converted,
                || false
            )
            .is_err());
    }
    let words: Vec<_> = data
        .iter()
        .flat_map(|&v| FloatFormat::Bf16.encode_f32(v).to_le_bytes())
        .collect();
    let compact = WeightByteView::new(
        &words,
        [m, k],
        ViewElement::Compact(FloatFormat::Bf16),
        2 * 2,
        0,
        1,
    )
    .unwrap();
    let lease = c.acquire(hq).unwrap();
    let expected = dot(
        m,
        k,
        n,
        &(0..m * k)
            .map(|i| FloatFormat::Bf16.decode_f32(FloatFormat::Bf16.encode_f32(data[2 + i % k])))
            .collect::<Vec<_>>(),
        |p, c| q.block(c, p / 2).unwrap().scale() * f32::from(q.code(c, p).unwrap()),
    );
    let e = lease
        .multiply_view_tile(compact, ViewRoute::Direct, 0..m * n, &mut got, || false)
        .unwrap();
    assert_bits(&values(&got), &expected);
    assert!(e.tile.compact_left_reads > 0);
    assert!(WeightByteView::new(&backing, [m, k], ViewElement::F32, 0, -1, 1).is_err());
    assert!(
        WeightByteView::new(&backing, [m, k], ViewElement::F32, 1, i64::MAX, i64::MAX).is_err()
    );
    assert!(WeightByteView::new(
        &backing,
        [0, k],
        ViewElement::F32,
        backing.len() + 1,
        i64::MIN,
        i64::MIN
    )
    .is_err());
    println!("native signed-strided routes exact {} output values, explicit materialization selected and charged",m*n*5);
}

fn independent_decode(bits: u16, format: FloatFormat) -> f32 {
    let (fraction_bits, exponent_bits, bias) = match format {
        FloatFormat::F16 => (10, 5, 15),
        FloatFormat::Bf16 => (7, 8, 127),
    };
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let raw_exp = i32::from((bits >> fraction_bits) & ((1 << exponent_bits) - 1));
    let mant = i32::from(bits & ((1 << fraction_bits) - 1));
    let max_exp = (1 << exponent_bits) - 1;
    if raw_exp == max_exp {
        return if mant == 0 {
            (sign * f64::INFINITY) as f32
        } else {
            f32::NAN
        };
    }
    if raw_exp == 0 {
        return (sign * f64::from(mant) * 2f64.powi(1 - bias - fraction_bits)) as f32;
    }
    (sign * f64::from((1 << fraction_bits) + mant) * 2f64.powi(raw_exp - bias - fraction_bits))
        as f32
}
fn independent_round(value: f32, format: FloatFormat) -> f32 {
    // Finite test fixture uses moderate normal magnitudes. Quantize to
    // spacing 2^(exponent-fraction bits) with ties-to-even separately
    // from production bitwise codec.
    if value == 0.0 {
        return value;
    }
    let f = match format {
        FloatFormat::F16 => 10,
        FloatFormat::Bf16 => 7,
    };
    let x = f64::from(value);
    let e = x.abs().log2().floor() as i32;
    let unit = 2f64.powi(e - f);
    ((x / unit).round_ties_even() * unit) as f32
}
#[test]
fn mixed_half_bfloat_precision_against_independent_math() {
    let (m, k, n) = (7usize, 31usize, 19usize);
    let a: Vec<_> = (0..m * k)
        .map(|i| ((i * 31 % 79) as f32 - 39.) / 61.)
        .collect();
    let raw: Vec<_> = (0..k * n)
        .map(|i| ((i * 13 % 113) as f32 - 56.) / 83.)
        .collect();
    let mut checked = 0;
    for format in [FloatFormat::F16, FloatFormat::Bf16] {
        let bits: Vec<_> = raw.iter().map(|&x| format.encode_f32(x)).collect();
        let decoded: Vec<_> = bits
            .iter()
            .zip(&raw)
            .map(|(&b, &x)| {
                let d = independent_decode(b, format);
                assert_eq!(d.to_bits(), independent_round(x, format).to_bits());
                d
            })
            .collect();
        let c = WeightCache::new(WeightCacheLimits::default()).unwrap();
        let h = c
            .publish(
                1,
                1,
                WeightSource::Compact {
                    k,
                    n,
                    format,
                    bits: &bits,
                },
                KernelPolicy::Auto,
            )
            .unwrap();
        let graph = MixedGraph {
            inputs: vec![GraphValue {
                width: k,
                storage: GraphStorage::F32,
            }],
            weights: vec![GraphWeight {
                k,
                n,
                format: WeightFormat::Compact(format),
            }],
            nodes: vec![
                MixedOp::CastCompact { input: 0, format },
                MixedOp::Linear {
                    input: 1,
                    weight: 0,
                    post_ops: vec![],
                },
            ],
            outputs: vec![2],
        };
        let mut graph = MixedSession::new(graph, MixedLimits::default()).unwrap();
        let run = graph.run(&c, m, &[&bytes(&a)], &[h], || false).unwrap();
        let expected_a: Vec<_> = a.iter().map(|&x| independent_round(x, format)).collect();
        let strict = dot(m, k, n, &expected_a, |p, c| decoded[p * n + c]);
        let actual = run.outputs[0].f32_values().unwrap();
        assert_bits(&actual, &strict);
        let mut max_abs = 0f64;
        let mut sse = 0f64;
        let mut norm = 0f64;
        let mut original_error = 0f64;
        for r in 0..m {
            for col in 0..n {
                let reference = (0..k)
                    .map(|p| f64::from(expected_a[r * k + p]) * f64::from(decoded[p * n + col]))
                    .sum::<f64>();
                let original = (0..k)
                    .map(|p| f64::from(a[r * k + p]) * f64::from(raw[p * n + col]))
                    .sum::<f64>();
                let e = f64::from(actual[r * n + col]) - reference;
                max_abs = max_abs.max(e.abs());
                sse += e * e;
                norm += reference * reference;
                original_error =
                    original_error.max((f64::from(actual[r * n + col]) - original).abs());
            }
        }
        let relative_l2 = (sse / norm).sqrt();
        assert!(max_abs < 1e-5 && relative_l2 < 1e-5);
        let tolerance = match format {
            FloatFormat::F16 => 0.003,
            FloatFormat::Bf16 => 0.02,
        };
        assert!(original_error < tolerance);
        assert_eq!(run.evidence.compact_cast_elements, m * k);
        assert_eq!(run.evidence.dense_conversion_bytes, 0);
        checked += actual.len();
        println!("native {format:?} graph independently rounded/decoded weights+activation: max_accum_abs={max_abs:e} relative_l2={relative_l2:e} max_original_dense_abs={original_error:e}, retained_pack={}B",c.stats().unwrap().retained_bytes);
    }
    assert_eq!(checked, 266);
}
