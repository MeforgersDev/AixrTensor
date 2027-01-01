use aixr_core::DType;
use aixr_cpu_opt::{
    GraphStorage, HierarchicalConfig, HierarchicalScratch, KernelPolicy, LinearPostOp,
    NativeHostConfig, PrimitiveCache, PrimitiveShape, ResidentRhs, ResolvedKernel, WeightFormat,
};
use std::sync::{Arc, Barrier};
fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 32) % 65537) as f64 * 0.000017 - 0.5
        })
        .collect()
}
fn bytes(x: &[f64], dtype: DType) -> Vec<u8> {
    match dtype {
        DType::F32 => x.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect(),
        DType::F64 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}
fn reference(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, dtype: DType) -> Vec<u8> {
    let mut out = Vec::new();
    for row in 0..m {
        for col in 0..n {
            match dtype {
                DType::F32 => {
                    let mut x = 0f32;
                    for p in 0..k {
                        x += (a[row * k + p] as f32) * (b[p * n + col] as f32);
                    }
                    out.extend(x.to_le_bytes());
                }
                DType::F64 => {
                    let mut x = 0f64;
                    for p in 0..k {
                        x += a[row * k + p] * b[p * n + col];
                    }
                    out.extend(x.to_le_bytes());
                }
            }
        }
    }
    out
}
#[test]
fn multi_level_panels_many_shape_tile_boundaries_and_native_tail_oracle() {
    let mut exact = 0;
    let mut outer = 0;
    let mut inner = 0;
    for dtype in [DType::F32, DType::F64] {
        for policy in [KernelPolicy::Scalar, KernelPolicy::Auto] {
            for (m, k, n) in [
                (0, 7, 19),
                (4, 0, 11),
                (4, 13, 0),
                (1, 1, 1),
                (3, 19, 7),
                (4, 33, 16),
                (5, 65, 17),
                (9, 37, 19),
                (7, 129, 25),
                (13, 17, 33),
                (8, 64, 8),
            ] {
                let a = values(m * k, 9);
                let b = values(k * n, 11);
                let input = bytes(&a, dtype);
                let r = ResidentRhs::new(dtype, k, n, b.iter().copied(), 1 << 24, policy).unwrap();
                let expected = reference(&a, &b, m, k, n, dtype);
                for (outer_k, inner_k, vectors_per_n_panel) in
                    [(1, 1, 1), (3, 2, 1), (17, 3, 2), (64, 16, 3), (128, 47, 4)]
                {
                    let config = HierarchicalConfig {
                        outer_k,
                        inner_k,
                        vectors_per_n_panel,
                    };
                    let mut scratch =
                        HierarchicalScratch::new(config, config.scratch_bytes().unwrap()).unwrap();
                    assert_eq!(scratch.capacity_bytes(), config.scratch_bytes().unwrap());
                    for tile in [1, 7, 13, 32, 127, m * n + 1] {
                        for first in (0..m * n).step_by(tile) {
                            let end = (first + tile).min(m * n);
                            let mut got = vec![0xcd; (end - first) * dtype.size_bytes()];
                            let e = r
                                .multiply_hierarchical(
                                    m,
                                    &input,
                                    first..end,
                                    &mut got,
                                    config,
                                    &mut scratch,
                                    || false,
                                )
                                .unwrap();
                            assert_eq!(
                                got,
                                expected[first * dtype.size_bytes()..end * dtype.size_bytes()],
                                "{dtype:?} {policy:?} {m}x{k}x{n} {config:?} {first}..{end}"
                            );
                            assert_eq!(e.scratch_capacity_bytes, scratch.capacity_bytes());
                            assert!(e.inner_k_panels >= e.outer_k_panels);
                            assert_eq!(e.outer_k_panels == 0, k == 0);
                            exact += end - first;
                            outer += e.outer_k_panels;
                            inner += e.inner_k_panels;
                        }
                    }
                }
                if m * n == 0 {
                    let config = HierarchicalConfig::default();
                    let mut scratch =
                        HierarchicalScratch::new(config, config.scratch_bytes().unwrap()).unwrap();
                    let e = r
                        .multiply_hierarchical(
                            m,
                            &input,
                            0..0,
                            &mut [],
                            config,
                            &mut scratch,
                            || false,
                        )
                        .unwrap();
                    assert_eq!(e.outer_k_panels, 0);
                }
            }
        }
    }
    println!("strict independent output values={exact}; native outer panels={outer}; inner panels={inner}");
}
#[test]
fn hierarchy_nonfinite_categories_signed_zero_cancel_and_bounds() {
    let config = HierarchicalConfig {
        outer_k: 3,
        inner_k: 2,
        vectors_per_n_panel: 1,
    };
    let mut scratch = HierarchicalScratch::new(config, config.scratch_bytes().unwrap()).unwrap();
    assert!(HierarchicalScratch::new(config, config.scratch_bytes().unwrap() - 1).is_err());
    assert!(HierarchicalScratch::new(
        HierarchicalConfig {
            inner_k: 4,
            ..config
        },
        10000
    )
    .is_err());
    for dtype in [DType::F32, DType::F64] {
        let a = vec![-0.0, 0.0, 1.0, f64::INFINITY, f64::NAN, -1., 2.0, -0.0];
        let b = vec![1., -0.0, 1., 0., -1., 1., 0., 0.];
        let left = bytes(&a, dtype);
        let rhs =
            ResidentRhs::new(dtype, 4, 2, b.iter().copied(), 10000, KernelPolicy::Auto).unwrap();
        let expected = reference(&a, &b, 2, 4, 2, dtype);
        let mut out = vec![0; expected.len()];
        rhs.multiply_hierarchical(2, &left, 0..4, &mut out, config, &mut scratch, || false)
            .unwrap();
        for (x, y) in out
            .chunks_exact(dtype.size_bytes())
            .zip(expected.chunks_exact(dtype.size_bytes()))
        {
            if x != y {
                assert!(match dtype {
                    DType::F32 =>
                        f32::from_le_bytes(x.try_into().unwrap()).is_nan()
                            && f32::from_le_bytes(y.try_into().unwrap()).is_nan(),
                    DType::F64 =>
                        f64::from_le_bytes(x.try_into().unwrap()).is_nan()
                            && f64::from_le_bytes(y.try_into().unwrap()).is_nan(),
                });
            }
        }
        let mut calls = 0;
        assert!(matches!(
            rhs.multiply_hierarchical(2, &left, 0..4, &mut out, config, &mut scratch, || {
                calls += 1;
                calls > 4
            }),
            Err(aixr_cpu_opt::CpuError::Cancelled)
        ));
        let large = HierarchicalConfig {
            outer_k: 100,
            ..config
        };
        assert!(rhs
            .multiply_hierarchical(2, &left, 0..4, &mut out, large, &mut scratch, || false)
            .is_err());
        assert!(rhs
            .multiply_hierarchical(2, &left[..1], 0..4, &mut out, config, &mut scratch, || {
                false
            })
            .is_err());
        rhs.multiply_hierarchical(2, &left, 0..4, &mut out, config, &mut scratch, || false)
            .unwrap();
    }
}
fn shape(rows: usize) -> PrimitiveShape {
    PrimitiveShape {
        rows,
        k: 19,
        n: 17,
        lhs_storage: GraphStorage::F32,
        weight_format: WeightFormat::F32,
        kernel: ResolvedKernel::Scalar,
        tile_elements: 128,
    }
}
#[test]
fn primitive_exact_key_concurrent_single_compilation_and_lru_live_leases() {
    let config = NativeHostConfig {
        max_primitives: 2,
        primitive_capacity_bytes: 4096,
        ..Default::default()
    };
    let cache = Arc::new(PrimitiveCache::new(config.clone()).unwrap());
    let ready = Arc::new(Barrier::new(8));
    let mut workers = Vec::new();
    for _ in 0..8 {
        let c = cache.clone();
        let b = ready.clone();
        workers.push(std::thread::spawn(move || {
            b.wait();
            c.get_or_compile(shape(5), &[LinearPostOp::Bias(vec![-0.0])])
                .unwrap()
        }));
    }
    let leases = workers
        .into_iter()
        .map(|w| w.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(leases.iter().filter(|x| !x.1).count(), 1);
    assert_eq!(cache.stats().unwrap().hits, 7);
    let (plus, hit) = cache
        .get_or_compile(shape(5), &[LinearPostOp::Bias(vec![0.0])])
        .unwrap();
    assert!(!hit);
    assert!(cache.get_or_compile(shape(6), &[]).is_err());
    assert_eq!(cache.stats().unwrap().active_leases, 2);
    let same_fresh = PrimitiveCache::new(config).unwrap();
    assert!(same_fresh.validate_lease(&plus).is_err());
    cache.invalidate().unwrap();
    assert!(cache.validate_lease(&plus).is_err());
    assert!(cache
        .get_or_compile(shape(5), &[LinearPostOp::Bias(vec![0.0])])
        .is_err());
    drop(plus);
    drop(leases);
    let (new, hit) = cache
        .get_or_compile(shape(5), &[LinearPostOp::Bias(vec![0.0])])
        .unwrap();
    assert!(!hit);
    assert_eq!(new.generation(), 2);
    cache.validate_lease(&new).unwrap();
    assert_eq!(cache.stats().unwrap().compilations, 3);
    assert!(cache.stats().unwrap().retained_descriptor_bytes <= 4096);
    let malformed = PrimitiveShape {
        lhs_storage: GraphStorage::F64,
        ..shape(5)
    };
    assert!(cache.get_or_compile(malformed, &[]).is_err());
    assert!(cache
        .get_or_compile(
            PrimitiveShape {
                rows: usize::MAX,
                ..shape(5)
            },
            &[]
        )
        .is_err());
    assert!(cache
        .get_or_compile(shape(5), &[LinearPostOp::Bias(vec![1.; 2])])
        .is_err());
}
#[test]
fn nan_payload_dtype_tile_layout_and_algorithm_keys_are_exact() {
    let c = PrimitiveCache::new(NativeHostConfig {
        max_primitives: 16,
        ..Default::default()
    })
    .unwrap();
    for x in [
        0x7ff8000000000001,
        0x7ff8000000000002,
        0,
        0x8000000000000000,
    ] {
        let ops = [LinearPostOp::Scale(vec![f64::from_bits(x)])];
        assert!(!c.get_or_compile(shape(2), &ops).unwrap().1);
        assert!(c.get_or_compile(shape(2), &ops).unwrap().1);
    }
    assert!(
        !c.get_or_compile(
            PrimitiveShape {
                lhs_storage: GraphStorage::F64,
                weight_format: WeightFormat::F64,
                ..shape(2)
            },
            &[]
        )
        .unwrap()
        .1
    );
    assert!(
        !c.get_or_compile(
            PrimitiveShape {
                tile_elements: 32,
                ..shape(2)
            },
            &[]
        )
        .unwrap()
        .1
    );
    assert!(
        !c.get_or_compile(PrimitiveShape { n: 18, ..shape(2) }, &[])
            .unwrap()
            .1
    );
    assert!(!c.get_or_compile(shape(2), &[]).unwrap().1);
    assert!(c.get_or_compile(shape(2), &[]).unwrap().1);
    let tight = PrimitiveCache::new(NativeHostConfig {
        max_tiles_per_primitive: 1,
        ..Default::default()
    })
    .unwrap();
    assert!(tight
        .get_or_compile(
            PrimitiveShape {
                tile_elements: 1,
                ..shape(2)
            },
            &[]
        )
        .is_err());
    assert_eq!(tight.stats().unwrap().entries, 0);
    let exhausted = PrimitiveCache::new(NativeHostConfig {
        primitive_capacity_bytes: 1,
        ..Default::default()
    })
    .unwrap();
    assert!(exhausted.get_or_compile(shape(2), &[]).is_err());
    assert_eq!(exhausted.stats().unwrap().retained_descriptor_bytes, 0);
}

#[test]
fn topology_policy_distinct_smt_and_balanced_numa_rejects_missing_metadata() {
    use aixr_cpu_opt::{CpuLocation, CpuTopology, TopologyPolicy};
    let loc = |logical_cpu, package, core, numa_node| CpuLocation {
        logical_cpu,
        package: Some(package),
        core: Some(core),
        numa_node: Some(numa_node),
    };
    let synthetic = CpuTopology {
        allowed: vec![
            loc(9, 1, 0, 1),
            loc(3, 0, 0, 0),
            loc(5, 0, 1, 0),
            loc(8, 0, 0, 0),
            loc(11, 1, 1, 1),
        ],
    };
    assert_eq!(
        synthetic
            .select_workers(4, TopologyPolicy::FirstAllowed)
            .unwrap(),
        vec![3, 5, 8, 9]
    );
    assert_eq!(
        synthetic
            .select_workers(4, TopologyPolicy::DistinctPhysicalCores)
            .unwrap(),
        vec![3, 5, 9, 11]
    );
    assert_eq!(
        synthetic
            .select_workers(
                2,
                TopologyPolicy::NumaLocal {
                    node: 0,
                    distinct_cores: true
                }
            )
            .unwrap(),
        vec![3, 5]
    );
    assert!(synthetic
        .select_workers(
            3,
            TopologyPolicy::NumaLocal {
                node: 0,
                distinct_cores: true
            }
        )
        .is_err());
    assert_eq!(
        synthetic
            .select_workers(
                4,
                TopologyPolicy::SpreadNuma {
                    distinct_cores: true
                }
            )
            .unwrap(),
        vec![3, 9, 5, 11]
    );
    assert!(synthetic
        .select_workers(
            1,
            TopologyPolicy::NumaLocal {
                node: 99,
                distinct_cores: false
            }
        )
        .is_err());
    let mut bad = synthetic.clone();
    bad.allowed[2].numa_node = None;
    assert!(bad
        .select_workers(
            2,
            TopologyPolicy::SpreadNuma {
                distinct_cores: false
            }
        )
        .is_err());
    bad.allowed[2].core = None;
    assert!(bad
        .select_workers(2, TopologyPolicy::DistinctPhysicalCores)
        .is_err());
    bad.allowed.push(bad.allowed[0].clone());
    assert!(bad.select_workers(1, TopologyPolicy::FirstAllowed).is_err());
}

#[test]
fn compiled_mixed_dtype_routes_share_native_descriptors_without_false_dense_dispatch() {
    use aixr_cpu_opt::{
        CompiledGraphExecution, GraphValue, GraphWeight, MixedGraph, MixedLimits, MixedOp,
        MixedSession, WeightCache, WeightCacheLimits, WeightSource, WorkerScratchSet,
    };
    use aixr_precision::FloatFormat;
    use std::sync::atomic::AtomicBool;
    let native = NativeHostConfig {
        workers: 2,
        hierarchy: HierarchicalConfig {
            outer_k: 5,
            inner_k: 2,
            vectors_per_n_panel: 2,
        },
        max_worker_scratch_bytes: 5 * 4 * 12,
        ..Default::default()
    };
    let primitives = PrimitiveCache::new(native.clone()).unwrap();
    let mut scratch =
        WorkerScratchSet::new(&native, native.scratch_reservation_bytes().unwrap()).unwrap();
    let weights = WeightCache::new(WeightCacheLimits::default()).unwrap();
    let (m, k, n) = (5, 7, 11);
    let dense_a = values(m * k, 42);
    let dense_b = values(k * n, 43);
    let f64_h = weights
        .publish(
            1,
            1,
            WeightSource::F64 {
                k,
                n,
                values: &dense_b,
            },
            KernelPolicy::Auto,
        )
        .unwrap();
    // The same values have exact IEEE half and bfloat representation.
    let compact_a: Vec<f64> = (0..m * k)
        .map(|i| ((i * 3 % 17) as f64 - 8.) / 8.)
        .collect();
    let compact_b: Vec<f64> = (0..k * n)
        .map(|i| ((i * 7 % 19) as f64 - 9.) / 16.)
        .collect();
    let f16_bits = compact_b
        .iter()
        .map(|x| FloatFormat::F16.encode_f32(*x as f32))
        .collect::<Vec<_>>();
    let bf16_bits = compact_b
        .iter()
        .map(|x| FloatFormat::Bf16.encode_f32(*x as f32))
        .collect::<Vec<_>>();
    let f16_h = weights
        .publish(
            2,
            1,
            WeightSource::Compact {
                k,
                n,
                format: FloatFormat::F16,
                bits: &f16_bits,
            },
            KernelPolicy::Auto,
        )
        .unwrap();
    let bf16_h = weights
        .publish(
            3,
            1,
            WeightSource::Compact {
                k,
                n,
                format: FloatFormat::Bf16,
                bits: &bf16_bits,
            },
            KernelPolicy::Auto,
        )
        .unwrap();
    let graph = MixedGraph {
        inputs: vec![
            GraphValue {
                width: k,
                storage: GraphStorage::F64,
            },
            GraphValue {
                width: k,
                storage: GraphStorage::F32,
            },
        ],
        weights: vec![
            GraphWeight {
                k,
                n,
                format: WeightFormat::F64,
            },
            GraphWeight {
                k,
                n,
                format: WeightFormat::Compact(FloatFormat::F16),
            },
            GraphWeight {
                k,
                n,
                format: WeightFormat::Compact(FloatFormat::Bf16),
            },
        ],
        nodes: vec![
            MixedOp::Linear {
                input: 0,
                weight: 0,
                post_ops: Vec::new(),
            },
            MixedOp::CastCompact {
                input: 1,
                format: FloatFormat::F16,
            },
            MixedOp::Linear {
                input: 3,
                weight: 1,
                post_ops: Vec::new(),
            },
            MixedOp::CastCompact {
                input: 1,
                format: FloatFormat::Bf16,
            },
            MixedOp::Linear {
                input: 5,
                weight: 2,
                post_ops: Vec::new(),
            },
        ],
        outputs: vec![2, 4, 6],
    };
    let mut a = MixedSession::new(graph.clone(), MixedLimits::default()).unwrap();
    let mut b = MixedSession::new(graph, MixedLimits::default()).unwrap();
    let x = bytes(&dense_a, DType::F64);
    let y = bytes(&compact_a, DType::F32);
    let expected64 = reference(&dense_a, &dense_b, m, k, n, DType::F64);
    let expected32 = reference(&compact_a, &compact_b, m, k, n, DType::F32);
    let cancel = AtomicBool::new(false);
    for (i, sess) in [&mut a, &mut b].into_iter().enumerate() {
        let r = sess
            .run_compiled(
                &weights,
                m,
                &[&x, &y],
                &[f64_h, f16_h, bf16_h],
                CompiledGraphExecution {
                    cache: &primitives,
                    scratch: &mut scratch,
                    cancel: &cancel,
                },
            )
            .unwrap();
        assert_eq!(r.outputs[0].bytes, expected64);
        assert_eq!(r.outputs[1].bytes, expected32);
        assert_eq!(r.outputs[2].bytes, expected32);
        assert_eq!(r.evidence.compiled_linear_hits, if i == 0 { 0 } else { 3 });
        assert_eq!(
            r.evidence.compiled_linear_misses,
            if i == 0 { 3 } else { 0 }
        );
        assert!(r.evidence.compiled_decoded_left_scalars > 0);
        assert!(r.evidence.decoded_weights > 0);
        assert!(r.evidence.compact_left_reads > 0);
        assert_eq!(r.evidence.dense_conversion_bytes, 0);
    }
    assert_eq!(primitives.stats().unwrap().compilations, 3);
    assert_eq!(weights.stats().unwrap().repacks, 3);
    println!(
        "compiled F64/F16/BF16 actual graph outputs={} exact values",
        m * n * 3 * 2
    );
}
