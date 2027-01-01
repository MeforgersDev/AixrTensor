use aixr_opt::parameter_stage::{ParameterModule, ParameterStageLimits};
use aixr_typed_graph as tg;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

fn graph(prefix: &str, dt: tg::DType, sub: bool) -> tg::Graph {
    let id = |x: &str| format!("{prefix}_{x}");
    let scale = match dt {
        tg::DType::F32 => tg::Data::F32(vec![tg::FloatScalar::Number(2.0)]),
        tg::DType::F64 => tg::Data::F64(vec![tg::FloatScalar::Number(2.0)]),
        tg::DType::I64 => tg::Data::I64(vec![2]),
        _ => unreachable!(),
    };
    let float = dt.is_float();
    let mul = if float {
        tg::Op::FloatBinary {
            op: tg::Binary::Mul,
        }
    } else {
        tg::Op::IntegerBinary {
            op: tg::IntegerBinary::Mul,
            overflow: tg::Overflow::Wrapping,
        }
    };
    let add = if float {
        tg::Op::FloatBinary {
            op: if sub {
                tg::Binary::Sub
            } else {
                tg::Binary::Add
            },
        }
    } else {
        tg::Op::IntegerBinary {
            op: if sub {
                tg::IntegerBinary::Sub
            } else {
                tg::IntegerBinary::Add
            },
            overflow: tg::Overflow::Checked,
        }
    };
    // Pure per-parameter transpose, scale, and negation share structural
    // identity across entry-local names. The checked Gather stays in the
    // original inference, even when unused. Its source parameter remains.
    let neg = if float {
        tg::Op::FloatUnary {
            op: tg::FloatUnary::Neg,
        }
    } else {
        tg::Op::IntegerUnary {
            op: tg::IntegerUnary::Neg,
            overflow: tg::Overflow::Wrapping,
        }
    };
    tg::Graph {
        version: 1,
        inputs: vec![
            tg::Input {
                id: "w".into(),
                shape: vec![2, 3],
                dtype: dt,
                constant: None,
            },
            tg::Input {
                id: "x".into(),
                shape: vec![3, 2],
                dtype: dt,
                constant: None,
            },
            tg::Input {
                id: "ix".into(),
                shape: vec![1],
                dtype: tg::DType::I64,
                constant: None,
            },
            tg::Input {
                id: id("scale"),
                shape: vec![],
                dtype: dt,
                constant: Some(scale),
            },
        ],
        nodes: vec![
            tg::Node {
                id: id("out"),
                inputs: vec![id("neg"), "x".into()],
                op: add,
            },
            tg::Node {
                id: id("neg"),
                inputs: vec![id("mul")],
                op: neg,
            },
            tg::Node {
                id: id("mul"),
                inputs: vec![id("perm"), id("scale")],
                op: mul,
            },
            tg::Node {
                id: id("guard"),
                inputs: vec!["w".into(), "ix".into()],
                op: tg::Op::GatherAxis { axis: 0 },
            },
            tg::Node {
                id: id("perm"),
                inputs: vec!["w".into()],
                op: tg::Op::Permute { axes: vec![1, 0] },
            },
        ],
        outputs: vec![id("out"), id("mul")],
    }
}
fn lit(dt: tg::DType, shape: Vec<usize>, v: &[i64]) -> tg::BinaryLiteral {
    let bytes = match dt {
        tg::DType::F32 => v.iter().flat_map(|&x| (x as f32).to_le_bytes()).collect(),
        tg::DType::F64 => v.iter().flat_map(|&x| (x as f64).to_le_bytes()).collect(),
        tg::DType::I64 => v.iter().flat_map(|&x| x.to_le_bytes()).collect(),
        _ => unreachable!(),
    };
    tg::BinaryLiteral {
        dtype: dt,
        shape,
        bytes,
    }
}
fn graphs(dt: tg::DType) -> BTreeMap<String, tg::Graph> {
    BTreeMap::from([
        ("one".into(), graph("first", dt, false)),
        ("two".into(), graph("second", dt, true)),
    ])
}
fn names() -> BTreeSet<String> {
    BTreeSet::from(["w".into()])
}
fn module(dt: tg::DType) -> ParameterModule {
    ParameterModule::compile(graphs(dt), names(), Default::default(), Default::default()).unwrap()
}
fn weight(dt: tg::DType, base: i64) -> tg::BinaryTensorSet {
    tg::BinaryTensorSet::from([(
        "w".into(),
        lit(
            dt,
            vec![2, 3],
            &(0..6).map(|i| base + i).collect::<Vec<_>>(),
        ),
    )])
}
fn feeds(dt: tg::DType, x: i64, ix: i64) -> tg::BinaryTensorSet {
    tg::BinaryTensorSet::from([
        (
            "x".into(),
            lit(dt, vec![3, 2], &(0..6).map(|i| x - i).collect::<Vec<_>>()),
        ),
        ("ix".into(), lit(tg::DType::I64, vec![1], &[ix])),
    ])
}
#[test]
fn exact_shared_native_parameter_transform_distinct_entry_names_and_versions() {
    let mut exact = 0usize;
    for dt in [tg::DType::F32, tg::DType::F64, tg::DType::I64] {
        let m = module(dt);
        let report = m.report();
        assert_eq!(report.candidate_nodes, 6);
        assert_eq!(report.unique_transform_nodes, 3);
        assert_eq!(report.deduplicated_transform_nodes, 3);
        assert_eq!(report.unique_transformed_outputs, 2);
        assert_eq!(report.transformed_payload_bytes, 12 * dt.bytes());
        assert!(report
            .entries
            .iter()
            .all(|e| e.runtime_nodes == 2 && e.retained_parameter_inputs == ["w"]));
        let orig = graphs(dt);
        for version in 1..=3 {
            let base = if dt == tg::DType::I64 {
                9_007_199_254_740_993 + version as i64
            } else {
                version as i64
            };
            let w = weight(dt, base);
            let ready = m.prepare(version, &w).unwrap();
            assert_eq!(ready.version(), version);
            assert_eq!(m.prepare(version, &w).unwrap().transformed_outputs(), 2);
            assert!(m.prepare(version, &weight(dt, base + 1)).is_err());
            assert!(m.prepare(version + 1, &w).is_err());
            let mut transposed = vec![];
            for col in 0..3 {
                for row in 0..2 {
                    transposed.push((base + row * 3 + col) * 2);
                }
            }
            for x in -7..=7 {
                for (name, prefix, sub) in [("one", "first", false), ("two", "second", true)] {
                    let f = feeds(dt, x, 0);
                    let mut original = f.clone();
                    original.extend(w.clone());
                    let a =
                        tg::execute_binary(&orig[name], &original, &Default::default()).unwrap();
                    let b = m.run(name, &ready, &f).unwrap();
                    assert_eq!(a, b);
                    let out = transposed
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| -v + if sub { -x + i as i64 } else { x - i as i64 })
                        .collect::<Vec<_>>();
                    assert_eq!(b[&format!("{prefix}_out")], lit(dt, vec![3, 2], &out));
                    assert_eq!(
                        b[&format!("{prefix}_mul")],
                        lit(dt, vec![3, 2], &transposed)
                    );
                    exact += 12;
                }
            }
            // Hidden checked dynamic operation still executes each inference.
            assert!(m.run("one", &ready, &feeds(dt, 1, 99)).is_err());
            let foreign = module(dt);
            assert!(foreign.run("one", &ready, &feeds(dt, 1, 0)).is_err());
            assert_eq!(m.stats().unwrap().current_version, Some(version));
            drop(ready);
            if version > 1 {
                assert!(m.prepare(version - 1, &w).is_err());
            }
        }
        let s = m.stats().unwrap();
        assert_eq!(s.preparation_count, 3);
        assert_eq!(s.preparation_hits, 3);
        assert_eq!(s.executed_transform_nodes, 9);
        assert_eq!(s.runtime_calls, 93);
        assert_eq!(s.runtime_failures, 3);
    }
    assert_eq!(exact, 3_240);
    eprintln!("shared parameter stage: {exact} exact native/scalar results; 6->3 lifted native nodes across entries, 3 generations");
}

#[test]
fn concurrent_prepare_one_execution_and_bounded_atomic_snapshot() {
    let dt = tg::DType::I64;
    let m = Arc::new(module(dt));
    let w = weight(dt, 13);
    std::thread::scope(|scope| {
        for i in 0..8 {
            let m = m.clone();
            let w = &w;
            scope.spawn(move || {
                let ready = m.prepare(1, w).unwrap();
                let out = m.run("one", &ready, &feeds(dt, i, 0)).unwrap();
                assert_eq!(
                    out["first_out"],
                    lit(
                        dt,
                        vec![3, 2],
                        &[-26 + i, -33 + i, -30 + i, -37 + i, -34 + i, -41 + i]
                    )
                );
            });
        }
    });
    let s = m.stats().unwrap();
    assert_eq!(s.preparation_count, 1);
    assert_eq!(s.preparation_hits, 7);
    assert_eq!(s.executed_transform_nodes, 3);
    assert_eq!(s.runtime_calls, 8);
    let cap = s.retained_parameter_bytes + s.retained_transformed_bytes;
    let tight = ParameterModule::compile(
        graphs(dt),
        names(),
        Default::default(),
        ParameterStageLimits {
            max_prepared_bytes: cap,
            ..Default::default()
        },
    )
    .unwrap();
    let initial = tight.prepare(1, &w).unwrap();
    drop(initial);
    assert!(
        tight.prepare(2, &weight(dt, 15)).is_err(),
        "atomic replacement charges both snapshots"
    );
    assert_eq!(tight.stats().unwrap().current_version, Some(1));
    assert!(tight.prepare(1, &w).is_ok());
    for policy in [
        ParameterStageLimits {
            max_prepared_bytes: cap - 1,
            ..Default::default()
        },
        ParameterStageLimits {
            max_combined_nodes: 2,
            ..Default::default()
        },
        ParameterStageLimits {
            max_key_bytes: 1,
            ..Default::default()
        },
        ParameterStageLimits {
            max_transform_work: 1,
            ..Default::default()
        },
    ] {
        assert!(ParameterModule::compile(graphs(dt), names(), Default::default(), policy).is_err());
    }
    let mut bad = graphs(dt);
    bad.get_mut("two").unwrap().inputs[0].shape = vec![3, 2];
    assert!(
        ParameterModule::compile(bad, names(), Default::default(), Default::default()).is_err()
    );
}

#[test]
fn native_parameter_payload_alias_stage_preserves_all_six_types_and_exact_ieee_bits() {
    use tg::DType::*;
    for (dt, bytes) in [
        (
            F32,
            [0x7fc0_0013u32, 0x8000_0000, 0x7f80_0000, 0xff80_0000]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
        (
            F64,
            [
                0x7ff8_0000_0000_0013u64,
                0x8000_0000_0000_0000,
                0x7ff0_0000_0000_0000,
                0xfff0_0000_0000_0000,
            ]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect(),
        ),
        (
            I32,
            [i32::MIN, 0, i32::MAX, -1]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
        ),
        (
            I64,
            [i64::MIN, 0, i64::MAX, -1]
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
        ),
        (U8, vec![255, 0, 127, 13]),
        (Bool, vec![1, 0, 0, 1]),
    ] {
        let entry = |id: &str| tg::Graph {
            version: 1,
            inputs: vec![tg::Input {
                id: "w".into(),
                shape: vec![2, 2],
                dtype: dt,
                constant: None,
            }],
            nodes: vec![tg::Node {
                id: id.into(),
                inputs: vec!["w".into()],
                op: tg::Op::Permute { axes: vec![1, 0] },
            }],
            outputs: vec![id.into()],
        };
        let graphs = BTreeMap::from([("A".into(), entry("a")), ("B".into(), entry("b"))]);
        let m = ParameterModule::compile(
            graphs.clone(),
            names(),
            Default::default(),
            Default::default(),
        )
        .unwrap();
        let w = tg::BinaryTensorSet::from([(
            "w".into(),
            tg::BinaryLiteral {
                shape: vec![2, 2],
                dtype: dt,
                bytes: bytes.clone(),
            },
        )]);
        let prep = m.prepare(1, &w).unwrap();
        let k = dt.bytes();
        let want = [0, 2, 1, 3]
            .iter()
            .flat_map(|&i| bytes[i * k..(i + 1) * k].iter().copied())
            .collect::<Vec<_>>();
        for (name, o) in [("A", "a"), ("B", "b")] {
            let result = m.run(name, &prep, &tg::BinaryTensorSet::new()).unwrap();
            assert_eq!(
                result,
                tg::execute_binary(&graphs[name], &w, &Default::default()).unwrap()
            );
            assert_eq!(result[o].bytes, want);
        }
        assert_eq!(m.stats().unwrap().executed_transform_nodes, 1);
        assert_eq!(m.report().deduplicated_transform_nodes, 1);
        assert_eq!(m.report().transformed_payload_bytes, k * 4);
        let mut corrupted = w.clone();
        corrupted.get_mut("w").unwrap().shape = vec![4];
        assert!(m.prepare(1, &corrupted).is_err());
        let mut bit_changed = w.clone();
        bit_changed.get_mut("w").unwrap().bytes[0] ^= 1;
        assert!(m.prepare(1, &bit_changed).is_err());
    }
}

#[test]
#[ignore = "native same-input parameter preparation timing, not a correctness prerequisite"]
fn parameter_stage_same_input_native_profile() {
    use std::time::Instant;
    let n = 128usize;
    let entry = |prefix: &str, sub: bool| tg::Graph {
        version: 1,
        inputs: vec![
            tg::Input {
                id: "w".into(),
                shape: vec![n, n],
                dtype: tg::DType::F32,
                constant: None,
            },
            tg::Input {
                id: "x".into(),
                shape: vec![n, n],
                dtype: tg::DType::F32,
                constant: None,
            },
        ],
        nodes: vec![
            tg::Node {
                id: format!("{prefix}_transpose"),
                inputs: vec!["w".into()],
                op: tg::Op::Permute { axes: vec![1, 0] },
            },
            tg::Node {
                id: format!("{prefix}_neg"),
                inputs: vec![format!("{prefix}_transpose")],
                op: tg::Op::FloatUnary {
                    op: tg::FloatUnary::Neg,
                },
            },
            tg::Node {
                id: format!("{prefix}_result"),
                inputs: vec![format!("{prefix}_neg"), "x".into()],
                op: tg::Op::FloatBinary {
                    op: if sub {
                        tg::Binary::Sub
                    } else {
                        tg::Binary::Add
                    },
                },
            },
        ],
        outputs: vec![format!("{prefix}_result")],
    };
    let graphs: BTreeMap<String, tg::Graph> = BTreeMap::from([
        ("one".into(), entry("a", false)),
        ("two".into(), entry("b", true)),
    ]);
    let limits = tg::Limits::default();
    let verified = graphs
        .iter()
        .map(|(id, g)| (id.clone(), tg::validate(g, &limits).unwrap()))
        .collect::<BTreeMap<_, _>>();
    let m = ParameterModule::compile(graphs, names(), limits.clone(), Default::default()).unwrap();
    let a = (0..n * n)
        .map(|i| (i as i64 * 7) % 37 - 18)
        .collect::<Vec<_>>();
    let b = (0..n * n)
        .map(|i| (i as i64 * 11) % 41 - 20)
        .collect::<Vec<_>>();
    let w = tg::BinaryTensorSet::from([("w".into(), lit(tg::DType::F32, vec![n, n], &a))]);
    let x = tg::BinaryTensorSet::from([("x".into(), lit(tg::DType::F32, vec![n, n], &b))]);
    let mut original = x.clone();
    original.extend(w.clone());
    let tick = Instant::now();
    let ready = m.prepare(1, &w).unwrap();
    let prep = tick.elapsed();
    let mut native = vec![];
    let mut staged = vec![];
    for iteration in 0..11 {
        let mut expected = Vec::new();
        for (name, sub) in [("one", false), ("two", true)] {
            let source = tg::execute_binary_validated(&verified[name], &original, &limits).unwrap();
            let prepared = m.run(name, &ready, &x).unwrap();
            assert_eq!(source, prepared);
            let mut oracle = vec![];
            for row in 0..n {
                for col in 0..n {
                    let v = -(a[col * n + row] as f32);
                    let x = b[row * n + col] as f32;
                    oracle.extend((if sub { v - x } else { v + x }).to_le_bytes());
                }
            }
            let independent = tg::BinaryLiteral {
                shape: vec![n, n],
                dtype: tg::DType::F32,
                bytes: oracle,
            };
            assert!(
                prepared.values().next().unwrap() == &independent,
                "independent native F32 exact oracle including zero signs"
            );
            expected.push((name, prepared));
        }
        let mut measure = |lifted: bool| {
            let start = Instant::now();
            let result = expected
                .iter()
                .map(|(name, _)| {
                    if lifted {
                        m.run(name, &ready, &x).unwrap()
                    } else {
                        tg::execute_binary_validated(&verified[*name], &original, &limits).unwrap()
                    }
                })
                .collect::<Vec<_>>();
            let elapsed = start.elapsed();
            assert!(result.iter().zip(&expected).all(|(a, (_, b))| a == b));
            if iteration > 0 {
                if lifted {
                    staged.push(elapsed)
                } else {
                    native.push(elapsed)
                }
            }
        };
        if iteration % 2 == 0 {
            measure(false);
            measure(true);
        } else {
            measure(true);
            measure(false);
        }
    }
    native.sort();
    staged.sort();
    eprintln!("parameter profile: preparation {:?}, same 2-entry 128x128 native/parameter stage median {:?}/{:?}, p95 {:?}/{:?}, exact 32768 scalar outputs per pair; retained transform {}B (not memory peak)",prep,(native[4]+native[5])/2,(staged[4]+staged[5])/2,native[9],staged[9],m.report().transformed_payload_bytes);
}
