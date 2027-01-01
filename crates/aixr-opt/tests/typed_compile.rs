use aixr_opt::typed::*;
use aixr_typed_graph as t;
use std::collections::BTreeMap;

fn input(id: &str, shape: &[usize], dtype: t::DType, constant: Option<t::Data>) -> t::Input {
    t::Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype,
        constant,
    }
}
fn node(id: &str, args: &[&str], op: t::Op) -> t::Node {
    t::Node {
        id: id.into(),
        inputs: args.iter().map(|s| (*s).to_owned()).collect(),
        op,
    }
}
fn graph(inputs: Vec<t::Input>, nodes: Vec<t::Node>, outputs: &[&str]) -> t::Graph {
    t::Graph {
        version: 1,
        inputs,
        nodes,
        outputs: outputs.iter().map(|s| (*s).to_owned()).collect(),
    }
}
fn bytes_f32(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
}
fn bytes_f64(x: &[f64]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()
}
fn bytes_i32(x: &[i32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn bytes_i64(x: &[i64]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn literal(shape: &[usize], dtype: t::DType, bytes: Vec<u8>) -> t::BinaryLiteral {
    t::BinaryLiteral {
        shape: shape.to_vec(),
        dtype,
        bytes,
    }
}
fn floats_f32(x: &[f32]) -> t::Data {
    t::Data::F32(
        x.iter()
            .map(|x| t::FloatScalar::Number(f64::from(*x)))
            .collect(),
    )
}
fn floats_f64(x: &[f64]) -> t::Data {
    t::Data::F64(x.iter().map(|x| t::FloatScalar::Number(*x)).collect())
}
fn opt(g: &t::Graph) -> TypedOptimizedGraph {
    optimize_typed(g, &Default::default(), &Default::default()).unwrap()
}
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[test]
fn randomized_six_dtype_cse_preserves_exact_native_outputs_and_fresh_aliases() {
    use t::{Binary, DType, IntegerBinary, Logical, Op, Overflow};
    let mut rng = Rng(0x1234_bac0_9601);
    let mut exact = 0;
    for dtype in [
        DType::F32,
        DType::F64,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::Bool,
    ] {
        let op = match dtype {
            DType::F32 | DType::F64 => Op::FloatBinary { op: Binary::Sub },
            DType::I32 | DType::I64 | DType::U8 => Op::IntegerBinary {
                op: IntegerBinary::Sub,
                overflow: Overflow::Wrapping,
            },
            DType::Bool => Op::Logical { op: Logical::Xor },
        };
        for shape in [[2, 3], [1, 5], [3, 4]] {
            let transpose = [shape[1], shape[0]];
            let g = graph(
                vec![
                    input("a", &shape, dtype, None),
                    input("b", &shape, dtype, None),
                    input("pick", &[], DType::Bool, None),
                ],
                vec![
                    // Deliberately reversed source declaration ordering.
                    node("out", &["pick", "left", "right"], Op::Select),
                    node("left", &["x2"], Op::Permute { axes: vec![1, 0] }),
                    node("right", &["reverse"], Op::Permute { axes: vec![1, 0] }),
                    node("direct", &["x1"], Op::Permute { axes: vec![1, 0] }),
                    node("x1", &["a", "b"], op.clone()),
                    node("x2", &["a", "b"], op.clone()),
                    node("reverse", &["b", "a"], op.clone()),
                    node("dead", &["a", "b"], op.clone()),
                ],
                &["out", "direct"],
            );
            let plan = opt(&g);
            assert_eq!(
                plan.report().cse_aliases.get("x2").map(String::as_str),
                Some("x1")
            );
            assert!(plan.report().pruned_nodes.contains(&"dead".to_string()));
            assert!(
                !plan.report().cse_aliases.contains_key("reverse"),
                "operand ordering changed"
            );
            let n = shape[0] * shape[1];
            for pass in 0..19 {
                let choice = pass % 2 == 0;
                let a: Vec<_> = (0..n).map(|_| rng.next()).collect();
                let b: Vec<_> = (0..n).map(|_| rng.next()).collect();
                let trans = |i: usize| (i % shape[0]) * shape[1] + i / shape[0];
                let (ab, bb, forward, backward) = match dtype {
                    DType::F32 => {
                        let aa: Vec<_> =
                            a.iter().map(|&x| (x as i32 % 1000) as f32 / 16.).collect();
                        let b: Vec<_> = b.iter().map(|&x| (x as i32 % 1000) as f32 / 16.).collect();
                        (
                            bytes_f32(&aa),
                            bytes_f32(&b),
                            bytes_f32(
                                &(0..n)
                                    .map(|i| aa[trans(i)] - b[trans(i)])
                                    .collect::<Vec<_>>(),
                            ),
                            bytes_f32(
                                &(0..n)
                                    .map(|i| b[trans(i)] - aa[trans(i)])
                                    .collect::<Vec<_>>(),
                            ),
                        )
                    }
                    DType::F64 => {
                        let aa: Vec<_> = a
                            .iter()
                            .map(|&x| (x as i64 % 1_000_000) as f64 / 1024.)
                            .collect();
                        let b: Vec<_> = b
                            .iter()
                            .map(|&x| (x as i64 % 1_000_000) as f64 / 1024.)
                            .collect();
                        (
                            bytes_f64(&aa),
                            bytes_f64(&b),
                            bytes_f64(
                                &(0..n)
                                    .map(|i| aa[trans(i)] - b[trans(i)])
                                    .collect::<Vec<_>>(),
                            ),
                            bytes_f64(
                                &(0..n)
                                    .map(|i| b[trans(i)] - aa[trans(i)])
                                    .collect::<Vec<_>>(),
                            ),
                        )
                    }
                    DType::I32 => {
                        let aa: Vec<_> = a.iter().map(|&x| x as i32).collect();
                        let b: Vec<_> = b.iter().map(|&x| x as i32).collect();
                        (
                            bytes_i32(&aa),
                            bytes_i32(&b),
                            bytes_i32(
                                &(0..n)
                                    .map(|i| aa[trans(i)].wrapping_sub(b[trans(i)]))
                                    .collect::<Vec<_>>(),
                            ),
                            bytes_i32(
                                &(0..n)
                                    .map(|i| b[trans(i)].wrapping_sub(aa[trans(i)]))
                                    .collect::<Vec<_>>(),
                            ),
                        )
                    }
                    DType::I64 => {
                        let aa: Vec<_> = a.iter().map(|&x| x as i64).collect();
                        let b: Vec<_> = b.iter().map(|&x| x as i64).collect();
                        (
                            bytes_i64(&aa),
                            bytes_i64(&b),
                            bytes_i64(
                                &(0..n)
                                    .map(|i| aa[trans(i)].wrapping_sub(b[trans(i)]))
                                    .collect::<Vec<_>>(),
                            ),
                            bytes_i64(
                                &(0..n)
                                    .map(|i| b[trans(i)].wrapping_sub(aa[trans(i)]))
                                    .collect::<Vec<_>>(),
                            ),
                        )
                    }
                    DType::U8 => {
                        let aa: Vec<_> = a.iter().map(|&x| x as u8).collect();
                        let b: Vec<_> = b.iter().map(|&x| x as u8).collect();
                        (
                            aa.clone(),
                            b.clone(),
                            (0..n)
                                .map(|i| aa[trans(i)].wrapping_sub(b[trans(i)]))
                                .collect(),
                            (0..n)
                                .map(|i| b[trans(i)].wrapping_sub(aa[trans(i)]))
                                .collect(),
                        )
                    }
                    DType::Bool => {
                        let aa: Vec<_> = a.iter().map(|&x| (x & 1) as u8).collect();
                        let b: Vec<_> = b.iter().map(|&x| (x & 1) as u8).collect();
                        let c: Vec<_> = (0..n).map(|i| aa[trans(i)] ^ b[trans(i)]).collect();
                        (aa, b, c.clone(), c)
                    }
                };
                let feed: BTreeMap<_, _> = [
                    ("a".into(), literal(&shape, dtype, ab)),
                    ("b".into(), literal(&shape, dtype, bb)),
                    (
                        "pick".into(),
                        literal(&[], DType::Bool, vec![u8::from(choice)]),
                    ),
                ]
                .into_iter()
                .collect();
                let source = t::execute_binary(&g, &feed, &Default::default()).unwrap();
                let optimized = plan.execute_binary(&feed, &Default::default()).unwrap();
                assert_eq!(source, optimized);
                assert_eq!(
                    optimized["direct"],
                    literal(&transpose, dtype, forward.clone())
                );
                assert_eq!(
                    optimized["out"],
                    literal(&transpose, dtype, if choice { forward } else { backward })
                );
                exact += n * 2;
            }
        }
    }
    println!("six dtype native source/optimized plus independent arithmetic: {exact} exact output scalars");
}

#[test]
fn binary_views_preserve_signed_zero_nan_payload_and_no_data_alias_between_runs() {
    use t::{DType, Op};
    let g = graph(
        vec![
            input("a", &[2, 3], DType::F64, None),
            input("b", &[2, 3], DType::F64, None),
            input("c", &[], DType::Bool, None),
        ],
        vec![
            node("p1", &["a"], Op::Permute { axes: vec![1, 0] }),
            node("p2", &["a"], Op::Permute { axes: vec![1, 0] }),
            node("pb", &["b"], Op::Permute { axes: vec![1, 0] }),
            node("r", &["c", "p2", "pb"], Op::Select),
            node("r2", &["c", "p1", "pb"], Op::Select),
        ],
        &["r", "r2"],
    );
    let plan = opt(&g);
    assert_eq!(plan.report().cse_aliases["p2"], "p1");
    let patterns = [
        0,
        1 << 63,
        0x7ff8_0000_0000_0001,
        0xfff0_0000_0000_0015,
        0x7ff0_0000_0000_0000,
        1,
    ];
    let mut previous: Option<(t::BinaryTensorSet, Vec<u8>)> = None;
    for pass in 0..16 {
        let left: Vec<_> = (0..6)
            .map(|i| patterns[(i + pass) % 6] ^ (u64::from(pass as u32) << 3))
            .collect();
        let right: Vec<_> = left.iter().map(|x| x.rotate_left(7)).collect();
        let bytes = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
        let feed = t::BinaryTensorSet::from([
            ("a".into(), literal(&[2, 3], DType::F64, bytes(&left))),
            ("b".into(), literal(&[2, 3], DType::F64, bytes(&right))),
            (
                "c".into(),
                literal(&[], DType::Bool, vec![(pass % 2) as u8]),
            ),
        ]);
        let output = plan.execute_binary(&feed, &Default::default()).unwrap();
        let source = t::execute_binary(&g, &feed, &Default::default()).unwrap();
        let picked = if pass % 2 == 1 { left } else { right };
        let expected = bytes(&[
            picked[0], picked[3], picked[1], picked[4], picked[2], picked[5],
        ]);
        assert_eq!(output, source);
        assert_eq!(output["r"].bytes, expected);
        if let Some((old, original)) = previous.take() {
            assert_eq!(old["r"].bytes, original, "old result aliased later run");
        }
        previous = Some((output, expected));
    }
}

#[test]
fn constant_folding_retains_bits_and_checked_failures_in_original_order() {
    use t::{Binary, DType, FloatUnary, Op};
    let mut g = graph(
        vec![
            input("a", &[4], DType::F32, Some(floats_f32(&[-0., 1., -2., 3.]))),
            input("c", &[4], DType::F32, Some(floats_f32(&[-0., 2., 2., 4.]))),
            input("x", &[4], DType::F32, None),
            input(
                "special",
                &[1],
                DType::F32,
                Some(t::Data::F32(vec![t::FloatScalar::Special(
                    t::SpecialFloat::Nan,
                )])),
            ),
            input("bad", &[], DType::F32, Some(floats_f32(&[-1.]))),
        ],
        vec![
            node("a_plus_c", &["a", "c"], Op::FloatBinary { op: Binary::Add }),
            node(
                "square",
                &["a_plus_c", "a_plus_c"],
                Op::FloatBinary { op: Binary::Mul },
            ),
            node(
                "signed",
                &["a_plus_c"],
                Op::FloatUnary {
                    op: FloatUnary::Neg,
                },
            ),
            node("out", &["x", "square"], Op::FloatBinary { op: Binary::Add }),
            node(
                "unfoldable",
                &["special"],
                Op::FloatUnary {
                    op: FloatUnary::Neg,
                },
            ),
            node(
                "known_invalid",
                &["bad"],
                Op::FloatUnary {
                    op: FloatUnary::Log,
                },
            ),
            node("guard", &["known_invalid"], Op::FloatAssertFinite),
            node("dead", &["a", "c"], Op::FloatBinary { op: Binary::Mul }),
        ],
        &["out", "signed", "unfoldable"],
    );
    let limits = t::Limits::default();
    let feed = t::BinaryTensorSet::from([(
        "x".into(),
        literal(&[4], DType::F32, bytes_f32(&[3., 4., 5., 6.])),
    )]);
    let plan = opt(&g);
    assert!(plan.report().folds.iter().any(|r| r.id == "signed"));
    assert!(plan.report().folds.iter().any(|r| r.id == "square"));
    assert!(plan.report().pruned_nodes.iter().any(|r| r == "dead"));
    assert!(plan.report().retained_effects.iter().any(|r| r == "guard"));
    assert!(plan
        .report()
        .fold_skips
        .iter()
        .any(|r| r.id == "unfoldable"));
    assert!(plan
        .report()
        .fold_skips
        .iter()
        .any(|r| r.id == "known_invalid"));
    let before = t::execute_binary(&g, &feed, &limits).unwrap_err();
    let after = plan.execute_binary(&feed, &limits).unwrap_err();
    assert_eq!(before, after);
    assert!(after.to_string().contains("node guard"));
    g.nodes.retain(|n| n.id != "guard");
    let plan = opt(&g);
    let source = t::execute_binary(&g, &feed, &limits).unwrap();
    let optimized = plan.execute_binary(&feed, &limits).unwrap();
    assert_eq!(source, optimized);
    assert_eq!(optimized["out"].bytes, bytes_f32(&[3., 13., 5., 55.]));
    assert_eq!(optimized["signed"].bytes, bytes_f32(&[0., -3., -0., -7.]));
    assert!(matches!(effect(&Op::FloatAssertFinite), Effect::MayReject));
    let options = TypedOptimizationOptions {
        max_fold_work: 1,
        ..Default::default()
    };
    let p = optimize_typed(&g, &limits, &options).unwrap();
    assert!(p.report().folds.is_empty());
    assert_eq!(p.execute_binary(&feed, &limits).unwrap(), source);
}

#[test]
fn checked_integer_overflow_and_bad_index_are_not_dead_or_reordered() {
    use t::{DType, IntegerBinary, Op, Overflow};
    let g = graph(
        vec![
            input("x", &[2], DType::I32, Some(t::Data::I32(vec![i32::MAX, 0]))),
            input("y", &[2], DType::I32, Some(t::Data::I32(vec![1, 0]))),
            input("idx", &[1], DType::I64, Some(t::Data::I64(vec![999]))),
        ],
        vec![
            node(
                "c1",
                &["x", "y"],
                Op::IntegerBinary {
                    op: IntegerBinary::Add,
                    overflow: Overflow::Checked,
                },
            ),
            node("c2", &["x", "idx"], Op::GatherAxis { axis: 0 }),
            node(
                "out",
                &["x", "y"],
                Op::IntegerBinary {
                    op: IntegerBinary::Add,
                    overflow: Overflow::Wrapping,
                },
            ),
        ],
        &["out"],
    );
    let p = opt(&g);
    assert_eq!(p.report().retained_effects, ["c1", "c2"]);
    let error = t::execute_binary(&g, &Default::default(), &Default::default()).unwrap_err();
    assert_eq!(
        p.execute_binary(&Default::default(), &Default::default())
            .unwrap_err(),
        error
    );
    assert!(error.to_string().contains("node c1"));
}

#[test]
fn quantization_boundaries_exact_u8_codes_and_native_dq_payloads() {
    use t::{DType, Op};
    // Tie cases at .5, saturation, non-zero offset, negative values and
    // different channel scales, all exactly representable binary values.
    for dtype in [DType::F32, DType::F64] {
        let a = if dtype == DType::F32 {
            floats_f32(&[-1000., -0.75, -0.25, 1.25, 3.75, 1000.])
        } else {
            floats_f64(&[-1000., -0.75, -0.25, 1.25, 3.75, 1000.])
        };
        let s = if dtype == DType::F32 {
            floats_f32(&[0.5, 1.5, 0.5])
        } else {
            floats_f64(&[0.5, 1.5, 0.5])
        };
        let g = graph(
            vec![
                input("x", &[2, 3], dtype, Some(a)),
                input("s", &[3], dtype, Some(s)),
                input("z", &[3], DType::U8, Some(t::Data::U8(vec![7, 128, 250]))),
            ],
            vec![
                node(
                    "q",
                    &["x", "s", "z"],
                    Op::QuantizeLinearU8 { axis: Some(1) },
                ),
                node(
                    "dq",
                    &["q", "s", "z"],
                    Op::DequantizeLinearU8 { axis: Some(1) },
                ),
            ],
            &["q", "dq"],
        );
        let p = opt(&g);
        assert_eq!(p.report().retained_effects, ["q", "dq"]);
        assert_eq!(p.graph().nodes.len(), 2);
        assert!(p.report().folds.is_empty());
        let source = t::execute_binary(&g, &Default::default(), &Default::default()).unwrap();
        let output = p
            .execute_binary(&Default::default(), &Default::default())
            .unwrap();
        assert_eq!(source, output);
        assert_eq!(output["q"].bytes, vec![0, 128, 250, 9, 130, 255]);
        let expected = [-3.5f64, 0., 0., 1., 3., 2.5];
        assert_eq!(
            output["dq"].bytes,
            if dtype == DType::F32 {
                bytes_f32(&expected.map(|x| x as f32))
            } else {
                bytes_f64(&expected)
            }
        );
        // A scale that is invalid is not hidden by pruning unused QDQ.
        let mut invalid = g.clone();
        invalid.outputs = vec!["x".into()];
        invalid.inputs[1].constant = Some(if dtype == DType::F32 {
            floats_f32(&[0.5, 0., 0.5])
        } else {
            floats_f64(&[0.5, 0., 0.5])
        });
        let bad = opt(&invalid);
        let e = t::execute_binary(&invalid, &Default::default(), &Default::default()).unwrap_err();
        assert_eq!(
            bad.execute_binary(&Default::default(), &Default::default())
                .unwrap_err(),
            e
        );
    }
}

#[test]
fn unsupported_nondeterministic_operation_and_malformed_dead_input_are_rejected() {
    let json = r#"{"version":1,"inputs":[{"id":"x","shape":[4],"dtype":"f32"}],"nodes":[{"id":"r","inputs":["x"],"op":{"kind":"random_uniform"}}],"outputs":["x"]}"#;
    assert!(serde_json::from_str::<t::Graph>(json).is_err());
    let malformed = graph(
        vec![input("x", &[4], t::DType::F32, None)],
        vec![node(
            "bad_dead",
            &["absent"],
            t::Op::FloatUnary {
                op: t::FloatUnary::Neg,
            },
        )],
        &["x"],
    );
    assert!(optimize_typed(&malformed, &Default::default(), &Default::default()).is_err());
}
