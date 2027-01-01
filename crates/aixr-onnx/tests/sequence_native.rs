use aixr_onnx::{import_sequence, SequenceLimits, SequenceSet, SequenceTensor, SequenceValue};
use aixr_typed_graph::{DType, Data, Literal};
use std::sync::Arc;
type Enc = Vec<u8>;
fn var(mut n: u64) -> Enc {
    let mut v = vec![];
    while n >= 128 {
        v.push((n as u8) | 128);
        n >>= 7;
    }
    v.push(n as u8);
    v
}
fn int(f: u32, n: i64) -> Enc {
    [var(u64::from(f) << 3), var(n as u64)].concat()
}
fn bytes(f: u32, b: &[u8]) -> Enc {
    [
        var((u64::from(f) << 3) | 2),
        var(b.len() as u64),
        b.to_vec(),
    ]
    .concat()
}
fn msg(f: u32, v: Vec<Enc>) -> Enc {
    bytes(f, &v.concat())
}
fn s(f: u32, t: &str) -> Enc {
    bytes(f, t.as_bytes())
}
fn value(f: u32, id: &str, dt: i64, shape: Option<&[i64]>, seq: bool) -> Enc {
    let mut fields = vec![int(1, dt)];
    if let Some(shape) = shape {
        fields.push(msg(
            2,
            shape
                .iter()
                .map(|&x| msg(1, if x < 0 { vec![] } else { vec![int(1, x)] }))
                .collect(),
        ));
    }
    let t = msg(1, fields);
    let t = if seq {
        msg(4, vec![msg(1, vec![t])])
    } else {
        t
    };
    msg(f, vec![s(1, id), msg(2, vec![t])])
}
fn attr(id: &str, v: i64) -> Enc {
    msg(5, vec![s(1, id), int(20, 2), int(3, v)])
}
fn node(op: &str, ins: &[&str], out: &str, attrs: Vec<Enc>) -> Enc {
    let mut v: Vec<_> = ins.iter().map(|x| s(1, x)).collect();
    v.extend([s(2, out), s(4, op)]);
    v.extend(attrs);
    msg(1, v)
}
fn model(fields: Vec<Enc>) -> Enc {
    [int(1, 7), msg(8, vec![int(2, 13)]), msg(7, fields)].concat()
}
fn t(shape: &[usize], v: Vec<i64>) -> SequenceValue {
    Literal {
        shape: shape.to_vec(),
        data: Data::I64(v),
    }
    .into()
}
fn tensor(v: &SequenceValue) -> (&[usize], &[i64]) {
    let SequenceValue::Tensor(v) = v else {
        panic!()
    };
    let Data::I64(x) = &v.data else { panic!() };
    (&v.shape, x)
}
fn sequence(v: &SequenceValue) -> &SequenceTensor {
    let SequenceValue::Sequence(s) = v else {
        panic!()
    };
    s
}
#[test]
fn ragged_lifecycle_and_native_dynamic_tensor_region() {
    let graph = model(vec![
        value(11, "x", 7, Some(&[-1]), false),
        value(11, "y", 7, Some(&[-1]), false),
        value(11, "i", 7, Some(&[]), false),
        node("SequenceConstruct", &["x", "y"], "s", vec![]),
        node("SequenceInsert", &["s", "x", "i"], "inserted", vec![]),
        node("SequenceErase", &["inserted", ""], "erased", vec![]),
        node("SequenceAt", &["erased", "i"], "selected", vec![]),
        node("SequenceLength", &["erased"], "len", vec![]),
        node("Add", &["selected", "len"], "sum", vec![]),
        value(12, "s", 7, None, true),
        value(12, "erased", 7, None, true),
        value(12, "sum", 7, Some(&[-1]), false),
        value(12, "len", 7, Some(&[]), false),
    ]);
    let m = import_sequence(&graph, &SequenceLimits::default()).unwrap();
    let mut cases = 0usize;
    for a in 0..8 {
        for b in 0..8 {
            for i in [-2, -1, 0, 1] {
                let x = (0..a as i64).collect::<Vec<_>>();
                let y = (0..b as i64).map(|n| 100 + n).collect::<Vec<_>>();
                let ins = SequenceSet::from([
                    ("x".into(), t(&[a], x.clone())),
                    ("y".into(), t(&[b], y.clone())),
                    ("i".into(), t(&[], vec![i])),
                ]);
                let r = m.run(&ins).unwrap();
                let p = if i < 0 { (2 + i) as usize } else { i as usize };
                let mut reference = vec![x.clone(), y];
                reference.insert(p, x);
                reference.pop();
                assert_eq!(tensor(&r.outputs["len"]), (&[][..], &[2][..]));
                let expected = reference[p].iter().map(|n| n + 2).collect::<Vec<_>>();
                assert_eq!(tensor(&r.outputs["sum"]).1, expected);
                let seq = sequence(&r.outputs["erased"]);
                assert_eq!(seq.items().len(), 2);
                for (member, expected) in seq.items().iter().zip(reference) {
                    assert_eq!(tensor(&SequenceValue::Tensor(member.clone())).1, expected);
                }
                let SequenceValue::Tensor(x) = &ins["x"] else {
                    panic!()
                };
                assert!(Arc::ptr_eq(&sequence(&r.outputs["s"]).items()[0], x));
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 256);
}
#[test]
fn split_concat_exact_strided_native() {
    for axis in [0, 1, 2, -1] {
        let graph = model(vec![
            value(11, "x", 7, Some(&[-1, -1, -1]), false),
            value(11, "split", 7, Some(&[-1]), false),
            node(
                "SplitToSequence",
                &["x", "split"],
                "parts",
                vec![attr("axis", axis), attr("keepdims", 0)],
            ),
            node(
                "ConcatFromSequence",
                &["parts"],
                "result",
                vec![attr("axis", axis)],
            ),
            value(12, "parts", 7, None, true),
            value(12, "result", 7, Some(&[-1, -1, -1]), false),
        ]);
        let m = import_sequence(&graph, &SequenceLimits::default()).unwrap();
        let a = if axis < 0 { 2 } else { axis as usize };
        for n in 1..9usize {
            let mut sh = vec![2, 3, 4];
            sh[a] = n;
            let data = (0..sh.iter().product::<usize>() as i64)
                .map(|x| x * 3 - 17)
                .collect::<Vec<_>>();
            let split = vec![0, 1, (n - 1) as i64, 0];
            let r = m
                .run(&SequenceSet::from([
                    ("x".into(), t(&sh, data.clone())),
                    ("split".into(), t(&[4], split)),
                ]))
                .unwrap();
            assert_eq!(tensor(&r.outputs["result"]), (&sh[..], &data[..]));
            let parts = sequence(&r.outputs["parts"]);
            assert_eq!(parts.items().len(), 4);
            // Independent coordinate oracle across each ragged split.
            let mut offset = 0usize;
            for part in parts.items() {
                let width = part.shape[a];
                let mut expected = vec![];
                for i in 0..part.shape[0] {
                    for j in 0..part.shape[1] {
                        for k in 0..part.shape[2] {
                            let mut c = [i, j, k];
                            c[a] += offset;
                            expected.push(data[(c[0] * sh[1] + c[1]) * sh[2] + c[2]]);
                        }
                    }
                }
                let Data::I64(v) = &part.data else { panic!() };
                assert_eq!(v, &expected);
                offset += width;
            }
        }
    }
}
#[test]
fn sequence_empty_external_invalid_positions_and_budget() {
    let graph = model(vec![
        value(11, "s", 7, None, true),
        value(11, "i", 7, Some(&[]), false),
        node("SequenceAt", &["s", "i"], "o", vec![]),
        value(12, "o", 7, None, false),
    ]);
    let m = import_sequence(&graph, &SequenceLimits::default()).unwrap();
    let member = Arc::new(Literal {
        shape: vec![2],
        data: Data::I64(vec![7, 8]),
    });
    let seq = SequenceTensor::new(DType::I64, vec![member.clone()]).unwrap();
    for i in [i64::MIN, -2, 1, 2, i64::MAX] {
        assert!(m
            .run(&SequenceSet::from([
                ("s".into(), SequenceValue::Sequence(seq.clone())),
                ("i".into(), t(&[], vec![i]))
            ]))
            .is_err());
    }
    for i in [-1, 0] {
        let r = m
            .run(&SequenceSet::from([
                ("s".into(), SequenceValue::Sequence(seq.clone())),
                ("i".into(), t(&[], vec![i])),
            ]))
            .unwrap();
        let SequenceValue::Tensor(v) = &r.outputs["o"] else {
            panic!()
        };
        assert!(Arc::ptr_eq(v, &member));
    }
    let empty = model(vec![
        node("SequenceEmpty", &[], "e", vec![attr("dtype", 7)]),
        node("SequenceLength", &["e"], "l", vec![]),
        value(12, "e", 7, None, true),
        value(12, "l", 7, Some(&[]), false),
    ]);
    let r = import_sequence(&empty, &SequenceLimits::default())
        .unwrap()
        .run(&SequenceSet::new())
        .unwrap();
    assert!(sequence(&r.outputs["e"]).items().is_empty());
    assert_eq!(tensor(&r.outputs["l"]).1, &[0]);
    let limits = SequenceLimits {
        max_sequence_items: 1,
        max_total_items: 1,
        ..Default::default()
    };
    let m = import_sequence(&graph, &limits).unwrap();
    let seq = SequenceTensor::new(DType::I64, vec![member.clone(), member]).unwrap();
    assert!(m
        .run(&SequenceSet::from([
            ("s".into(), SequenceValue::Sequence(seq)),
            ("i".into(), t(&[], vec![0]))
        ]))
        .is_err());
}

#[test]
fn official_runtime_same_file_sequence_exchange() {
    let Ok(runner) = std::env::var("AIXR_SEQUENCE_ORT") else {
        return;
    };
    let graph = model(vec![
        value(11, "x", 7, Some(&[-1, -1]), false),
        value(11, "p", 7, Some(&[]), false),
        node(
            "SplitToSequence",
            &["x"],
            "s",
            vec![attr("axis", 1), attr("keepdims", 0)],
        ),
        node("SequenceAt", &["s", "p"], "v", vec![]),
        node("SequenceInsert", &["s", "v", "p"], "inserted", vec![]),
        node("SequenceErase", &["inserted", ""], "erased", vec![]),
        node("SequenceLength", &["erased"], "length", vec![]),
        node(
            "ConcatFromSequence",
            &["erased"],
            "stacked",
            vec![attr("axis", 1), attr("new_axis", 1)],
        ),
        value(12, "s", 7, None, true),
        value(12, "erased", 7, None, true),
        value(12, "length", 7, Some(&[]), false),
        value(12, "stacked", 7, Some(&[-1, -1]), false),
        value(12, "v", 7, Some(&[-1]), false),
    ]);
    let m = import_sequence(&graph, &SequenceLimits::default()).unwrap();
    let dir = std::env::temp_dir().join(format!("aixr-seq-ort-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let onnx = dir.join("sequence.onnx");
    let input = dir.join("input.bin");
    let output = dir.join("output.bin");
    std::fs::write(&onnx, graph).unwrap();
    let bin = |v: &Literal| {
        let Data::I64(data) = &v.data else { panic!() };
        aixr_typed_graph::BinaryLiteral {
            shape: v.shape.clone(),
            dtype: DType::I64,
            bytes: data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    };
    let mut cases = 0;
    let mut values = 0;
    for rows in [1usize, 2, 4] {
        for cols in [1usize, 3, 7] {
            for p in [-1i64, 0] {
                let ext = SequenceSet::from([
                    (
                        "x".into(),
                        t(
                            &[rows, cols],
                            (0..rows * cols).map(|x| x as i64 * 13 - 5).collect(),
                        ),
                    ),
                    ("p".into(), t(&[], vec![p])),
                ]);
                let inputs = ext
                    .iter()
                    .map(|(k, x)| {
                        let SequenceValue::Tensor(v) = x else {
                            panic!()
                        };
                        (k.clone(), bin(v))
                    })
                    .collect();
                std::fs::write(
                    &input,
                    aixr_typed_graph::encode_binary(&inputs, &aixr_typed_graph::Limits::default())
                        .unwrap(),
                )
                .unwrap();
                let r = m.run(&ext).unwrap();
                let mut expected = aixr_typed_graph::BinaryTensorSet::new();
                for (k, v) in r.outputs {
                    match v {
                        SequenceValue::Tensor(v) => {
                            expected.insert(k, bin(&v));
                        }
                        SequenceValue::Sequence(s) => {
                            expected.insert(
                                format!("{k}__length"),
                                bin(&Literal {
                                    shape: vec![],
                                    data: Data::I64(vec![s.items().len() as i64]),
                                }),
                            );
                            for (i, member) in s.items().iter().enumerate() {
                                expected.insert(format!("{k}__{i:04}"), bin(member));
                            }
                        }
                    }
                }
                let r = std::process::Command::new(&runner)
                    .arg(&onnx)
                    .arg(&input)
                    .arg(&output)
                    .output()
                    .unwrap();
                assert!(
                    r.status.success(),
                    "ORT: {}",
                    String::from_utf8_lossy(&r.stderr)
                );
                let actual = aixr_typed_graph::decode_binary(
                    &std::fs::read(&output).unwrap(),
                    &aixr_typed_graph::Limits::default(),
                )
                .unwrap();
                assert_eq!(actual.len(), expected.len());
                for (k, v) in expected {
                    let a = &actual[&k];
                    assert_eq!((&a.shape, a.dtype, &a.bytes), (&v.shape, v.dtype, &v.bytes));
                    values += v.bytes.len() / 8;
                }
                cases += 1;
            }
        }
    }
    // Invalid index: same model, same input shape.
    let ext = SequenceSet::from([
        ("x".into(), t(&[1, 1], vec![7])),
        ("p".into(), t(&[], vec![1])),
    ]);
    let inputs = ext
        .iter()
        .map(|(k, x)| {
            let SequenceValue::Tensor(v) = x else {
                panic!()
            };
            (k.clone(), bin(v))
        })
        .collect();
    std::fs::write(
        &input,
        aixr_typed_graph::encode_binary(&inputs, &aixr_typed_graph::Limits::default()).unwrap(),
    )
    .unwrap();
    assert!(m.run(&ext).is_err());
    assert!(!std::process::Command::new(&runner)
        .arg(&onnx)
        .arg(&input)
        .arg(&output)
        .output()
        .unwrap()
        .status
        .success());
    std::fs::remove_dir_all(dir).unwrap();
    println!("ORT actual {cases} same-file sequence runs, {values} exact I64 values, shared invalid index rejection");
}

#[test]
fn data_dependent_nms_composes_with_sequence_and_tensor_consumers() {
    use aixr_typed_graph::FloatScalar;
    let graph = model(vec![
        value(11, "boxes", 1, Some(&[1, 3, 4]), false),
        value(11, "scores", 1, Some(&[1, 1, 3]), false),
        value(11, "cap", 7, Some(&[]), false),
        node(
            "NonMaxSuppression",
            &["boxes", "scores", "cap"],
            "rows",
            vec![],
        ),
        node(
            "SplitToSequence",
            &["rows"],
            "row_seq",
            vec![attr("axis", 0), attr("keepdims", 0)],
        ),
        node("SequenceLength", &["row_seq"], "count", vec![]),
        node("Shape", &["rows"], "shape", vec![]),
        value(12, "rows", 7, Some(&[-1, 3]), false),
        value(12, "row_seq", 7, None, true),
        value(12, "count", 7, Some(&[]), false),
        value(12, "shape", 7, Some(&[2]), false),
    ]);
    let m = import_sequence(&graph, &SequenceLimits::default()).unwrap();
    let f = |shape: Vec<usize>, data: &[f64]| {
        SequenceValue::from(Literal {
            shape,
            data: Data::F32(data.iter().map(|&x| FloatScalar::from_value(x)).collect()),
        })
    };
    for cap in 0..=4 {
        let r = m
            .run(&SequenceSet::from([
                (
                    "boxes".into(),
                    f(
                        vec![1, 3, 4],
                        &[0., 0., 1., 1., 2., 2., 3., 3., 4., 4., 5., 5.],
                    ),
                ),
                ("scores".into(), f(vec![1, 1, 3], &[0.7, 0.9, 0.2])),
                ("cap".into(), t(&[], vec![cap])),
            ]))
            .unwrap();
        let n = cap.min(3) as usize;
        let expected = [0, 0, 1, 0, 0, 0, 0, 0, 2];
        assert_eq!(
            tensor(&r.outputs["rows"]),
            (&[n, 3][..], &expected[..n * 3])
        );
        assert_eq!(tensor(&r.outputs["count"]).1, &[n as i64]);
        assert_eq!(tensor(&r.outputs["shape"]).1, &[n as i64, 3]);
        assert_eq!(sequence(&r.outputs["row_seq"]).items().len(), n);
    }
}

#[test]
fn all_six_dtypes_split_stack_and_member_ownership() {
    use aixr_typed_graph::FloatScalar;
    let vals = [
        (
            1,
            Data::F32(vec![
                FloatScalar::from_value(-0.0),
                FloatScalar::from_value(f64::INFINITY),
                FloatScalar::from_value(4.25),
                FloatScalar::from_value(f64::NAN),
            ]),
        ),
        (
            11,
            Data::F64(vec![
                FloatScalar::from_value(-0.0),
                FloatScalar::from_value(f64::NEG_INFINITY),
                FloatScalar::from_value(9.125),
                FloatScalar::from_value(f64::NAN),
            ]),
        ),
        (6, Data::I32(vec![i32::MIN, -1, 0, i32::MAX])),
        (7, Data::I64(vec![i64::MIN, -1, 0, i64::MAX])),
        (2, Data::U8(vec![0, 1, 254, 255])),
        (9, Data::Bool(vec![true, false, true, true])),
    ];
    for (code, data) in vals {
        let g = model(vec![
            value(11, "x", code, Some(&[2, 2]), false),
            node(
                "SplitToSequence",
                &["x"],
                "s",
                vec![attr("axis", -1), attr("keepdims", 0)],
            ),
            node(
                "ConcatFromSequence",
                &["s"],
                "y",
                vec![attr("axis", -1), attr("new_axis", 1)],
            ),
            value(12, "s", code, None, true),
            value(12, "y", code, Some(&[2, 2]), false),
        ]);
        let m = import_sequence(&g, &SequenceLimits::default()).unwrap();
        let orig = serde_json::to_string(&data).unwrap();
        let dtype = data.dtype();
        let r = m
            .run(&SequenceSet::from([(
                "x".into(),
                Literal {
                    shape: vec![2, 2],
                    data,
                }
                .into(),
            )]))
            .unwrap();
        let SequenceValue::Tensor(y) = &r.outputs["y"] else {
            panic!()
        };
        assert_eq!(serde_json::to_string(&y.data).unwrap(), orig);
        assert_eq!(sequence(&r.outputs["s"]).dtype(), dtype);
        assert_eq!(sequence(&r.outputs["s"]).items().len(), 2);
    }
}
