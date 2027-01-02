use aixr_graph::{
    schema::{FloatType, Scalar, TensorData, TensorSet},
    Limits,
};
use aixr_onnx::import;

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
fn int(field: u32, n: i64) -> Enc {
    let mut v = var(u64::from(field) << 3);
    v.extend(var(n as u64));
    v
}
fn bytes(field: u32, b: &[u8]) -> Enc {
    let mut v = var((u64::from(field) << 3) | 2);
    v.extend(var(b.len() as u64));
    v.extend_from_slice(b);
    v
}
fn msg(field: u32, fs: Vec<Enc>) -> Enc {
    bytes(field, &fs.concat())
}
fn s(field: u32, t: &str) -> Enc {
    bytes(field, t.as_bytes())
}
fn val(field: u32, id: &str, ty: i64, shape: &[i64]) -> Enc {
    msg(
        field,
        vec![
            s(1, id),
            msg(
                2,
                vec![msg(
                    1,
                    vec![
                        int(1, ty),
                        msg(2, shape.iter().map(|&d| msg(1, vec![int(1, d)])).collect()),
                    ],
                )],
            ),
        ],
    )
}
fn tensor(name: &str, ty: i64, shape: &[i64], field: u32, data: Enc) -> Enc {
    msg(
        5,
        vec![
            s(8, name),
            int(2, ty),
            bytes(
                1,
                &shape
                    .iter()
                    .flat_map(|&v| var(v as u64))
                    .collect::<Vec<_>>(),
            ),
            bytes(field, &data),
        ],
    )
}
fn node(op: &str, ins: &[&str], out: &str, extra: Vec<Enc>) -> Enc {
    let mut fs: Vec<_> = ins.iter().map(|x| s(1, x)).collect();
    fs.extend([s(2, out), s(4, op)]);
    fs.extend(extra);
    msg(1, fs)
}
fn attr(name: &str, v: i64) -> Enc {
    msg(5, vec![s(1, name), int(20, 2), int(3, v)])
}
fn model(graph: Vec<Enc>) -> Enc {
    model_version(graph, 7, 13)
}
fn model_version(mut graph: Vec<Enc>, ir: i64, opset: i64) -> Enc {
    graph.push(s(2, "test"));
    [int(1, ir), msg(8, vec![int(2, opset)]), msg(7, graph)].concat()
}
fn f32s(v: &[f32]) -> Enc {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f64s(v: &[f64]) -> Enc {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn golden() -> Enc {
    model(vec![
        val(11, "A", 1, &[2, 3]),
        tensor("B", 1, &[3, 2], 9, f32s(&[2., -1., 0., 3., -2., 1.])),
        tensor("bias", 1, &[2], 4, f32s(&[5., -4.])),
        node("MatMul", &["A", "B"], "product", vec![]),
        node("Add", &["product", "bias"], "biased", vec![]),
        node("Relu", &["biased"], "result", vec![]),
        val(12, "result", 1, &[2, 2]),
    ])
}
fn inputs() -> TensorSet {
    [(
        "A".to_string(),
        TensorData {
            shape: vec![2, 3],
            dtype: FloatType::F32,
            data: [1., 2., 3., -1., 0., 2.]
                .into_iter()
                .map(Scalar::Number)
                .collect(),
        },
    )]
    .into()
}
fn values(report: &aixr_graph::RunReport, id: &str) -> Vec<f64> {
    report.outputs[id].data.iter().map(|v| v.value()).collect()
}
#[test]
fn imported_matmul_bias_relu_actual_execution_and_roundtrip() {
    let limits = Limits::default();
    let g = import(&golden(), &limits).unwrap();
    let a = aixr_graph::execute(&g, &inputs(), &limits).unwrap();
    assert_eq!(values(&a, "result"), vec![1., 4., 0., 0.]);
    assert!(!a.fallback_used);
    let native = serde_json::to_vec(&g).unwrap();
    let restored = aixr_graph::io::parse_graph(&native, &limits).unwrap();
    let b = aixr_graph::execute(&restored, &inputs(), &limits).unwrap();
    assert_eq!(values(&b, "result"), vec![1., 4., 0., 0.]);
}
#[test]
fn f64_softmax_axis_resolve_reshape_and_raw_shape() {
    let l = Limits::default();
    let g = import(
        &model(vec![
            tensor("A", 11, &[2, 2], 10, f64s(&[0., 1., 2., 3.])),
            tensor(
                "shape",
                7,
                &[2],
                9,
                [0i64, -1].iter().flat_map(|x| x.to_le_bytes()).collect(),
            ),
            node("Reshape", &["A", "shape"], "R", vec![]),
            node("Softmax", &["R"], "S", vec![attr("axis", -2)]),
            val(12, "S", 11, &[2, 2]),
        ]),
        &l,
    )
    .unwrap();
    assert_eq!(g.inputs.len(), 1);
    let r = aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap();
    let e = 2f64.exp();
    let expected = [1. / (1. + e), 1. / (1. + e), e / (1. + e), e / (1. + e)];
    for (a, b) in values(&r, "S").iter().zip(expected) {
        assert!((a - b).abs() < 1e-12);
    }
}
#[test]
fn numeric_unpacked_and_cast_transpose_concat() {
    let l = Limits::default();
    let mut fs = vec![s(8, "A"), int(2, 1), int(1, 1), int(1, 2)];
    for x in [1f32, 2.] {
        let mut f = var((4 << 3) | 5);
        f.extend(x.to_le_bytes());
        fs.push(f);
    }
    let g = import(
        &model(vec![
            msg(5, fs),
            node("Transpose", &["A"], "T", vec![]),
            node("Cast", &["T"], "D", vec![attr("to", 11)]),
            node("Concat", &["D", "D"], "C", vec![attr("axis", -1)]),
            val(12, "C", 11, &[2, 2]),
        ]),
        &l,
    )
    .unwrap();
    assert_eq!(
        values(
            &aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap(),
            "C"
        ),
        vec![1., 1., 2., 2.]
    );
}
#[test]
fn deterministic_broadcast_arithmetic() {
    let l = Limits::default();
    for i in -8..=8 {
        let a = [i as f64, 2., -3., 4.];
        let b = [2., -2.];
        let g = import(
            &model(vec![
                tensor("A", 11, &[2, 2], 9, f64s(&a)),
                tensor("B", 11, &[2], 9, f64s(&b)),
                node("Add", &["A", "B"], "S", vec![]),
                node("Sub", &["S", "B"], "T", vec![]),
                node("Mul", &["T", "B"], "U", vec![]),
                node("Div", &["U", "B"], "R", vec![]),
                val(12, "R", 11, &[2, 2]),
            ]),
            &l,
        )
        .unwrap();
        assert_eq!(
            values(
                &aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap(),
                "R"
            ),
            a
        );
    }
}
#[test]
fn strict_rejections() {
    let l = Limits::default();
    let unary = |op: &str, extra: Vec<Enc>| {
        model(vec![
            val(11, "A", 1, &[2]),
            node(op, &["A"], "R", extra),
            val(12, "R", 1, &[2]),
        ])
    };
    for bad in [
        unary("NonExistent", vec![]),
        unary("Relu", vec![attr("axis", 1)]),
        unary("Relu", vec![s(7, "custom")]),
        unary("Relu", vec![s(2, "other_output")]),
        unary("Softmax", vec![attr("axis", 2)]),
        unary("Softmax", vec![attr("axis", 0), attr("axis", 0)]),
        model_version(vec![], 7, 12),
        model_version(vec![], 11, 13),
        model(vec![
            val(11, "A", 1, &[2]),
            node("Relu", &["A"], "R", vec![]),
            val(12, "R", 1, &[3]),
        ]),
        model(vec![
            val(11, "A", 1, &[2]),
            node("Relu", &["R"], "X", vec![]),
            node("Relu", &["X"], "R", vec![]),
            val(12, "R", 1, &[2]),
        ]),
        model(vec![
            val(11, "A", 1, &[2]),
            node("Relu", &["A"], "A", vec![]),
            val(12, "A", 1, &[2]),
        ]),
        model(vec![
            val(11, "A", 1, &[2]),
            tensor("A", 1, &[2], 9, f32s(&[1., 2.])),
            val(12, "A", 1, &[2]),
        ]),
        model(vec![
            tensor("A", 1, &[2], 9, f32s(&[1.])),
            val(12, "A", 1, &[2]),
        ]),
        model(vec![
            tensor("A", 1, &[1], 10, f64s(&[1.])),
            val(12, "A", 1, &[1]),
        ]),
        model(vec![
            msg(5, vec![s(8, "A"), int(2, 1), int(1, 1), int(14, 1)]),
            val(12, "A", 1, &[1]),
        ]),
        model(vec![
            val(11, "A", 1, &[2]),
            val(11, "B", 11, &[2]),
            node("Add", &["A", "B"], "R", vec![]),
            val(12, "R", 11, &[2]),
        ]),
        model(vec![
            msg(
                11,
                vec![
                    s(1, "A"),
                    msg(
                        2,
                        vec![msg(
                            1,
                            vec![int(1, 1), msg(2, vec![msg(1, vec![s(2, "batch")])])],
                        )],
                    ),
                ],
            ),
            val(12, "A", 1, &[2]),
        ]),
        model(vec![
            val(11, "A", 1, &[i64::MAX]),
            val(12, "A", 1, &[i64::MAX]),
        ]),
        model(vec![
            val(11, "A", 1, &[2]),
            tensor(
                "shape",
                7,
                &[2],
                7,
                [var(-1i64 as u64), var(-1i64 as u64)].concat(),
            ),
            node("Reshape", &["A", "shape"], "R", vec![]),
            val(12, "R", 1, &[2]),
        ]),
    ] {
        assert!(import(&bad, &l).is_err(), "accepted bad model: {bad:?}");
    }
}
#[test]
fn bounded_malformed_wire_messages() {
    let l = Limits::default();
    let b = golden();
    for cut in 0..b.len() {
        assert!(
            import(&b[..cut], &l).is_err(),
            "accepted truncation at {cut}"
        );
    }
    for bad in [
        vec![0],
        vec![0xff; 11],
        vec![
            0x3a, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 2,
        ],
        vec![0x0b],
    ] {
        assert!(import(&bad, &l).is_err());
    }
    assert!(import(
        &b,
        &Limits {
            graph_file_bytes: b.len() - 1,
            ..l.clone()
        }
    )
    .is_err());
    assert!(import(
        &b,
        &Limits {
            max_nodes: 2,
            ..l.clone()
        }
    )
    .is_err());
    assert!(import(
        &b,
        &Limits {
            max_rank: 1,
            ..l.clone()
        }
    )
    .is_err());
    assert!(import(
        &b,
        &Limits {
            max_total_elements: 10,
            ..l.clone()
        }
    )
    .is_err());
    assert!(import(
        &b,
        &Limits {
            max_scalar_work: 1,
            ..l
        }
    )
    .is_err());
}
#[test]
fn deterministic_malformed_bytes_do_not_panic() {
    let l = Limits::default();
    let mut state = 0x4b3b_2c5du32;
    for size in 0..256 {
        let bytes: Vec<_> = (0..size)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        let _ = import(&bytes, &l);
    }
}
#[test]
fn cli_import_then_run() {
    use std::{fs, process::Command};
    let path = std::env::temp_dir().join(format!("aixr-onnx-test-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let source = path.join("golden.onnx");
    let native = path.join("golden.axt.json");
    let external = path.join("inputs.json");
    fs::write(&source, golden()).unwrap();
    fs::write(&external, serde_json::to_vec(&inputs()).unwrap()).unwrap();
    let bin = env!("CARGO_BIN_EXE_aixr-onnx");
    let result = Command::new(bin)
        .arg("import")
        .arg(&source)
        .arg(&native)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let second = Command::new(bin)
        .arg("import")
        .arg(&source)
        .arg(&native)
        .output()
        .unwrap();
    assert_eq!(second.status.code(), Some(2));
    let run = Command::new(bin)
        .arg("run")
        .arg(&source)
        .arg(&external)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(
        json["outputs"]["result"]["data"],
        serde_json::json!([1.0, 4.0, 0.0, 0.0])
    );
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn unary_operator_values_match_scalar_formulas() {
    let l = Limits::default();
    type UnaryCase = (&'static str, fn(f64) -> f64);
    let cases: [UnaryCase; 10] = [
        ("Relu", |x| x.max(0.0)),
        ("Sigmoid", |x| 1.0 / (1.0 + (-x).exp())),
        ("Tanh", f64::tanh),
        ("Neg", |x| -x),
        ("Abs", f64::abs),
        ("Exp", f64::exp),
        ("Log", f64::ln),
        ("Sqrt", f64::sqrt),
        ("Identity", |x| x),
        ("Cast", |x| x),
    ];
    for (op, f) in cases {
        let input = [0.25, 1.0, 2.0, 4.0];
        let attrs = if op == "Cast" {
            vec![attr("to", 11)]
        } else {
            vec![]
        };
        let g = import(
            &model(vec![
                tensor("A", 11, &[4], 9, f64s(&input)),
                node(op, &["A"], "R", attrs),
                val(12, "R", 11, &[4]),
            ]),
            &l,
        )
        .unwrap();
        let report = aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap();
        for (actual, x) in values(&report, "R").iter().zip(input) {
            assert!((actual - f(x)).abs() < 1e-12, "{op}: {actual}");
        }
    }
    let g = import(
        &model(vec![
            tensor("A", 11, &[2, 2], 9, f64s(&[1., 2., 3., 4.])),
            node("LogSoftmax", &["A"], "R", vec![]),
            val(12, "R", 11, &[2, 2]),
        ]),
        &l,
    )
    .unwrap();
    let expected = [-(1.0 + 1.0f64.exp()).ln(), -(1.0 + (-1.0f64).exp()).ln()];
    for (i, actual) in values(
        &aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap(),
        "R",
    )
    .into_iter()
    .enumerate()
    {
        assert!((actual - expected[i % 2]).abs() < 1e-12);
    }
}

#[test]
fn reshape_packed_shape_to_scalar_and_nonfinite_initializers() {
    let l = Limits::default();
    let g = import(
        &model(vec![
            tensor("A", 1, &[1], 9, f32s(&[f32::NEG_INFINITY])),
            tensor("shape", 7, &[0], 7, vec![]),
            node("Reshape", &["A", "shape"], "R", vec![]),
            val(12, "R", 1, &[]),
        ]),
        &l,
    )
    .unwrap();
    let r = aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap();
    assert_eq!(values(&r, "R"), vec![f64::NEG_INFINITY]);
    assert_eq!(r.outputs["R"].shape, Vec::<usize>::new());
    let json = serde_json::to_vec(&g).unwrap();
    assert!(String::from_utf8(json).unwrap().contains("-inf"));
}

fn attrs(name: &str, v: &[i64]) -> Enc {
    msg(
        5,
        vec![
            s(1, name),
            int(20, 7),
            bytes(
                8,
                &v.iter().flat_map(|&x| var(x as u64)).collect::<Vec<_>>(),
            ),
        ],
    )
}
fn i64s(v: &[i64]) -> Enc {
    v.iter().flat_map(|&x| x.to_le_bytes()).collect()
}
fn float_data(ty: i64, v: &[f64]) -> Enc {
    if ty == 1 {
        f32s(&v.iter().map(|&x| x as f32).collect::<Vec<_>>())
    } else {
        f64s(v)
    }
}
fn reductions_fixture(ty: i64) -> Enc {
    model(vec![
        val(11, "X", ty, &[2, 3]),
        tensor("axes", 7, &[1], 9, i64s(&[-1])),
        tensor("empty", 7, &[0], 7, vec![]),
        tensor("lo", ty, &[], 9, float_data(ty, &[-1.])),
        tensor("hi", ty, &[], 9, float_data(ty, &[4.])),
        tensor("threshold", ty, &[], 9, float_data(ty, &[2.])),
        node("ReduceSum", &["X", "axes"], "S", vec![attr("keepdims", 0)]),
        node("ReduceMean", &["X"], "M", vec![attrs("axes", &[0])]),
        node("ReduceMax", &["X"], "Xmax", vec![attr("keepdims", 0)]),
        node(
            "ReduceMin",
            &["X"],
            "Xmin",
            vec![attrs("axes", &[-2]), attr("keepdims", 0)],
        ),
        node("ReduceLogSumExp", &["X"], "L", vec![attrs("axes", &[1])]),
        node(
            "ReduceSum",
            &["X", "empty"],
            "N",
            vec![attr("noop_with_empty_axes", 1), attr("keepdims", 0)],
        ),
        node("Clip", &["X", "lo", "hi"], "C", vec![]),
        node("Clip", &["X", "", "hi"], "Upper", vec![]),
        node("Max", &["X", "threshold"], "Hi", vec![]),
        node("Min", &["X", "threshold"], "Lo", vec![]),
        val(12, "S", ty, &[2]),
        val(12, "M", ty, &[1, 3]),
        val(12, "Xmax", ty, &[]),
        val(12, "Xmin", ty, &[3]),
        val(12, "L", ty, &[2, 1]),
        val(12, "N", ty, &[2, 3]),
        val(12, "C", ty, &[2, 3]),
        val(12, "Upper", ty, &[2, 3]),
        val(12, "Hi", ty, &[2, 3]),
        val(12, "Lo", ty, &[2, 3]),
    ])
}
const X: [f64; 6] = [1., -2., 3., 4., -5., 6.];
fn reduction_input(ty: i64) -> TensorSet {
    [(
        "X".into(),
        TensorData {
            shape: vec![2, 3],
            dtype: if ty == 1 {
                FloatType::F32
            } else {
                FloatType::F64
            },
            data: X.into_iter().map(Scalar::Number).collect(),
        },
    )]
    .into()
}
fn expected_reductions() -> Vec<(&'static str, Vec<usize>, Vec<f64>)> {
    let lse = |r: &[f64]| {
        let m = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        m + r.iter().map(|&x| (x - m).exp()).sum::<f64>().ln()
    };
    vec![
        ("S", vec![2], vec![2., 5.]),
        ("M", vec![1, 3], vec![2.5, -3.5, 4.5]),
        ("Xmax", vec![], vec![6.]),
        ("Xmin", vec![3], vec![1., -5., 3.]),
        ("L", vec![2, 1], vec![lse(&X[..3]), lse(&X[3..])]),
        ("N", vec![2, 3], X.to_vec()),
        ("C", vec![2, 3], X.map(|x| x.clamp(-1., 4.)).to_vec()),
        ("Upper", vec![2, 3], X.map(|x| x.min(4.)).to_vec()),
        ("Hi", vec![2, 3], X.map(|x| x.max(2.)).to_vec()),
        ("Lo", vec![2, 3], X.map(|x| x.min(2.)).to_vec()),
    ]
}
#[test]
fn opset13_reduction_and_clip_binary_extrema_native_math() {
    let l = Limits::default();
    for ty in [1, 11] {
        let g = import(&reductions_fixture(ty), &l).unwrap();
        let r = aixr_graph::execute(&g, &reduction_input(ty), &l).unwrap();
        assert!(!r.fallback_used);
        assert_eq!(g.nodes.len(), 10);
        // Two INT64 axes constants are compile-time data; no disguised float conversion.
        assert_eq!(g.inputs.len(), 4);
        for (id, shape, expected) in expected_reductions() {
            let out = &r.outputs[id];
            assert_eq!(out.shape, shape);
            assert_eq!(
                out.dtype,
                if ty == 1 {
                    FloatType::F32
                } else {
                    FloatType::F64
                }
            );
            let tol = if id == "L" {
                if ty == 1 {
                    1e-6
                } else {
                    1e-12
                }
            } else {
                0.
            };
            for (&got, &expected) in values(&r, id).iter().zip(&expected) {
                assert!((got - expected).abs() <= tol, "{id} {got} != {expected}");
            }
        }
    }
}
#[test]
fn reduce_sum_opset13_axes_default_optional_placeholder_and_noop() {
    let l = Limits::default();
    for (inputs, extra, shape, expected) in [
        (vec!["A"], vec![], vec![1, 1], vec![21.]),
        (vec!["A", ""], vec![attr("keepdims", 0)], vec![], vec![21.]),
        (
            vec!["A", ""],
            vec![attr("noop_with_empty_axes", 1), attr("keepdims", 0)],
            vec![2, 3],
            vec![1., 2., 3., 4., 5., 6.],
        ),
        (vec!["A", "empty"], vec![], vec![1, 1], vec![21.]),
        (
            vec!["A", "empty"],
            vec![attr("noop_with_empty_axes", 1)],
            vec![2, 3],
            vec![1., 2., 3., 4., 5., 6.],
        ),
        (
            vec!["A", "axes"],
            vec![attr("noop_with_empty_axes", 1)],
            vec![1, 3],
            vec![5., 7., 9.],
        ),
    ] {
        let mut m = vec![tensor("A", 11, &[2, 3], 9, f64s(&[1., 2., 3., 4., 5., 6.]))];
        if inputs.contains(&"axes") {
            m.push(tensor("axes", 7, &[1], 7, var((-2i64) as u64)));
        }
        if inputs.contains(&"empty") {
            m.push(tensor("empty", 7, &[0], 9, vec![]));
        }
        m.extend([
            node("ReduceSum", &inputs, "R", extra),
            val(12, "R", 11, &shape),
        ]);
        let r =
            aixr_graph::execute(&import(&model(m), &l).unwrap(), &TensorSet::new(), &l).unwrap();
        assert_eq!(values(&r, "R"), expected);
    }
}
#[test]
fn native_reductions_scalar_multi_axis_and_empty_lanes() {
    let l = Limits::default();
    for op in [
        "ReduceSum",
        "ReduceMean",
        "ReduceMax",
        "ReduceMin",
        "ReduceLogSumExp",
    ] {
        let g = import(
            &model(vec![
                tensor("A", 11, &[], 9, f64s(&[3.])),
                node(op, &["A"], "R", vec![]),
                val(12, "R", 11, &[]),
            ]),
            &l,
        )
        .unwrap();
        assert_eq!(
            values(
                &aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap(),
                "R"
            ),
            [3.]
        );
    }
    // Actual all-axis empty attr semantics of v13 attribute-based reducers.
    let g = import(
        &model(vec![
            tensor(
                "A",
                11,
                &[2, 2, 2],
                9,
                f64s(&[1., 2., 3., 4., 5., 6., 7., 8.]),
            ),
            node(
                "ReduceMean",
                &["A"],
                "R",
                vec![attrs("axes", &[]), attr("keepdims", 0)],
            ),
            val(12, "R", 11, &[]),
        ]),
        &l,
    )
    .unwrap();
    assert_eq!(
        values(
            &aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap(),
            "R"
        ),
        [4.5]
    );
    let g = import(
        &model(vec![
            tensor(
                "A",
                11,
                &[2, 2, 2],
                9,
                f64s(&[1., 2., 3., 4., 5., 6., 7., 8.]),
            ),
            node(
                "ReduceMax",
                &["A"],
                "R",
                vec![attrs("axes", &[-1, 0]), attr("keepdims", 0)],
            ),
            val(12, "R", 11, &[2]),
        ]),
        &l,
    )
    .unwrap();
    assert_eq!(
        values(
            &aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap(),
            "R"
        ),
        [6., 8.]
    );
    // Empty reduction lane native sum and logsumexp have spec identities.
    let g = import(
        &model(vec![
            tensor("A", 11, &[2, 0], 9, vec![]),
            tensor("axes", 7, &[1], 9, i64s(&[1])),
            node("ReduceSum", &["A", "axes"], "S", vec![attr("keepdims", 0)]),
            node(
                "ReduceLogSumExp",
                &["A"],
                "L",
                vec![attrs("axes", &[1]), attr("keepdims", 0)],
            ),
            val(12, "S", 11, &[2]),
            val(12, "L", 11, &[2]),
        ]),
        &l,
    )
    .unwrap();
    let r = aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap();
    assert_eq!(values(&r, "S"), [0.; 2]);
    assert_eq!(values(&r, "L"), [f64::NEG_INFINITY; 2]);
    for op in ["ReduceMean", "ReduceMax", "ReduceMin"] {
        let nonempty = import(
            &model(vec![
                tensor("A", 11, &[2, 0], 9, vec![]),
                node(
                    op,
                    &["A"],
                    "R",
                    vec![attrs("axes", &[1]), attr("keepdims", 0)],
                ),
                val(12, "R", 11, &[2]),
            ]),
            &l,
        );
        if op == "ReduceMean" {
            assert!(nonempty.is_err());
        } else {
            let g = nonempty.unwrap();
            let result = aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap();
            let expected = if op == "ReduceMax" {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            assert_eq!(values(&result, "R"), [expected; 2]);
            assert_eq!(g.nodes[0].op, aixr_graph::schema::Operation::BroadcastTo);
        }
        // Unreduced empty dimension gives no output elements; defined vacuity.
        let g = import(
            &model(vec![
                tensor("A", 11, &[2, 0], 9, vec![]),
                node(
                    op,
                    &["A"],
                    "R",
                    vec![attrs("axes", &[0]), attr("keepdims", 0)],
                ),
                val(12, "R", 11, &[0]),
            ]),
            &l,
        )
        .unwrap();
        assert!(values(
            &aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap(),
            "R"
        )
        .is_empty());
    }
    // Stable logs across values for which exp itself overflows.
    let g = import(
        &model(vec![
            tensor("A", 11, &[2], 9, f64s(&[1000., 1001.])),
            node("ReduceLogSumExp", &["A"], "R", vec![attr("keepdims", 0)]),
            val(12, "R", 11, &[]),
        ]),
        &l,
    )
    .unwrap();
    let actual = values(
        &aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap(),
        "R",
    )[0];
    assert!((actual - (1001. + (-1f64).exp().ln_1p())).abs() < 1e-12);
}
#[test]
fn clip_defaults_are_dtype_finite_extrema_and_explicit_bounds() {
    let l = Limits::default();
    for ty in [1, 11] {
        let max = if ty == 1 {
            f64::from(f32::MAX)
        } else {
            f64::MAX
        };
        let g = import(
            &model(vec![
                tensor(
                    "A",
                    ty,
                    &[3],
                    9,
                    float_data(ty, &[f64::NEG_INFINITY, 3., f64::INFINITY]),
                ),
                node("Clip", &["A"], "R", vec![]),
                val(12, "R", ty, &[3]),
            ]),
            &l,
        )
        .unwrap();
        assert_eq!(
            values(
                &aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap(),
                "R"
            ),
            [-max, 3., max]
        );
    }
}
#[test]
fn malformed_reduction_and_clip_contracts_are_rejected() {
    let l = Limits::default();
    let fail = |op: &str, ins: &[&str], extra: Vec<Enc>, mut initializers: Vec<Enc>| {
        initializers.insert(0, val(11, "A", 11, &[2, 3]));
        initializers.extend([node(op, ins, "R", extra), val(12, "R", 11, &[2, 3])]);
        assert!(import(&model(initializers), &l).is_err(), "{op} {ins:?}");
    };
    fail("ReduceSum", &["A"], vec![attrs("axes", &[1])], vec![]);
    fail(
        "ReduceSum",
        &["A"],
        vec![attr("noop_with_empty_axes", 2)],
        vec![],
    );
    fail(
        "ReduceMean",
        &["A"],
        vec![attr("noop_with_empty_axes", 1)],
        vec![],
    );
    fail("ReduceMean", &["A"], vec![attr("keepdims", -1)], vec![]);
    fail("ReduceMax", &["A"], vec![attr("axes", 1)], vec![]);
    fail("ReduceMin", &["A"], vec![attrs("axes", &[1, -1])], vec![]);
    fail("ReduceLogSumExp", &["A"], vec![attrs("axes", &[2])], vec![]);
    fail(
        "ReduceSum",
        &["A", "axes"],
        vec![],
        vec![tensor("axes", 7, &[2], 9, i64s(&[1, -1]))],
    );
    fail(
        "ReduceSum",
        &["A", "axes"],
        vec![],
        vec![tensor("axes", 11, &[1], 9, f64s(&[1.]))],
    );
    fail("ReduceSum", &["", "A"], vec![], vec![]);
    fail("ReduceSum", &["A", "", ""], vec![], vec![]);
    fail("ReduceMean", &["A", ""], vec![], vec![]);
    fail("Clip", &["A", "A"], vec![], vec![]);
    fail(
        "Clip",
        &["A", "lo"],
        vec![],
        vec![tensor("lo", 11, &[1], 9, f64s(&[-1.]))],
    );
    fail(
        "Clip",
        &["A", "lo"],
        vec![],
        vec![tensor("lo", 1, &[], 9, f32s(&[-1.]))],
    );
    fail(
        "Clip",
        &["A", "lo"],
        vec![],
        vec![tensor("lo", 11, &[], 9, f64s(&[f64::NAN]))],
    );
    fail("Clip", &["A"], vec![attr("min", 0)], vec![]);
}
#[test]
fn reduction_cli_and_optional_actual_ort_reference() {
    use std::{fs, process::Command};
    let path = std::env::temp_dir().join(format!("aixr-onnx-reduction-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let bin = env!("CARGO_BIN_EXE_aixr-onnx");
    for ty in [1, 11] {
        let source = path.join(format!("reduction-{ty}.onnx"));
        let native = path.join(format!("reduction-{ty}.json"));
        let input = path.join(format!("input-{ty}.json"));
        fs::write(&source, reductions_fixture(ty)).unwrap();
        fs::write(&input, serde_json::to_vec(&reduction_input(ty)).unwrap()).unwrap();
        let r = Command::new(bin)
            .arg("import")
            .arg(&source)
            .arg(&native)
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let r = Command::new(bin)
            .arg("run")
            .arg(&source)
            .arg(&input)
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let json: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        assert_eq!(json["outputs"]["S"]["data"], serde_json::json!([2., 5.]));
        assert_eq!(
            json["outputs"]["C"]["data"],
            serde_json::json!([1., -1., 3., 4., -1., 4.])
        );
        if let Some(refcli) = std::env::var_os("AIXR_ONNX_ORT_REDUCTION") {
            let r = Command::new(&refcli)
                .arg(&source)
                .arg(ty.to_string())
                .output()
                .unwrap();
            assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
            let output = String::from_utf8(r.stdout).unwrap();
            assert!(output.contains("PARITY PASS"));
            println!("{output}");
        }
    }
    fs::remove_dir_all(path).unwrap();
}

fn expanded_fixture(ty: i64) -> Enc {
    model(vec![
        val(11, "X", ty, &[2, 3]),
        val(11, "lo", ty, &[]),
        val(11, "hi", ty, &[]),
        tensor(
            "_onnx_lowered_0",
            ty,
            &[1, 3],
            9,
            float_data(ty, &[2., -3., 4.]),
        ),
        tensor("row", ty, &[2, 1], 9, float_data(ty, &[-1., 5.])),
        tensor("end", ty, &[], 9, float_data(ty, &[0.])),
        node(
            "Max",
            &["X", "_onnx_lowered_0", "row", "end"],
            "Maximum",
            vec![],
        ),
        node(
            "Min",
            &["X", "row", "_onnx_lowered_0", "end"],
            "Minimum",
            vec![],
        ),
        node("Max", &["X"], "UnaryMaximum", vec![]),
        node("Min", &["X"], "UnaryMinimum", vec![]),
        node("Clip", &["X", "lo", "hi"], "DynamicClip", vec![]),
        node("Clip", &["X", "lo"], "DynamicLower", vec![]),
        node("Clip", &["X", "", "hi"], "DynamicUpper", vec![]),
        val(12, "Maximum", ty, &[2, 3]),
        val(12, "Minimum", ty, &[2, 3]),
        val(12, "UnaryMaximum", ty, &[2, 3]),
        val(12, "UnaryMinimum", ty, &[2, 3]),
        val(12, "DynamicClip", ty, &[2, 3]),
        val(12, "DynamicLower", ty, &[2, 3]),
        val(12, "DynamicUpper", ty, &[2, 3]),
    ])
}
fn expanded_inputs(ty: i64, lo: f64, hi: f64) -> TensorSet {
    let mut t = reduction_input(ty);
    for (name, val) in [("lo", lo), ("hi", hi)] {
        t.insert(
            name.into(),
            TensorData {
                shape: vec![],
                dtype: t["X"].dtype,
                data: vec![Scalar::Number(val)],
            },
        );
    }
    t
}
fn expanded_expected(lo: f64, hi: f64) -> Vec<(&'static str, Vec<f64>)> {
    let col = [2., -3., 4.];
    let row = [-1., 5.];
    vec![
        (
            "Maximum",
            (0..6)
                .map(|i| X[i].max(col[i % 3]).max(row[i / 3]).max(0.))
                .collect(),
        ),
        (
            "Minimum",
            (0..6)
                .map(|i| X[i].min(row[i / 3]).min(col[i % 3]).min(0.))
                .collect(),
        ),
        ("UnaryMaximum", X.to_vec()),
        ("UnaryMinimum", X.to_vec()),
        ("DynamicClip", X.map(|x| x.max(lo).min(hi)).to_vec()),
        ("DynamicLower", X.map(|x| x.max(lo)).to_vec()),
        ("DynamicUpper", X.map(|x| x.min(hi)).to_vec()),
    ]
}
#[test]
fn static_reversed_clip_matches_onnx_definition() {
    let l = Limits::default();
    let proto = model(vec![
        tensor("A", 11, &[3], 9, f64s(&[-10., 1., 10.])),
        tensor("lo", 11, &[], 9, f64s(&[2.])),
        tensor("hi", 11, &[], 9, f64s(&[1.])),
        node("Clip", &["A", "lo", "hi"], "R", vec![]),
        val(12, "R", 11, &[3]),
    ]);
    let g = import(&proto, &l).unwrap();
    let r = aixr_graph::execute(&g, &TensorSet::new(), &l).unwrap();
    assert_eq!(values(&r, "R"), vec![1.; 3]);
}
#[test]
fn expanded_variadic_and_runtime_clip_actual_native_and_ort() {
    use std::{fs, process::Command};
    let path = std::env::temp_dir().join(format!("aixr-onnx-expanded-{}", std::process::id()));
    fs::create_dir(&path).unwrap();
    let l = Limits::default();
    for ty in [1, 11] {
        let model = expanded_fixture(ty);
        let g = import(&model, &l).unwrap();
        assert_eq!(g.nodes.len(), 14);
        assert_eq!(g.inputs.len(), 8);
        // Synthetic ids never replace caller's source ID.
        assert!(g.inputs.iter().any(|i| i.id == "_onnx_lowered_0"));
        let src = path.join(format!("expanded-{ty}.onnx"));
        fs::write(&src, &model).unwrap();
        for (case, (lo, hi)) in [(-1., 4.), (5., -1.), (-2., -2.)].into_iter().enumerate() {
            let input = expanded_inputs(ty, lo, hi);
            let native = aixr_graph::execute(&g, &input, &l).unwrap();
            assert!(!native.fallback_used);
            for (name, expected) in expanded_expected(lo, hi) {
                assert_eq!(native.outputs[name].shape, [2, 3]);
                assert_eq!(values(&native, name), expected, "{ty} {name}");
            }
            let file = path.join(format!("expanded-{ty}-{case}.json"));
            fs::write(&file, serde_json::to_vec(&input).unwrap()).unwrap();
            let actual = Command::new(env!("CARGO_BIN_EXE_aixr-onnx"))
                .arg("run")
                .arg(&src)
                .arg(&file)
                .output()
                .unwrap();
            assert!(
                actual.status.success(),
                "{}",
                String::from_utf8_lossy(&actual.stderr)
            );
            let cli: serde_json::Value = serde_json::from_slice(&actual.stdout).unwrap();
            for (name, expected) in expanded_expected(lo, hi) {
                assert_eq!(cli["outputs"][name]["data"], serde_json::json!(expected));
            }
        }
        if let Some(refcli) = std::env::var_os("AIXR_ONNX_ORT_EXPANDED") {
            let run = Command::new(refcli)
                .arg(&src)
                .arg(ty.to_string())
                .output()
                .unwrap();
            assert!(
                run.status.success(),
                "{}",
                String::from_utf8_lossy(&run.stderr)
            );
            let log = String::from_utf8(run.stdout).unwrap();
            assert!(log.contains("PARITY PASS"));
            println!("{log}");
        }
        assert!(import(
            &model,
            &Limits {
                max_nodes: 13,
                ..l.clone()
            }
        )
        .is_err());
        assert!(import(
            &model,
            &Limits {
                max_inputs: 7,
                ..l.clone()
            }
        )
        .is_err());
    }
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn static_composite_norms_and_logsum() {
    let l = Limits::default();
    for (op, expected) in [
        ("ReduceL1", vec![7., 5.]),
        ("ReduceL2", vec![5., 3.]),
        ("ReduceSumSquare", vec![25., 9.]),
        ("ReduceLogSum", vec![1_f64.ln(), 3_f64.ln()]),
    ] {
        let data = if op == "ReduceLogSum" {
            vec![-3., 4., 0., 1., 1., 1.]
        } else {
            vec![-3., 4., 0., -1., 2., -2.]
        };
        let m = model(vec![
            tensor("X", 11, &[2, 3], 9, f64s(&data)),
            node(
                op,
                &["X"],
                "Y",
                vec![attrs("axes", &[-1]), attr("keepdims", 0)],
            ),
            val(12, "Y", 11, &[2]),
        ]);
        let graph = import(&m, &l).unwrap();
        let got = aixr_graph::execute(&graph, &TensorSet::new(), &l).unwrap();
        for (a, b) in values(&got, "Y").iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12, "{op}: {a} vs {b}");
        }
    }
    for op in ["ArgMax", "ArgMin"] {
        // Legacy graph's schema cannot represent I64 output; never fake it
        // by returning rounded floating-point indices.
        let m = model(vec![
            tensor("X", 11, &[2], 9, f64s(&[1., 2.])),
            node(op, &["X"], "Y", vec![]),
            val(12, "Y", 7, &[1]),
        ]);
        assert!(import(&m, &l).is_err());
    }
}
