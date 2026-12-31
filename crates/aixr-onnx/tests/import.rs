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
