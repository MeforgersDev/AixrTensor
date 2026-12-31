use aixr_dynamic::{parse, run, specialize, Constraint, Dim, ReshapeDim};
use aixr_graph::{
    oracle::{compare_outputs, reference_outputs},
    schema::{FloatType, Scalar, TensorData, TensorSet},
    Limits,
};
fn g() -> aixr_dynamic::DynamicGraph {
    parse(
        include_bytes!("../fixtures/projection.dynamic.json"),
        &Limits::default(),
    )
    .unwrap()
}
fn t(shape: Vec<usize>, data: Vec<f64>) -> TensorData {
    TensorData {
        shape,
        dtype: FloatType::F32,
        data: data.into_iter().map(Scalar::Number).collect(),
    }
}
fn inputs(b: usize, k: usize, n: usize) -> TensorSet {
    [
        (
            "X".into(),
            t(
                vec![b, k],
                (0..b * k).map(|i| f64::from(i as i32 % 7 - 3)).collect(),
            ),
        ),
        (
            "W".into(),
            t(
                vec![k, n],
                (0..k * n).map(|i| f64::from(i as i32 % 5 - 2)).collect(),
            ),
        ),
        (
            "bias".into(),
            t(vec![n], (0..n).map(|i| f64::from(i as i32 - 1)).collect()),
        ),
    ]
    .into()
}
#[test]
fn many_shapes_actual_math() {
    let l = Limits::default();
    for b in 0..=4 {
        for k in 0..=5 {
            for n in 0..=4 {
                let ins = inputs(b, k, n);
                let s = specialize(&g(), &ins, &l).unwrap();
                assert_eq!(s.bindings["B"].value, b);
                assert_eq!(s.bindings["K"].value, k);
                let a = run(&g(), &ins, &l).unwrap();
                let mut expected = Vec::new();
                for i in 0..b {
                    for j in 0..n {
                        let sum = (0..k)
                            .map(|d| {
                                ins["X"].data[i * k + d].value() * ins["W"].data[d * n + j].value()
                            })
                            .sum::<f64>()
                            + ins["bias"].data[j].value();
                        expected.push(sum.max(0.));
                    }
                }
                assert_eq!(a.outputs["R"].shape, vec![b, n]);
                assert_eq!(a.outputs["flat"].shape, vec![b * n]);
                for id in ["R", "flat"] {
                    assert_eq!(
                        a.outputs[id]
                            .data
                            .iter()
                            .map(|d| d.value())
                            .collect::<Vec<_>>(),
                        expected
                    );
                }
                assert!(
                    compare_outputs(
                        &a.outputs,
                        &reference_outputs(&s.graph, &ins, &l).unwrap(),
                        None
                    )
                    .unwrap()
                    .passed
                );
            }
        }
    }
}
#[test]
fn reject_symbol_conflicts_and_unknowns() {
    let l = Limits::default();
    let mut ins = inputs(2, 3, 2);
    ins.insert("W".into(), t(vec![4, 2], vec![1.; 8]));
    assert!(specialize(&g(), &ins, &l).is_err());
    let mut model = g();
    model.constraints.push(Constraint::Equal {
        left: Dim::Symbol("missing".into()),
        right: Dim::Fixed(1),
    });
    assert!(specialize(&model, &inputs(2, 3, 2), &l).is_err());
    let mut model = g();
    model.constraints.push(Constraint::Equal {
        left: Dim::Symbol("B".into()),
        right: Dim::Fixed(4),
    });
    assert!(specialize(&model, &inputs(2, 3, 2), &l).is_err());
    let mut model = g();
    model.inputs[0].shape[0] = Dim::Fixed(3);
    assert!(specialize(&model, &inputs(2, 3, 2), &l).is_err());
}
#[test]
fn reject_ambiguous_reshape_and_overflow() {
    let l = Limits::default();
    let ins = inputs(2, 3, 2);
    for spec in [
        vec![ReshapeDim::Infer, ReshapeDim::Infer],
        vec![ReshapeDim::Fixed(0), ReshapeDim::Infer],
        vec![ReshapeDim::Fixed(3), ReshapeDim::Infer],
        vec![ReshapeDim::CopyAxis(3)],
        vec![ReshapeDim::Symbol("unbound".into())],
        vec![ReshapeDim::Fixed(usize::MAX), ReshapeDim::Fixed(usize::MAX)],
    ] {
        let mut model = g();
        model.nodes[3].reshape = Some(spec);
        assert!(specialize(&model, &ins, &l).is_err());
    }
    let mut model = g();
    model.nodes[3].reshape = Some(vec![ReshapeDim::CopyAxis(0), ReshapeDim::Infer]);
    assert_eq!(
        specialize(&model, &ins, &l).unwrap().validation.values["flat"].shape,
        vec![2, 2]
    );
    assert!(specialize(&model, &inputs(0, 3, 2), &l).is_err());
}
#[test]
fn reject_constraints_missing_and_limits() {
    let l = Limits::default();
    let mut model = g();
    model.constraints.push(Constraint::Broadcast {
        left: Dim::Fixed(0),
        right: Dim::Fixed(1),
        result: Dim::Fixed(1),
    });
    assert!(specialize(&model, &inputs(2, 3, 2), &l).is_err());
    let mut model = g();
    model.nodes.swap(0, 1);
    assert!(specialize(&model, &inputs(2, 3, 2), &l).is_err());
    let mut model = g();
    model.nodes[0].expect_shape = Some(vec![Dim::Fixed(3), Dim::Fixed(2)]);
    assert!(specialize(&model, &inputs(2, 3, 2), &l).is_err());
    let mut ins = inputs(2, 3, 2);
    ins.remove("bias");
    assert!(specialize(&g(), &ins, &l).is_err());
    let ins = inputs(2, 3, 2);
    assert!(specialize(
        &g(),
        &ins,
        &Limits {
            max_total_elements: 10,
            ..l.clone()
        }
    )
    .is_err());
    assert!(specialize(
        &g(),
        &ins,
        &Limits {
            max_scalar_work: 1,
            ..l.clone()
        }
    )
    .is_err());
    assert!(parse(
        include_bytes!("../fixtures/projection.dynamic.json"),
        &Limits {
            graph_file_bytes: 1,
            ..l
        }
    )
    .is_err());
}
#[test]
fn actual_cli() {
    let bin = env!("CARGO_BIN_EXE_aixr-dynamic");
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/projection.dynamic.json"
    );
    let inputs = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/projection.inputs.json"
    );
    for cmd in ["specialize", "run", "verify"] {
        let a = std::process::Command::new(bin)
            .args([cmd, model, inputs])
            .output()
            .unwrap();
        assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
        let j: serde_json::Value = serde_json::from_slice(&a.stdout).unwrap();
        match cmd {
            "specialize" => assert_eq!(j["bindings"]["B"]["value"], 2),
            "run" => assert_eq!(
                j["outputs"]["R"]["data"],
                serde_json::json!([1., 4., 0., 0.])
            ),
            _ => assert_eq!(j["passed"], true),
        }
    }
}

#[test]
fn broadcast_batch_matmul_reduce_concat_and_cast() {
    let model = br#"{
      "version":1,
      "inputs":[
        {"id":"A","shape":[{"symbol":"B"},{"fixed":2},{"symbol":"K"}],"dtype":"f32"},
        {"id":"W","shape":[{"fixed":1},{"symbol":"K"},{"fixed":2}],"dtype":"f32"}
      ],
      "nodes":[
        {"id":"P","op":"matmul","inputs":["A","W"]},
        {"id":"S","op":"sum","inputs":["P"],"attrs":{"axes":[2],"keepdim":true}},
        {"id":"C","op":"concat","inputs":["S","S"],"attrs":{"axis":2}},
        {"id":"D","op":"cast","inputs":["C"],"attrs":{"dtype":"f64"}},
        {"id":"O","op":"reshape","inputs":["D"],"reshape":[{"symbol":"B"},"infer"]}
      ],
      "outputs":["O"]
    }"#;
    let l = Limits::default();
    let g = parse(model, &l).unwrap();
    let ins: TensorSet = [
        (
            "A".into(),
            t(vec![2, 2, 3], (1..=12).map(f64::from).collect()),
        ),
        ("W".into(), t(vec![1, 3, 2], vec![1., 2., 3., 4., 5., 6.])),
    ]
    .into();
    let r = run(&g, &ins, &l).unwrap();
    assert_eq!(r.outputs["O"].shape, vec![2, 4]);
    assert_eq!(r.outputs["O"].dtype, FloatType::F64);
    assert_eq!(
        r.outputs["O"]
            .data
            .iter()
            .map(|s| s.value())
            .collect::<Vec<_>>(),
        vec![50., 50., 113., 113., 176., 176., 239., 239.]
    );
}
#[test]
fn fixed_zero_and_shape_product_overflow_are_distinct() {
    let l = Limits::default();
    let mut model = g();
    model.nodes[3].reshape = Some(vec![ReshapeDim::Fixed(0), ReshapeDim::Fixed(3)]);
    assert_eq!(
        specialize(&model, &inputs(0, 3, 2), &l)
            .unwrap()
            .validation
            .values["flat"]
            .shape,
        vec![0, 3]
    );
    let mut model = g();
    model.nodes[3].reshape = Some(vec![ReshapeDim::Fixed(usize::MAX), ReshapeDim::Fixed(2)]);
    let wide = Limits {
        max_dim: usize::MAX,
        max_elements: usize::MAX,
        ..l
    };
    assert!(specialize(&model, &inputs(2, 3, 2), &wide).is_err());
}
