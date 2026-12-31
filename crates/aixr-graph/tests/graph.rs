use aixr_graph::{
    execute,
    io::{parse_graph, parse_json_inputs},
    oracle::{compare_outputs, reference_outputs, verify, Tolerances},
    schema::{FloatType, Scalar, TensorData, TensorSet},
    validate, Graph, Limits,
};
use serde_json::{json, Value};

fn graph(value: Value) -> Graph {
    parse_graph(&serde_json::to_vec(&value).unwrap(), &Limits::default()).unwrap()
}
fn run(g: &Graph) -> TensorSet {
    execute(g, &TensorSet::new(), &Limits::default())
        .unwrap()
        .outputs
}
fn values(set: &TensorSet, id: &str) -> Vec<f64> {
    set[id].data.iter().map(|x| x.value()).collect()
}
fn golden() -> Graph {
    parse_graph(
        include_bytes!("../fixtures/matmul_bias_relu.axt.json"),
        &Limits::default(),
    )
    .unwrap()
}
fn simple(input: Value, nodes: Value, outputs: Value) -> Graph {
    graph(json!({"version":1,"inputs":input,"nodes":nodes,"outputs":outputs}))
}

#[test]
fn real_native_fixture() {
    let g = golden();
    let limits = Limits::default();
    let actual = execute(&g, &TensorSet::new(), &limits).unwrap();
    assert_eq!(actual.device, "cpu");
    assert!(!actual.fallback_used);
    assert_eq!(
        actual.trace.iter().map(|t| t.operation).collect::<Vec<_>>(),
        ["matmul", "add", "relu"]
    );
    assert_eq!(actual.outputs["result"].shape, [2, 2]);
    assert_eq!(values(&actual.outputs, "result"), [1., 4., 0., 0.]);
    let check = verify(&g, &TensorSet::new(), &limits, None).unwrap();
    assert!(check.passed);
    assert_eq!(check.checks["result"].checked, 4);
}
#[test]
fn out_of_order_nodes_and_parallel_edges() {
    let g = simple(
        json!([{"id":"x","shape":[2],"dtype":"f32","data":[1,3]}]),
        json!([
            {"id":"triple","op":"add","inputs":["double","x"]},
            {"id":"double","op":"add","inputs":["x","x"]},
        ]),
        json!(["triple", "double", "x"]),
    );
    let p = validate(&g, &Limits::default()).unwrap();
    assert_eq!(p.node_order, [1, 0]);
    let report = execute(&g, &TensorSet::new(), &Limits::default()).unwrap();
    assert_eq!(values(&report.outputs, "triple"), [3., 9.]);
    assert_eq!(values(&report.outputs, "double"), [2., 6.]);
    assert_eq!(values(&report.outputs, "x"), [1., 3.]);
}
#[test]
fn vector_dot_and_batched_matmul() {
    let v = simple(
        json!([{"id":"a","shape":[3],"dtype":"f64","data":[1,2,3]},{"id":"b","shape":[3],"dtype":"f32","data":[-2,4,1]}]),
        json!([{"id":"c","op":"matmul","inputs":["a","b"]}]),
        json!(["c"]),
    );
    let out = run(&v);
    assert_eq!(out["c"].shape, Vec::<usize>::new());
    assert_eq!(out["c"].dtype, FloatType::F64);
    assert_eq!(values(&out, "c"), [9.]);
    assert!(
        verify(&v, &TensorSet::new(), &Limits::default(), None)
            .unwrap()
            .passed
    );
    let b = simple(
        json!([{"id":"a","shape":[2,1,2],"dtype":"f32","data":[1,2,3,4]},{"id":"b","shape":[2,2],"dtype":"f32","data":[5,6,7,8]}]),
        json!([{"id":"c","op":"matmul","inputs":["a","b"]}]),
        json!(["c"]),
    );
    let out = run(&b);
    assert_eq!(out["c"].shape, [2, 1, 2]);
    assert_eq!(values(&out, "c"), [19., 22., 43., 50.]);
    assert!(
        verify(&b, &TensorSet::new(), &Limits::default(), None)
            .unwrap()
            .passed
    );
}
#[test]
fn views_need_explicit_contiguous_before_reshape() {
    let input = json!([{"id":"x","shape":[2,3],"dtype":"f64","data":[1,2,3,4,5,6]}]);
    let mut nodes = json!([
        {"id":"t","op":"transpose","inputs":["x"],"attrs":{"axes":[0,1]}},
        {"id":"s","op":"slice","inputs":["t"],"attrs":{"axis":0,"start":0,"end":3,"step":2}},
        {"id":"flat","op":"reshape","inputs":["s"],"attrs":{"shape":[4]}}
    ]);
    let invalid = simple(input.clone(), nodes.clone(), json!(["flat"]));
    assert!(validate(&invalid, &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("contiguous"));
    nodes.as_array_mut().unwrap()[2] = json!({"id":"dense","op":"contiguous","inputs":["s"]});
    nodes
        .as_array_mut()
        .unwrap()
        .push(json!({"id":"flat","op":"reshape","inputs":["dense"],"attrs":{"shape":[4]}}));
    let g = simple(input, nodes, json!(["flat", "t"]));
    let out = run(&g);
    assert_eq!(values(&out, "flat"), [1., 4., 3., 6.]);
    assert_eq!(values(&out, "t"), [1., 4., 2., 5., 3., 6.]);
    assert!(
        verify(&g, &TensorSet::new(), &Limits::default(), None)
            .unwrap()
            .passed
    );
}
#[test]
fn empty_shape_semantics_and_reductions() {
    let empty = simple(
        json!([{"id":"a","shape":[2,0],"dtype":"f32","data":[]},{"id":"b","shape":[1],"dtype":"f32","data":[1]}]),
        json!([
            {"id":"c","op":"add","inputs":["a","b"]},
            {"id":"sum","op":"sum","inputs":["c"],"attrs":{"axes":[1]}},
            {"id":"mean","op":"mean","inputs":["c"],"attrs":{"axes":[1]}},
            {"id":"sm","op":"softmax","inputs":["c"],"attrs":{"axis":1}}
        ]),
        json!(["sum", "mean", "sm"]),
    );
    let out = run(&empty);
    assert_eq!(values(&out, "sum"), [0., 0.]);
    assert!(values(&out, "mean").iter().all(|x| x.is_nan()));
    assert_eq!(out["sm"].shape, [2, 0]);
    assert!(out["sm"].data.is_empty());
    assert!(
        verify(&empty, &TensorSet::new(), &Limits::default(), None)
            .unwrap()
            .passed
    );
}
#[test]
fn stable_softmax_and_nonfinite_serialization() {
    let g = simple(
        json!([{"id":"a","shape":[3,3],"dtype":"f64","data":[1000,1001,1002,"+inf",-1,"+inf","-inf","-inf","-inf"]}]),
        json!([{"id":"b","op":"softmax","inputs":["a"],"attrs":{"axis":1}}]),
        json!(["b"]),
    );
    let out = run(&g);
    let d = values(&out, "b");
    assert!((d[..3].iter().sum::<f64>() - 1.).abs() < 1e-12);
    assert_eq!(&d[3..6], &[0.5, 0., 0.5]);
    assert!(d[6..].iter().all(|x| x.is_nan()));
    let encoded = serde_json::to_string(&out).unwrap();
    assert!(encoded.contains("\"nan\""));
    assert!(!encoded.contains("null"));
    assert!(
        verify(&g, &TensorSet::new(), &Limits::default(), None)
            .unwrap()
            .passed
    );
}
#[test]
fn external_input_contract() {
    let g = parse_graph(
        include_bytes!("../fixtures/external_inputs.axt.json"),
        &Limits::default(),
    )
    .unwrap();
    let mut data = parse_json_inputs(
        include_bytes!("../fixtures/external_inputs.json"),
        &Limits::default(),
    )
    .unwrap();
    assert_eq!(
        values(
            &execute(&g, &data, &Limits::default()).unwrap().outputs,
            "z"
        ),
        [11., 22., 13., 24.]
    );
    data.insert("extra".into(), data["y"].clone());
    assert!(execute(&g, &data, &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("undeclared"));
    data.remove("extra");
    data.remove("y");
    assert!(execute(&g, &data, &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("missing"));
}
#[test]
fn malformed_graphs_rejected_before_execution() {
    let base = json!({"version":1,"inputs":[{"id":"x","dtype":"f32","shape":[2],"data":[1,2]}],
        "nodes":[{"id":"y","op":"relu","inputs":["x"]}],"outputs":["y"]});
    let mut bad = base.clone();
    bad["nodes"][0]["id"] = json!("x");
    assert!(validate(&graph(bad), &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("duplicate"));
    let mut bad = base.clone();
    bad["nodes"][0]["inputs"] = json!(["z"]);
    assert!(validate(&graph(bad), &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("missing"));
    let mut bad = base.clone();
    bad["nodes"][0]["inputs"] = json!(["y"]);
    assert!(validate(&graph(bad), &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("cycle"));
    let mut bad = base.clone();
    bad["nodes"][0]["inputs"] = json!(["x", "x"]);
    assert!(validate(&graph(bad), &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("requires"));
    let mut bad = base.clone();
    bad["nodes"][0]["attrs"] = json!({"axis":0});
    assert!(validate(&graph(bad), &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("does not accept"));
    let mut bad = base.clone();
    bad["nodes"][0]["op"] = json!("unknown");
    assert!(parse_graph(&serde_json::to_vec(&bad).unwrap(), &Limits::default()).is_err());
    let mut bad = base.clone();
    bad["outputs"] = json!(["z"]);
    assert!(validate(&graph(bad), &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("unknown output"));
    let mut bad = base.clone();
    bad["inputs"][0]["shape"] = json!([3]);
    assert!(validate(&graph(bad), &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("expected"));
    let mut bad = base.clone();
    bad["unexpected"] = json!(true);
    assert!(parse_graph(&serde_json::to_vec(&bad).unwrap(), &Limits::default()).is_err());
    let mut bad = base;
    bad["version"] = json!(2);
    assert!(validate(&graph(bad), &Limits::default()).is_err());
}
#[test]
fn resource_limits_and_invalid_shape_contract() {
    let g = golden();
    let limits = Limits {
        graph_file_bytes: 10,
        ..Limits::default()
    };
    assert!(parse_graph(
        include_bytes!("../fixtures/matmul_bias_relu.axt.json"),
        &limits
    )
    .is_err());
    let limits = Limits {
        max_nodes: 2,
        ..Limits::default()
    };
    assert!(validate(&g, &limits).is_err());
    let limits = Limits {
        max_total_elements: 4,
        ..Limits::default()
    };
    assert!(validate(&g, &limits).is_err());
    let limits = Limits {
        max_scalar_work: 1,
        ..Limits::default()
    };
    assert!(validate(&g, &limits).is_err());
    let incompatible = simple(
        json!([{"id":"a","dtype":"f32","shape":[2],"data":[1,2]},{"id":"b","dtype":"f32","shape":[3],"data":[1,2,3]}]),
        json!([{"id":"c","op":"add","inputs":["a","b"]}]),
        json!(["c"]),
    );
    assert!(validate(&incompatible, &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("broadcast"));
    let invalid = simple(
        json!([{"id":"a","dtype":"f32","shape":[2],"data":[1,2]}]),
        json!([{"id":"c","op":"sum","inputs":["a"],"attrs":{"axes":[0,0]}}]),
        json!(["c"]),
    );
    assert!(validate(&invalid, &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("duplicate reduction"));
}
#[test]
fn verification_detects_precision_loss_and_deliberate_mismatch() {
    let g = simple(
        json!([{"id":"a","dtype":"f32","shape":[3],"data":[10000000000.0,1,-10000000000.0]}]),
        json!([{"id":"b","op":"sum","inputs":["a"],"attrs":{"axes":[0]}}]),
        json!(["b"]),
    );
    let candidate = run(&g);
    let reference = reference_outputs(&g, &TensorSet::new(), &Limits::default()).unwrap();
    assert_eq!(values(&candidate, "b"), [0.]);
    assert_eq!(values(&reference, "b"), [1.]);
    let result = compare_outputs(&candidate, &reference, None).unwrap();
    assert!(!result.passed);
    assert_eq!(result.checks["b"].mismatches, 1);
    let mut ideal = run(&golden());
    ideal.get_mut("result").unwrap().data[1] = Scalar::Number(3.9);
    let reference = reference_outputs(&golden(), &TensorSet::new(), &Limits::default()).unwrap();
    assert!(
        !compare_outputs(&ideal, &reference, Some(Tolerances { atol: 0., rtol: 0. }))
            .unwrap()
            .passed
    );
    assert!(Tolerances {
        atol: f64::NAN,
        rtol: 0.
    }
    .validate()
    .is_err());
}
#[test]
fn mismatched_shape_and_dtype_detected() {
    let a = TensorSet::from([(
        "out".into(),
        TensorData {
            shape: vec![1],
            dtype: FloatType::F32,
            data: vec![Scalar::Number(1.)],
        },
    )]);
    let mut b = a.clone();
    b.get_mut("out").unwrap().dtype = FloatType::F64;
    assert!(compare_outputs(&a, &b, None).is_err());
}
