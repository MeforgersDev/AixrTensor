use aixr_typed_graph::*;
fn graph(s: &str) -> Graph {
    serde_json::from_str(s).unwrap()
}
fn run(g: &Graph) -> ExecutionReport {
    execute(g, &TensorSet::new(), &Limits::default()).unwrap()
}
fn i64s(x: &Literal) -> &[i64] {
    if let Data::I64(v) = &x.data {
        v
    } else {
        panic!("not i64")
    }
}
fn u8s(x: &Literal) -> &[u8] {
    if let Data::U8(v) = &x.data {
        v
    } else {
        panic!("not u8")
    }
}
fn bools(x: &Literal) -> &[bool] {
    if let Data::Bool(v) = &x.data {
        v
    } else {
        panic!("not bool")
    }
}
fn floats(x: &Literal) -> Vec<f64> {
    match &x.data {
        Data::F32(v) | Data::F64(v) => v.iter().map(|x| x.value()).collect(),
        _ => panic!("not float"),
    }
}
#[test]
fn typed_fixture_and_order() {
    let g = graph(include_str!("../fixtures/typed.json"));
    let p = validate(&g, &Limits::default()).unwrap();
    assert_ne!(p.order()[0], 0);
    let r = execute_validated(&p, &TensorSet::new()).unwrap();
    assert_eq!(i64s(&r.outputs["mul"]), [2, 6, 12, 8, 15, 24]);
    assert_eq!(
        bools(&r.outputs["mask"]),
        [false, false, true, false, true, true]
    );
    assert_eq!(bools(&r.outputs["any"]), [true, true]);
    assert_eq!(floats(&r.outputs["out"]), [80., 100., 173., 220.]);
    assert!(!r.fallback_used);
    assert_eq!(r.executed_nodes, 5);
}
#[test]
fn integer_overflow_policy_and_exact_large_json() {
    let g = graph(
        r#"{"version":1,"inputs":[{"id":"a","shape":[],"dtype":"i64","constant":{"dtype":"i64","values":[9223372036854775807]}},{"id":"b","shape":[],"dtype":"i64","constant":{"dtype":"i64","values":[1]}}],"nodes":[{"id":"w","inputs":["a","b"],"op":{"kind":"integer_binary","op":"add","overflow":"wrapping"}},{"id":"s","inputs":["a","b"],"op":{"kind":"integer_binary","op":"add","overflow":"saturating"}},{"id":"u","inputs":["a"],"op":{"kind":"cast","to":"u8","mode":"wrapping"}}],"outputs":["a","w","s","u"]}"#,
    );
    let r = run(&g);
    assert_eq!(i64s(&r.outputs["a"]), [i64::MAX]);
    assert_eq!(i64s(&r.outputs["w"]), [i64::MIN]);
    assert_eq!(i64s(&r.outputs["s"]), [i64::MAX]);
    assert_eq!(u8s(&r.outputs["u"]), [255]);
    let json = serde_json::to_string(&r).unwrap();
    assert!(json.contains("9223372036854775807"));
    let mut g = g;
    g.nodes[0].op = Op::IntegerBinary {
        op: IntegerBinary::Add,
        overflow: Overflow::Checked,
    };
    assert!(execute(&g, &TensorSet::new(), &Limits::default())
        .unwrap_err()
        .to_string()
        .contains("node w"));
}
#[test]
fn casts_exact_and_no_implicit_coercion() {
    let mut g = graph(
        r#"{"version":1,"inputs":[{"id":"i","shape":[2],"dtype":"i64","constant":{"dtype":"i64","values":[9007199254740993,2]}},{"id":"f","shape":[2],"dtype":"f64","constant":{"dtype":"f64","values":[1,2]}}],"nodes":[{"id":"c","inputs":["i"],"op":{"kind":"cast","to":"f64","mode":"exact"}}],"outputs":["c"]}"#,
    );
    assert!(validate(&g, &Limits::default()).is_ok());
    assert!(execute(&g, &TensorSet::new(), &Limits::default()).is_err());
    g.nodes[0].inputs = vec!["i".into(), "f".into()];
    g.nodes[0].op = Op::FloatBinary { op: Binary::Add };
    assert!(validate(&g, &Limits::default()).is_err());
    g.nodes[0].inputs = vec!["f".into()];
    g.nodes[0].op = Op::Cast {
        to: DType::I32,
        mode: CastMode::RoundFloat,
    };
    assert!(validate(&g, &Limits::default()).is_err());
    g.nodes[0].op = Op::Cast {
        to: DType::I32,
        mode: CastMode::Exact,
    };
    assert!(execute(&g, &TensorSet::new(), &Limits::default()).is_ok());
    g.inputs[1].constant = Some(Data::F64(vec![
        FloatScalar::Number(1.5),
        FloatScalar::Number(2.),
    ]));
    assert!(execute(&g, &TensorSet::new(), &Limits::default()).is_err());
}
#[test]
fn nonfinite_float_comparison_and_roundtrip() {
    let g = graph(
        r#"{"version":1,"inputs":[{"id":"a","shape":[4],"dtype":"f32","constant":{"dtype":"f32","values":["nan","+inf","-inf",-0.0]}},{"id":"b","shape":[],"dtype":"f32","constant":{"dtype":"f32","values":[0]}}],"nodes":[{"id":"le","inputs":["a","b"],"op":{"kind":"compare","op":"le"}},{"id":"ne","inputs":["a","b"],"op":{"kind":"compare","op":"ne"}},{"id":"r","inputs":["a"],"op":{"kind":"float_unary","op":"relu"}},{"id":"truth","inputs":["le"],"op":{"kind":"cast","to":"i64","mode":"exact"}}],"outputs":["a","le","ne","r","truth"]}"#,
    );
    let r = run(&g);
    assert_eq!(bools(&r.outputs["le"]), [false, false, true, true]);
    assert_eq!(bools(&r.outputs["ne"]), [true, true, true, false]);
    assert_eq!(i64s(&r.outputs["truth"]), [0, 0, 1, 1]);
    let f = floats(&r.outputs["r"]);
    assert!(f[0].is_nan());
    assert_eq!(f[1], f64::INFINITY);
    assert_eq!(f[2].to_bits(), 0);
    assert_eq!(f[3].to_bits(), 0);
    assert!(serde_json::to_string(&r).unwrap().contains("\"nan\""));
}
#[test]
fn gather_scatter_views_and_bool() {
    let g = graph(
        r#"{"version":1,"inputs":[
    {"id":"a","shape":[2,3],"dtype":"i32","constant":{"dtype":"i32","values":[1,2,3,4,5,6]}},
    {"id":"ids","shape":[3,2],"dtype":"i64","constant":{"dtype":"i64","values":[2,0,2,1,0,1]}},
    {"id":"src","shape":[3,2],"dtype":"i32","constant":{"dtype":"i32","values":[10,20,30,40,50,60]}}
    ],"nodes":[
    {"id":"p","inputs":["a"],"op":{"kind":"permute","axes":[1,0]}},
    {"id":"g","inputs":["p","ids"],"op":{"kind":"gather","axis":0}},
    {"id":"s","inputs":["p","ids","src"],"op":{"kind":"integer_scatter_add","axis":0,"overflow":"checked"}},
    {"id":"b","inputs":["s"],"op":{"kind":"cast","to":"bool","mode":"truthy"}},
    {"id":"n","inputs":["b"],"op":{"kind":"not"}},
    {"id":"l","inputs":["b","n"],"op":{"kind":"logical","op":"xor"}},
    {"id":"r","inputs":["l"],"op":{"kind":"bool_reduce","op":"all","axis":0}}
    ],"outputs":["g","s","r"]}"#,
    );
    let r = run(&g);
    if let Data::I32(v) = &r.outputs["g"].data {
        assert_eq!(v, &[3, 4, 3, 5, 1, 5]);
    } else {
        panic!();
    }
    if let Data::I32(v) = &r.outputs["s"].data {
        assert_eq!(v, &[51, 24, 2, 105, 43, 6]);
    } else {
        panic!();
    }
    assert_eq!(bools(&r.outputs["r"]), [true, true]);
}
#[test]
fn dag_validation_and_limits() {
    let g = graph(include_str!("../fixtures/typed.json"));
    for l in [
        Limits {
            max_nodes: 1,
            ..Default::default()
        },
        Limits {
            max_edges: 1,
            ..Default::default()
        },
        Limits {
            max_rank: 1,
            ..Default::default()
        },
        Limits {
            max_elements: 1,
            ..Default::default()
        },
        Limits {
            max_logical_bytes: 1,
            ..Default::default()
        },
    ] {
        assert!(validate(&g, &l).is_err());
    }
    let mut bad = g.clone();
    bad.nodes[0].inputs[0] = "out".into();
    assert!(validate(&bad, &Limits::default()).is_err());
    let mut bad = g.clone();
    bad.nodes[0].inputs[0] = "missing".into();
    assert!(validate(&bad, &Limits::default()).is_err());
    let mut bad = g.clone();
    bad.nodes[0].id = "a".into();
    assert!(validate(&bad, &Limits::default()).is_err());
    let mut bad = g.clone();
    bad.outputs.push("out".into());
    assert!(validate(&bad, &Limits::default()).is_err());
}
#[test]
fn external_validation_and_repeated_execution() {
    let mut g = graph(include_str!("../fixtures/typed.json"));
    g.inputs[0].constant = None;
    let p = validate(&g, &Limits::default()).unwrap();
    assert!(execute_validated(&p, &TensorSet::new()).is_err());
    let mut external = TensorSet::new();
    external.insert(
        "a".into(),
        Literal {
            shape: vec![2, 3],
            data: Data::I64(vec![1, 2, 3, 4, 5, 6]),
        },
    );
    let r = execute_validated(&p, &external).unwrap();
    assert_eq!(i64s(&r.outputs["mul"]), [2, 6, 12, 8, 15, 24]);
    external.insert(
        "a".into(),
        Literal {
            shape: vec![2, 3],
            data: Data::I64(vec![0; 6]),
        },
    );
    assert_eq!(
        i64s(&execute_validated(&p, &external).unwrap().outputs["mul"]),
        [0; 6]
    );
    external.insert(
        "b".into(),
        Literal {
            shape: vec![3],
            data: Data::I64(vec![1; 3]),
        },
    );
    assert!(execute_validated(&p, &external).is_err());
}
#[test]
fn empty_reduce_and_invalid_index() {
    let mut g = graph(
        r#"{"version":1,"inputs":[{"id":"a","shape":[2,0],"dtype":"u8","constant":{"dtype":"u8","values":[]}}],"nodes":[{"id":"s","inputs":["a"],"op":{"kind":"integer_reduce","op":"sum","axis":1,"overflow":"checked"}}],"outputs":["s"]}"#,
    );
    assert_eq!(u8s(&run(&g).outputs["s"]), [0, 0]);
    g.nodes[0].op = Op::IntegerReduce {
        op: IntegerReduce::Max,
        axis: Some(1),
        overflow: Overflow::Checked,
    };
    assert!(validate(&g, &Limits::default()).is_err());
    let g = graph(
        r#"{"version":1,"inputs":[{"id":"a","shape":[2],"dtype":"f32","constant":{"dtype":"f32","values":[1,2]}},{"id":"i","shape":[1],"dtype":"i64","constant":{"dtype":"i64","values":[-1]}}],"nodes":[{"id":"g","inputs":["a","i"],"op":{"kind":"gather","axis":0}}],"outputs":["g"]}"#,
    );
    assert!(validate(&g, &Limits::default()).is_ok());
    assert!(execute(&g, &TensorSet::new(), &Limits::default()).is_err());
}
#[test]
fn actual_cli() {
    let exe = env!("CARGO_BIN_EXE_aixr-typed-graph");
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/typed.json");
    for sub in ["inspect", "run"] {
        let r = std::process::Command::new(exe)
            .args([sub, path])
            .output()
            .unwrap();
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        if sub == "run" {
            assert_eq!(j["device"], "cpu:typed_native");
            assert_eq!(j["fallback_used"], false);
        } else {
            assert_eq!(j["order"].as_array().unwrap().len(), 5);
        }
    }
}

#[test]
fn random_cross_type_against_host_math() {
    let mut seed = 177287u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) % 31) as i32 - 15
    };
    for m in 1..7 {
        for k in 1..9 {
            let n = (m + k) % 5 + 1;
            let a: Vec<i32> = (0..m * k).map(|_| next()).collect();
            let b: Vec<i32> = (0..k).map(|_| next()).collect();
            let weights: Vec<i32> = (0..k * n).map(|_| next()).collect();
            let g:Graph=serde_json::from_value(serde_json::json!({"version":1,
                "inputs":[{"id":"a","shape":[m,k],"dtype":"i32","constant":{"dtype":"i32","values":a}},
                {"id":"b","shape":[k],"dtype":"i32","constant":{"dtype":"i32","values":b}},
                {"id":"w","shape":[k,n],"dtype":"i32","constant":{"dtype":"i32","values":weights}}],
                "nodes":[{"id":"s","inputs":["a","b"],"op":{"kind":"integer_binary","op":"add","overflow":"checked"}},
                {"id":"sum","inputs":["s"],"op":{"kind":"integer_reduce","op":"sum","axis":1,"overflow":"checked"}},
                {"id":"x","inputs":["s"],"op":{"kind":"cast","to":"f64","mode":"exact"}},
                {"id":"y","inputs":["w"],"op":{"kind":"cast","to":"f64","mode":"exact"}},
                {"id":"z","inputs":["x","y"],"op":{"kind":"float_matmul"}},
                {"id":"out","inputs":["z"],"op":{"kind":"float_reduce","op":"sum","axis":1}}],
                "outputs":["sum","z","out"]})).unwrap();
            let r = run(&g);
            let s: Vec<i32> = (0..m * k).map(|i| a[i] + b[i % k]).collect();
            let sum: Vec<i32> = s.chunks(k).map(|row| row.iter().sum()).collect();
            if let Data::I32(v) = &r.outputs["sum"].data {
                assert_eq!(v, &sum);
            } else {
                panic!();
            }
            let z: Vec<f64> = (0..m * n)
                .map(|i| {
                    (0..k)
                        .map(|j| s[(i / n) * k + j] as f64 * weights[j * n + i % n] as f64)
                        .sum()
                })
                .collect();
            assert_eq!(floats(&r.outputs["z"]), z);
            assert_eq!(
                floats(&r.outputs["out"]),
                z.chunks(n)
                    .map(|row| row.iter().sum())
                    .collect::<Vec<f64>>()
            );
        }
    }
}
#[test]
fn float_gather_scatter_and_reshape_view() {
    let g = graph(
        r#"{"version":1,"inputs":[{"id":"a","shape":[2,3],"dtype":"f64","constant":{"dtype":"f64","values":[1,2,3,4,5,6]}},{"id":"ix","shape":[2,2],"dtype":"i64","constant":{"dtype":"i64","values":[1,1,0,2]}},{"id":"u","shape":[2,2],"dtype":"f64","constant":{"dtype":"f64","values":[10,20,30,40]}}],"nodes":[{"id":"g","inputs":["a","ix"],"op":{"kind":"gather","axis":1}},{"id":"s","inputs":["a","ix","u"],"op":{"kind":"float_scatter_add","axis":1}},{"id":"p","inputs":["s"],"op":{"kind":"permute","axes":[1,0]}},{"id":"r","inputs":["p"],"op":{"kind":"reshape","shape":[6]}}],"outputs":["g","r"]}"#,
    );
    let r = run(&g);
    assert_eq!(floats(&r.outputs["g"]), [2., 2., 4., 6.]);
    assert_eq!(floats(&r.outputs["r"]), [1., 34., 32., 5., 3., 46.]);
}
#[test]
fn bool_scatter_set_duplicate_and_broadcast() {
    let g = graph(
        r#"{"version":1,"inputs":[{"id":"a","shape":[1,3],"dtype":"bool","constant":{"dtype":"bool","values":[false,true,false]}},{"id":"ix","shape":[2,2],"dtype":"i64","constant":{"dtype":"i64","values":[0,0,1,2]}},{"id":"u","shape":[2,2],"dtype":"bool","constant":{"dtype":"bool","values":[true,false,false,true]}}],"nodes":[{"id":"b","inputs":["a"],"op":{"kind":"broadcast","shape":[2,3]}},{"id":"s","inputs":["b","ix","u"],"op":{"kind":"scatter_set","axis":1}},{"id":"x","inputs":["s"],"op":{"kind":"bool_reduce","op":"any","axis":0}}],"outputs":["s","x"]}"#,
    );
    let r = run(&g);
    assert_eq!(
        bools(&r.outputs["s"]),
        [false, true, false, false, false, true]
    );
    assert_eq!(bools(&r.outputs["x"]), [false, true, true]);
}
