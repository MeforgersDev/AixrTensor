use aixr_typed_graph::*;
fn graph(s: &str) -> Graph {
    serde_json::from_str(s).unwrap()
}
fn run(g: &Graph) -> ExecutionReport {
    execute(g, &TensorSet::new(), &Limits::default()).unwrap()
}
fn i64s(t: &Literal) -> &[i64] {
    if let Data::I64(v) = &t.data {
        v
    } else {
        panic!("not i64")
    }
}
fn bools(t: &Literal) -> &[bool] {
    if let Data::Bool(v) = &t.data {
        v
    } else {
        panic!("not bool")
    }
}
#[test]
fn native_graph_batched_matmul_reduce_cast_and_session() {
    let g = graph(
        r#"{"version":1,"inputs":[
    {"id":"a","shape":[2,1,2,2],"dtype":"i64","constant":{"dtype":"i64","values":[1,2,3,4,5,6,7,8]}},
    {"id":"b","shape":[1,3,2,2],"dtype":"i64","constant":{"dtype":"i64","values":[1,0,0,1,2,0,0,2,3,0,0,3]}}
    ],"nodes":[
    {"id":"m","inputs":["a","b"],"op":{"kind":"integer_matmul","overflow":"checked"}},
    {"id":"r","inputs":["m"],"op":{"kind":"integer_reduce_axes","op":"sum","axes":[0,2],"keepdim":true,"overflow":"checked"}},
    {"id":"f","inputs":["r"],"op":{"kind":"cast","to":"f64","mode":"exact"}},
    {"id":"z","inputs":["f"],"op":{"kind":"float_reduce_axes","op":"sum","axes":[1,3],"keepdim":false}}
    ],"outputs":["m","r","z"]}"#,
    );
    let s = TypedSession::new(
        &g,
        &Limits::default(),
        SessionConfig {
            workers: WorkerConfig {
                workers: 2,
                queue_capacity: 2,
            },
            max_inflight_jobs: 2,
            max_inflight_logical_bytes: 4096,
        },
    )
    .unwrap();
    for _ in 0..2 {
        let r = s
            .run(TensorSet::new(), &CancellationToken::new())
            .unwrap()
            .execution;
        assert_eq!(r.outputs["m"].shape, &[2, 3, 2, 2]);
        let expected: Vec<_> = (0..2)
            .flat_map(|i| {
                (1..=3).flat_map(move |s| (0..4).map(move |j| ((i * 4 + j + 1) * s) as i64))
            })
            .collect();
        assert_eq!(i64s(&r.outputs["m"]), expected);
        assert_eq!(r.outputs["r"].shape, &[1, 3, 1, 2]);
        assert_eq!(i64s(&r.outputs["r"]), [16, 20, 32, 40, 48, 60]);
        assert_eq!(r.outputs["z"].shape, &[1, 1]);
        let Data::F64(v) = &r.outputs["z"].data else {
            panic!()
        };
        assert_eq!(v[0].value(), 216.);
    }
    assert_eq!(s.stats().successful_jobs, 2);
    assert_eq!(s.stats().worker_submitted, 2);
}
#[test]
fn bool_stack_concat_slice_compare_and_reduce() {
    let g = graph(
        r#"{"version":1,"inputs":[
    {"id":"a","shape":[2,3],"dtype":"bool","constant":{"dtype":"bool","values":[true,false,true,false,true,false]}},
    {"id":"b","shape":[2,3],"dtype":"bool","constant":{"dtype":"bool","values":[true,true,false,false,true,true]}}
    ],"nodes":[
    {"id":"s","inputs":["a","b"],"op":{"kind":"stack","axis":1}},
    {"id":"c","inputs":["a","b","a"],"op":{"kind":"concat","axis":1}},
    {"id":"sliced","inputs":["c"],"op":{"kind":"slice","axis":1,"start":0,"end":9,"step":3}},
    {"id":"eq","inputs":["sliced","a"],"op":{"kind":"compare","op":"eq"}},
    {"id":"r","inputs":["s"],"op":{"kind":"bool_reduce_axes","op":"all","axes":[0,2],"keepdim":true}}
    ],"outputs":["s","c","sliced","eq","r"]}"#,
    );
    let r = run(&g);
    assert_eq!(r.outputs["s"].shape, &[2, 2, 3]);
    assert_eq!(
        bools(&r.outputs["s"]),
        [true, false, true, true, true, false, false, true, false, false, true, true]
    );
    assert_eq!(r.outputs["c"].shape, &[2, 9]);
    assert_eq!(
        bools(&r.outputs["sliced"]),
        [true, true, true, false, false, false]
    );
    assert_eq!(
        bools(&r.outputs["eq"]),
        [true, false, true, true, false, true]
    );
    assert_eq!(r.outputs["r"].shape, &[1, 2, 1]);
    assert_eq!(bools(&r.outputs["r"]), [false, false]);
}
#[test]
fn float_vector_matmul_and_joins() {
    let g = graph(
        r#"{"version":1,"inputs":[
    {"id":"a","shape":[3],"dtype":"f32","constant":{"dtype":"f32","values":[1,2,3]}},
    {"id":"b","shape":[2,3,2],"dtype":"f32","constant":{"dtype":"f32","values":[1,0,0,1,1,1,2,0,0,2,2,2]}}
    ],"nodes":[{"id":"m","inputs":["a","b"],"op":{"kind":"float_matmul"}},{"id":"s","inputs":["m","m"],"op":{"kind":"stack","axis":0}},{"id":"c","inputs":["m","m"],"op":{"kind":"concat","axis":1}}],"outputs":["m","s","c"]}"#,
    );
    let r = run(&g);
    assert_eq!(r.outputs["m"].shape, &[2, 2]);
    let Data::F32(v) = &r.outputs["m"].data else {
        panic!()
    };
    assert_eq!(
        v.iter().map(|x| x.value()).collect::<Vec<_>>(),
        [4., 5., 8., 10.]
    );
    assert_eq!(r.outputs["s"].shape, &[2, 2, 2]);
    assert_eq!(r.outputs["c"].shape, &[2, 4]);
}
#[test]
fn overflow_and_invalid_nd_validation() {
    let mut g = graph(
        r#"{"version":1,"inputs":[{"id":"a","shape":[2],"dtype":"i64","constant":{"dtype":"i64","values":[9223372036854775807,1]}},{"id":"b","shape":[2],"dtype":"i64","constant":{"dtype":"i64","values":[1,1]}}],"nodes":[{"id":"r","inputs":["a","b"],"op":{"kind":"integer_matmul","overflow":"wrapping"}}],"outputs":["r"]}"#,
    );
    assert_eq!(i64s(&run(&g).outputs["r"]), [i64::MIN]);
    g.nodes[0].op = Op::IntegerMatmul {
        overflow: Overflow::Checked,
    };
    assert!(execute(&g, &TensorSet::new(), &Limits::default()).is_err());
    g.nodes[0].op = Op::Stack { axis: 2 };
    assert!(validate(&g, &Limits::default()).is_err());
    g.nodes[0].op = Op::Concat { axis: 0 };
    g.nodes[0].inputs.clear();
    assert!(validate(&g, &Limits::default()).is_err());
    g.nodes[0].inputs = vec!["a".into()];
    g.nodes[0].op = Op::IntegerReduceAxes {
        op: IntegerReduce::Sum,
        axes: vec![0, 0],
        keepdim: false,
        overflow: Overflow::Checked,
    };
    assert!(validate(&g, &Limits::default()).is_err());
    g.nodes[0].op = Op::Slice {
        axis: 0,
        start: 0,
        end: 2,
        step: 0,
    };
    assert!(validate(&g, &Limits::default()).is_err());
}
#[test]
fn zero_k_and_empty_extrema() {
    let mut g = graph(
        r#"{"version":1,"inputs":[{"id":"a","shape":[2,0],"dtype":"u8","constant":{"dtype":"u8","values":[]}},{"id":"b","shape":[0,3],"dtype":"u8","constant":{"dtype":"u8","values":[]}}],"nodes":[{"id":"p","inputs":["a","b"],"op":{"kind":"integer_matmul","overflow":"checked"}},{"id":"r","inputs":["a"],"op":{"kind":"integer_reduce_axes","op":"product","axes":[1],"keepdim":true,"overflow":"checked"}}],"outputs":["p","r"]}"#,
    );
    let r = run(&g);
    let Data::U8(v) = &r.outputs["p"].data else {
        panic!()
    };
    assert_eq!(v, &[0; 6]);
    let Data::U8(v) = &r.outputs["r"].data else {
        panic!()
    };
    assert_eq!(v, &[1; 2]);
    assert_eq!(r.outputs["r"].shape, &[2, 1]);
    g.nodes[1].op = Op::IntegerReduceAxes {
        op: IntegerReduce::Max,
        axes: vec![1],
        keepdim: true,
        overflow: Overflow::Checked,
    };
    assert!(validate(&g, &Limits::default()).is_err());
}
#[test]
fn randomized_graph_vs_independent_integer_oracle() {
    let mut seed = 913u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 32) % 25) as i32 - 12
    };
    for m in 1..6 {
        for k in 1..7 {
            let n = (m + k) % 5 + 1;
            let a: Vec<_> = (0..m * k).map(|_| next()).collect();
            let b: Vec<_> = (0..k * n).map(|_| next()).collect();
            let g:Graph=serde_json::from_value(serde_json::json!({"version":1,"inputs":[{"id":"a","shape":[m,k],"dtype":"i32","constant":{"dtype":"i32","values":a}},{"id":"b","shape":[k,n],"dtype":"i32","constant":{"dtype":"i32","values":b}}],
            "nodes":[{"id":"m","inputs":["a","b"],"op":{"kind":"integer_matmul","overflow":"checked"}},{"id":"r","inputs":["m"],"op":{"kind":"integer_reduce_axes","op":"sum","axes":[0,1],"keepdim":true,"overflow":"checked"}}],"outputs":["m","r"]})).unwrap();
            let expected: Vec<i32> = (0..m * n)
                .map(|i| (0..k).map(|j| a[(i / n) * k + j] * b[j * n + i % n]).sum())
                .collect();
            let r = run(&g);
            let Data::I32(v) = &r.outputs["m"].data else {
                panic!()
            };
            assert_eq!(v, &expected);
            let Data::I32(v) = &r.outputs["r"].data else {
                panic!()
            };
            assert_eq!(v, &[expected.iter().sum::<i32>()]);
        }
    }
}
