use aixr_typed_graph::*;
fn graph(s: &str) -> Graph {
    serde_json::from_str(s).unwrap()
}
fn run(g: &Graph) -> ExecutionReport {
    execute(g, &TensorSet::new(), &Limits::default()).unwrap()
}
fn ints(t: &Literal) -> Vec<i64> {
    match &t.data {
        Data::I32(v) => v.iter().map(|&x| x as i64).collect(),
        Data::I64(v) => v.clone(),
        Data::U8(v) => v.iter().map(|&x| x as i64).collect(),
        Data::Bool(v) => v.iter().map(|&x| i64::from(x)).collect(),
        Data::F32(v) | Data::F64(v) => v.iter().map(|&x| x.value() as i64).collect(),
    }
}
fn data(dt: DType, vals: &[i64]) -> Data {
    match dt {
        DType::I32 => Data::I32(vals.iter().map(|&x| x as i32).collect()),
        DType::I64 => Data::I64(vals.to_vec()),
        DType::U8 => Data::U8(vals.iter().map(|&x| x as u8).collect()),
        DType::Bool => Data::Bool(vals.iter().map(|&x| x != 0).collect()),
        DType::F32 => Data::F32(
            vals.iter()
                .map(|&x| FloatScalar::Number(x as f64))
                .collect(),
        ),
        DType::F64 => Data::F64(
            vals.iter()
                .map(|&x| FloatScalar::Number(x as f64))
                .collect(),
        ),
    }
}
fn input(id: &str, shape: &[usize], dt: DType, v: &[i64]) -> Input {
    Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype: dt,
        constant: Some(data(dt, v)),
    }
}
fn node(id: &str, inputs: &[&str], op: Op) -> Node {
    Node {
        id: id.into(),
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        op,
    }
}
#[test]
fn all_six_dtypes_index_select_axis_and_nd_scatter() {
    for dt in [
        DType::F32,
        DType::F64,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::Bool,
    ] {
        let mut a = vec![1, 2, 3, 4, 5, 6];
        let mut updates = vec![7, 8, 9, 10];
        if dt == DType::Bool {
            a = vec![1, 0, 0, 1, 1, 0];
            updates = vec![0, 0, 1, 1];
        }
        if dt == DType::I64 {
            a[0] = 9_007_199_254_740_993;
        }
        let mut nodes = vec![
            node("select", &["a", "select_ids"], Op::IndexSelect { axis: 0 }),
            node("axis", &["a", "axis_ids"], Op::GatherAxis { axis: 1 }),
            node("nd", &["a", "nd_ids"], Op::GatherNd { batch_dims: 0 }),
            node(
                "set",
                &["a", "nd_ids", "updates"],
                Op::ScatterNdSet { batch_dims: 0 },
            ),
        ];
        let mut outputs = vec!["select".into(), "axis".into(), "nd".into(), "set".into()];
        if dt != DType::Bool {
            nodes.push(node(
                "add",
                &["a", "nd_ids", "updates"],
                if dt.is_float() {
                    Op::FloatScatterNdAdd { batch_dims: 0 }
                } else {
                    Op::IntegerScatterNdAdd {
                        batch_dims: 0,
                        overflow: Overflow::Checked,
                    }
                },
            ));
            outputs.push("add".into());
        }
        // a shape [3,2]; nd_ids both point to row 1, so duplicate updates.
        let g = Graph {
            version: 1,
            inputs: vec![
                input("a", &[3, 2], dt, &a),
                input("select_ids", &[2], DType::I64, &[2, 0]),
                input("axis_ids", &[2, 2], DType::I64, &[1, 0, 0, 1]),
                input("nd_ids", &[2, 1], DType::I64, &[1, 1]),
                input("updates", &[2, 2], dt, &updates),
            ],
            nodes,
            outputs,
        };
        let r = run(&g);
        assert_eq!(r.outputs["select"].shape, &[2, 2]);
        assert_eq!(r.outputs["select"].data.dtype(), dt);
        assert_eq!(ints(&r.outputs["select"]), [a[4], a[5], a[0], a[1]]);
        assert_eq!(r.outputs["axis"].shape, &[3, 2, 2]);
        assert_eq!(
            ints(&r.outputs["axis"]),
            [a[1], a[0], a[0], a[1], a[3], a[2], a[2], a[3], a[5], a[4], a[4], a[5]]
        );
        assert_eq!(ints(&r.outputs["nd"]), [a[2], a[3], a[2], a[3]]);
        assert_eq!(
            ints(&r.outputs["set"]),
            [a[0], a[1], updates[2], updates[3], a[4], a[5]]
        );
        if dt != DType::Bool {
            assert_eq!(
                ints(&r.outputs["add"]),
                [
                    a[0],
                    a[1],
                    a[2] + updates[0] + updates[2],
                    a[3] + updates[1] + updates[3],
                    a[4],
                    a[5]
                ]
            );
        }
        assert!(!r.fallback_used);
    }
}
#[test]
fn persistent_session_fixture_exact_and_independent_host() {
    let g = graph(include_str!("../fixtures/nd-index-session.json"));
    let requests: Vec<TensorSet> =
        serde_json::from_str(include_str!("../fixtures/nd-index-requests.json")).unwrap();
    let s = TypedSession::new(
        &g,
        &Limits::default(),
        SessionConfig {
            workers: WorkerConfig {
                workers: 2,
                queue_capacity: 2,
            },
            max_inflight_jobs: 4,
            max_inflight_logical_bytes: 4096,
        },
    )
    .unwrap();
    for (job, req) in requests.into_iter().enumerate() {
        let a = ints(&req["base"]);
        let mut added = a.clone();
        let mut gathered = Vec::new();
        let indices = [1, 1, 2, 0];
        let updates = [1, 2, 3, 4, 5, 6, 7, 8];
        for b in 0..2 {
            for q in 0..2 {
                for c in 0..2 {
                    let dst = (b * 3 + indices[b * 2 + q]) * 2 + c;
                    gathered.push(a[dst]);
                    added[dst] += updates[(b * 2 + q) * 2 + c];
                }
            }
        }
        let expected: Vec<_> = added[6..].iter().chain(&added[..6]).copied().collect();
        let r = s.run(req, &CancellationToken::new()).unwrap();
        assert_eq!(r.job_id, job as u64 + 1);
        assert_eq!(ints(&r.execution.outputs["gathered"]), gathered);
        assert_eq!(ints(&r.execution.outputs["selected"]), expected);
        assert_eq!(
            ints(&r.execution.outputs["mask"]),
            expected
                .iter()
                .map(|&x| i64::from(x != 0))
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(s.stats().successful_jobs, 2);
    assert_eq!(s.stats().worker_submitted, 2);
}
#[test]
fn invalid_static_shapes_runtime_indices_and_zero_output() {
    let mut g = Graph {
        version: 1,
        inputs: vec![
            input("a", &[2, 0], DType::I64, &[]),
            input("i", &[1, 1], DType::I64, &[2]),
        ],
        nodes: vec![node("g", &["a", "i"], Op::GatherNd { batch_dims: 0 })],
        outputs: vec!["g".into()],
    };
    assert!(validate(&g, &Limits::default()).is_ok());
    assert!(execute(&g, &TensorSet::new(), &Limits::default()).is_err());
    g.inputs[1].constant = Some(Data::I64(vec![1]));
    assert_eq!(run(&g).outputs["g"].shape, &[1, 0]);
    g.nodes[0].op = Op::IndexSelect { axis: 0 };
    assert!(validate(&g, &Limits::default()).is_err());
    g.nodes[0].op = Op::GatherNd { batch_dims: 1 };
    assert!(validate(&g, &Limits::default()).is_err());
    g.nodes[0].op = Op::GatherAxis { axis: 0 };
    assert_eq!(run(&g).outputs["g"].shape, &[1, 1, 0]);
    g.inputs[1].dtype = DType::I32;
    g.inputs[1].constant = Some(Data::I32(vec![1]));
    assert!(validate(&g, &Limits::default()).is_err());
}
#[test]
fn duplicate_overflow_and_bool_add_rejected() {
    let mut g = Graph {
        version: 1,
        inputs: vec![
            input("a", &[1], DType::I64, &[i64::MAX]),
            input("i", &[2, 1], DType::I64, &[0, 0]),
            input("u", &[2], DType::I64, &[1, -1]),
        ],
        nodes: vec![node(
            "x",
            &["a", "i", "u"],
            Op::IntegerScatterNdAdd {
                batch_dims: 0,
                overflow: Overflow::Checked,
            },
        )],
        outputs: vec!["x".into()],
    };
    assert!(execute(&g, &TensorSet::new(), &Limits::default()).is_err());
    g.nodes[0].op = Op::IntegerScatterNdAdd {
        batch_dims: 0,
        overflow: Overflow::Saturating,
    };
    assert_eq!(ints(&run(&g).outputs["x"]), [i64::MAX - 1]);
    g.nodes[0].op = Op::IntegerScatterNdAdd {
        batch_dims: 0,
        overflow: Overflow::Wrapping,
    };
    assert_eq!(ints(&run(&g).outputs["x"]), [i64::MAX]);
    g.inputs[0].dtype = DType::Bool;
    g.inputs[0].constant = Some(Data::Bool(vec![false]));
    g.inputs[2].dtype = DType::Bool;
    g.inputs[2].constant = Some(Data::Bool(vec![true, false]));
    assert!(validate(&g, &Limits::default()).is_err());
}
#[test]
fn float_scatter_set_preserves_signed_zero_and_view() {
    let g = graph(
        r#"{"version":1,"inputs":[{"id":"a","shape":[2,3],"dtype":"f32","constant":{"dtype":"f32","values":[1,2,3,4,5,6]}},{"id":"i","shape":[2,2],"dtype":"i64","constant":{"dtype":"i64","values":[1,0,1,0]}},{"id":"u","shape":[2],"dtype":"f32","constant":{"dtype":"f32","values":["nan",-0.0]}}],"nodes":[{"id":"p","inputs":["a"],"op":{"kind":"permute","axes":[1,0]}},{"id":"s","inputs":["p","i","u"],"op":{"kind":"scatter_nd_set","batch_dims":0}},{"id":"g","inputs":["s","i"],"op":{"kind":"gather_nd","batch_dims":0}}],"outputs":["p","s","g"]}"#,
    );
    let r = run(&g);
    let Data::F32(v) = &r.outputs["g"].data else {
        panic!()
    };
    assert_eq!(
        v.iter().map(|x| x.value().to_bits()).collect::<Vec<_>>(),
        [(-0_f64).to_bits(); 2]
    );
    assert_eq!(ints(&r.outputs["p"]), [1, 4, 2, 5, 3, 6]);
}
#[test]
fn randomized_graph_against_scalar_coordinate_oracle() {
    let mut seed = 1234u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as usize
    };
    for rows in 1..7 {
        for cols in 1..6 {
            let q = (rows + cols) % 6;
            let a: Vec<i64> = (0..2 * rows * cols)
                .map(|_| (rnd() % 31) as i64 - 15)
                .collect();
            let ids: Vec<i64> = (0..2 * q).map(|_| (rnd() % rows) as i64).collect();
            let v: Vec<i64> = (0..2 * q * cols).map(|_| (rnd() % 19) as i64 - 9).collect();
            let g = Graph {
                version: 1,
                inputs: vec![
                    input("a", &[2, rows, cols], DType::I64, &a),
                    input("i", &[2, q, 1], DType::I64, &ids),
                    input("u", &[2, q, cols], DType::I64, &v),
                ],
                nodes: vec![
                    node("g", &["a", "i"], Op::GatherNd { batch_dims: 1 }),
                    node(
                        "x",
                        &["a", "i", "u"],
                        Op::IntegerScatterNdAdd {
                            batch_dims: 1,
                            overflow: Overflow::Checked,
                        },
                    ),
                ],
                outputs: vec!["g".into(), "x".into()],
            };
            let mut gathered = Vec::new();
            let mut added = a.clone();
            for b in 0..2 {
                for p in 0..q {
                    for c in 0..cols {
                        let dst = (b * rows + ids[b * q + p] as usize) * cols + c;
                        gathered.push(a[dst]);
                        added[dst] += v[(b * q + p) * cols + c];
                    }
                }
            }
            let r = run(&g);
            assert_eq!(ints(&r.outputs["g"]), gathered);
            assert_eq!(ints(&r.outputs["x"]), added);
        }
    }
}
#[test]
fn actual_session_cli_nd_fixture() {
    let exe = env!("CARGO_BIN_EXE_aixr-typed-graph");
    let graph = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/nd-index-session.json"
    );
    let requests = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/nd-index-requests.json"
    );
    let r = std::process::Command::new(exe)
        .args(["session-run", graph, requests, "2", "2", "4", "4096"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let text = String::from_utf8(r.stdout).unwrap();
    let lines: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(
        lines[0]["execution"]["outputs"]["selected"]["data"]["values"][6].as_i64(),
        Some(9_007_199_254_740_993)
    );
    assert_eq!(lines[2]["session_stats"]["successful_jobs"], 2);
}
