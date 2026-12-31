use aixr_typed_graph::*;
use std::collections::BTreeMap;

fn input(id: &str, shape: &[usize], dtype: DType, constant: Option<Data>) -> Input {
    Input {
        id: id.into(),
        shape: shape.into(),
        dtype,
        constant,
    }
}
fn int_input(id: &str, shape: &[usize], values: Vec<i64>) -> Input {
    input(id, shape, DType::I64, Some(Data::I64(values)))
}
fn node(id: &str, inputs: &[&str], op: Op) -> Node {
    Node {
        id: id.into(),
        inputs: inputs.iter().map(|s| (*s).into()).collect(),
        op,
    }
}
fn graph(inputs: Vec<Input>, nodes: Vec<Node>, outputs: &[&str]) -> Graph {
    Graph {
        version: 1,
        inputs,
        nodes,
        outputs: outputs.iter().map(|s| (*s).into()).collect(),
    }
}
fn limits(work: u64) -> Limits {
    Limits {
        max_scalar_work: work,
        ..Limits::default()
    }
}
fn check_exact(g: &Graph, expected_total: u64, expected_nodes: &[(&str, u64)]) {
    let v = validate(g, &limits(expected_total)).unwrap();
    assert_eq!(v.estimated_scalar_work(), expected_total);
    let expected: BTreeMap<_, _> = expected_nodes
        .iter()
        .map(|(s, n)| ((*s).to_string(), *n))
        .collect();
    assert_eq!(*v.node_scalar_work(), expected);
    if expected_total > 0 {
        let e = validate(g, &limits(expected_total - 1)).unwrap_err();
        assert!(e.to_string().contains("scalar work limit"), "{e}");
    }
}
fn execute_at_budget(g: &Graph, budget: u64) -> ExecutionReport {
    let out = execute(g, &TensorSet::new(), &limits(budget)).unwrap();
    assert_eq!(out.validated_scalar_work, budget);
    assert!(!out.fallback_used);
    out
}

#[test]
fn broadcast_nd_matmul_charges_full_output_contraction_and_preserves_exact_i64() {
    let a = vec![
        9_007_199_254_740_993,
        2,
        -3,
        4,
        -5,
        6,
        7,
        8,
        -9,
        10,
        -11,
        12,
    ];
    let b: Vec<i64> = (0..24).map(|v| (v % 3) - 1).collect();
    let g = graph(
        vec![
            int_input("a", &[2, 1, 2, 3], a.clone()),
            int_input("b", &[1, 4, 3, 2], b.clone()),
        ],
        vec![node(
            "out",
            &["a", "b"],
            Op::IntegerMatmul {
                overflow: Overflow::Checked,
            },
        )],
        &["out"],
    );
    // 32 output elements across 8 broadcast batches; 3 products per dot.
    let node_cost = 1 + 12 + 24 + 32 + 2 * 32 * 3;
    let total = 12 + 24 + node_cost + 32;
    check_exact(&g, total, &[("out", node_cost)]);
    let mut reference = Vec::new();
    for ab in 0..2 {
        for bb in 0..4 {
            for row in 0..2 {
                for col in 0..2 {
                    let acc: i128 = (0..3)
                        .map(|k| {
                            i128::from(a[ab * 6 + row * 3 + k])
                                * i128::from(b[bb * 6 + k * 2 + col])
                        })
                        .sum();
                    reference.push(i64::try_from(acc).unwrap());
                }
            }
        }
    }
    let r = execute_at_budget(&g, total);
    assert_eq!(r.outputs["out"].shape, [2, 4, 2, 2]);
    assert!(matches!(&r.outputs["out"].data, Data::I64(x) if x == &reference));
}

#[test]
fn float_vector_dot_cost_uses_contraction_not_squeezed_rank() {
    for dtype in [DType::F32, DType::F64] {
        let data = |values: &[f64]| {
            let values = values.iter().copied().map(FloatScalar::Number).collect();
            if dtype == DType::F32 {
                Data::F32(values)
            } else {
                Data::F64(values)
            }
        };
        let g = graph(
            vec![
                input("x", &[3], dtype, Some(data(&[1., 2., 3.]))),
                input("y", &[3], dtype, Some(data(&[4., 5., 6.]))),
            ],
            vec![node("dot", &["x", "y"], Op::FloatMatmul)],
            &["dot"],
        );
        let n = 1 + 3 + 3 + 1 + 2 * 3;
        check_exact(&g, 6 + n + 1, &[("dot", n)]);
        let r = execute_at_budget(&g, 6 + n + 1);
        assert!(r.outputs["dot"].shape.is_empty());
        assert!(
            matches!(&r.outputs["dot"].data, Data::F32(v) | Data::F64(v) if v.len() == 1 && v[0].value() == 32.0)
        );
    }
}

#[test]
fn matmul_empty_contraction_and_batch_have_no_phantom_products() {
    let op = Op::IntegerMatmul {
        overflow: Overflow::Checked,
    };
    let g = graph(
        vec![
            int_input("a", &[2, 0], vec![]),
            int_input("b", &[0, 3], vec![]),
        ],
        vec![node("z", &["a", "b"], op.clone())],
        &["z"],
    );
    check_exact(&g, 13, &[("z", 7)]);
    let r = execute_at_budget(&g, 13);
    assert!(matches!(&r.outputs["z"].data, Data::I64(v) if v == &[0;6]));
    let g = graph(
        vec![
            int_input("a", &[0, 2, 3], vec![]),
            int_input("b", &[1, 3, 4], vec![1; 12]),
        ],
        vec![node("z", &["a", "b"], op)],
        &["z"],
    );
    check_exact(&g, 25, &[("z", 13)]);
    let r = execute_at_budget(&g, 25);
    assert_eq!(r.outputs["z"].shape, [0, 2, 4]);
    assert!(matches!(&r.outputs["z"].data, Data::I64(v) if v.is_empty()));
}

#[test]
fn matmul_work_rejected_without_materializing_or_loading_inputs() {
    let g = graph(
        vec![
            input("a", &[1000, 1000], DType::F32, None),
            input("b", &[1000, 1000], DType::F32, None),
        ],
        vec![node("z", &["a", "b"], Op::FloatMatmul)],
        &["z"],
    );
    let e = execute(&g, &TensorSet::new(), &Limits::default()).unwrap_err();
    assert!(
        e.to_string()
            .contains("node z: typed graph estimated scalar work limit"),
        "{e}"
    );
    let e = TypedSession::new(
        &g,
        &Limits::default(),
        SessionConfig {
            workers: WorkerConfig {
                workers: 1,
                queue_capacity: 1,
            },
            max_inflight_jobs: 1,
            max_inflight_logical_bytes: 128 * 1024 * 1024,
        },
    )
    .err()
    .expect("must reject before worker creation");
    assert!(matches!(e, SessionError::Preflight(_)));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn checked_work_multiplication_never_wraps() {
    // All metadata shapes are representable on 64-bit and the logical
    // byte cap fits. The cubic contraction work cannot fit in a u64.
    let d = 1usize << 22;
    let g = graph(
        vec![
            input("a", &[d, d], DType::F32, None),
            input("b", &[d, d], DType::F32, None),
        ],
        vec![node("z", &["a", "b"], Op::FloatMatmul)],
        &["z"],
    );
    let e = validate(
        &g,
        &Limits {
            max_elements: usize::MAX,
            max_logical_bytes: usize::MAX,
            max_scalar_work: u64::MAX,
            ..Limits::default()
        },
    )
    .unwrap_err();
    assert!(e.to_string().contains("scalar work overflow"), "{e}");
}

#[test]
fn duplicate_scatter_nd_updates_are_all_charged_and_kept_in_order() {
    let base = 9_007_199_254_740_993i64;
    let g = graph(
        vec![
            int_input("b", &[2, 2], vec![base, 2, 3, 4]),
            int_input("ids", &[3, 1], vec![0, 0, 0]),
            int_input("u", &[3, 2], vec![1, 2, 3, 4, 5, 6]),
        ],
        vec![
            node(
                "add",
                &["b", "ids", "u"],
                Op::IntegerScatterNdAdd {
                    batch_dims: 0,
                    overflow: Overflow::Checked,
                },
            ),
            node(
                "set",
                &["b", "ids", "u"],
                Op::ScatterNdSet { batch_dims: 0 },
            ),
        ],
        &["add", "set"],
    );
    let n = 1 + 4 + 3 + 6 + 4 + 3 + 2 * 6;
    let total = 4 + 3 + 6 + 2 * n + 8;
    check_exact(&g, total, &[("add", n), ("set", n)]);
    let r = execute_at_budget(&g, total);
    assert!(matches!(&r.outputs["add"].data,Data::I64(v) if v == &[base+9,14,3,4]));
    assert!(matches!(&r.outputs["set"].data,Data::I64(v) if v == &[5,6,3,4]));
    // A limit enough for either node individually cannot admit the full graph.
    assert!(validate(&g, &limits(4 + 3 + 6 + n + 8)).is_err());
}

#[test]
fn indexing_charges_every_supplied_coordinate_even_empty_suffix() {
    let mut g = graph(
        vec![
            int_input("a", &[2, 0], vec![]),
            int_input("ids", &[3, 1], vec![0, 1, 1]),
        ],
        vec![node("z", &["a", "ids"], Op::GatherNd { batch_dims: 0 })],
        &["z"],
    );
    check_exact(&g, 10, &[("z", 7)]);
    let r = execute_at_budget(&g, 10);
    assert_eq!(r.outputs["z"].shape, [3, 0]);
    g.inputs[1].constant = Some(Data::I64(vec![0, 1, 2]));
    assert_eq!(
        validate(&g, &limits(10)).unwrap().estimated_scalar_work(),
        10
    );
    assert!(execute(&g, &TensorSet::new(), &limits(10)).is_err());
}

#[test]
fn multi_axis_reduction_charges_source_elements_not_just_lanes() {
    let g = graph(
        vec![int_input("a", &[2, 3, 2], (1..=12).collect())],
        vec![
            node(
                "r",
                &["a"],
                Op::IntegerReduceAxes {
                    op: IntegerReduce::Sum,
                    axes: vec![2, 0],
                    keepdim: true,
                    overflow: Overflow::Checked,
                },
            ),
            node(
                "s",
                &["r"],
                Op::IntegerReduce {
                    op: IntegerReduce::Sum,
                    axis: None,
                    overflow: Overflow::Checked,
                },
            ),
        ],
        &["r", "s"],
    );
    let r = 1 + 12 + 3 + 12 + 3;
    let s = 1 + 3 + 1 + 3 + 1;
    let total = 12 + r + s + 4;
    check_exact(&g, total, &[("r", r), ("s", s)]);
    let out = execute_at_budget(&g, total);
    assert!(matches!(&out.outputs["r"].data,Data::I64(v) if v==&[18,26,34]));
    assert!(matches!(&out.outputs["s"].data,Data::I64(v) if v==&[78]));
}

#[test]
fn join_charges_empty_input_edges_per_outer_block_and_repeated_dag_edges() {
    let g = graph(
        vec![
            int_input("a", &[3, 1], vec![1, 2, 3]),
            int_input("empty", &[3, 0], vec![]),
        ],
        vec![
            node("out", &["a", "empty", "empty", "a"], Op::Concat { axis: 1 }),
            node("copy", &["out", "out"], Op::Stack { axis: 0 }),
        ],
        &["copy"],
    );
    let n = 1 + 3 + 3 + 6 + 3 * 4 + 6; // Empty reads add no elements but retain block visits.
    let m = 1 + 6 + 6 + 12 + 2 + 12; // One outer block with two operands.
    let total = 3 + n + m + 12;
    check_exact(&g, total, &[("out", n), ("copy", m)]);
    let out = execute_at_budget(&g, total);
    assert_eq!(out.outputs["copy"].shape, [2, 3, 2]);
    assert!(matches!(&out.outputs["copy"].data,Data::I64(v) if v==&[1,1,2,2,3,3,1,1,2,2,3,3]));
}

#[test]
fn input_only_graph_still_charges_io_and_empty_graph_nodes_charge_one() {
    let g = graph(vec![int_input("a", &[2], vec![1, 2])], vec![], &["a"]);
    check_exact(&g, 4, &[]);
    assert!(matches!(&execute_at_budget(&g,4).outputs["a"].data,Data::I64(v) if v==&[1,2]));
    let g = graph(
        vec![int_input("a", &[0], vec![])],
        vec![node("b", &["a"], Op::Reshape { shape: vec![0, 2] })],
        &["b"],
    );
    check_exact(&g, 1, &[("b", 1)]);
    assert!(execute_at_budget(&g, 1).outputs["b"].data.is_empty());
}

#[test]
fn report_is_bound_to_immutable_snapshot_and_does_not_recompute_from_mutated_graph() {
    let mut g = graph(
        vec![int_input("a", &[2], vec![2, 3])],
        vec![node(
            "b",
            &["a", "a"],
            Op::IntegerBinary {
                op: IntegerBinary::Mul,
                overflow: Overflow::Checked,
            },
        )],
        &["b"],
    );
    let v = validate(&g, &Limits::default()).unwrap();
    g.nodes[0].op = Op::IntegerBinary {
        op: IntegerBinary::Add,
        overflow: Overflow::Checked,
    };
    let out = execute_validated(&v, &TensorSet::new()).unwrap();
    assert_eq!(out.validated_scalar_work, v.estimated_scalar_work());
    assert!(matches!(&out.outputs["b"].data,Data::I64(v) if v==&[4,9]));
}
