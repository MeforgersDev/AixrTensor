use aixr_pipeline_runtime::vmap::{lower_error_values, VmapSpec};
use aixr_typed_graph as t;
use t::{
    functional::{ErrorKind, LaneValue},
    DType, Data, Input, Literal, Node, Op,
};
#[test]
fn explicit_vmap_error_values_keeps_ordinary_lowering_failfast() {
    let source = t::Graph {
        version: 1,
        inputs: vec![
            Input {
                id: "a".into(),
                shape: vec![2],
                dtype: DType::I64,
                constant: None,
            },
            Input {
                id: "b".into(),
                shape: vec![2],
                dtype: DType::I64,
                constant: None,
            },
        ],
        nodes: vec![Node {
            id: "divide".into(),
            op: Op::IntegerBinary {
                op: t::IntegerBinary::Div,
                overflow: t::Overflow::Checked,
            },
            inputs: vec!["a".into(), "b".into()],
        }],
        outputs: vec!["divide".into()],
    };
    let spec = VmapSpec {
        batch: 4,
        input_axes: [("a".into(), Some(-1)), ("b".into(), Some(0))]
            .into_iter()
            .collect(),
        output_axes: [("divide".into(), 1)].into_iter().collect(),
    };
    let inputs = [
        (
            "a".into(),
            Literal {
                shape: vec![2, 4],
                data: Data::I64(vec![12, 8, 9, i64::MIN, 16, 8, 18, 21]),
            },
        ),
        (
            "b".into(),
            Literal {
                shape: vec![4, 2],
                data: Data::I64(vec![3, 4, 0, 1, 3, 6, -1, 3]),
            },
        ),
    ]
    .into_iter()
    .collect();
    let plan = lower_error_values(&source, &spec, true, true, Default::default()).unwrap();
    let report = plan.execute(&inputs).unwrap();
    for (index, lane) in report.lanes.iter().enumerate() {
        match index {
            1 | 3 => {
                let LaneValue::Error(e) = lane else { panic!() };
                assert_eq!(e.lane, index);
                assert_eq!(e.source, "divide");
                assert_eq!(
                    e.kind,
                    if index == 1 {
                        ErrorKind::DivideByZero
                    } else {
                        ErrorKind::Overflow
                    }
                );
            }
            _ => {
                let LaneValue::Output(values) = lane else {
                    panic!()
                };
                let Data::I64(v) = &values["divide"].data else {
                    panic!()
                };
                assert_eq!(v, if index == 0 { &[4, 4] } else { &[3, 3] });
            }
        }
    }
    let normal = aixr_pipeline_runtime::vmap::lower(&source, &spec, &Default::default()).unwrap();
    assert!(t::execute(&normal.graph, &inputs, &Default::default()).is_err());
    let empty = VmapSpec { batch: 0, ..spec };
    let plan = lower_error_values(&source, &empty, true, true, Default::default()).unwrap();
    let empty_inputs = [
        (
            "a".into(),
            Literal {
                shape: vec![2, 0],
                data: Data::I64(vec![]),
            },
        ),
        (
            "b".into(),
            Literal {
                shape: vec![0, 2],
                data: Data::I64(vec![]),
            },
        ),
    ]
    .into_iter()
    .collect();
    assert!(plan.execute(&empty_inputs).unwrap().lanes.is_empty());
}

fn masked_int_fixture(lanes: usize) -> (t::Graph, VmapSpec, t::TensorSet) {
    let source = t::Graph {
        version: 1,
        inputs: vec![
            Input {
                id: "a".into(),
                shape: vec![3],
                dtype: DType::I64,
                constant: None,
            },
            Input {
                id: "b".into(),
                shape: vec![3],
                dtype: DType::I64,
                constant: None,
            },
            Input {
                id: "index".into(),
                shape: vec![2],
                dtype: DType::I64,
                constant: None,
            },
        ],
        nodes: vec![
            Node {
                id: "divide".into(),
                op: Op::IntegerBinary {
                    op: t::IntegerBinary::Div,
                    overflow: t::Overflow::Checked,
                },
                inputs: vec!["a".into(), "b".into()],
            },
            Node {
                id: "gather".into(),
                op: Op::GatherAxis { axis: 0 },
                inputs: vec!["divide".into(), "index".into()],
            },
        ],
        outputs: vec!["gather".into()],
    };
    let mut a = vec![];
    let mut b = vec![];
    let mut index = vec![];
    for i in 0..lanes {
        a.extend([12, if i % 5 == 1 { i64::MIN } else { 24 }, 36]);
        b.extend([
            if i % 5 == 0 { 0 } else { 3 },
            if i % 5 == 1 { -1 } else { 6 },
            9,
        ]);
        index.extend([
            0,
            if i % 5 == 2 {
                -1
            } else if i % 5 == 3 {
                4
            } else {
                2
            },
        ]);
    }
    let feeds = [
        (
            "a".into(),
            Literal {
                shape: vec![lanes, 3],
                data: Data::I64(a),
            },
        ),
        (
            "b".into(),
            Literal {
                shape: vec![lanes, 3],
                data: Data::I64(b),
            },
        ),
        (
            "index".into(),
            Literal {
                shape: vec![lanes, 2],
                data: Data::I64(index),
            },
        ),
    ]
    .into_iter()
    .collect();
    let spec = VmapSpec {
        batch: lanes,
        input_axes: [
            ("a".into(), Some(0)),
            ("b".into(), Some(0)),
            ("index".into(), Some(0)),
        ]
        .into_iter()
        .collect(),
        output_axes: [("gather".into(), 1)].into_iter().collect(),
    };
    (source, spec, feeds)
}
fn check_integer_lanes(report: &aixr_pipeline_runtime::vmap::error_masks::MaskedVmapReport) {
    for (lane, value) in report.lanes.iter().enumerate() {
        match lane % 5 {
            4 => {
                let LaneValue::Output(values) = value else {
                    panic!()
                };
                let Data::I64(v) = &values["gather"].data else {
                    panic!()
                };
                assert_eq!(v, &[4, 4]);
            }
            typ => {
                let LaneValue::Error(e) = value else {
                    panic!("lane {lane}")
                };
                assert_eq!(e.lane, lane);
                assert_eq!(e.source, if typ <= 1 { "divide" } else { "gather" });
                assert_eq!(
                    e.kind,
                    match typ {
                        0 => ErrorKind::DivideByZero,
                        1 => ErrorKind::Overflow,
                        _ => ErrorKind::OutOfBounds,
                    }
                );
            }
        }
    }
}
#[test]
fn masked_single_native_dag_division_overflow_index() {
    let mut count = 0;
    let mut previous = None;
    for lanes in [1, 5, 7, 16, 31, 64] {
        let (source, spec, feeds) = masked_int_fixture(lanes);
        let plan = aixr_pipeline_runtime::vmap::error_masks::lower_masked(
            &source,
            &spec,
            true,
            true,
            &Default::default(),
        )
        .unwrap();
        let result = plan.execute_cpu(&feeds).unwrap();
        check_integer_lanes(&result);
        count += lanes;
        if lanes > 1 {
            if let Some(p) = previous {
                assert_eq!(p, result.native_executed_nodes);
            }
            previous = Some(result.native_executed_nodes);
        }
        // Same original functional CPU isolated semantics, independent of
        // native masked transform.
        let isolated = lower_error_values(&source, &spec, true, true, Default::default())
            .unwrap()
            .execute(&feeds)
            .unwrap();
        for (a, b) in result.lanes.iter().zip(isolated.lanes) {
            match (a, b) {
                (LaneValue::Error(x), LaneValue::Error(y)) => {
                    assert_eq!((&x.kind, &x.source), (&y.kind, &y.source))
                }
                (LaneValue::Output(x), LaneValue::Output(y)) => assert_eq!(
                    serde_json::to_string(x).unwrap(),
                    serde_json::to_string(&y).unwrap()
                ),
                _ => panic!("disagreement"),
            }
        }
    }
    println!(
        "one native DAG {count} lane values, invariant {} executed nodes",
        previous.unwrap()
    );
}
#[test]
fn masked_float_nan_division_and_finite_guard() {
    let source = t::Graph {
        version: 1,
        inputs: vec![
            Input {
                id: "a".into(),
                shape: vec![2],
                dtype: DType::F64,
                constant: None,
            },
            Input {
                id: "b".into(),
                shape: vec![2],
                dtype: DType::F64,
                constant: None,
            },
        ],
        nodes: vec![
            Node {
                id: "div".into(),
                op: Op::FloatBinary { op: t::Binary::Div },
                inputs: vec!["a".into(), "b".into()],
            },
            Node {
                id: "sqrt".into(),
                op: Op::FloatUnary {
                    op: t::FloatUnary::Sqrt,
                },
                inputs: vec!["div".into()],
            },
            Node {
                id: "finite".into(),
                op: Op::FloatAssertFinite,
                inputs: vec!["sqrt".into()],
            },
        ],
        outputs: vec!["finite".into()],
    };
    let spec = VmapSpec {
        batch: 5,
        input_axes: [("a".into(), Some(0)), ("b".into(), Some(0))]
            .into_iter()
            .collect(),
        output_axes: [("finite".into(), 0)].into_iter().collect(),
    };
    let f = |xs: &[f64]| Data::F64(xs.iter().map(|x| t::FloatScalar::from_value(*x)).collect());
    let inputs = [
        (
            "a".into(),
            Literal {
                shape: vec![5, 2],
                data: f(&[4., 4., -4., 4., f64::NAN, 4., f64::INFINITY, 4., 4., 4.]),
            },
        ),
        (
            "b".into(),
            Literal {
                shape: vec![5, 2],
                data: f(&[0., 1., 1., 1., 1., 1., 1., 1., 1., 1.]),
            },
        ),
    ]
    .into_iter()
    .collect();
    let p = aixr_pipeline_runtime::vmap::error_masks::lower_masked(
        &source,
        &spec,
        true,
        true,
        &Default::default(),
    )
    .unwrap();
    let report = p.execute_cpu(&inputs).unwrap();
    for (i, (kind, id)) in [
        (ErrorKind::DivideByZero, "div"),
        (ErrorKind::NaN, "sqrt"),
        (ErrorKind::NaN, "a"),
        (ErrorKind::NonFinite, "finite"),
    ]
    .iter()
    .enumerate()
    {
        let LaneValue::Error(e) = &report.lanes[i] else {
            panic!()
        };
        assert_eq!((&e.kind, e.source.as_str()), (kind, *id));
    }
    let LaneValue::Output(out) = &report.lanes[4] else {
        panic!()
    };
    let Data::F64(v) = &out["finite"].data else {
        panic!()
    };
    assert!(v.iter().all(|x| x.value() == 2.));
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires native Vulkan ICD"]
fn masked_integer_vulkan_actual_single_dispatch_plan() {
    let gpu = aixr_vulkan::VulkanBackend::new(0, aixr_vulkan::AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    let (source, spec, feeds) = masked_int_fixture(31);
    let plan = aixr_pipeline_runtime::vmap::error_masks::lower_masked(
        &source,
        &spec,
        true,
        true,
        &Default::default(),
    )
    .unwrap();
    let r = plan.execute_vulkan(&feeds, &gpu, 1 << 20).unwrap();
    check_integer_lanes(&r);
    assert!(r.native_dispatches.unwrap() > 0);
    println!(
        "actual native {:?} masked batch 31 lanes {} dispatches",
        gpu.info().kind,
        r.native_dispatches.unwrap()
    );
}

fn branch_fixture(lanes: usize) -> (t::functional::Region, VmapSpec, t::TensorSet) {
    use t::functional::Region;
    let (mut g, mut spec, mut inputs) = masked_int_fixture(lanes);
    for id in ["outer", "inner"] {
        g.inputs.push(t::Input {
            id: id.into(),
            shape: vec![],
            dtype: DType::Bool,
            constant: None,
        });
        spec.input_axes.insert(id.into(), Some(0));
        inputs.insert(
            id.into(),
            Literal {
                shape: vec![lanes],
                data: Data::Bool(
                    (0..lanes)
                        .map(|i| {
                            if id == "outer" {
                                i % 3 == 0
                            } else {
                                i % 3 == 1
                            }
                        })
                        .collect(),
                ),
            },
        );
    }
    let mut add = g.clone();
    add.nodes[0].op = Op::IntegerBinary {
        op: t::IntegerBinary::Add,
        overflow: t::Overflow::Wrapping,
    };
    let mut rem = g.clone();
    rem.nodes[0].op = Op::IntegerBinary {
        op: t::IntegerBinary::Rem,
        overflow: t::Overflow::Checked,
    };
    (
        Region::If {
            id: "outer_region".into(),
            predicate: "outer".into(),
            yes: Box::new(Region::Graph(g)),
            no: Box::new(Region::If {
                id: "inner_region".into(),
                predicate: "inner".into(),
                yes: Box::new(Region::Graph(add)),
                no: Box::new(Region::Graph(rem)),
            }),
        },
        spec,
        inputs,
    )
}
fn check_branch_outputs(
    r: &aixr_pipeline_runtime::vmap::error_masks::branch::BranchReport,
    inputs: &t::TensorSet,
) -> (usize, usize) {
    let Data::I64(a) = &inputs["a"].data else {
        panic!()
    };
    let Data::I64(b) = &inputs["b"].data else {
        panic!()
    };
    let Data::I64(ix) = &inputs["index"].data else {
        panic!()
    };
    let mut outputs = 0;
    let mut errors = 0;
    assert_eq!(r.groups.len(), 3);
    assert_eq!(
        r.groups
            .iter()
            .map(|x| x.original_lanes.len())
            .sum::<usize>(),
        r.lanes.len()
    );
    for (i, value) in r.lanes.iter().enumerate() {
        let path = if i % 3 == 0 {
            vec![("outer_region".into(), true)]
        } else {
            vec![
                ("outer_region".into(), false),
                ("inner_region".into(), i % 3 == 1),
            ]
        };
        let mut failed = None;
        let mut native = vec![];
        for j in 0..3 {
            let (x, y) = (a[i * 3 + j], b[i * 3 + j]);
            match i % 3 {
                1 => native.push(x.wrapping_add(y)),
                0 | 2 => {
                    if y == 0 {
                        failed = Some((ErrorKind::DivideByZero, "divide"));
                        break;
                    }
                    if i % 3 == 0 && x == i64::MIN && y == -1 {
                        failed = Some((ErrorKind::Overflow, "divide"));
                        break;
                    }
                    native.push(if i % 3 == 0 {
                        x / y
                    } else {
                        ((x as i128) % (y as i128)) as i64
                    });
                }
                _ => unreachable!(),
            }
        }
        if failed.is_none() && ix[i * 2..i * 2 + 2].iter().any(|&x| !(0..3).contains(&x)) {
            failed = Some((ErrorKind::OutOfBounds, "gather"));
        }
        if let Some((kind, id)) = failed {
            let LaneValue::Error(e) = value else {
                panic!("expected branch error {i}")
            };
            assert_eq!(e.kind, kind);
            assert_eq!(e.source, id);
            assert_eq!(e.lane, i);
            assert_eq!(e.branch_path, path);
            errors += 1;
        } else {
            let LaneValue::Output(v) = value else {
                panic!("unexpected branch error {i}")
            };
            let Data::I64(v) = &v["gather"].data else {
                panic!()
            };
            assert_eq!(
                v,
                &ix[i * 2..i * 2 + 2]
                    .iter()
                    .map(|x| native[*x as usize])
                    .collect::<Vec<_>>()
            );
            outputs += v.len();
        }
    }
    (outputs, errors)
}
#[test]
fn grouped_native_masked_nested_branch_executes_only_selected_groups() {
    use aixr_pipeline_runtime::vmap::error_masks::branch::*;
    let mut vals = 0;
    let mut errors = 0;
    for lanes in [15, 31, 60, 96] {
        let (region, spec, inputs) = branch_fixture(lanes);
        let plan = lower_branches(&region, &spec, true, true, Default::default()).unwrap();
        let r = plan.execute_cpu(&inputs).unwrap();
        let (v, e) = check_branch_outputs(&r, &inputs);
        vals += v;
        errors += e;
        assert_eq!(r.groups.len(), 3);
        assert!(r.groups.iter().all(|g| g.native_nodes > 0));
    }
    let (region, spec, mut inputs) = branch_fixture(12);
    inputs.get_mut("outer").unwrap().data = Data::Bool(vec![false; 12]);
    inputs.get_mut("inner").unwrap().data = Data::Bool(vec![true; 12]);
    let r = lower_branches(&region, &spec, true, true, Default::default())
        .unwrap()
        .execute_cpu(&inputs)
        .unwrap();
    assert_eq!(r.groups.len(), 1);
    assert_eq!(
        r.groups[0].path,
        vec![
            ("outer_region".into(), false),
            ("inner_region".into(), true)
        ]
    );
    // Divisor zeros in unselected divide/rem arms must not fail this add arm.
    for i in [0, 5, 10] {
        assert!(matches!(r.lanes[i], LaneValue::Output(_)));
    }
    println!("native grouped branches: {vals} exact scalar outputs, {errors} exact structured errors, 3 native batch regions per workload; add-only region executes once");
}
#[cfg(feature = "vulkan")]
#[test]
#[ignore = "needs actual Vulkan ICD"]
fn grouped_native_branch_vulkan() {
    use aixr_pipeline_runtime::vmap::error_masks::branch::*;
    let gpu = aixr_vulkan::VulkanBackend::new(0, aixr_vulkan::AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, aixr_vulkan::AdapterKind::SoftwareCpu);
    }
    let (region, spec, inputs) = branch_fixture(30);
    let r = lower_branches(&region, &spec, true, true, Default::default())
        .unwrap()
        .execute_vulkan(&inputs, &gpu, 1 << 20)
        .unwrap();
    let (vals, errors) = check_branch_outputs(&r, &inputs);
    let dispatches = r
        .groups
        .iter()
        .map(|g| g.native_dispatches.unwrap())
        .sum::<u64>();
    assert!(dispatches > 0);
    println!("actual {:?} grouped branch scalar outputs={vals}, errors={errors}, {} real native groups, {dispatches} dispatches",gpu.info().kind,r.groups.len());
}
