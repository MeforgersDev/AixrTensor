use aixr_typed_graph::*;

fn constant(id: &str, shape: &[usize], data: Data) -> Input {
    Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype: data.dtype(),
        constant: Some(data),
    }
}
fn select_graph(left: Data, right: Data, mask: Data) -> Graph {
    Graph {
        version: 1,
        inputs: vec![
            constant("c", &[2, 1], mask),
            constant("a", &[1, 3], left),
            constant("b", &[], right),
        ],
        nodes: vec![Node {
            id: "out".into(),
            inputs: vec!["c".into(), "a".into(), "b".into()],
            op: Op::Select,
        }],
        outputs: vec!["out".into()],
    }
}
fn run(g: &Graph) -> Literal {
    let r = execute(g, &TensorSet::new(), &Limits::default()).unwrap();
    assert_eq!(r.device, "cpu:typed_native");
    assert!(!r.fallback_used);
    assert_eq!(r.executed_nodes, 1);
    assert_eq!(r.outputs["out"].shape, [2, 3]);
    r.outputs["out"].clone()
}
#[test]
fn exact_multidirectional_select_all_six_native_dtypes() {
    let mask = || Data::Bool(vec![true, false]);
    let g = select_graph(
        Data::I64(vec![i64::MIN, i64::MAX, 9_007_199_254_740_993]),
        Data::I64(vec![-9_007_199_254_740_993]),
        mask(),
    );
    let Data::I64(v) = run(&g).data else {
        panic!("wrong I64")
    };
    assert_eq!(
        v,
        vec![
            i64::MIN,
            i64::MAX,
            9_007_199_254_740_993,
            -9_007_199_254_740_993,
            -9_007_199_254_740_993,
            -9_007_199_254_740_993
        ]
    );
    let g = select_graph(
        Data::I32(vec![i32::MIN, i32::MAX, 16_777_217]),
        Data::I32(vec![-16_777_217]),
        mask(),
    );
    let Data::I32(v) = run(&g).data else {
        panic!("wrong I32")
    };
    assert_eq!(
        v,
        vec![
            i32::MIN,
            i32::MAX,
            16_777_217,
            -16_777_217,
            -16_777_217,
            -16_777_217
        ]
    );
    let g = select_graph(Data::U8(vec![0, 255, 1]), Data::U8(vec![128]), mask());
    let Data::U8(v) = run(&g).data else {
        panic!("wrong U8")
    };
    assert_eq!(v, vec![0, 255, 1, 128, 128, 128]);
    let g = select_graph(
        Data::Bool(vec![true, false, true]),
        Data::Bool(vec![false]),
        mask(),
    );
    let Data::Bool(v) = run(&g).data else {
        panic!("wrong Bool")
    };
    assert_eq!(v, vec![true, false, true, false, false, false]);
    let values = || {
        vec![
            FloatScalar::Number(-0.),
            FloatScalar::Special(SpecialFloat::Nan),
            FloatScalar::Special(SpecialFloat::NegativeInfinity),
        ]
    };
    for dtype in [DType::F32, DType::F64] {
        let (left, right) = if dtype == DType::F32 {
            (
                Data::F32(values()),
                Data::F32(vec![FloatScalar::Number(7.)]),
            )
        } else {
            (
                Data::F64(values()),
                Data::F64(vec![FloatScalar::Number(7.)]),
            )
        };
        let g = select_graph(left, right, mask());
        let (Data::F32(v) | Data::F64(v)) = run(&g).data else {
            panic!("wrong floating dtype")
        };
        assert_eq!(v[0].value().to_bits(), (-0f64).to_bits());
        assert!(v[1].value().is_nan());
        assert_eq!(v[2].value(), f64::NEG_INFINITY);
        assert!(v[3..].iter().all(|x| x.value() == 7.));
    }
}
#[test]
fn select_rejects_wrong_arity_dtype_shape_and_guard_before_next_node() {
    let mut g = select_graph(
        Data::I32(vec![1, 2, 3]),
        Data::I64(vec![4]),
        Data::Bool(vec![true, false]),
    );
    assert!(validate(&g, &Limits::default()).is_err());
    g.inputs[2] = constant("b", &[], Data::I32(vec![4]));
    g.inputs[0] = constant("c", &[2, 1], Data::I32(vec![0, 1]));
    assert!(validate(&g, &Limits::default()).is_err());
    g.inputs[0] = constant("c", &[2, 2], Data::Bool(vec![true, false, true, false]));
    assert!(validate(&g, &Limits::default()).is_err());
    g.inputs[0] = constant("c", &[2, 1], Data::Bool(vec![true, false]));
    g.nodes[0].inputs.pop();
    assert!(validate(&g, &Limits::default()).is_err());
    let mut g = Graph {
        version: 1,
        inputs: vec![constant(
            "input",
            &[2],
            Data::F64(vec![FloatScalar::Number(0.), FloatScalar::Number(1000.)]),
        )],
        nodes: vec![
            Node {
                id: "exp".into(),
                inputs: vec!["input".into()],
                op: Op::FloatUnary {
                    op: FloatUnary::Exp,
                },
            },
            Node {
                id: "guard".into(),
                inputs: vec!["exp".into()],
                op: Op::FloatAssertFinite,
            },
            Node {
                id: "mask".into(),
                inputs: vec!["guard".into(), "input".into()],
                op: Op::FloatBinary { op: Binary::Min },
            },
        ],
        outputs: vec!["mask".into()],
    };
    let err = execute(&g, &TensorSet::new(), &Limits::default()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "node guard: checked native finite guard failed at lane 1"
    );
    g.nodes[1].op = Op::FloatPowI { exponent: 1025 };
    assert!(validate(&g, &Limits::default()).is_err());
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires real Vulkan ICD"]
fn unsupported_native_cpu_variants_fail_vulkan_preflight_before_device_traffic() {
    use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
    let i = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devs = enumerate_devices().unwrap();
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(i, devs[i].uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    let g = select_graph(
        Data::I32(vec![1, 2, 3]),
        Data::I32(vec![4]),
        Data::Bool(vec![true, false]),
    );
    let selected = execute_vulkan(&g, &TensorSet::new(), &Limits::default(), &gpu, 4096).unwrap();
    assert!(!selected.fallback_used && selected.stats.dispatches > 0);
    assert_eq!(selected.outputs["out"].shape, [2, 3]);
    let Data::I32(values) = &selected.outputs["out"].data else {
        panic!("wrong native Select dtype")
    };
    assert_eq!(values, &[1, 2, 3, 4, 4, 4]);
    // These formerly unsupported F64 operations now have native kernels.
    for op in [FloatUnary::Tanh, FloatUnary::Sigmoid] {
        let g = Graph {
            version: 1,
            inputs: vec![constant(
                "x",
                &[5],
                Data::F64(
                    [-20.0, -2.0, 0.0, 1.0, 2.0]
                        .map(FloatScalar::Number)
                        .to_vec(),
                ),
            )],
            nodes: vec![Node {
                id: "y".into(),
                inputs: vec!["x".into()],
                op: Op::FloatUnary { op },
            }],
            outputs: vec!["y".into()],
        };
        let before = gpu.stats();
        if !gpu.info().shader_float64 || !gpu.info().shader_int64 {
            assert!(execute_vulkan(&g, &TensorSet::new(), &Limits::default(), &gpu, 4096).is_err());
            assert_eq!(gpu.stats(), before);
            continue;
        }
        let r = execute_vulkan(&g, &TensorSet::new(), &Limits::default(), &gpu, 4096).unwrap();
        assert!(!r.fallback_used && r.stats.dispatches > 0);
        let Data::F64(out) = &r.outputs["y"].data else {
            panic!("wrong native dtype")
        };
        for (value, x) in out.iter().zip([-20.0_f64, -2.0, 0.0, 1.0, 2.0]) {
            let expected = match op {
                FloatUnary::Tanh => x.tanh(),
                FloatUnary::Sigmoid => 1.0 / (1.0 + (-x).exp()),
                _ => unreachable!(),
            };
            assert!((value.value() - expected).abs() <= 2e-14);
        }
    }
    let before = gpu.stats();
    for op in [
        Op::FloatUnary {
            op: FloatUnary::Sin,
        },
        Op::FloatUnary {
            op: FloatUnary::Cos,
        },
        Op::FloatUnary {
            op: FloatUnary::Softplus,
        },
        Op::FloatPowI { exponent: 3 },
        Op::FloatUnaryChain {
            steps: vec![
                FloatUnaryStep::Unary {
                    op: FloatUnary::Sin,
                },
                FloatUnaryStep::Unary {
                    op: FloatUnary::Cos,
                },
            ],
        },
        Op::FloatAssertFinite,
    ] {
        let g = Graph {
            version: 1,
            inputs: vec![constant(
                "x",
                &[2],
                Data::F64(vec![FloatScalar::Number(1.), FloatScalar::Number(2.)]),
            )],
            nodes: vec![Node {
                id: "y".into(),
                inputs: vec!["x".into()],
                op,
            }],
            outputs: vec!["y".into()],
        };
        assert!(validate(&g, &Limits::default()).is_ok());
        assert!(execute_vulkan(&g, &TensorSet::new(), &Limits::default(), &gpu, 4096).is_err());
    }
    let qdq = Graph {
        version: 1,
        inputs: vec![
            constant(
                "x",
                &[2],
                Data::F32(vec![FloatScalar::Number(1.), FloatScalar::Number(2.)]),
            ),
            constant("scale", &[], Data::F32(vec![FloatScalar::Number(0.5)])),
            constant("zero", &[], Data::U8(vec![128])),
        ],
        nodes: vec![
            Node {
                id: "q".into(),
                inputs: vec!["x".into(), "scale".into(), "zero".into()],
                op: Op::QuantizeLinearU8 { axis: None },
            },
            Node {
                id: "dq".into(),
                inputs: vec!["q".into(), "scale".into(), "zero".into()],
                op: Op::DequantizeLinearU8 { axis: None },
            },
        ],
        outputs: vec!["dq".into()],
    };
    assert!(validate(&qdq, &Limits::default()).is_ok());
    assert!(execute_vulkan(&qdq, &TensorSet::new(), &Limits::default(), &gpu, 4096).is_err());
    assert_eq!(gpu.stats(), before, "rejected graph issued device traffic");
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    println!(
        "six exact Select values and ten F64 reference values (when advertised); strict unsupported CPU formula variants rejected before any Vulkan dispatch, adapter {:?}",
        gpu.info().kind
    );
}

#[test]
fn finite_guard_scans_actual_logical_views_without_materialization() {
    let t = aixr_core::Tensor::from_f64(vec![1., 2., f64::INFINITY, 4., f64::NAN, 6.], &[2, 3])
        .unwrap();
    assert_eq!(t.first_non_finite(), Some(2));
    let transposed = t.permute(&[1, 0]).unwrap();
    assert_eq!(transposed.first_non_finite(), Some(3));
    let single = aixr_core::Tensor::from_f32(vec![f32::NEG_INFINITY], &[]).unwrap();
    assert_eq!(
        single.broadcast_to(&[2, 3]).unwrap().first_non_finite(),
        Some(0)
    );
    assert_eq!(
        single.broadcast_to(&[0, 3]).unwrap().first_non_finite(),
        None
    );
}
