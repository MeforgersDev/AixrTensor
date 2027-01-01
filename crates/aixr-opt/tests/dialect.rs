use aixr_opt::dialect::*;
use aixr_typed_graph as t;
use std::{collections::BTreeMap, sync::atomic::AtomicBool};
fn ty(dtype: t::DType, shape: &[usize]) -> ValueType {
    ValueType {
        dtype,
        shape: shape.to_vec(),
    }
}
fn arg(id: &str, ty: &ValueType) -> Argument {
    Argument {
        id: id.into(),
        ty: ty.clone(),
    }
}
fn ids(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| (*s).into()).collect()
}
fn lit_i32(v: &[i32]) -> t::BinaryLiteral {
    t::BinaryLiteral {
        shape: vec![v.len()],
        dtype: t::DType::I32,
        bytes: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}
fn lit_bool(x: bool) -> t::BinaryLiteral {
    t::BinaryLiteral {
        shape: vec![],
        dtype: t::DType::Bool,
        bytes: vec![u8::from(x)],
    }
}
fn read_i32(v: &t::BinaryLiteral) -> Vec<i32> {
    v.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| i32::from_le_bytes(*x))
        .collect()
}
fn no() -> AtomicBool {
    AtomicBool::new(false)
}
fn bin_graph(dtype: t::DType, n: usize, op: t::IntegerBinary, overflow: t::Overflow) -> t::Graph {
    t::Graph {
        version: 1,
        inputs: vec![
            t::Input {
                id: "__dialect_cast_0".into(),
                shape: vec![n],
                dtype,
                constant: None,
            },
            t::Input {
                id: "rhs".into(),
                shape: vec![n],
                dtype,
                constant: None,
            },
        ],
        nodes: vec![t::Node {
            id: "result".into(),
            inputs: ids(&["__dialect_cast_0", "rhs"]),
            op: t::Op::IntegerBinary { op, overflow },
        }],
        outputs: ids(&["result"]),
    }
}
fn binary_region(n: usize, dtype: t::DType, op: t::IntegerBinary, overflow: t::Overflow) -> Region {
    let v = ty(dtype, &[n]);
    let b = ty(t::DType::Bool, &[]);
    Region {
        args: vec![arg("x", &v), arg("y", &v), arg("inner", &b)],
        ops: vec![RegionOp::Compute {
            graph: bin_graph(dtype, n, op, overflow),
            args: ids(&["x", "y"]),
            results: ids(&["out"]),
        }],
        yields: ids(&["out", "y", "inner"]),
        result_types: vec![v.clone(), v, b],
    }
}
fn nested(n: usize, iterations: u32) -> Module {
    let v = ty(t::DType::I32, &[n]);
    let b = ty(t::DType::Bool, &[]);
    let params = vec![arg("x", &v), arg("y", &v), arg("inner", &b)];
    let rtypes = vec![v.clone(), v.clone(), b.clone()];
    let pass = ids(&["x", "y", "inner"]);
    let outputs = ids(&["out", "ret_y", "ret_inner"]);
    let body = Region {
        args: params.clone(),
        ops: vec![RegionOp::If {
            condition: "inner".into(),
            then_region: "add".into(),
            else_region: "min".into(),
            args: pass.clone(),
            results: outputs.clone(),
        }],
        yields: outputs.clone(),
        result_types: rtypes.clone(),
    };
    let callable = Region {
        args: params.clone(),
        ops: vec![RegionOp::Call {
            callee: "body".into(),
            args: pass.clone(),
            results: outputs.clone(),
        }],
        yields: outputs.clone(),
        result_types: rtypes.clone(),
    };
    let loop_region = Region {
        args: params.clone(),
        ops: vec![RegionOp::Loop {
            iterations,
            body: "callable".into(),
            args: pass.clone(),
            results: outputs.clone(),
        }],
        yields: outputs.clone(),
        result_types: rtypes.clone(),
    };
    let mut main_args = params;
    main_args.push(arg("outer", &b));
    let main = Region {
        args: main_args,
        ops: vec![RegionOp::If {
            condition: "outer".into(),
            then_region: "loop".into(),
            else_region: "rejecting".into(),
            args: pass,
            results: outputs.clone(),
        }],
        yields: outputs,
        result_types: rtypes,
    };
    Module {
        regions: BTreeMap::from([
            ("main".into(), main),
            ("loop".into(), loop_region),
            ("callable".into(), callable),
            ("body".into(), body),
            (
                "add".into(),
                binary_region(
                    n,
                    t::DType::I32,
                    t::IntegerBinary::Add,
                    t::Overflow::Wrapping,
                ),
            ),
            (
                "min".into(),
                binary_region(
                    n,
                    t::DType::I32,
                    t::IntegerBinary::Min,
                    t::Overflow::Checked,
                ),
            ),
            (
                "rejecting".into(),
                binary_region(
                    n,
                    t::DType::I32,
                    t::IntegerBinary::Div,
                    t::Overflow::Checked,
                ),
            ),
        ]),
        entries: ids(&["main"]),
    }
}
fn preserve() -> ConversionTarget {
    ConversionTarget {
        integer_boundary: IntegerBoundary::Preserve,
        ..Default::default()
    }
}
fn seed_next(seed: &mut u64) -> i32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 32) as i32
}
#[test]
fn real_nested_if_loop_call_widened_vs_source_and_independent_oracle() {
    let mut comparisons = 0;
    let mut native_calls = 0;
    let mut seed = 1812u64;
    for n in [0, 1, 3, 17, 64] {
        for iterations in [0, 1, 4] {
            let module = nested(n, iterations);
            let old = serde_json::to_vec(&module).unwrap();
            let baseline = legalize(&module, &preserve(), &DialectLimits::default()).unwrap();
            let compiled = legalize(
                &module,
                &ConversionTarget::default(),
                &DialectLimits::default(),
            )
            .unwrap();
            assert_eq!(old, serde_json::to_vec(&module).unwrap());
            assert_eq!(
                compiled.report().source_effect_order,
                compiled.report().committed_effect_order
            );
            assert_eq!(compiled.report().signatures.len(), 7);
            for s in &compiled.report().signatures {
                assert!(s
                    .converted_args
                    .iter()
                    .all(|v| !matches!(v.dtype, t::DType::I32 | t::DType::U8)));
                assert!(s
                    .converted_results
                    .iter()
                    .all(|v| !matches!(v.dtype, t::DType::I32 | t::DType::U8)));
            }
            let graphs = compiled.native_graphs();
            assert_eq!(graphs["min:0"].nodes.len(), 1);
            assert_eq!(graphs["add:0"].nodes.len(), 4);
            assert!(
                !compiled
                    .report()
                    .attempts
                    .iter()
                    .find(|a| a.region == "add" && a.pattern == Pattern::WideNative)
                    .unwrap()
                    .accepted
            );
            for case in 0..12 {
                let x = (0..n)
                    .map(|i| {
                        if i % 5 == 0 {
                            i32::MAX
                        } else {
                            seed_next(&mut seed)
                        }
                    })
                    .collect::<Vec<_>>();
                let y = (0..n)
                    .map(|i| if i % 5 == 0 { 1 } else { seed_next(&mut seed) })
                    .collect::<Vec<_>>();
                let inner = case % 2 == 0;
                let outer = case % 3 != 0;
                let args = vec![lit_i32(&x), lit_i32(&y), lit_bool(inner), lit_bool(outer)];
                let old = baseline.execute("main", args.clone(), &no()).unwrap();
                let new = compiled.execute("main", args, &no()).unwrap();
                let expected = x
                    .iter()
                    .zip(&y)
                    .map(|(&x, &y)| {
                        if outer {
                            (0..iterations).fold(x, |v, _| {
                                if inner {
                                    v.wrapping_add(y)
                                } else {
                                    v.min(y)
                                }
                            })
                        } else {
                            x / y
                        }
                    })
                    .collect::<Vec<_>>();
                assert_eq!(new.outputs, old.outputs);
                assert_eq!(read_i32(&new.outputs[0]), expected);
                assert_eq!(read_i32(&new.outputs[1]), y);
                assert_eq!(new.outputs[2], lit_bool(inner));
                assert_eq!(
                    new.trace.loop_iterations,
                    if outer { u64::from(iterations) } else { 0 }
                );
                assert_eq!(
                    new.trace.branch_decisions.len(),
                    if outer { 1 + iterations as usize } else { 1 }
                );
                comparisons += 2 * n + 1;
                native_calls += new.trace.native_invocations;
            }
        }
    }
    println!("nested typed native parity: {comparisons} exact scalar outputs, {native_calls} real native graph/cast invocations");
}
#[test]
fn late_candidate_rollback_preserves_generated_ids_bindings_and_values() {
    let module = Module {
        regions: BTreeMap::from([(
            "min".into(),
            binary_region(
                4,
                t::DType::I32,
                t::IntegerBinary::Min,
                t::Overflow::Checked,
            ),
        )]),
        entries: ids(&["min"]),
    };
    let initial = serde_json::to_vec(&module).unwrap();
    let target = ConversionTarget {
        prefer_source_materialization: true,
        ..Default::default()
    };
    let unrestricted = legalize(&module, &target, &DialectLimits::default()).unwrap();
    assert_eq!(unrestricted.native_graphs()["min:0"].nodes.len(), 4);
    let mut limits = DialectLimits::default();
    limits.native.max_nodes = 2;
    let fallback = legalize(&module, &target, &limits).unwrap();
    assert_eq!(fallback.report().attempts.len(), 2);
    let a = &fallback.report().attempts[0];
    assert_eq!(a.pattern, Pattern::SourceMaterialization);
    assert!(!a.accepted);
    assert_eq!(
        a.generated_ids,
        ids(&["__dialect_cast_1", "__dialect_cast_2", "__dialect_cast_3"])
    );
    let b = &fallback.report().attempts[1];
    assert!(b.accepted);
    assert_eq!(b.pattern, Pattern::WideNative);
    assert!(b.generated_ids.is_empty());
    let graph = fallback.native_graphs()["min:0"];
    assert_eq!(graph.nodes.len(), 1);
    assert_eq!(graph.nodes[0].inputs, ids(&["__dialect_cast_0", "rhs"]));
    assert_eq!(serde_json::to_vec(&module).unwrap(), initial);
    let args = vec![
        lit_i32(&[i32::MIN, -1, 0, i32::MAX]),
        lit_i32(&[0, -7, 1, i32::MAX]),
        lit_bool(true),
    ];
    let old = legalize(&module, &preserve(), &DialectLimits::default())
        .unwrap()
        .execute("min", args.clone(), &no())
        .unwrap();
    assert_eq!(
        unrestricted
            .execute("min", args.clone(), &no())
            .unwrap()
            .outputs,
        old.outputs
    );
    assert_eq!(
        fallback
            .execute("min", args.clone(), &no())
            .unwrap()
            .outputs,
        old.outputs
    );
    let illegal = ConversionTarget {
        forbidden_native_ops: ["integer_binary".to_owned()].into_iter().collect(),
        ..target
    };
    let error = legalize(&module, &illegal, &DialectLimits::default())
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("no legal pattern"));
    assert!(error.contains("target rejects native opcode"));
    assert_eq!(serde_json::to_vec(&module).unwrap(), initial);
    assert_eq!(
        fallback.execute("min", args, &no()).unwrap().outputs,
        old.outputs
    );
}
#[test]
fn branch_laziness_checked_failures_zero_trip_and_cancellation() {
    let module = nested(2, 4);
    let baseline = legalize(&module, &preserve(), &DialectLimits::default()).unwrap();
    let converted = legalize(
        &module,
        &ConversionTarget::default(),
        &DialectLimits::default(),
    )
    .unwrap();
    let args = vec![
        lit_i32(&[i32::MAX, i32::MIN]),
        lit_i32(&[1, 0]),
        lit_bool(true),
        lit_bool(true),
    ];
    assert_eq!(
        converted
            .execute("main", args.clone(), &no())
            .unwrap()
            .outputs,
        baseline
            .execute("main", args.clone(), &no())
            .unwrap()
            .outputs
    );
    let mut fail = args.clone();
    fail[3] = lit_bool(false);
    let a = baseline
        .execute("main", fail.clone(), &no())
        .err()
        .unwrap()
        .to_string();
    let b = converted
        .execute("main", fail, &no())
        .err()
        .unwrap()
        .to_string();
    assert_eq!(a, b);
    assert!(a.contains("division") || a.contains("divide"));
    assert!(converted
        .execute("main", args.clone(), &AtomicBool::new(true))
        .is_err());
    let limits = DialectLimits {
        max_trip_count: 3,
        ..Default::default()
    };
    assert!(legalize(&module, &ConversionTarget::default(), &limits).is_err());
    let limits = DialectLimits {
        max_expanded_invocations: 3,
        ..Default::default()
    };
    assert!(legalize(&module, &ConversionTarget::default(), &limits).is_err());
    let zero = legalize(
        &nested(2, 0),
        &ConversionTarget::default(),
        &DialectLimits::default(),
    )
    .unwrap()
    .execute("main", args.clone(), &no())
    .unwrap();
    assert_eq!(zero.outputs[0], args[0]);
    assert_eq!(zero.trace.loop_iterations, 0);
    let strict = ConversionTarget {
        allow_source_materialization: false,
        ..Default::default()
    };
    assert!(legalize(&module, &strict, &DialectLimits::default()).is_err());
}
#[test]
fn malformed_recursive_and_signature_legality() {
    let mut module = nested(3, 1);
    module.regions.get_mut("callable").unwrap().ops[0] = RegionOp::Call {
        callee: "callable".into(),
        args: ids(&["x", "y", "inner"]),
        results: ids(&["out", "ret_y", "ret_inner"]),
    };
    assert!(legalize(
        &module,
        &ConversionTarget::default(),
        &DialectLimits::default()
    )
    .err()
    .unwrap()
    .to_string()
    .contains("recursive"));
    let mut module = nested(3, 1);
    module.regions.get_mut("body").unwrap().result_types[0].dtype = t::DType::I64;
    assert!(legalize(
        &module,
        &ConversionTarget::default(),
        &DialectLimits::default()
    )
    .is_err());
    let target = ConversionTarget {
        allow_if: false,
        ..Default::default()
    };
    assert!(legalize(&nested(3, 1), &target, &DialectLimits::default()).is_err());
    let target = ConversionTarget {
        allow_call: false,
        ..Default::default()
    };
    assert!(legalize(&nested(3, 1), &target, &DialectLimits::default()).is_err());
    let target = ConversionTarget {
        allow_loop: false,
        ..Default::default()
    };
    assert!(legalize(&nested(3, 1), &target, &DialectLimits::default()).is_err());
}
#[test]
fn u8_wrapping_and_all_float_payload_identity() {
    let module = Module {
        regions: BTreeMap::from([(
            "u8".into(),
            binary_region(
                256,
                t::DType::U8,
                t::IntegerBinary::Add,
                t::Overflow::Wrapping,
            ),
        )]),
        entries: ids(&["u8"]),
    };
    let compiled = legalize(
        &module,
        &ConversionTarget::default(),
        &DialectLimits::default(),
    )
    .unwrap();
    let baseline = legalize(&module, &preserve(), &DialectLimits::default()).unwrap();
    for value in 0..=u8::MAX {
        let bytes = (0..=u8::MAX).collect::<Vec<_>>();
        let args = vec![
            t::BinaryLiteral {
                shape: vec![256],
                dtype: t::DType::U8,
                bytes: bytes.clone(),
            },
            t::BinaryLiteral {
                shape: vec![256],
                dtype: t::DType::U8,
                bytes: vec![value; 256],
            },
            lit_bool(false),
        ];
        let result = compiled.execute("u8", args.clone(), &no()).unwrap();
        assert_eq!(
            result.outputs,
            baseline.execute("u8", args, &no()).unwrap().outputs
        );
        assert_eq!(
            result.outputs[0].bytes,
            bytes
                .iter()
                .map(|x| x.wrapping_add(value))
                .collect::<Vec<_>>()
        );
    }
    for dtype in [t::DType::F32, t::DType::F64, t::DType::I64, t::DType::Bool] {
        let v = ty(dtype, &[4]);
        let region = Region {
            args: vec![arg("x", &v)],
            ops: vec![RegionOp::Compute {
                graph: t::Graph {
                    version: 1,
                    inputs: vec![t::Input {
                        id: "x".into(),
                        shape: vec![4],
                        dtype,
                        constant: None,
                    }],
                    nodes: vec![],
                    outputs: ids(&["x"]),
                },
                args: ids(&["x"]),
                results: ids(&["out"]),
            }],
            yields: ids(&["out"]),
            result_types: vec![v],
        };
        let module = Module {
            regions: BTreeMap::from([("id".into(), region)]),
            entries: ids(&["id"]),
        };
        let compiled = legalize(
            &module,
            &ConversionTarget::default(),
            &DialectLimits::default(),
        )
        .unwrap();
        let bytes = match dtype {
            t::DType::F32 => [0x7f800001u32, 0x80000000, 0x7fc12345, 1]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            t::DType::F64 => [
                0x7ff0000000000001u64,
                0x8000000000000000,
                0x7ff8000000012345,
                1,
            ]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect(),
            t::DType::I64 => [i64::MIN, i64::MAX, 0, -1]
                .into_iter()
                .flat_map(i64::to_le_bytes)
                .collect(),
            t::DType::Bool => vec![0, 1, 1, 0],
            _ => unreachable!(),
        };
        let value = t::BinaryLiteral {
            shape: vec![4],
            dtype,
            bytes,
        };
        assert_eq!(
            compiled
                .execute("id", vec![value.clone()], &no())
                .unwrap()
                .outputs,
            vec![value]
        );
    }
    println!("all 65,536 independent U8 wrapping sums and full source tuple parity, exact IEEE/I64/Bool identity payloads");
}

#[test]
fn independently_selected_signature_maps_and_widened_constant() {
    let shape = vec![4];
    let v = ty(t::DType::U8, &shape);
    let graph = t::Graph {
        version: 1,
        inputs: vec![
            t::Input {
                id: "x".into(),
                shape: shape.clone(),
                dtype: t::DType::U8,
                constant: None,
            },
            t::Input {
                id: "cap".into(),
                shape: shape.clone(),
                dtype: t::DType::U8,
                constant: Some(t::Data::U8(vec![1, 200, 0, 255])),
            },
        ],
        nodes: vec![t::Node {
            id: "y".into(),
            inputs: ids(&["x", "cap"]),
            op: t::Op::IntegerBinary {
                op: t::IntegerBinary::Min,
                overflow: t::Overflow::Checked,
            },
        }],
        outputs: ids(&["y"]),
    };
    let r = Region {
        args: vec![arg("x", &v)],
        ops: vec![RegionOp::Compute {
            graph,
            args: ids(&["x"]),
            results: ids(&["y"]),
        }],
        yields: ids(&["y"]),
        result_types: vec![v],
    };
    let module = Module {
        regions: BTreeMap::from([("cap".into(), r)]),
        entries: ids(&["cap"]),
    };
    let bytes = serde_json::to_vec(&module).unwrap();
    let module = parse_module(&bytes, &DialectLimits::default()).unwrap();
    assert!(parse_module(
        &bytes,
        &DialectLimits {
            max_module_bytes: 1,
            ..Default::default()
        }
    )
    .is_err());
    for (map, dtype) in [
        (IntegerBoundary::Preserve, t::DType::U8),
        (IntegerBoundary::WideI64, t::DType::I64),
        (IntegerBoundary::U8ToI32, t::DType::I32),
        (IntegerBoundary::U8ToI64, t::DType::I64),
        (IntegerBoundary::I32ToI64, t::DType::U8),
    ] {
        let target = ConversionTarget {
            integer_boundary: map,
            ..Default::default()
        };
        let compiled = legalize(&module, &target, &DialectLimits::default()).unwrap();
        assert_eq!(
            compiled.report().signatures[0].converted_args[0].dtype,
            dtype
        );
        assert_eq!(compiled.native_graphs()["cap:0"].inputs[1].dtype, dtype);
        let args = vec![t::BinaryLiteral {
            shape: shape.clone(),
            dtype: t::DType::U8,
            bytes: vec![2, 201, 254, 127],
        }];
        assert_eq!(
            compiled.execute("cap", args, &no()).unwrap().outputs[0].bytes,
            vec![1, 200, 0, 127]
        );
    }
}
