use aixr_formula_compiler::{
    graph_tensor as tg, parse_formula, CompileOptions, FormulaError, InputSpec, Limits, Type, Value,
};
use aixr_runtime::{Runtime, RuntimeConfig};
use std::time::Duration;
fn f32s(shape: &[usize], values: &[f32]) -> tg::Literal {
    tg::Literal {
        shape: shape.to_vec(),
        data: tg::Data::F32(
            values
                .iter()
                .map(|x| tg::FloatScalar::Number(f64::from(*x)))
                .collect(),
        ),
    }
}
fn f64s(shape: &[usize], values: &[f64]) -> tg::Literal {
    tg::Literal {
        shape: shape.to_vec(),
        data: tg::Data::F64(values.iter().map(|x| tg::FloatScalar::Number(*x)).collect()),
    }
}
fn bools(shape: &[usize], values: &[bool]) -> tg::Literal {
    tg::Literal {
        shape: shape.to_vec(),
        data: tg::Data::Bool(values.to_vec()),
    }
}
fn scalar_values(l: &tg::Literal) -> Vec<Value> {
    match &l.data {
        tg::Data::F32(v) => v.iter().map(|x| Value::f32(x.value() as f32)).collect(),
        tg::Data::F64(v) => v.iter().map(|x| Value::f64(x.value())).collect(),
        tg::Data::Bool(v) => v.iter().map(|x| Value::boolean(*x)).collect(),
        _ => panic!("unexpected formula dtype"),
    }
}
#[test]
fn failed_native_guard_stops_before_actual_later_dispatch_and_returns_no_partial_outputs() {
    for (expr, bad) in [
        ("select(flag,1,log(x))", -1.),
        ("min(exp(x),1)", 1000.),
        ("sqrt(x)>0", -1.),
        ("select(flag,true,1/x>0)", -0.),
        ("f32(x)>0f32", 1e300),
        ("select(flag,5,powi(x,-3))", 0.),
    ] {
        let src = format!("{expr}; sin(y)+cos(y)+tanh(y)+exp(y); sigmoid(y)+softplus(y); y*y");
        let p = parse_formula(
            &src,
            vec![
                InputSpec::new("x", Type::F64),
                InputSpec::new("y", Type::F64),
                InputSpec::new("flag", Type::Bool),
            ],
            Limits::default(),
        )
        .unwrap()
        .compile(
            CompileOptions {
                cse: false,
                constant_fold: false,
                ..Default::default()
            },
            Limits::default(),
        )
        .unwrap();
        let plan = p.lower_typed_graph(&[3], &Default::default()).unwrap();
        let feeds = |x: f64| {
            vec![
                f64s(&[3], &[1., x, 2.]),
                f64s(&[3], &[0.25, 0.5, 0.75]),
                bools(&[3], &[true, true, true]),
            ]
        };
        let bad_attempt = plan.execute_observed(feeds(bad));
        assert!(
            matches!(bad_attempt.result, Err(FormulaError::Domain { .. })),
            "{expr}"
        );
        let progress = bad_attempt.progress;
        assert_eq!(progress.attempted_nodes, progress.completed_nodes + 1);
        assert_eq!(
            progress.events.len(),
            progress.attempted_nodes + progress.completed_nodes
        );
        let last = progress.events.last().unwrap();
        let tg::NodeEvent::Started { node: failed } = last else {
            panic!("failed guard completed")
        };
        assert!(failed.starts_with("guard_"));
        assert!(progress.attempted_nodes < plan.graph().nodes.len());
        let good = plan.execute_observed(feeds(1.));
        assert_eq!(
            good.result.as_ref().unwrap().executed_nodes,
            plan.graph().nodes.len()
        );
        assert_eq!(good.progress.attempted_nodes, plan.graph().nodes.len());
        assert_eq!(good.progress.completed_nodes, plan.graph().nodes.len());
        assert_eq!(
            progress.events[..progress.events.len() - 1],
            good.progress.events[..progress.events.len() - 1]
        );
        assert_eq!(last, &good.progress.events[progress.events.len() - 1]);
        println!("actual native guard case {expr}: attempted {}/{} nodes, completed {}, failed at {failed}",progress.attempted_nodes,good.progress.attempted_nodes,progress.completed_nodes);
        let absent = plan.execute_observed(vec![]);
        assert!(absent.result.is_err());
        assert_eq!(absent.progress.attempted_nodes, 0);
        // The production session path uses the same dispatch implementation,
        // not a second scalar evaluator. It also rejects the failing job,
        // then accepts a later valid job without stale partial output.
        let runtime = Runtime::new(RuntimeConfig::bounded(1024 * 1024 * 8, 2)).unwrap();
        let session = plan
            .open(
                &runtime,
                tg::SessionConfig {
                    workers: tg::WorkerConfig {
                        workers: 1,
                        queue_capacity: 4,
                    },
                    max_inflight_jobs: 4,
                    max_inflight_logical_bytes: 1024 * 1024,
                },
            )
            .unwrap();
        let bad_job = session.submit(feeds(bad)).unwrap();
        assert!(matches!(
            session.collect(bad_job, Duration::from_secs(10)),
            Err(FormulaError::Domain { .. })
        ));
        let good_job = session.submit(feeds(1.)).unwrap();
        let output = session.collect(good_job, Duration::from_secs(10)).unwrap();
        assert_eq!(
            output.outputs.iter().map(scalar_values).collect::<Vec<_>>(),
            good.result
                .unwrap()
                .outputs
                .iter()
                .map(scalar_values)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn native_transcendentals_and_eager_select_all_formula_types_against_independent_math() {
    let x64 = [
        -1024., -20., -3.25, -1., -0., 0., 0.125, 0.75, 1., 3.25, 20., 1024.,
    ];
    let x32 = x64.map(|x| x as f32);
    let flags = [
        true, false, true, false, true, false, true, false, true, false, true, false,
    ];
    let src="sin(x);cos(x);tanh(x);sigmoid(x);softplus(x);powi(x,3);select(flag,x,-x);select(flag,true,false);select(flag,f64(x),-f64(x));select(flag,f32(x),-f32(x))";
    let mut exact = 0;
    for (dtype, x) in [
        (Type::F32, f32s(&[3, 4], &x32)),
        (Type::F64, f64s(&[3, 4], &x64)),
    ] {
        let spec = parse_formula(
            src,
            vec![
                InputSpec::new("x", dtype),
                InputSpec::new("flag", Type::Bool),
            ],
            Limits::default(),
        )
        .unwrap();
        let p = spec.compile(Default::default(), Limits::default()).unwrap();
        let baseline = spec
            .compile(
                CompileOptions {
                    cse: false,
                    constant_fold: false,
                    ..Default::default()
                },
                Limits::default(),
            )
            .unwrap();
        let plan = p.lower_typed_graph(&[3, 4], &Default::default()).unwrap();
        let base = baseline
            .lower_typed_graph(&[3, 4], &Default::default())
            .unwrap();
        let output = plan
            .execute(vec![x.clone(), bools(&[3, 4], &flags)])
            .unwrap();
        let old = base.execute(vec![x, bools(&[3, 4], &flags)]).unwrap();
        let outputs = output.outputs.iter().map(scalar_values).collect::<Vec<_>>();
        assert_eq!(
            outputs,
            old.outputs.iter().map(scalar_values).collect::<Vec<_>>()
        );
        for i in 0..x64.len() {
            let (x, f) = (x64[i], flags[i]);
            let expected = if dtype == Type::F32 {
                let y = x as f32;
                let sigmoid = if y >= 0. {
                    1. / (1. + (-y).exp())
                } else {
                    let e = y.exp();
                    e / (1. + e)
                };
                let softplus = if y > 0. {
                    y + (-y).exp().ln_1p()
                } else {
                    y.exp().ln_1p()
                };
                vec![
                    Value::f32(y.sin()),
                    Value::f32(y.cos()),
                    Value::f32(y.tanh()),
                    Value::f32(sigmoid),
                    Value::f32(softplus),
                    Value::f32(y.powi(3)),
                    Value::f32(if f { y } else { -y }),
                    Value::boolean(f),
                    Value::f64(if f { x } else { -x }),
                    Value::f32(if f { y } else { -y }),
                ]
            } else {
                let sigmoid = if x >= 0. {
                    1. / (1. + (-x).exp())
                } else {
                    let e = x.exp();
                    e / (1. + e)
                };
                let softplus = if x > 0. {
                    x + (-x).exp().ln_1p()
                } else {
                    x.exp().ln_1p()
                };
                vec![
                    Value::f64(x.sin()),
                    Value::f64(x.cos()),
                    Value::f64(x.tanh()),
                    Value::f64(sigmoid),
                    Value::f64(softplus),
                    Value::f64(x.powi(3)),
                    Value::f64(if f { x } else { -x }),
                    Value::boolean(f),
                    Value::f64(if f { x } else { -x }),
                    Value::f32(if f { x as f32 } else { -(x as f32) }),
                ]
            };
            let inputs = [
                if dtype == Type::F32 {
                    Value::f32(x as f32)
                } else {
                    Value::f64(x)
                },
                Value::boolean(f),
            ];
            let scalar = p.evaluate(&inputs).unwrap();
            let actual = outputs.iter().map(|col| col[i]).collect::<Vec<_>>();
            assert_eq!(actual, scalar, "scalar/native discrepancy");
            assert_eq!(
                actual, expected,
                "independent primitive oracle {dtype:?} at {x}"
            );
            exact += actual.len();
        }
    }
    println!("actual native formula all three types, optimized/unoptimized and independent stable primitives: {exact} exact outputs");
}
