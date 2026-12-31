use aixr_formula_compiler::{
    graph_tensor as tg, parse_formula, CompileOptions, CompiledFormula, DomainPolicy, FormulaError,
    InputSpec, Interval, Limits, Result, Type, Value,
};
use aixr_runtime::{Runtime, RuntimeConfig};
use std::time::Duration;

fn compile(source: &str, inputs: Vec<InputSpec>) -> Result<CompiledFormula> {
    parse_formula(source, inputs, Limits::default())?.compile(Default::default(), Limits::default())
}
fn input(name: &str, ty: Type) -> InputSpec {
    InputSpec::new(name, ty)
}
fn f32s(shape: &[usize], a: &[f32]) -> tg::Literal {
    tg::Literal {
        shape: shape.to_vec(),
        data: tg::Data::F32(
            a.iter()
                .map(|&x| tg::FloatScalar::Number(f64::from(x)))
                .collect(),
        ),
    }
}
fn f64s(shape: &[usize], a: &[f64]) -> tg::Literal {
    tg::Literal {
        shape: shape.to_vec(),
        data: tg::Data::F64(a.iter().map(|&x| tg::FloatScalar::Number(x)).collect()),
    }
}
fn bools(shape: &[usize], a: &[bool]) -> tg::Literal {
    tg::Literal {
        shape: shape.to_vec(),
        data: tg::Data::Bool(a.to_vec()),
    }
}
fn values(l: &tg::Literal) -> Vec<Value> {
    match &l.data {
        tg::Data::F32(v) => v.iter().map(|x| Value::f32(x.value() as f32)).collect(),
        tg::Data::F64(v) => v.iter().map(|x| Value::f64(x.value())).collect(),
        tg::Data::Bool(v) => v.iter().map(|&x| Value::boolean(x)).collect(),
        _ => panic!("unexpected dtype"),
    }
}
fn rows_to_columns(rows: &[Vec<Value>]) -> Vec<Vec<Value>> {
    (0..rows[0].len())
        .map(|i| rows.iter().map(|r| r[i]).collect())
        .collect()
}
fn session_cfg(max: usize) -> tg::SessionConfig {
    tg::SessionConfig {
        workers: tg::WorkerConfig {
            workers: 1,
            queue_capacity: max.max(1),
        },
        max_inflight_jobs: max,
        max_inflight_logical_bytes: 1024 * 1024,
    }
}

#[test]
fn actual_typed_graph_matches_independent_f32_f64_math_and_cse() -> Result<()> {
    let shape = [8, 9];
    let x: Vec<_> = (0..72).map(|i| (i as f32 - 37.) / 8.).collect();
    let y: Vec<_> = (0..72).map(|i| 1. + (i % 13) as f32 / 16.).collect();
    let flags: Vec<_> = (0..72).map(|i| i % 3 == 0).collect();
    let p = compile(
        "(x*x+y)*(x*x+y);x*x+y;log(y)+sqrt(y);min(x,y);max(x,y);relu(-x);abs(x);exp(x/8f32);select(flag,x>y,!(x==y));f64(x+y);x*x+y",
        vec![input("x", Type::F32), input("y", Type::F32), input("flag", Type::Bool)],
    )?;
    assert!(p.stats().cse_hits > 3);
    let plan = p.lower_typed_graph(&shape, &Default::default())?;
    assert!(plan.graph().outputs.len() <= p.outputs().len());
    assert!(plan.observation_count() > p.outputs().len());
    let out = plan.execute(vec![
        f32s(&shape, &x),
        f32s(&shape, &y),
        bools(&shape, &flags),
    ])?;
    assert_eq!(out.device, "cpu:typed_native");
    assert!(!out.fallback_used);
    assert_eq!(out.executed_nodes, plan.graph().nodes.len());
    assert_eq!(out.validated_scalar_work, plan.estimated_scalar_work());
    assert!(out.validated_scalar_work > 72);
    assert_eq!(out.outputs.len(), 11);
    for t in &out.outputs {
        assert_eq!(t.shape, shape);
    }
    let actual: Vec<_> = out.outputs.iter().map(values).collect();
    let mut independent = Vec::new();
    for i in 0..x.len() {
        let (a, b) = (x[i], y[i]);
        let s = a * a + b;
        independent.push(vec![
            Value::f32(s * s),
            Value::f32(s),
            Value::f32(b.ln() + b.sqrt()),
            Value::f32(a.min(b)),
            Value::f32(a.max(b)),
            Value::f32((-a).max(0.)),
            Value::f32(a.abs()),
            Value::f32((a / 8.).exp()),
            Value::boolean(if flags[i] { a > b } else { a != b }),
            Value::f64(f64::from(a + b)),
            Value::f32(s),
        ]);
    }
    assert_eq!(actual, rows_to_columns(&independent));
    let rows = x
        .iter()
        .zip(&y)
        .zip(&flags)
        .map(|((&a, &b), &f)| vec![Value::f32(a), Value::f32(b), Value::boolean(f)])
        .collect::<Vec<_>>();
    assert_eq!(actual, rows_to_columns(&p.evaluate_batch(&rows)?));
    // Same operations in F64, including explicit round-to-F32 cast.
    let p64 = compile(
        "f32(x*x+y);log(y)+sqrt(y);exp(x/8);x<=y;x>=y;x==y;flag==true",
        vec![
            input("x", Type::F64),
            input("y", Type::F64),
            input("flag", Type::Bool),
        ],
    )?;
    let plan64 = p64.lower_typed_graph(&shape, &Default::default())?;
    let x64: Vec<_> = x.iter().map(|&x| f64::from(x)).collect();
    let y64: Vec<_> = y.iter().map(|&x| f64::from(x)).collect();
    let r = plan64.execute(vec![
        f64s(&shape, &x64),
        f64s(&shape, &y64),
        bools(&shape, &flags),
    ])?;
    let scalar = x64
        .iter()
        .zip(&y64)
        .zip(&flags)
        .map(|((&a, &b), &f)| vec![Value::f64(a), Value::f64(b), Value::boolean(f)])
        .collect::<Vec<_>>();
    assert_eq!(
        r.outputs.iter().map(values).collect::<Vec<_>>(),
        rows_to_columns(&p64.evaluate_batch(&scalar)?)
    );
    println!("actual native typed graph CSE & mathematical parity: {} F32/mixed and {} F64/mixed scalars",72*11,72*7);
    Ok(())
}

#[test]
fn signed_zero_rounding_scalar_empty_constant_and_repeated_ports() -> Result<()> {
    let plan = compile(
        "min(x,y);max(x,y);relu(x);-x;sqrt(x);x",
        vec![input("x", Type::F64), input("y", Type::F64)],
    )?
    .lower_typed_graph(&[4], &Default::default())?;
    let x = [-0., 0., -0., 0.];
    let y = [0., -0., -0., 0.];
    let r = plan.execute(vec![f64s(&[4], &x), f64s(&[4], &y)])?;
    assert_eq!(values(&r.outputs[0]), [-0., -0., -0., 0.].map(Value::f64));
    assert_eq!(values(&r.outputs[1]), [0., 0., -0., 0.].map(Value::f64));
    assert_eq!(values(&r.outputs[2]), [0.; 4].map(Value::f64));
    assert_eq!(values(&r.outputs[3]), x.map(|a| Value::f64(-a)));
    assert_eq!(values(&r.outputs[4]), x.map(|a| Value::f64(a.sqrt())));

    let scalar = compile("x*x+1;x;x*x+1", vec![input("x", Type::F64)])?
        .lower_typed_graph(&[], &Default::default())?;
    let r = scalar.execute(vec![f64s(&[], &[3.])])?;
    assert_eq!(
        r.outputs.iter().map(values).collect::<Vec<_>>(),
        vec![
            vec![Value::f64(10.)],
            vec![Value::f64(3.)],
            vec![Value::f64(10.)]
        ]
    );
    assert_eq!(scalar.result_copy_bytes(), 24);
    let constant = compile("2f32*3f32;true;2f32*3f32", vec![])?;
    for shape in [vec![], vec![2, 3], vec![3, 0, 4]] {
        let plan = constant.lower_typed_graph(&shape, &Default::default())?;
        let out = plan.execute(vec![])?;
        let count = shape.iter().product::<usize>();
        assert_eq!(values(&out.outputs[0]), vec![Value::f32(6.); count]);
        assert_eq!(values(&out.outputs[1]), vec![Value::boolean(true); count]);
        assert_eq!(values(&out.outputs[2]), vec![Value::f32(6.); count]);
    }
    // No row exists, so no mathematical input violation is manufactured for
    // an empty checked batch, matching scalar-row evaluator semantics.
    let empty = compile("log(x);x>0", vec![input("x", Type::F64)])?
        .lower_typed_graph(&[3, 0, 2], &Default::default())?;
    let out = empty.execute(vec![f64s(&[3, 0, 2], &[])])?;
    for r in out.outputs {
        assert_eq!(r.shape, [3, 0, 2]);
        assert!(r.data.is_empty());
    }
    Ok(())
}

#[test]
fn checked_domains_survive_masking_and_unused_input_intervals() -> Result<()> {
    for (source, bad) in [
        ("exp(x)>0", 1000.),
        ("min(exp(x),1)", 1000.),
        ("log(x)>0", 0.),
        ("sqrt(x)>0", -1.),
        ("1/x>0", -0.),
        ("f32(x)>0f32", 1e300),
        ("select(flag, true, log(x)>0)", -1.),
    ] {
        let p = compile(
            source,
            vec![input("x", Type::F64), input("flag", Type::Bool)],
        )?;
        let plan = p.lower_typed_graph(&[2], &Default::default())?;
        assert!(
            matches!(
                plan.execute(vec![f64s(&[2], &[1., bad]), bools(&[2], &[true, true])]),
                Err(FormulaError::Domain { .. })
            ),
            "{source}"
        );
        assert!(
            p.evaluate(&[Value::f64(bad), Value::boolean(true)])
                .is_err(),
            "{source}"
        );
    }
    let p = compile(
        "x*x",
        vec![
            input("x", Type::F32),
            input("unused", Type::F32).bounded(Interval::new(1., 1.)?),
        ],
    )?;
    let plan = p.lower_typed_graph(&[1], &Default::default())?;
    // Interval is evaluated after F32 conversion, despite raw number's
    // representable F64 value lying just outside the interval.
    let rounded = tg::Literal {
        shape: vec![1],
        data: tg::Data::F32(vec![tg::FloatScalar::Number(
            1. + f64::from(f32::EPSILON) / 4.,
        )]),
    };
    assert!(plan.execute(vec![f32s(&[1], &[2.]), rounded]).is_ok());
    for data in [
        tg::Data::F32(vec![tg::FloatScalar::Number(2.)]),
        tg::Data::F32(vec![tg::FloatScalar::Special(tg::SpecialFloat::Nan)]),
        tg::Data::F32(vec![tg::FloatScalar::Number(1e100)]),
        tg::Data::F64(vec![tg::FloatScalar::Number(1.)]),
    ] {
        assert!(matches!(
            plan.execute(vec![
                f32s(&[1], &[2.]),
                tg::Literal {
                    shape: vec![1],
                    data
                }
            ]),
            Err(FormulaError::Input { index: 1, .. })
        ));
    }
    assert!(plan
        .execute(vec![f32s(&[1, 1], &[2.]), f32s(&[1], &[1.])])
        .is_err());
    assert!(plan.execute(vec![f32s(&[1], &[2.])]).is_err());
    Ok(())
}

#[test]
fn unsupported_semantics_and_compile_bounds_fail_closed() -> Result<()> {
    for (src, expected) in [
        ("sin(x)", 2f64.sin()),
        ("cos(x)", 2f64.cos()),
        ("tanh(x)", 2f64.tanh()),
        ("sigmoid(x)", 1. / (1. + (-2f64).exp())),
        ("softplus(x)", 2. + (-2f64).exp().ln_1p()),
        ("powi(x,3)", 8.),
        ("select(x>0,x,-x)", 2.),
    ] {
        let p = compile(src, vec![input("x", Type::F64)])?;
        let plan = p.lower_typed_graph(&[1], &Default::default())?;
        let actual = plan.execute(vec![f64s(&[1], &[2.])])?;
        assert_eq!(
            values(&actual.outputs[0]),
            vec![Value::f64(expected)],
            "{src}"
        );
    }
    // Explicitly folded scalar opcode need not execute in graph.
    let folded = compile("sin(0);x", vec![input("x", Type::F64)])?
        .lower_typed_graph(&[2], &Default::default())?;
    assert_eq!(
        values(&folded.execute(vec![f64s(&[2], &[2., 3.])])?.outputs[0]),
        vec![Value::f64(0.); 2]
    );
    let ieee = parse_formula("x", vec![input("x", Type::F64)], Limits::default())?.compile(
        CompileOptions {
            policy: DomainPolicy::Ieee,
            ..Default::default()
        },
        Limits::default(),
    )?;
    assert!(ieee.lower_typed_graph(&[1], &Default::default()).is_err());
    let p = compile("x*x+1;x*x+1;x>0", vec![input("x", Type::F64)])?;
    for limits in [
        tg::Limits {
            max_rank: 1,
            ..Default::default()
        },
        tg::Limits {
            max_elements: 3,
            ..Default::default()
        },
        tg::Limits {
            max_nodes: 1,
            ..Default::default()
        },
        tg::Limits {
            max_inputs: 1,
            ..Default::default()
        },
        tg::Limits {
            max_outputs: 1,
            ..Default::default()
        },
        tg::Limits {
            max_scalar_work: 1,
            ..Default::default()
        },
        tg::Limits {
            max_logical_bytes: 32,
            ..Default::default()
        },
    ] {
        assert!(p.lower_typed_graph(&[2, 2], &limits).is_err(), "{limits:?}");
    }
    let plan = p.lower_typed_graph(&[2, 2], &Default::default())?;
    let lim = tg::Limits {
        max_logical_bytes: plan.logical_admission_bytes() - 1,
        ..Default::default()
    };
    assert!(matches!(
        p.lower_typed_graph(&[2, 2], &lim),
        Err(FormulaError::Limit { .. })
    ));
    assert!(p
        .lower_typed_graph(&[usize::MAX, 2], &Default::default())
        .is_err());
    let l = Limits {
        max_work: 3,
        ..Default::default()
    };
    let p = parse_formula("x*x", vec![input("x", Type::F64)], l)?.compile(Default::default(), l)?;
    assert!(p.lower_typed_graph(&[4], &Default::default()).is_err());
    Ok(())
}

#[test]
fn runtime_reuses_actual_native_worker_and_cleans_guard_error_and_cancel() -> Result<()> {
    let p = compile("x*x+1;log(x);x>0", vec![input("x", Type::F64)])?;
    let plan = p.lower_typed_graph(&[2], &Default::default())?;
    let runtime = Runtime::new(RuntimeConfig::bounded(1024 * 1024, 2)).unwrap();
    let session = plan.open(&runtime, session_cfg(2))?;
    runtime.pause_dispatch().unwrap();
    let a = session.submit(vec![f64s(&[2], &[2., 3.])])?;
    let b = session.submit(vec![f64s(&[2], &[4., 5.])])?;
    assert_eq!(runtime.typed_stats().queued, 2);
    assert!(session.collect(a, Duration::ZERO).is_err());
    assert!(session.submit(vec![f64s(&[2], &[1., 1.])]).is_err());
    runtime.resume_dispatch().unwrap();
    let r2 = session.collect(b, Duration::from_secs(5))?;
    let r1 = session.collect(a, Duration::from_secs(5))?;
    assert_eq!(r1.job_sequence, Some(a.sequence()));
    assert_eq!(r2.job_sequence, Some(b.sequence()));
    assert_eq!(r1.worker_thread, r2.worker_thread);
    assert_eq!(values(&r1.outputs[0]), [5., 10.].map(Value::f64));
    assert_eq!(values(&r2.outputs[0]), [17., 26.].map(Value::f64));
    assert!(session.collect(a, Duration::ZERO).is_err());
    let invalid = session.submit(vec![f64s(&[2], &[1., 0.])])?;
    assert!(matches!(
        session.collect(invalid, Duration::from_secs(5)),
        Err(FormulaError::Domain { .. })
    ));
    assert_eq!(runtime.stats().outputs, 0);
    runtime.validate_accounting().unwrap();
    runtime.pause_dispatch().unwrap();
    let cancelled = session.submit(vec![f64s(&[2], &[1., 2.])])?;
    session.cancel(cancelled)?;
    assert!(session.collect(cancelled, Duration::from_secs(1)).is_err());
    // Sync compatibility paused admission must not leak reservation.
    assert!(session.execute(vec![f64s(&[2], &[1., 2.])]).is_err());
    runtime.resume_dispatch().unwrap();
    let ok = session.execute(vec![f64s(&[2], &[6., 7.])])?;
    assert_eq!(values(&ok.outputs[0]), [37., 50.].map(Value::f64));
    assert_eq!(runtime.stats().outputs, 0);
    runtime.validate_accounting().unwrap();
    session.close()?;
    assert_eq!(runtime.typed_stats().sessions, 0);
    runtime.validate_accounting().unwrap();
    println!("actual shared Runtime: two queued native jobs, guard error/cancel/timeout cleanup, successful re-admission verified");
    Ok(())
}

#[test]
fn graph_forward_agrees_with_independent_finite_difference_and_formula_vjp() -> Result<()> {
    let p = compile(
        "(x*x+y)*(x*x+y)+log(y)",
        vec![input("x", Type::F64), input("y", Type::F64)],
    )?;
    let plan = p.lower_typed_graph(&[1], &Default::default())?;
    let mut max_error = 0f64;
    for i in 0..48 {
        let x = (i as f64 - 24.) / 17.;
        let y = 0.8 + (i % 13) as f64 / 11.;
        let reference = |a: f64, b: f64| {
            let s = a * a + b;
            s * s + b.ln()
        };
        let via_graph = |a: f64, b: f64| -> Result<f64> {
            let r = plan.execute(vec![f64s(&[1], &[a]), f64s(&[1], &[b])])?;
            Ok(values(&r.outputs[0])[0].as_f64().unwrap())
        };
        assert_eq!(via_graph(x, y)?.to_bits(), reference(x, y).to_bits());
        let h = 1e-5;
        let dx = (via_graph(x + h, y)? - via_graph(x - h, y)?) / (2. * h);
        let dy = (via_graph(x, y + h)? - via_graph(x, y - h)?) / (2. * h);
        let expected = [4. * x * (x * x + y), 2. * (x * x + y) + 1. / y];
        let grad = p.vjp(&[Value::f64(x), Value::f64(y)], &[Some(Value::f64(1.))])?;
        for ((fd, e), g) in [dx, dy].into_iter().zip(expected).zip(grad.input_gradients) {
            max_error = max_error.max((fd - e).abs());
            assert!((fd - e).abs() < 3e-8);
            assert!((g.unwrap().as_f64().unwrap() - e).abs() < 1e-12);
        }
    }
    println!("96 independent graph finite difference partials max abs {max_error:.3e}");
    Ok(())
}

#[test]
fn real_formula_graph_cli_executes_and_rejects_hidden_domain() {
    use std::process::Command;
    let exe = env!("CARGO_BIN_EXE_aixr-formula-graph");
    let r = Command::new(exe)
        .args(["x*x+1;x>0", "2x2", "x:f64=-1,2,3,4"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let o = String::from_utf8(r.stdout).unwrap();
    assert!(o.contains("device=cpu:typed_native fallback=false"));
    assert!(o.contains("worker=") && o.contains("job="));
    assert!(o.contains("output[0] F64 [2, 2] = [2, 5, 10, 17]"));
    assert!(o.contains("output[1] Bool [2, 2] = [false, true, true, true]"));
    let new = Command::new(exe)
        .args([
            "select(x>0,powi(x,3),softplus(x));sin(x);cos(x)",
            "2",
            "x:f64=-0,2",
        ])
        .output()
        .unwrap();
    assert!(
        new.status.success(),
        "{}",
        String::from_utf8_lossy(&new.stderr)
    );
    let new = String::from_utf8(new.stdout).unwrap();
    assert!(
        new.contains("fallback=false")
            && new.contains("output[0] F64 [2] = [0.6931471805599453, 8]")
    );
    let bad = Command::new(exe)
        .args(["min(exp(x),1)", "2", "x:f64=1,1000"])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
    assert!(bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("domain error"));
    for arguments in [
        vec!["x", "4097", "x:f64=1"],
        vec!["x", "2", "x:f32=3"],
        vec!["x", "scalar", "x:bool=perhaps"],
    ] {
        let r = Command::new(exe).args(arguments).output().unwrap();
        assert_eq!(r.status.code(), Some(2));
        assert!(r.stdout.is_empty());
    }
}

#[test]
fn native_new_ops_broadcast_f32_f64_against_scalar_and_finite_difference() -> Result<()> {
    let shape = [9, 11];
    let shapes = vec![vec![9, 1], vec![1, 11], vec![11]];
    let x: Vec<f64> = (0..9).map(|i| (i as f64 - 4.) * 0.75).collect();
    let y: Vec<f64> = (0..11).map(|i| 1. + i as f64 * 0.1).collect();
    let flags: Vec<bool> = (0..11).map(|i| i % 2 == 0).collect();
    let p = compile("sin(x);cos(x);tanh(x);sigmoid(x);softplus(x);powi(y,-3);select(flag,x,y);powi(x,0);powi(x,3);sin(x)*cos(x)+softplus(x)",
        vec![input("x", Type::F64),input("y",Type::F64),input("flag",Type::Bool)])?;
    let plan = p.lower_broadcast_graph(&shape, &shapes, &Default::default())?;
    let feed = || {
        vec![
            f64s(&shapes[0], &x),
            f64s(&shapes[1], &y),
            bools(&shapes[2], &flags),
        ]
    };
    let direct = plan.execute(feed())?;
    let runtime = Runtime::new(RuntimeConfig::bounded(8 * 1024 * 1024, 2))
        .map_err(|e| FormulaError::Tensor(e.to_string()))?;
    let s = plan.open(&runtime, session_cfg(2))?;
    let job = s.submit(feed())?;
    let queued = s.collect(job, Duration::from_secs(5))?;
    let actual: Vec<_> = direct.outputs.iter().map(values).collect();
    assert_eq!(
        actual,
        queued.outputs.iter().map(values).collect::<Vec<_>>()
    );
    let mut expected: Vec<Vec<Value>> = Vec::new();
    for &a in &x {
        for (&b, &flag) in y.iter().zip(&flags) {
            expected.push(vec![
                Value::f64(a.sin()),
                Value::f64(a.cos()),
                Value::f64(a.tanh()),
                Value::f64(if a >= 0. {
                    1. / (1. + (-a).exp())
                } else {
                    let e = a.exp();
                    e / (1. + e)
                }),
                Value::f64(a.max(0.) + (-a.abs()).exp().ln_1p()),
                Value::f64(b.powi(-3)),
                Value::f64(if flag { a } else { b }),
                Value::f64(1.),
                Value::f64(a.powi(3)),
                Value::f64(a.sin() * a.cos() + a.max(0.) + (-a.abs()).exp().ln_1p()),
            ]);
        }
    }
    // Parenthesize the last expression in the independent reference exactly as
    // the SSA to avoid claiming bit equivalence after reassociation.
    for (i, &a) in x.iter().enumerate() {
        for j in 0..11 {
            expected[i * 11 + j][9] =
                Value::f64(a.sin() * a.cos() + (a.max(0.) + (-a.abs()).exp().ln_1p()));
        }
    }
    assert_eq!(actual, rows_to_columns(&expected));
    // Native graph directional finite difference against independent derivative.
    let h = 1e-5;
    let plus: Vec<_> = x.iter().map(|a| a + h).collect();
    let minus: Vec<_> = x.iter().map(|a| a - h).collect();
    let eval = |v: &[f64]| {
        plan.execute(vec![
            f64s(&shapes[0], v),
            f64s(&shapes[1], &y),
            bools(&shapes[2], &flags),
        ])
    };
    let plus = values(&eval(&plus)?.outputs[9]);
    let minus = values(&eval(&minus)?.outputs[9]);
    let mut max_err = 0f64;
    for (i, &a) in x.iter().enumerate() {
        let d = (2. * a).cos() + 1. / (1. + (-a).exp());
        for j in 0..11 {
            let k = i * 11 + j;
            let got = (plus[k].as_f64().unwrap() - minus[k].as_f64().unwrap()) / (2. * h);
            max_err = max_err.max((got - d).abs());
        }
    }
    assert!(max_err < 2e-10, "finite difference error {max_err}");
    let p32=compile("sin(x);cos(x);tanh(x);sigmoid(x);softplus(x);powi(y,-3);select(flag,x,y);powi(x,0);powi(x,3)",
        vec![input("x", Type::F32),input("y",Type::F32),input("flag",Type::Bool)])?;
    let plan32 = p32.lower_broadcast_graph(&shape, &shapes, &Default::default())?;
    let xa: Vec<_> = x.iter().map(|a| *a as f32).collect();
    let ya: Vec<_> = y.iter().map(|a| *a as f32).collect();
    let r = plan32.execute(vec![
        f32s(&shapes[0], &xa),
        f32s(&shapes[1], &ya),
        bools(&shapes[2], &flags),
    ])?;
    let mut e32 = Vec::new();
    for &a in &xa {
        for (&b, &flag) in ya.iter().zip(&flags) {
            e32.push(vec![
                Value::f32(a.sin()),
                Value::f32(a.cos()),
                Value::f32(a.tanh()),
                Value::f32(if a >= 0. {
                    1. / (1. + (-a).exp())
                } else {
                    let e = a.exp();
                    e / (1. + e)
                }),
                Value::f32(a.max(0.) + (-a.abs()).exp().ln_1p()),
                Value::f32(b.powi(-3)),
                Value::f32(if flag { a } else { b }),
                Value::f32(1.),
                Value::f32(a.powi(3)),
            ]);
        }
    }
    assert_eq!(
        r.outputs.iter().map(values).collect::<Vec<_>>(),
        rows_to_columns(&e32)
    );
    println!("native new formula ops & explicit logical broadcast exact {} F64 + {} F32, {} graph finite differences max abs {max_err:.12e}",99*10,99*9,99);
    assert!(p
        .lower_broadcast_graph(
            &shape,
            &[vec![2, 9], vec![1, 11], vec![11]],
            &Default::default()
        )
        .is_err());
    assert!(plan
        .execute(vec![
            f64s(&[9], &x),
            f64s(&shapes[1], &y),
            bools(&shapes[2], &flags)
        ])
        .is_err());
    s.close()?;
    Ok(())
}

#[test]
fn finite_native_guard_prevents_masked_pow_overflow_and_negative_zero() -> Result<()> {
    let p = compile(
        "select(flag,powi(x,-3),softplus(x));x",
        vec![input("x", Type::F64), input("flag", Type::Bool)],
    )?;
    let plan = p.lower_typed_graph(&[2], &Default::default())?;
    let invalid = || vec![f64s(&[2], &[-0., 2.]), bools(&[2], &[false, true])];
    let err = plan.execute(invalid()).unwrap_err();
    assert!(matches!(err, FormulaError::Domain { .. }), "{err}");
    let runtime = Runtime::new(RuntimeConfig::bounded(8 * 1024 * 1024, 2))
        .map_err(|e| FormulaError::Tensor(e.to_string()))?;
    let s = plan.open(&runtime, session_cfg(2))?;
    let handle = s.submit(invalid())?;
    let err2 = s.collect(handle, Duration::from_secs(5)).unwrap_err();
    assert_eq!(err, err2);
    let finite = s.execute(vec![f64s(&[2], &[-2., 2.]), bools(&[2], &[false, true])])?;
    assert_eq!(
        values(&finite.outputs[0]),
        vec![Value::f64((-2f64).exp().ln_1p()), Value::f64(0.125)]
    );
    s.close()?;
    let p = compile(
        "softplus(x);sigmoid(x);tanh(x);select(flag,x,-x)",
        vec![input("x", Type::F64), input("flag", Type::Bool)],
    )?;
    let p = p.lower_typed_graph(&[4], &Default::default())?;
    let out = p.execute(vec![
        f64s(&[4], &[-1000., 1000., -0., 0.]),
        bools(&[4], &[true, false, true, false]),
    ])?;
    assert_eq!(
        values(&out.outputs[0]),
        [-0., 1000., 2f64.ln(), 2f64.ln()].map(|x| Value::f64(x + 0.))
    );
    assert_eq!(values(&out.outputs[1]), [0., 1., 0.5, 0.5].map(Value::f64));
    assert_eq!(values(&out.outputs[2]), [-1., 1., -0., 0.].map(Value::f64));
    assert_eq!(
        values(&out.outputs[3]),
        [-1000., -1000., -0., -0.].map(Value::f64)
    );
    Ok(())
}

#[test]
fn native_broadcast_adjoint_matches_independent_loss_finite_difference() -> Result<()> {
    let p = compile("x*y", vec![input("x", Type::F64), input("y", Type::F64)])?;
    let plan = p.lower_broadcast_graph(&[2, 3], &[vec![2, 1], vec![3]], &Default::default())?;
    let x = [2., 3.];
    let y = [4., 5., 6.];
    let dx = plan.reduce_broadcast_cotangent(0, f64s(&[2, 3], &[4., 5., 6., 4., 5., 6.]))?;
    let dy = plan.reduce_broadcast_cotangent(1, f64s(&[2, 3], &[2., 2., 2., 3., 3., 3.]))?;
    assert_eq!(dx.shape, [2, 1]);
    assert_eq!(dy.shape, [3]);
    assert_eq!(values(&dx), vec![Value::f64(15.); 2]);
    assert_eq!(values(&dy), vec![Value::f64(5.); 3]);
    let loss = |a: &[f64], b: &[f64]| -> Result<f64> {
        Ok(
            values(&plan.execute(vec![f64s(&[2, 1], a), f64s(&[3], b)])?.outputs[0])
                .iter()
                .map(|v| v.as_f64().unwrap())
                .sum(),
        )
    };
    let h = 1e-5;
    for i in 0..2 {
        let (mut a, mut b) = (x, x);
        a[i] += h;
        b[i] -= h;
        let derivative = (loss(&a, &y)? - loss(&b, &y)?) / (2. * h);
        assert!((derivative - 15.).abs() < 1e-8);
    }
    for i in 0..3 {
        let (mut a, mut b) = (y, y);
        a[i] += h;
        b[i] -= h;
        let derivative = (loss(&x, &a)? - loss(&x, &b)?) / (2. * h);
        assert!((derivative - 5.).abs() < 1e-8);
    }
    // Zero output lane reduced to nonempty original singleton is exact sum identity.
    let plan = p.lower_broadcast_graph(&[2, 0], &[vec![2, 1], vec![0]], &Default::default())?;
    let result = plan.reduce_broadcast_cotangent(0, f64s(&[2, 0], &[]))?;
    assert_eq!(result.shape, [2, 1]);
    assert_eq!(values(&result), vec![Value::f64(0.); 2]);
    assert!(plan.reduce_broadcast_cotangent(1, f64s(&[0], &[])).is_err());
    assert!(plan
        .reduce_broadcast_cotangent(2, f64s(&[2, 0], &[]))
        .is_err());
    Ok(())
}

#[test]
fn trigonometric_large_phase_and_empty_pow_boundary() -> Result<()> {
    let p = compile("sin(x);cos(x)", vec![input("x", Type::F64)])?;
    let x = [
        -0.,
        0.,
        std::f64::consts::FRAC_PI_2,
        1e100,
        -1e300,
        f64::MAX,
    ];
    let plan = p.lower_typed_graph(&[6], &Default::default())?;
    let results = plan.execute(vec![f64s(&[6], &x)])?;
    assert_eq!(values(&results.outputs[0]), x.map(|a| Value::f64(a.sin())));
    assert_eq!(values(&results.outputs[1]), x.map(|a| Value::f64(a.cos())));
    let x32 = [
        -0f32,
        0.,
        std::f32::consts::FRAC_PI_2,
        1e10,
        -1e30,
        f32::MAX,
    ];
    let p32 = compile("sin(x);cos(x)", vec![input("x", Type::F32)])?;
    let results = p32
        .lower_typed_graph(&[6], &Default::default())?
        .execute(vec![f32s(&[6], &x32)])?;
    assert_eq!(
        values(&results.outputs[0]),
        x32.map(|a| Value::f32(a.sin()))
    );
    assert_eq!(
        values(&results.outputs[1]),
        x32.map(|a| Value::f32(a.cos()))
    );
    let empty = p
        .lower_typed_graph(&[0, 7], &Default::default())?
        .execute(vec![f64s(&[0, 7], &[])])?;
    assert!(empty
        .outputs
        .iter()
        .all(|x| x.shape == [0, 7] && x.data.is_empty()));
    let powers = compile("powi(x,-1024);powi(x,1024)", vec![input("x", Type::F64)])?;
    let plan = powers.lower_typed_graph(&[2], &Default::default())?;
    let got = plan.execute(vec![f64s(&[2], &[-1., 1.])])?;
    assert!(got
        .outputs
        .iter()
        .all(|x| values(x) == vec![Value::f64(1.); 2]));
    assert!(matches!(
        plan.execute(vec![f64s(&[2], &[4., 1.])]),
        Err(FormulaError::Domain { .. })
    ));
    Ok(())
}
