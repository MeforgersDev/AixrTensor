use aixr_formula_compiler::{
    graph_tensor as tg, parse_formula, CompiledFormula, DerivativeMode, InputSpec, Limits, Type,
    Value,
};
use aixr_runtime::{Runtime, RuntimeConfig};
use std::time::Duration;
fn compile(s: &str, types: &[(&str, Type)]) -> CompiledFormula {
    parse_formula(
        s,
        types.iter().map(|(n, t)| InputSpec::new(*n, *t)).collect(),
        Limits::default(),
    )
    .unwrap()
    .compile(Default::default(), Limits::default())
    .unwrap()
}
fn f64s(shape: &[usize], data: &[f64]) -> tg::Literal {
    tg::Literal {
        shape: shape.to_vec(),
        data: tg::Data::F64(data.iter().map(|&x| tg::FloatScalar::Number(x)).collect()),
    }
}
fn f32s(shape: &[usize], data: &[f32]) -> tg::Literal {
    tg::Literal {
        shape: shape.to_vec(),
        data: tg::Data::F32(
            data.iter()
                .map(|&x| tg::FloatScalar::Number(f64::from(x)))
                .collect(),
        ),
    }
}
fn bools(shape: &[usize], data: &[bool]) -> tg::Literal {
    tg::Literal {
        shape: shape.to_vec(),
        data: tg::Data::Bool(data.to_vec()),
    }
}
fn vals(v: &tg::Literal) -> Vec<f64> {
    match &v.data {
        tg::Data::F64(a) | tg::Data::F32(a) => a.iter().map(|x| x.value()).collect(),
        _ => panic!("expected float"),
    }
}
fn same(a: &tg::Literal, b: &tg::Literal) {
    assert_eq!(a.shape, b.shape);
    assert_eq!(a.data.dtype(), b.data.dtype());
    assert_eq!(
        serde_json::to_vec(a).unwrap(),
        serde_json::to_vec(b).unwrap()
    );
}
fn approx(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol * (1. + a.abs().max(b.abs())),
        "{a} != {b}"
    )
}
fn cfg() -> tg::SessionConfig {
    tg::SessionConfig {
        workers: tg::WorkerConfig {
            workers: 2,
            queue_capacity: 4,
        },
        max_inflight_jobs: 4,
        max_inflight_logical_bytes: 4 * 1024 * 1024,
    }
}
fn independent(x: f64, y: f64, flag: bool) -> Vec<f64> {
    let a = x * x + y;
    let sigmoid = 1. / (1. + (-x).exp());
    vec![
        a * a + (-x).sin() + y.cos(),
        y.ln() + y.sqrt() + x.exp() / y,
        if flag { a } else { x * y },
        sigmoid + x.tanh() + (1. + y.exp()).ln() + x.powi(3),
        a,
    ]
}
#[test]
fn native_mixed_broadcast_jvp_vjp_multiple_outputs_runtime_checkpoint() {
    let spec=compile("(x*x+y)*(x*x+y)+sin(-x)+cos(y);log(y)+sqrt(y)+exp(x)/y;select(flag,x*x+y,x*y);sigmoid(x)+tanh(x)+softplus(y)+powi(x,3);x*x+y;flag",
        &[("x",Type::F64),("y",Type::F64),("flag",Type::Bool)]);
    let shape = [2, 3];
    let input_shapes = vec![vec![2, 1], vec![1, 3], vec![2, 3]];
    let l = tg::Limits::default();
    let x = [-0.4, 0.7];
    let y = [0.8, 1.3, 2.0];
    let flag = [true, false, true, false, true, false];
    let dx = [0.25, -0.6];
    let dy = [0.5, -0.25, 0.9];
    let inputs = || vec![f64s(&[2, 1], &x), f64s(&[1, 3], &y), bools(&shape, &flag)];
    let directions = || vec![Some(f64s(&[2, 1], &dx)), Some(f64s(&[1, 3], &dy)), None];
    let jp = spec
        .lower_derivative_graph(DerivativeMode::Jvp, &shape, &input_shapes, &l)
        .unwrap();
    let jr = jp.execute(inputs(), directions()).unwrap();
    assert_eq!(jr.device, "cpu:typed_native");
    assert_eq!(jr.executed_nodes, jp.graph().nodes.len());
    let eps = 1e-6;
    let mut checks = 0;
    let mut max_error = 0f64;
    for r in 0..2 {
        for c in 0..3 {
            let pos = r * 3 + c;
            let plus = independent(x[r] + eps * dx[r], y[c] + eps * dy[c], flag[pos]);
            let minus = independent(x[r] - eps * dx[r], y[c] - eps * dy[c], flag[pos]);
            let primal = independent(x[r], y[c], flag[pos]);
            for o in 0..5 {
                approx(vals(&jr.primals[o])[pos], primal[o], 1e-13);
                let oracle = (plus[o] - minus[o]) / (2. * eps);
                let got = vals(jr.derivatives[o].as_ref().unwrap())[pos];
                max_error = max_error.max((got - oracle).abs());
                approx(got, oracle, 1e-8);
                checks += 1;
            }
        }
    }
    assert!(jr.derivatives[5].is_none());
    let weights: Vec<Vec<f64>> = (0..5)
        .map(|o| {
            (0..6)
                .map(|p| ((o * 7 + p * 3) % 11) as f64 / 5. - 1.)
                .collect()
        })
        .collect();
    let seeds = || {
        weights
            .iter()
            .map(|w| Some(f64s(&shape, w)))
            .chain([None])
            .collect::<Vec<_>>()
    };
    let vp = spec
        .lower_derivative_graph(DerivativeMode::Vjp, &shape, &input_shapes, &l)
        .unwrap();
    let vr = vp.execute(inputs(), seeds()).unwrap();
    assert_eq!(vr.derivatives[0].as_ref().unwrap().shape, [2, 1]);
    assert_eq!(vr.derivatives[1].as_ref().unwrap().shape, [1, 3]);
    assert!(vr.derivatives[2].is_none());
    let loss = |x: [f64; 2], y: [f64; 3]| -> f64 {
        let mut v = 0.;
        for (r, &xr) in x.iter().enumerate() {
            for (c, &yc) in y.iter().enumerate() {
                let p = r * 3 + c;
                for (o, val) in independent(xr, yc, flag[p]).iter().enumerate() {
                    v += weights[o][p] * val;
                }
            }
        }
        v
    };
    for i in 0..2 {
        let mut plus = x;
        let mut minus = x;
        plus[i] += eps;
        minus[i] -= eps;
        let oracle = (loss(plus, y) - loss(minus, y)) / (2. * eps);
        let got = vals(vr.derivatives[0].as_ref().unwrap())[i];
        max_error = max_error.max((got - oracle).abs());
        approx(got, oracle, 1e-8);
        checks += 1;
    }
    for i in 0..3 {
        let mut plus = y;
        let mut minus = y;
        plus[i] += eps;
        minus[i] -= eps;
        let oracle = (loss(x, plus) - loss(x, minus)) / (2. * eps);
        let got = vals(vr.derivatives[1].as_ref().unwrap())[i];
        max_error = max_error.max((got - oracle).abs());
        approx(got, oracle, 1e-8);
        checks += 1;
    }
    // Exact graph checkpoint verification and replay with same formula.
    let ck = vp.checkpoint().unwrap();
    let restored = spec.restore_derivative_graph(&ck, &l).unwrap();
    assert_eq!(restored.checkpoint().unwrap(), ck);
    let replay = restored.execute(inputs(), seeds()).unwrap();
    for (a, b) in vr.derivatives.iter().zip(&replay.derivatives) {
        if let (Some(a), Some(b)) = (a, b) {
            same(a, b)
        }
    }
    let mut corrupt: serde_json::Value = serde_json::from_slice(&ck).unwrap();
    corrupt["graph"]["outputs"][0] = serde_json::Value::String("wrong".into());
    assert!(spec
        .restore_derivative_graph(&serde_json::to_vec(&corrupt).unwrap(), &l)
        .is_err());
    // Real common Runtime native typed worker, multiple jobs and repeated plan.
    let runtime = Runtime::new(RuntimeConfig::bounded(16 * 1024 * 1024, 2)).unwrap();
    let s = restored.open(&runtime, cfg()).unwrap();
    let first = s.submit(inputs(), seeds()).unwrap();
    let second = s.submit(inputs(), seeds()).unwrap();
    let r2 = s.collect(second, Duration::from_secs(10)).unwrap();
    let r1 = s.collect(first, Duration::from_secs(10)).unwrap();
    assert!(r1.worker_thread.is_some());
    assert_ne!(r1.job_sequence, r2.job_sequence);
    for (a, b) in r1.derivatives.iter().zip(&vr.derivatives) {
        if let (Some(a), Some(b)) = (a, b) {
            same(a, b)
        }
    }
    for (a, b) in r2.derivatives.iter().zip(&vr.derivatives) {
        if let (Some(a), Some(b)) = (a, b) {
            same(a, b)
        }
    }
    runtime.pause_dispatch().unwrap();
    let cancelled = s.submit(inputs(), seeds()).unwrap();
    s.cancel(cancelled).unwrap();
    assert!(s.collect(cancelled, Duration::from_secs(1)).is_err());
    runtime.resume_dispatch().unwrap();
    runtime.validate_accounting().unwrap();
    let r3 = s.execute(inputs(), seeds()).unwrap();
    for (a, b) in r3.derivatives.iter().zip(&vr.derivatives) {
        if let (Some(a), Some(b)) = (a, b) {
            same(a, b)
        }
    }
    s.close().unwrap();
    println!("native JVP/VJP broadcast {checks} independent FD scalars max {max_error:.6e}; exact checkpoint and Runtime repeated job replay");
}
#[test]
fn native_f32_alias_ties_and_cast_matches_scalar_derivative() {
    let p = compile(
        "min(x,y);max(x,y);abs(x);relu(x);x*x+y;f64(x*x+y);x*x+y;flag;select(flag,x,y)",
        &[("x", Type::F32), ("y", Type::F32), ("flag", Type::Bool)],
    );
    let n = 5;
    let shape = [n];
    let input_shapes = vec![shape.to_vec(); 3];
    let x = [0., 1., -1., 2., -2.];
    let y = [0., 2., -1., 1., -3.];
    let flags = [true, false, true, false, true];
    let seeds_x = [-0., 0.5, 1., -1., 0.];
    let seeds_y = [1., -0.5, 0., 2., 3.];
    let inputs = || vec![f32s(&shape, &x), f32s(&shape, &y), bools(&shape, &flags)];
    let l = tg::Limits::default();
    let jp = p
        .lower_derivative_graph(DerivativeMode::Jvp, &shape, &input_shapes, &l)
        .unwrap();
    let j = jp
        .execute(
            inputs(),
            vec![
                Some(f32s(&shape, &seeds_x)),
                Some(f32s(&shape, &seeds_y)),
                None,
            ],
        )
        .unwrap();
    let vp = p
        .lower_derivative_graph(DerivativeMode::Vjp, &shape, &input_shapes, &l)
        .unwrap();
    let v_seeds = (0..9)
        .map(|i| {
            if i == 7 {
                None
            } else if i == 5 {
                Some(f64s(&shape, &[0.5; 5]))
            } else {
                Some(f32s(&shape, &[i as f32 / 4.; 5]))
            }
        })
        .collect::<Vec<_>>();
    let v = vp.execute(inputs(), v_seeds).unwrap();
    for i in 0..n {
        let inputs = [Value::f32(x[i]), Value::f32(y[i]), Value::boolean(flags[i])];
        let a = p
            .jvp(
                &inputs,
                &[
                    Some(Value::f32(seeds_x[i])),
                    Some(Value::f32(seeds_y[i])),
                    None,
                ],
            )
            .unwrap();
        for (got, expected) in j.derivatives.iter().zip(a.tangents) {
            match (got, expected) {
                (Some(g), Some(e)) => approx(vals(g)[i], e.as_f64().unwrap(), 0.),
                (None, None) => {}
                _ => panic!(),
            }
        }
        let s = (0..9)
            .map(|j| {
                if j == 7 {
                    None
                } else if j == 5 {
                    Some(Value::f64(0.5))
                } else {
                    Some(Value::f32(j as f32 / 4.))
                }
            })
            .collect::<Vec<_>>();
        let b = p.vjp(&inputs, &s).unwrap();
        for (got, expected) in v.derivatives.iter().zip(b.input_gradients) {
            match (got, expected) {
                (Some(g), Some(e)) => approx(vals(g)[i], e.as_f64().unwrap(), 0.),
                (None, None) => {}
                _ => panic!(),
            }
        }
    }
    assert!(j.derivatives[7].is_none());
    assert!(v.derivatives[2].is_none());
    println!("native F32 ties, alias accumulation, discrete Bool and STE cast exact scalar derivative oracle");
}
#[test]
fn inactive_singular_derivatives_primal_guards_and_native_limits() {
    let p = compile(
        "select(flag,sqrt(x),x)",
        &[("x", Type::F64), ("flag", Type::Bool)],
    );
    let shape = [2];
    let shapes = vec![shape.to_vec(); 2];
    let l = tg::Limits::default();
    let vp = p
        .lower_derivative_graph(DerivativeMode::Vjp, &shape, &shapes, &l)
        .unwrap();
    let result = vp
        .execute(
            vec![f64s(&shape, &[0., 4.]), bools(&shape, &[false, true])],
            vec![Some(f64s(&shape, &[1., 2.]))],
        )
        .unwrap();
    assert_eq!(vals(result.derivatives[0].as_ref().unwrap()), [1., 0.5]);
    assert!(vp
        .execute(
            vec![f64s(&shape, &[0., 4.]), bools(&shape, &[true, true])],
            vec![Some(f64s(&shape, &[1., 2.]))]
        )
        .is_err());
    assert!(vp
        .execute(
            vec![f64s(&shape, &[-1., 4.]), bools(&shape, &[false, true])],
            vec![None]
        )
        .is_err());
    let jp = p
        .lower_derivative_graph(DerivativeMode::Jvp, &shape, &shapes, &l)
        .unwrap();
    assert!(jp
        .execute(
            vec![f64s(&shape, &[0., 4.]), bools(&shape, &[false, true])],
            vec![Some(f64s(&shape, &[1., 2.])), None]
        )
        .is_err());
    let j = jp
        .execute(
            vec![f64s(&shape, &[0., 4.]), bools(&shape, &[false, true])],
            vec![Some(f64s(&shape, &[0., 2.])), None],
        )
        .unwrap();
    assert_eq!(vals(j.derivatives[0].as_ref().unwrap()), [0., 0.5]);
    let q = compile("powi(x,-1024)", &[("x", Type::F64)]);
    let k = q
        .lower_derivative_graph(DerivativeMode::Jvp, &[1], &[vec![1]], &l)
        .unwrap();
    assert_eq!(
        vals(
            k.execute(vec![f64s(&[1], &[1.])], vec![Some(f64s(&[1], &[1.]))])
                .unwrap()
                .derivatives[0]
                .as_ref()
                .unwrap()
        ),
        [-1024.]
    );
    let tiny = tg::Limits {
        max_nodes: 3,
        ..l.clone()
    };
    assert!(p
        .lower_derivative_graph(DerivativeMode::Vjp, &shape, &shapes, &tiny)
        .is_err());
    // Zero expanded axes reduce to scalar zero at the original broadcast input.
    let z = compile("x+y", &[("x", Type::F64), ("y", Type::F64)]);
    let plan = z
        .lower_derivative_graph(DerivativeMode::Vjp, &[0, 3], &[vec![1, 3], vec![0, 3]], &l)
        .unwrap();
    let result = plan
        .execute(
            vec![f64s(&[1, 3], &[1., 2., 3.]), f64s(&[0, 3], &[])],
            vec![None],
        )
        .unwrap();
    assert_eq!(vals(result.derivatives[0].as_ref().unwrap()), [0., 0., 0.]);
    assert!(vals(result.derivatives[1].as_ref().unwrap()).is_empty());
}
