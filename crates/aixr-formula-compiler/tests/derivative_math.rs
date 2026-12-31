use aixr_formula_compiler::{
    parse_formula, CompileOptions, DomainPolicy, InputSpec, Limits, Result, Type, Value,
};
fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol + tol * b.abs(),
        "actual {a:.16e}, expected {b:.16e}, tolerance {tol}"
    );
}
fn numeric(x: Option<Value>) -> f64 {
    x.unwrap().as_f64().unwrap()
}
fn diff(x: &[f64], h: f64, f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let mut v = x.to_vec();
    (0..x.len())
        .map(|i| {
            v[i] = x[i] + h;
            let a = f(&v);
            v[i] = x[i] - h;
            let b = f(&v);
            v[i] = x[i];
            (a - b) / (2. * h)
        })
        .collect()
}
fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(x, y)| x * y).sum()
}
fn sig(name: &str) -> InputSpec {
    InputSpec::new(name, Type::F64)
}

#[test]
fn all_differentiable_elementary_ops_match_independent_central_difference() -> Result<()> {
    let expression="exp(tanh(x))+log(sigmoid(y)+2)+sqrt(x*x+0.5)+sin(x*y)+cos(y)+softplus(x-y)+powi(y,-2)+abs(x)+relu(y)+min(x,y)+max(x,y)+x/y";
    let oracle = |v: &[f64]| {
        let x = v[0];
        let y = v[1];
        x.tanh().exp()
            + (1. / (1. + (-y).exp()) + 2.).ln()
            + (x * x + 0.5).sqrt()
            + (x * y).sin()
            + y.cos()
            + (1. + (x - y).exp()).ln()
            + y.powi(-2)
            + x.abs()
            + y.max(0.)
            + x.min(y)
            + x.max(y)
            + x / y
    };
    let x = [-0.7, 1.3];
    let dir = [0.5, -0.9];
    let expected = diff(&x, 1e-6, oracle);
    let program = parse_formula(expression, vec![sig("x"), sig("y")], Limits::default())?
        .compile(Default::default(), Limits::default())?;
    let inputs = x.map(Value::f64);
    let vjp = program.vjp(&inputs, &[Some(Value::f64(1.))])?;
    close(vjp.outputs[0].as_f64().unwrap(), oracle(&x), 1e-12);
    for (a, b) in vjp.input_gradients.iter().zip(&expected) {
        close(numeric(*a), *b, 2e-8);
    }
    let jvp = program.jvp(&inputs, &dir.map(|x| Some(Value::f64(x))))?;
    close(numeric(jvp.tangents[0]), dot(&expected, &dir), 2e-8);
    Ok(())
}

#[test]
fn shared_multi_output_graph_cse_preserves_adjoint_identity_and_finite_difference() -> Result<()> {
    let source = "x*x+y; sin(x*x+y)+x*y; select(x>y,(x*x+y)*x,(x*x+y)*y); x*x+y";
    let spec = parse_formula(source, vec![sig("x"), sig("y")], Limits::default())?;
    let base = spec.compile(
        CompileOptions {
            cse: false,
            constant_fold: false,
            ..Default::default()
        },
        Limits::default(),
    )?;
    let candidate = spec.compile(Default::default(), Limits::default())?;
    let x = [1.2, 0.3];
    let v = [-0.7, 0.4];
    let u = [0.2, -0.6, 1.3, 0.5];
    let input = x.map(Value::f64);
    let direction = v.map(|x| Some(Value::f64(x)));
    let seed = u.map(|x| Some(Value::f64(x)));
    let oracle = |x: &[f64]| {
        let s = x[0] * x[0] + x[1];
        [s, s.sin() + x[0] * x[1], s * x[0].max(x[1]), s]
    };
    let expected = diff(&x, 1e-6, |x| dot(&oracle(x), &u));
    let j = candidate.jvp(&input, &direction)?;
    let g = candidate.vjp(&input, &seed)?;
    let oldj = base.jvp(&input, &direction)?;
    let oldg = base.vjp(&input, &seed)?;
    assert_eq!(j.outputs, oldj.outputs);
    assert_eq!(g.outputs, oldg.outputs);
    for (a, b) in j.tangents.iter().zip(oldj.tangents) {
        close(numeric(*a), numeric(b), 1e-12);
    }
    for ((a, b), expected) in g
        .input_gradients
        .iter()
        .zip(oldg.input_gradients)
        .zip(expected)
    {
        close(numeric(*a), numeric(b), 1e-12);
        close(numeric(*a), expected, 2e-8);
    }
    let jv: Vec<f64> = j.tangents.iter().map(|&v| numeric(v)).collect();
    let vjp: Vec<f64> = g.input_gradients.iter().map(|&v| numeric(v)).collect();
    close(dot(&jv, &u), dot(&v, &vjp), 1e-12);
    Ok(())
}

#[test]
fn duplicate_operands_and_duplicate_outputs_sum_reverse_cotangents() -> Result<()> {
    let p = parse_formula("x*x+x*x; x*x+x*x", vec![sig("x")], Limits::default())?
        .compile(Default::default(), Limits::default())?;
    let v = p.vjp(
        &[Value::f64(3.)],
        &[Some(Value::f64(2.)), Some(Value::f64(5.))],
    )?;
    assert_eq!(v.input_gradients, vec![Some(Value::f64(84.))]);
    let j = p.jvp(&[Value::f64(3.)], &[Some(Value::f64(0.5))])?;
    assert_eq!(j.tangents, vec![Some(Value::f64(6.)), Some(Value::f64(6.))]);
    Ok(())
}

#[test]
fn min_max_equal_tie_and_abs_relu_zero_subgradients() -> Result<()> {
    let p = parse_formula(
        "min(x,y)+max(x,y)+abs(x)+relu(x)",
        vec![sig("x"), sig("y")],
        Limits::default(),
    )?
    .compile(Default::default(), Limits::default())?;
    let g = p.vjp(&[Value::f64(0.), Value::f64(-0.)], &[Some(Value::f64(1.))])?;
    assert_eq!(
        g.input_gradients,
        vec![Some(Value::f64(1.)), Some(Value::f64(1.))]
    );
    let j = p.jvp(
        &[Value::f64(0.), Value::f64(0.)],
        &[Some(Value::f64(2.)), Some(Value::f64(3.))],
    )?;
    assert_eq!(j.tangents, vec![Some(Value::f64(5.))]);
    Ok(())
}

#[test]
fn select_routes_only_selected_float_branch_and_bool_has_no_gradient() -> Result<()> {
    let p = parse_formula(
        "select(flag,x*x,y*y); x<y",
        vec![InputSpec::new("flag", Type::Bool), sig("x"), sig("y")],
        Limits::default(),
    )?
    .compile(Default::default(), Limits::default())?;
    let inputs = [Value::boolean(false), Value::f64(2.), Value::f64(3.)];
    let g = p.vjp(&inputs, &[Some(Value::f64(1.)), None])?;
    assert_eq!(
        g.input_gradients,
        vec![None, Some(Value::f64(0.)), Some(Value::f64(6.))]
    );
    let j = p.jvp(&inputs, &[None, Some(Value::f64(8.)), Some(Value::f64(2.))])?;
    assert_eq!(j.tangents, vec![Some(Value::f64(12.)), None]);
    assert!(p
        .jvp(&inputs, &[Some(Value::boolean(true)), None, None])
        .is_err());
    assert!(p.vjp(&inputs, &[None, Some(Value::boolean(true))]).is_err());
    Ok(())
}

#[test]
fn singular_derivative_only_errors_when_active_and_not_constant_only() -> Result<()> {
    let options = CompileOptions {
        constant_fold: false,
        ..Default::default()
    };
    let p = parse_formula("sqrt(x)", vec![sig("x")], Limits::default())?
        .compile(options, Limits::default())?;
    let x = [Value::f64(0.)];
    assert!(p.vjp(&x, &[Some(Value::f64(1.))]).is_err());
    assert!(p.jvp(&x, &[Some(Value::f64(1.))]).is_err());
    assert_eq!(
        p.vjp(&x, &[None])?.input_gradients,
        vec![Some(Value::f64(0.))]
    );
    assert_eq!(p.jvp(&x, &[None])?.tangents, vec![Some(Value::f64(0.))]);
    let p = parse_formula(
        "x+sqrt(0); select(false,sqrt(x),1)",
        vec![sig("x")],
        Limits::default(),
    )?
    .compile(options, Limits::default())?;
    // sqrt(0) as constant and unselected sqrt(x) have no needed reverse path.
    assert_eq!(
        p.vjp(&x, &[Some(Value::f64(1.)), Some(Value::f64(1.))])?
            .input_gradients,
        vec![Some(Value::f64(1.))]
    );
    Ok(())
}

#[test]
fn explicitly_typed_cast_derivative_preserves_precision_contract() -> Result<()> {
    let p = parse_formula("f64(f32(x)*f32(x))", vec![sig("x")], Limits::default())?
        .compile(Default::default(), Limits::default())?;
    let x = 1.234567891234;
    let expected = f64::from(2. * x as f32);
    let g = p.vjp(&[Value::f64(x)], &[Some(Value::f64(1.))])?;
    assert_eq!(numeric(g.input_gradients[0]), expected);
    assert_eq!(g.input_gradients[0].unwrap().ty(), Type::F64);
    let j = p.jvp(&[Value::f64(x)], &[Some(Value::f64(1.))])?;
    assert_eq!(numeric(j.tangents[0]), expected);
    assert!(p.jvp(&[Value::f64(x)], &[Some(Value::f32(1.))]).is_err());
    Ok(())
}

#[test]
fn ieee_nonfinite_derivative_and_powi_zero_edge_cases() -> Result<()> {
    let p = parse_formula("powi(x,0);powi(x,1)", vec![sig("x")], Limits::default())?
        .compile(Default::default(), Limits::default())?;
    let x = [Value::f64(0.)];
    assert_eq!(
        p.jvp(&x, &[Some(Value::f64(1.))])?.tangents,
        vec![Some(Value::f64(0.)), Some(Value::f64(1.))]
    );
    let p = parse_formula("sqrt(x)", vec![sig("x")], Limits::default())?.compile(
        CompileOptions {
            policy: DomainPolicy::Ieee,
            ..Default::default()
        },
        Limits::default(),
    )?;
    assert_eq!(
        numeric(p.vjp(&x, &[Some(Value::f64(1.))])?.input_gradients[0]),
        f64::INFINITY
    );
    assert_eq!(numeric(p.vjp(&x, &[None])?.input_gradients[0]), 0.);
    let p = parse_formula("powi(x,-1)", vec![sig("x")], Limits::default())?
        .compile(Default::default(), Limits::default())?;
    assert!(p.evaluate(&x).is_err());
    Ok(())
}
