use aixr_formula_compiler::{
    CompileOptions, CompiledFormula, DomainPolicy, InputSpec, Limits, Type, Value, parse_formula,
};
use aixr_formula_numeric::experiments::{sigmoid_gate, softsign};
use aixr_formula_numeric::{Error, NumericFormula, NumericLimits};
fn formula(source: &str, names: &[&str]) -> CompiledFormula {
    parse_formula(
        source,
        names
            .iter()
            .map(|n| InputSpec::new(*n, Type::F64))
            .collect(),
        Limits::default(),
    )
    .unwrap()
    .compile(CompileOptions::default(), Limits::default())
    .unwrap()
}
fn close(a: f64, b: f64, t: f64) {
    assert!(
        (a - b).abs() <= t * (1. + b.abs()),
        "{a} != {b}, tolerance {t}"
    );
}
fn eqv(a: &[f64], b: &[f64], t: f64) {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        close(x, y, t);
    }
}
fn gradient(f: &CompiledFormula, x: &[f64], w: &[f64]) -> Vec<f64> {
    f.vjp(
        &x.iter().map(|&v| Value::f64(v)).collect::<Vec<_>>(),
        &w.iter().map(|&v| Some(Value::f64(v))).collect::<Vec<_>>(),
    )
    .unwrap()
    .input_gradients
    .iter()
    .map(|v| v.expect("real gradient").as_f64().unwrap())
    .collect()
}
fn objective(f: &CompiledFormula, x: &[f64], w: &[f64]) -> f64 {
    f.evaluate(&x.iter().map(|&v| Value::f64(v)).collect::<Vec<_>>())
        .unwrap()
        .iter()
        .zip(w)
        .map(|(v, &s)| v.as_f64().unwrap() * s)
        .sum()
}
#[test]
fn analytic_mixed_polynomial() {
    let f = formula("powi(x,3)-2*x*y-powi(y,6)", &["x", "y"]);
    let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
    let r = n.directional(&[1., 2.], &[3., -1.], &[1.]).unwrap();
    eqv(&r.gradient, &[-1., -194.], 1e-14);
    eqv(&r.hvp, &[20., 474.], 1e-14);
    close(r.second_directional, -414., 1e-14);
    close(r.first_directional, 191., 1e-14);
    eqv(
        &n.dense(&[1., 2.], &[1.]).unwrap().hessian,
        &[6., -2., -2., -480.],
        1e-14,
    );
}
#[test]
fn duplicate_edges_and_outputs() {
    let f = formula(
        "(x*x+y)*(x*x+y);x*x+y;(x*x+y)*(x*x+y)",
        &["x", "y", "unused"],
    );
    let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
    let r = n
        .directional(&[2., 3., 4.], &[1., -2., 7.], &[2., 0.5, -1.])
        .unwrap();
    eqv(&r.outputs, &[49., 7., 49.], 1e-14);
    eqv(&r.gradient, &[58., 14.5, 0.], 1e-14);
    eqv(&r.hvp, &[45., 4., 0.], 1e-14);
    close(r.second_directional, 37., 1e-14);
    eqv(&r.output_tangents, &[28., 2., 28.], 1e-14);
    eqv(&r.output_curvatures, &[36., 2., 36.], 1e-14);
    assert!(f.stats().cse_hits > 0);
}
#[test]
fn independent_gradient_fd_and_hessian_adjoint() {
    let f = formula(
        "exp(x*y)+log(z)+sqrt(z)+sin(x)+cos(y)+tanh(x-z)+sigmoid(y*z)+softplus(x/y)+powi(z,-3); x*y/z + min(x,y)+max(x,z)+abs(y)+relu(x)",
        &["x", "y", "z"],
    );
    let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
    let a = [0.7, 1.6, 2.4];
    let v = [0.3, -0.8, 0.2];
    let u = [-0.2, 0.4, -0.9];
    let w = [1.2, -0.7];
    let r = n.directional(&a, &v, &w).unwrap();
    eqv(&r.gradient, &gradient(&f, &a, &w), 2e-13);
    let h = 1e-5;
    let xp: Vec<_> = a.iter().zip(v).map(|(&x, d)| x + h * d).collect();
    let xm: Vec<_> = a.iter().zip(v).map(|(&x, d)| x - h * d).collect();
    let gp = gradient(&f, &xp, &w);
    let gm = gradient(&f, &xm, &w);
    let fd: Vec<_> = gp
        .iter()
        .zip(gm)
        .map(|(&a, b)| (a - b) / (2. * h))
        .collect();
    eqv(&r.hvp, &fd, 1e-8);
    let ru = n.directional(&a, &u, &w).unwrap();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(&x, &y)| x * y).sum::<f64>();
    close(dot(&u, &r.hvp), dot(&v, &ru.hvp), 1e-13);
    close(dot(&r.gradient, &v), r.first_directional, 1e-13);
    close(dot(&r.output_curvatures, &w), r.second_directional, 1e-13);
    let hh = 2e-4;
    let xp: Vec<_> = a.iter().zip(v).map(|(&x, d)| x + hh * d).collect();
    let xm: Vec<_> = a.iter().zip(v).map(|(&x, d)| x - hh * d).collect();
    let fd2 =
        (objective(&f, &xp, &w) - 2. * objective(&f, &a, &w) + objective(&f, &xm, &w)) / (hh * hh);
    close(r.second_directional, fd2, 1e-6);
    println!(
        "HVP {:?}, independent FD {:?}, second directional {} vs {}",
        r.hvp, fd, r.second_directional, fd2
    );
}
#[test]
fn quotient_analytic_and_zero_directions() {
    let f = formula("x/y", &["x", "y"]);
    let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
    let d = n.dense(&[3., 2.], &[1.]).unwrap();
    eqv(&d.gradient, &[0.5, -0.75], 1e-15);
    eqv(&d.hessian, &[0., -0.25, -0.25, 0.75], 1e-15);
    eqv(
        &n.directional(&[3., 2.], &[0., 0.], &[1.]).unwrap().hvp,
        &[0., 0.],
        0.,
    );
    eqv(
        &n.directional(&[3., 2.], &[1., 1.], &[0.]).unwrap().hvp,
        &[0., 0.],
        0.,
    );
}
#[test]
fn constants_empty_variables_and_unused_variables() {
    let f = formula("2*3", &[]);
    let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
    let d = n.dense(&[], &[1.]).unwrap();
    assert_eq!(d.dimension, 0);
    assert!(d.gradient.is_empty() && d.hessian.is_empty());
    eqv(&d.outputs, &[6.], 0.);
    let f = formula("powi(x,0)+powi(x,1)+powi(x,2)", &["x", "y"]);
    let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
    let d = n.dense(&[0., 2.], &[1.]).unwrap();
    eqv(&d.gradient, &[1., 0.], 0.);
    eqv(&d.hessian, &[2., 0., 0., 0.], 0.);
}
#[test]
fn nonsmooth_rejections_and_branches() {
    for s in ["abs(x)", "relu(x)", "sqrt(x)", "min(x,0)", "max(0,x)"] {
        let f = formula(s, &["x"]);
        let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
        assert!(
            matches!(
                n.directional(&[0.], &[1.], &[1.]),
                Err(Error::NonSmooth { .. })
            ),
            "{s}"
        );
    }
    let f = formula("abs(x)+relu(x)+max(x,1)+min(x,2)", &["x"]);
    let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
    eqv(
        &n.directional(&[-2.], &[1.], &[1.]).unwrap().gradient,
        &[0.],
        0.,
    );
    eqv(
        &n.directional(&[3.], &[1.], &[1.]).unwrap().gradient,
        &[3.],
        0.,
    );
    assert!(n.directional(&[1.], &[0.], &[0.]).is_err());
}
#[test]
fn checked_and_ieee_invalid_inputs() {
    let f = formula("log(x)", &["x"]);
    let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
    assert!(n.directional(&[-1.], &[1.], &[1.]).is_err());
    assert!(n.directional(&[1.], &[f64::NAN], &[1.]).is_err());
    assert!(n.directional(&[1.], &[1.], &[f64::INFINITY]).is_err());
    assert!(n.directional(&[1.], &[], &[1.]).is_err());
    let f = parse_formula(
        "1/x",
        vec![InputSpec::new("x", Type::F64)],
        Limits::default(),
    )
    .unwrap()
    .compile(
        CompileOptions {
            policy: DomainPolicy::Ieee,
            ..Default::default()
        },
        Limits::default(),
    )
    .unwrap();
    let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
    assert!(n.directional(&[0.], &[1.], &[1.]).is_err());
    assert!(n.directional(&[f64::MIN_POSITIVE], &[1.], &[1.]).is_err());
}
#[test]
fn unsupported_types_and_bounds() {
    let f = formula("select(x>0,x,-x)", &["x"]);
    assert!(matches!(
        NumericFormula::new(&f, NumericLimits::default()),
        Err(Error::Unsupported { .. })
    ));
    let f = parse_formula(
        "x*x",
        vec![InputSpec::new("x", Type::F32)],
        Limits::default(),
    )
    .unwrap()
    .compile(CompileOptions::default(), Limits::default())
    .unwrap();
    assert!(NumericFormula::new(&f, NumericLimits::default()).is_err());
    let f = formula("x*y", &["x", "y"]);
    assert!(
        NumericFormula::new(
            &f,
            NumericLimits {
                max_nodes: 1,
                ..Default::default()
            }
        )
        .is_err()
    );
    let n = NumericFormula::new(
        &f,
        NumericLimits {
            max_dense_entries: 3,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(n.dense(&[1., 2.], &[1.]).is_err());
    let n = NumericFormula::new(
        &f,
        NumericLimits {
            max_work: 22,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(n.directional(&[1., 2.], &[1., 0.], &[1.]).is_ok());
    assert!(n.dense(&[1., 2.], &[1.]).is_err());
}
#[test]
fn stable_experimental_jets() {
    for x in [-20., -3., -0.5, 0.5, 3., 20.] {
        let sf = formula("x/(1+abs(x))", &["x"]);
        let gf = formula("x*sigmoid(x)", &["x"]);
        for (f, j) in [(sf, softsign(x).unwrap()), (gf, sigmoid_gate(x).unwrap())] {
            let n = NumericFormula::new(&f, NumericLimits::default()).unwrap();
            let r = n.directional(&[x], &[1.], &[1.]).unwrap();
            close(j.value, r.outputs[0], 1e-14);
            close(j.first, r.gradient[0], 1e-14);
            close(j.second, r.hvp[0], 1e-13);
            let h = 1e-4;
            let xp = objective(&f, &[x + h], &[1.]);
            let xm = objective(&f, &[x - h], &[1.]);
            close(j.first, (xp - xm) / (2. * h), 1e-7);
            close(j.second, (xp - 2. * j.value + xm) / (h * h), 1e-6);
        }
    }
    let tail = softsign(1e100).unwrap();
    close(tail.value, 1., 0.);
    assert_eq!(tail.first, 1e-200);
    close(tail.second / (-2e-300), 1., 1e-14);
    assert!(softsign(0.).is_err());
    assert_eq!(sigmoid_gate(f64::MAX).unwrap().first, 1.);
    assert_eq!(sigmoid_gate(-f64::MAX).unwrap().first, 0.);
    let j = sigmoid_gate(0.).unwrap();
    eqv(&[j.value, j.first, j.second], &[0., 0.5, 0.5], 0.);
}

#[test]
fn compiled_and_unoptimized_sweeps_and_deterministic_grid() {
    let spec = parse_formula(
        "exp(x*y)+sin(y)+x*x;x*x+x*y/(1+z*z);exp(x*y)+sin(y)+x*x",
        ["x", "y", "z"]
            .into_iter()
            .map(|n| InputSpec::new(n, Type::F64))
            .collect(),
        Limits::default(),
    )
    .unwrap();
    let a = spec
        .compile(CompileOptions::default(), Limits::default())
        .unwrap();
    let b = spec
        .compile(
            CompileOptions {
                cse: false,
                constant_fold: false,
                ..Default::default()
            },
            Limits::default(),
        )
        .unwrap();
    let na = NumericFormula::new(&a, NumericLimits::default()).unwrap();
    let nb = NumericFormula::new(&b, NumericLimits::default()).unwrap();
    let v = [0.2, -0.5, 0.3];
    let w = [1.5, -0.2, -0.7];
    let h = 1e-5;
    let mut max_fd: f64 = 0.;
    for i in 0..100 {
        let x = [
            (i % 10) as f64 * 0.17 - 0.6,
            (i / 10) as f64 * 0.13 - 0.5,
            0.1 + i as f64 * 0.02,
        ];
        let ra = na.directional(&x, &v, &w).unwrap();
        let rb = nb.directional(&x, &v, &w).unwrap();
        eqv(&ra.outputs, &rb.outputs, 0.);
        eqv(&ra.gradient, &rb.gradient, 1e-13);
        eqv(&ra.hvp, &rb.hvp, 1e-13);
        let xp: Vec<_> = x.iter().zip(v).map(|(&x, d)| x + h * d).collect();
        let xm: Vec<_> = x.iter().zip(v).map(|(&x, d)| x - h * d).collect();
        let gp = gradient(&a, &xp, &w);
        let gm = gradient(&a, &xm, &w);
        for ((&p, m), hv) in gp.iter().zip(gm).zip(&ra.hvp) {
            let fd = (p - m) / (2. * h);
            max_fd = max_fd.max((fd - hv).abs());
            close(*hv, fd, 1e-8);
        }
        close(
            ra.output_curvatures.iter().zip(w).map(|(x, y)| x * y).sum(),
            ra.second_directional,
            1e-13,
        );
    }
    println!(
        "100 points, CSE {} -> {} nodes, max absolute FD HVP error {max_fd:.3e}",
        b.instructions().len(),
        a.instructions().len()
    );
}
