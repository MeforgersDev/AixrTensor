use aixr_autograd::{GraphAdLimits, Tape, Var};
use aixr_core::Tensor;
fn scalar(t: &mut Tape, x: f64) -> Var {
    t.variable(Tensor::from_f64(vec![x], &[]).unwrap()).unwrap()
}
fn c(t: &mut Tape, x: f64) -> Var {
    t.constant(Tensor::from_f64(vec![x], &[]).unwrap()).unwrap()
}
fn val(t: &Tape, v: &Var) -> f64 {
    t.value(v).unwrap().to_vec_f64().unwrap()[0]
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-10 * (1. + b.abs()), "{a} != {b}");
}
#[test]
fn custom_pointwise_composition_and_mixed_hessian() {
    let lim = GraphAdLimits::default();
    let mut n = 0;
    for i in -5..6 {
        for j in -4..5 {
            let (xv, yv) = (i as f64 * 0.3, j as f64 * 0.2);
            let mut t = Tape::new();
            let x = scalar(&mut t, xv);
            let y = scalar(&mut t, yv);
            let two = c(&mut t, 2.);
            let three = c(&mut t, 3.);
            let xx = t.square(&x).unwrap();
            let yy = t.square(&y).unwrap();
            let xxy = t.mul(&xx, &y).unwrap();
            let yyy = t.mul(&yy, &y).unwrap();
            let primal = t.add(&xxy, &yyy).unwrap();
            let xy = t.mul(&x, &y).unwrap();
            let dx = t.mul(&two, &xy).unwrap();
            let y3 = t.mul(&three, &yy).unwrap();
            let dy = t.add(&xx, &y3).unwrap();
            let f = t
                .custom_pointwise(&primal, &[(x.clone(), dx), (y.clone(), dy)])
                .unwrap();
            let gx = t.differentiate(&f, &x, lim).unwrap();
            let gy = t.differentiate(&f, &y, lim).unwrap();
            close(val(&t, &f), xv * xv * yv + yv * yv * yv);
            close(val(&t, &gx), 2. * xv * yv);
            close(val(&t, &gy), xv * xv + 3. * yv * yv);
            let plain = t.backward(&f).unwrap();
            close(
                plain.get(&x).unwrap().unwrap().to_vec_f64().unwrap()[0],
                2. * xv * yv,
            );
            close(
                plain.get(&y).unwrap().unwrap().to_vec_f64().unwrap()[0],
                xv * xv + 3. * yv * yv,
            );
            assert!(plain.get(&primal).unwrap().is_none());
            let gxx = t.differentiate(&gx, &x, lim).unwrap();
            let gxy = t.differentiate(&gx, &y, lim).unwrap();
            let gyx = t.differentiate(&gy, &x, lim).unwrap();
            let gyy = t.differentiate(&gy, &y, lim).unwrap();
            close(val(&t, &gxx), 2. * yv);
            close(val(&t, &gxy), 2. * xv);
            close(val(&t, &gyx), 2. * xv);
            close(val(&t, &gyy), 6. * yv);
            let dxx_y = t.differentiate(&gxx, &y, lim).unwrap();
            let dyy_y = t.differentiate(&gyy, &y, lim).unwrap();
            close(val(&t, &dxx_y), 2.);
            close(val(&t, &dyy_y), 6.);
            let vx = c(&mut t, 0.7);
            let vy = c(&mut t, -0.4);
            let dirs = [(x.clone(), vx), (y.clone(), vy)];
            let jvp = t.jvp_graph(&f, &dirs, lim).unwrap();
            let hvx = t.jvp_graph(&gx, &dirs, lim).unwrap();
            let hvy = t.jvp_graph(&gy, &dirs, lim).unwrap();
            close(
                val(&t, &jvp),
                1.4 * xv * yv - 0.4 * (xv * xv + 3. * yv * yv),
            );
            close(val(&t, &hvx), 1.4 * yv - 0.8 * xv);
            close(val(&t, &hvy), 1.4 * xv - 2.4 * yv);
            let seed = scalar(&mut t, 1.7);
            let vjp = t.vjp_graph(&f, &seed, lim).unwrap();
            let sx = vjp.get(&x).unwrap().unwrap();
            close(val(&t, sx), 3.4 * xv * yv);
            let sd = t.differentiate(sx, &seed, lim).unwrap();
            close(val(&t, &sd), 2. * xv * yv);
            n += 16;
        }
    }
    println!("{n} native custom rule analytic scalar checks (99 fixtures)");
}
#[test]
fn intentionally_overridden_rule_and_guards() {
    let mut t = Tape::new();
    let l = GraphAdLimits::default();
    let x = scalar(&mut t, 2.);
    let p = t.square(&x).unwrap();
    // A deliberately different local rule proves the primal's built-in VJP is bypassed.
    let f = t.custom_pointwise(&p, &[(x.clone(), p.clone())]).unwrap();
    let d = t.differentiate(&f, &x, l).unwrap();
    close(val(&t, &d), 4.);
    let dd = t.differentiate(&d, &x, l).unwrap();
    close(val(&t, &dd), 4.);
    let ddd = t.differentiate(&dd, &x, l).unwrap();
    close(val(&t, &ddd), 2.);
    let initial = t.len();
    assert!(t.custom_pointwise(&p, &[]).is_err());
    assert!(t
        .custom_pointwise(&p, &[(x.clone(), p.clone()), (x.clone(), p.clone())])
        .is_err());
    let mut other = Tape::new();
    let foreign = scalar(&mut other, 1.);
    assert!(t.custom_pointwise(&p, &[(foreign, p.clone())]).is_err());
    assert_eq!(t.len(), initial);
    let before = t.len();
    assert!(t
        .differentiate(
            &f,
            &x,
            GraphAdLimits {
                max_new_nodes: 0,
                ..l
            }
        )
        .is_err());
    assert_eq!(t.len(), before);
}

#[test]
fn pointwise_vector_f32_hessian_and_finite_difference() {
    let l = GraphAdLimits::default();
    let xvals = [-1.2f32, 0.4, 1.7];
    let mut t = Tape::new();
    let x = t
        .variable(Tensor::from_f32(xvals.to_vec(), &[3]).unwrap())
        .unwrap();
    let xx = t.square(&x).unwrap();
    let y = t.mul(&xx, &x).unwrap();
    let three = t
        .constant(Tensor::from_f32(vec![3.; 3], &[3]).unwrap())
        .unwrap();
    let partial = t.mul(&xx, &three).unwrap();
    let f = t.custom_pointwise(&y, &[(x.clone(), partial)]).unwrap();
    let loss = t.sum_all(&f).unwrap();
    let h = t.hessian(&loss, &x, l).unwrap().to_vec_f64().unwrap();
    let direction = [0.7f32, -0.2, 0.4];
    let d = t
        .constant(Tensor::from_f32(direction.to_vec(), &[3]).unwrap())
        .unwrap();
    let g = t.differentiate(&loss, &x, l).unwrap();
    let hv = t.jvp_graph(&g, &[(x.clone(), d)], l).unwrap();
    let hv = t.value(&hv).unwrap().to_vec_f64().unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 6. * xvals[i] as f64 } else { 0. };
            assert!((h[i * 3 + j] - expected).abs() < 1e-6);
        }
        let eps = 1e-3;
        let x = xvals[i] as f64;
        let d = direction[i] as f64;
        let fd = (3. * (x + eps * d).powi(2) - 3. * (x - eps * d).powi(2)) / (2. * eps);
        assert!((hv[i] - fd).abs() < 2e-6);
    }
    let scalar = scalar(&mut t, 1.);
    assert!(t.custom_pointwise(&f, &[(x, scalar)]).is_err());
}
