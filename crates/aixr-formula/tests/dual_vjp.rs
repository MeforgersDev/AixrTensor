//! Independent forward-mode/reverse-mode duality on nontrivial broadcasting.
use aixr_autograd::Tape;
use aixr_core::Tensor;
use aixr_formula::{Bindings, Formula};

fn f(data: Vec<f64>, shape: &[usize]) -> Tensor {
    Tensor::from_f64(data, shape).unwrap()
}
fn dot(a: &Tensor, b: &Tensor) -> f64 {
    let a = a.to_vec_f64().unwrap();
    let b = b.to_vec_f64().unwrap();
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
#[test]
fn jvp_and_vjp_duality_matches_finite_difference() {
    // z = tanh(x*y + x) + sigmoid(y), with two differently
    // broadcast inputs. The reverse path must reduce broadcast gradients.
    let a = f(vec![-0.6, 1.1], &[2, 1]);
    let b = f(vec![0.4, -0.7, 1.2], &[1, 3]);
    let da = f(vec![0.2, 0.9], &[2, 1]);
    let db = f(vec![0.3, 0.8, -0.4], &[1, 3]);
    let cotangent = f(vec![1.3, -0.4, 0.5, 0.2, -1.2, 0.7], &[2, 3]);
    let formula = Formula::parse("tanh(x*y+x)+sigmoid(y)").unwrap();
    let inputs = Bindings::from([("x".into(), a.clone()), ("y".into(), b.clone())]);
    let dirs = Bindings::from([("x".into(), da.clone()), ("y".into(), db.clone())]);
    let jvp = formula.jvp(&inputs, &dirs).unwrap();

    let mut tape = Tape::new();
    let av = tape.variable(a.clone()).unwrap();
    let bv = tape.variable(b.clone()).unwrap();
    let ab = tape.mul(&av, &bv).unwrap();
    let s = tape.add(&ab, &av).unwrap();
    let ts = tape.tanh(&s).unwrap();
    let sb = tape.sigmoid(&bv).unwrap();
    let z = tape.add(&ts, &sb).unwrap();
    let grad = tape.backward_with_seed(&z, &cotangent).unwrap();
    let ga = grad.get(&av).unwrap().unwrap();
    let gb = grad.get(&bv).unwrap().unwrap();
    assert_eq!(ga.shape(), a.shape());
    assert_eq!(gb.shape(), b.shape());
    let forward = dot(&jvp.tangent, &cotangent);
    let reverse = dot(ga, &da) + dot(gb, &db);
    assert!(
        (forward - reverse).abs() < 1e-11,
        "duality failure: {forward} {reverse}"
    );

    // Independent scalar reference, not reusing either tensor derivative path.
    let x = [-0.6_f64, 1.1];
    let y = [0.4_f64, -0.7, 1.2];
    let dx = [0.2, 0.9];
    let dy = [0.3, 0.8, -0.4];
    let c = [1.3, -0.4, 0.5, 0.2, -1.2, 0.7];
    let scalar = |h: f64| {
        let mut total = 0.0;
        for i in 0..2 {
            for j in 0..3 {
                let xx = x[i] + h * dx[i];
                let yy = y[j] + h * dy[j];
                total += c[i * 3 + j] * ((xx * yy + xx).tanh() + 1. / (1. + (-yy).exp()));
            }
        }
        total
    };
    let h = 1e-5;
    let fd = (scalar(h) - scalar(-h)) / (2. * h);
    assert!(
        (reverse - fd).abs() < 1e-8,
        "finite difference failure: {reverse} {fd}"
    );
}
