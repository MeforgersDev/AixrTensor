use aixr_core::{DType, Tensor};
use aixr_formula::{Bindings, Formula};
use std::collections::BTreeMap;

fn f64s(data: Vec<f64>, shape: &[usize]) -> Tensor {
    Tensor::from_f64(data, shape).unwrap()
}
fn assert_close(actual: &[f64], expected: &[f64], atol: f64, rtol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= atol + rtol * b.abs(),
            "index {i}: {a} != {b}"
        );
    }
}
#[test]
fn precedence_and_literal_exponents() {
    let f = Formula::parse("1.5e2 + 2 * (3-5) / -2").unwrap();
    let out = f.evaluate(&BTreeMap::new()).unwrap();
    assert_eq!(out.dtype(), DType::F32);
    assert_close(&out.to_vec_f64().unwrap(), &[152.0], 0.0, 0.0);
}
#[test]
fn softsign_native_tensor_formula_with_exact_known_gradient() {
    let f = Formula::parse("x/(1+abs(x))").unwrap();
    let x = f64s(vec![-2.0, -1.0, 0.0, 1.0, 2.0], &[5]);
    let i = Bindings::from([("x".into(), x)]);
    let d = Bindings::from([("x".into(), Tensor::ones(&[5], DType::F64).unwrap())]);
    let r = f.jvp(&i, &d).unwrap();
    assert_close(
        &r.value.to_vec_f64().unwrap(),
        &[-2.0 / 3.0, -0.5, 0.0, 0.5, 2.0 / 3.0],
        1e-14,
        1e-14,
    );
    assert_close(
        &r.tangent.to_vec_f64().unwrap(),
        &[1.0 / 9.0, 0.25, 1.0, 0.25, 1.0 / 9.0],
        1e-14,
        1e-14,
    );
}
#[test]
fn forward_directional_derivative_matches_independent_scalar_math() {
    let f = Formula::parse("tanh(x*y)+exp(x/3)+sqrt(y+4)-log(y+2)+sigmoid(x)").unwrap();
    let xs = [-1.0, -0.2, 0.7, 2.0];
    let ys = [0.8, -0.4, 1.2, 0.5];
    let dx = [0.4, 1.0, -1.0, 2.0];
    let dy = [-0.2, 0.5, 0.9, -1.1];
    let i = Bindings::from([
        ("x".into(), f64s(xs.to_vec(), &[4])),
        ("y".into(), f64s(ys.to_vec(), &[4])),
    ]);
    let d = Bindings::from([
        ("x".into(), f64s(dx.to_vec(), &[4])),
        ("y".into(), f64s(dy.to_vec(), &[4])),
    ]);
    let r = f.jvp(&i, &d).unwrap();
    let scalar = |x: f64, y: f64| {
        (x * y).tanh() + (x / 3.).exp() + (y + 4.).sqrt() - (y + 2.).ln() + 1. / (1. + (-x).exp())
    };
    let h = 1e-5;
    let ref_values = (0..4).map(|j| scalar(xs[j], ys[j])).collect::<Vec<_>>();
    let ref_deriv = (0..4)
        .map(|j| {
            (scalar(xs[j] + h * dx[j], ys[j] + h * dy[j])
                - scalar(xs[j] - h * dx[j], ys[j] - h * dy[j]))
                / (2. * h)
        })
        .collect::<Vec<_>>();
    assert_close(&r.value.to_vec_f64().unwrap(), &ref_values, 1e-13, 1e-13);
    assert_close(&r.tangent.to_vec_f64().unwrap(), &ref_deriv, 1e-8, 1e-8);
}
#[test]
fn broadcasting_and_noncontiguous_view() {
    let f = Formula::parse("x*y+1").unwrap();
    let x = f64s(vec![1., 2., 3., 4.], &[2, 2]).transpose(0, 1).unwrap();
    let y = f64s(vec![10., 20.], &[2]);
    let i = Bindings::from([("x".into(), x), ("y".into(), y)]);
    let d = Bindings::from([("y".into(), f64s(vec![2., 3.], &[2]))]);
    let r = f.jvp(&i, &d).unwrap();
    assert_eq!(r.value.shape(), &[2, 2]);
    assert_close(
        &r.value.to_vec_f64().unwrap(),
        &[11., 61., 21., 81.],
        0.,
        0.,
    );
    assert_close(&r.tangent.to_vec_f64().unwrap(), &[2., 9., 4., 12.], 0., 0.);
}
#[test]
fn malformed_and_resource_exhaustion_rejected() {
    for input in [
        "",
        "foo(x)",
        "1e",
        "x +",
        "x; shell()",
        "1e999",
        "(.5",
        "x y",
        "x+y)",
    ] {
        assert!(Formula::parse(input).is_err(), "accepted {input}");
    }
    assert!(Formula::parse(&"(".repeat(1000)).is_err());
    assert!(Formula::parse(&vec!["1"; 300].join("+")).is_err());
    let f = Formula::parse("x+y").unwrap();
    let b = Bindings::from([("x".into(), f64s(vec![1.], &[1]))]);
    assert!(f.evaluate(&b).is_err());
}
#[test]
fn dtype_policy_and_direction_validation() {
    let f = Formula::parse("relu(x)+2").unwrap();
    let i = Bindings::from([(
        "x".into(),
        Tensor::from_f32(vec![-2., 0., 3.], &[3]).unwrap(),
    )]);
    let p = Bindings::from([("x".into(), Tensor::ones(&[3], DType::F32).unwrap())]);
    let r = f.jvp(&i, &p).unwrap();
    assert_eq!(r.value.dtype(), DType::F32);
    assert_eq!(r.value.to_vec_f64().unwrap(), vec![2., 2., 5.]);
    assert_eq!(r.tangent.to_vec_f64().unwrap(), vec![0., 0., 1.]);
    let p = Bindings::from([("x".into(), Tensor::ones(&[3], DType::F64).unwrap())]);
    assert!(f.jvp(&i, &p).is_err());
}

#[test]
fn broadcast_admission_rejects_large_intermediate_before_evaluation() {
    use aixr_formula::EvalLimits;
    let f = Formula::parse("x*y+1").unwrap();
    let values = Bindings::from([
        ("x".into(), Tensor::ones(&[64, 1], DType::F32).unwrap()),
        ("y".into(), Tensor::ones(&[1, 64], DType::F32).unwrap()),
    ]);
    let denied = EvalLimits {
        max_tensor_elements: 1024,
        max_element_work: 100_000,
    };
    assert!(f.evaluate_with_limits(&values, denied).is_err());
    let bounded = EvalLimits {
        max_tensor_elements: 4096,
        max_element_work: 100_000,
    };
    assert_eq!(
        f.evaluate_with_limits(&values, bounded).unwrap().shape(),
        &[64, 64]
    );
    let work_limited = EvalLimits {
        max_tensor_elements: 4096,
        max_element_work: 1000,
    };
    assert!(f.evaluate_with_limits(&values, work_limited).is_err());
}

#[test]
fn jvp_does_not_mask_undefined_derivatives() {
    let f = Formula::parse("relu(log(x))").unwrap();
    let values = Bindings::from([("x".into(), f64s(vec![-1.0], &[1]))]);
    assert!(f.jvp(&values, &Bindings::new()).is_err());
    let f = Formula::parse("relu(x)").unwrap();
    let values = Bindings::from([("x".into(), f64s(vec![f64::NAN], &[1]))]);
    assert!(f.jvp(&values, &Bindings::new()).is_err());
}
