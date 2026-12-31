use aixr_autograd::Tape;
use aixr_checkpoint_grad::{
    Activation, CheckpointPolicy, DenseLayer, Error, Gradients, Limits, Sequential,
};
use aixr_core::{DType, Tensor, ops};

fn tensor(values: Vec<f64>, shape: &[usize]) -> Tensor {
    Tensor::from_f64(values, shape).unwrap()
}
fn values(x: &Tensor) -> Vec<f64> {
    x.to_vec_f64().unwrap()
}
fn close(a: f64, b: f64, t: f64) {
    assert!(
        (a - b).abs() <= t * (1. + b.abs()),
        "{a} != {b} tolerance {t}"
    );
}
fn eq(a: &Tensor, b: &Tensor, t: f64) {
    assert_eq!(a.shape(), b.shape());
    for (&a, &b) in values(a).iter().zip(&values(b)) {
        close(a, b, t);
    }
}
fn exact(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    assert!(
        values(a)
            .iter()
            .zip(values(b))
            .all(|(&a, b)| a.to_bits() == b.to_bits())
    );
}
fn gradients_equal(a: &Gradients, b: &Gradients) {
    exact(&a.input, &b.input);
    assert_eq!(a.layers.len(), b.layers.len());
    for (a, b) in a.layers.iter().zip(&b.layers) {
        exact(&a.weight, &b.weight);
        exact(&a.bias, &b.bias);
    }
}
fn layer(i: usize, o: usize, idx: usize, act: Activation) -> DenseLayer {
    DenseLayer::new(
        tensor(
            (0..i * o)
                .map(|k| (((k * 13 + idx * 5) % 23) as f64 - 11.) / (10. * i as f64))
                .collect(),
            &[i, o],
        ),
        tensor(
            (0..o)
                .map(|k| 0.2 + ((k * 7 + idx) % 11) as f64 * 0.04)
                .collect(),
            &[o],
        ),
        act,
    )
    .unwrap()
}
fn mixed() -> Sequential {
    Sequential::new(vec![
        layer(3, 4, 1, Activation::Tanh),
        layer(4, 5, 2, Activation::Relu),
        layer(5, 3, 3, Activation::Sigmoid),
        layer(3, 3, 4, Activation::Silu),
        layer(3, 2, 5, Activation::Identity),
    ])
    .unwrap()
}
fn input() -> Tensor {
    tensor(vec![-0.2, 0.4, 0.3, -0.5, 0.7, 0.8], &[3, 2])
        .transpose(0, 1)
        .unwrap()
}
fn tape_reference(
    model: &Sequential,
    input: &Tensor,
    seed: &Tensor,
    output: &Tensor,
    actual: &Gradients,
) {
    let mut tape = Tape::new();
    let x = tape.variable(input.clone()).unwrap();
    let mut cur = x.clone();
    let mut parameters = Vec::new();
    for layer in model.layers() {
        let w = tape.variable(layer.weight().clone()).unwrap();
        let b = tape.variable(layer.bias().clone()).unwrap();
        let z = tape.matmul(&cur, &w).unwrap();
        let z = tape.add(&z, &b).unwrap();
        cur = match layer.activation() {
            Activation::Identity => z,
            Activation::Tanh => tape.tanh(&z).unwrap(),
            Activation::Relu => tape.relu(&z).unwrap(),
            Activation::Sigmoid => tape.sigmoid(&z).unwrap(),
            Activation::Silu => tape.silu(&z).unwrap(),
        };
        parameters.push((w, b));
    }
    exact(tape.value(&cur).unwrap(), output);
    let gradients = tape.backward_with_seed(&cur, seed).unwrap();
    eq(gradients.get(&x).unwrap().unwrap(), &actual.input, 1e-13);
    for ((w, b), g) in parameters.iter().zip(&actual.layers) {
        eq(gradients.get(w).unwrap().unwrap(), &g.weight, 1e-13);
        eq(gradients.get(b).unwrap().unwrap(), &g.bias, 1e-13);
    }
}
#[test]
fn every_interval_matches_saved_and_native_tape() {
    let model = mixed();
    let x = input();
    assert!(!x.is_contiguous());
    let seed = tensor(vec![0.3, -0.8, 1.1, 0.5], &[2, 2]);
    let all = model
        .forward(&x, CheckpointPolicy::SaveAll, Limits::default())
        .unwrap();
    let output = all.output().clone();
    let g0 = all.backward(&seed).unwrap();
    tape_reference(&model, &x, &seed, &output, &g0);
    assert_eq!(g0.statistics.replayed_layers, 0);
    for interval in 1..=8 {
        let policy = CheckpointPolicy::Every(interval);
        let plan = model.plan(&x, policy, Limits::default()).unwrap();
        let run = model.forward(&x, policy, Limits::default()).unwrap();
        exact(run.output(), &output);
        assert_eq!(
            run.statistics().retained_activation_bytes,
            plan.retained_activation_bytes
        );
        let g = run.backward(&seed).unwrap();
        gradients_equal(&g0, &g);
        assert_eq!(g.statistics.replayed_layers, 5);
        assert_eq!(g.statistics.backward_layers, 5);
        assert_eq!(g.statistics.forward_layers, 5);
        assert_eq!(
            g.statistics.peak_activation_bytes(),
            plan.peak_activation_bytes
        );
    }
}
// Independent scalar objective, not using tensor ops or the checkpoint forward.
fn scalar_model(model: &Sequential, x: &[f64], batch: usize, seed: &[f64]) -> f64 {
    let mut c = x.to_vec();
    for l in model.layers() {
        let i = l.input_width();
        let o = l.output_width();
        let w = values(l.weight());
        let b = values(l.bias());
        let mut y = vec![0.; batch * o];
        for r in 0..batch {
            for j in 0..o {
                let z = b[j] + (0..i).map(|k| c[r * i + k] * w[k * o + j]).sum::<f64>();
                y[r * o + j] = match l.activation() {
                    Activation::Identity => z,
                    Activation::Tanh => z.tanh(),
                    Activation::Relu => z.max(0.),
                    Activation::Sigmoid => 1. / (1. + (-z).exp()),
                    Activation::Silu => z / (1. + (-z).exp()),
                };
            }
        }
        c = y;
    }
    c.iter().zip(seed).map(|(&x, &y)| x * y).sum()
}
fn changed(m: &Sequential, layer: usize, bias: bool, index: usize, amount: f64) -> Sequential {
    let mut layers = m.layers().to_vec();
    let old = &layers[layer];
    let mut w = values(old.weight());
    let mut b = values(old.bias());
    if bias {
        b[index] += amount;
    } else {
        w[index] += amount;
    }
    layers[layer] = DenseLayer::new(
        tensor(w, old.weight().shape()),
        tensor(b, old.bias().shape()),
        old.activation(),
    )
    .unwrap();
    Sequential::new(layers).unwrap()
}
#[test]
fn finite_difference_all_weights_biases_and_inputs() {
    let model = mixed();
    let x = input();
    let seed = tensor(vec![0.3, -0.8, 1.1, 0.5], &[2, 2]);
    let sv = values(&seed);
    let run = model
        .forward(&x, CheckpointPolicy::Every(2), Limits::default())
        .unwrap();
    let actual = values(run.output())
        .iter()
        .zip(&sv)
        .map(|(&x, &s)| x * s)
        .sum::<f64>();
    let xv = values(&x);
    close(actual, scalar_model(&model, &xv, 2, &sv), 1e-14);
    let g = run.backward(&seed).unwrap();
    let h = 1e-5;
    let mut max_error = 0_f64;
    for (i, &grad) in values(&g.input).iter().enumerate() {
        let mut xp = xv.clone();
        let mut xm = xv.clone();
        xp[i] += h;
        xm[i] -= h;
        let fd = (scalar_model(&model, &xp, 2, &sv) - scalar_model(&model, &xm, 2, &sv)) / (2. * h);
        close(grad, fd, 2e-9);
        max_error = max_error.max((grad - fd).abs());
    }
    for (i, l) in g.layers.iter().enumerate() {
        for (bias, grad) in [(false, &l.weight), (true, &l.bias)] {
            for (j, &grad) in values(grad).iter().enumerate() {
                let p = changed(&model, i, bias, j, h);
                let m = changed(&model, i, bias, j, -h);
                let fd = (scalar_model(&p, &xv, 2, &sv) - scalar_model(&m, &xv, 2, &sv)) / (2. * h);
                close(grad, fd, 2e-9);
                max_error = max_error.max((grad - fd).abs());
            }
        }
    }
    println!("Independent central FD all parameters and input max absolute error {max_error:.3e}");
}
#[test]
fn measured_retained_and_peak_storage_deep_network() {
    let model = Sequential::new(
        (0..48)
            .map(|i| layer(16, 16, i, Activation::Tanh))
            .collect(),
    )
    .unwrap();
    let x = Tensor::full(&[8, 16], DType::F64, 0.25).unwrap();
    let seed = Tensor::ones(&[8, 16], DType::F64).unwrap();
    let full = model
        .forward(&x, CheckpointPolicy::SaveAll, Limits::default())
        .unwrap();
    let output = full.output().clone();
    let full = full.backward(&seed).unwrap();
    let checkpoint = model
        .forward(&x, CheckpointPolicy::Every(7), Limits::default())
        .unwrap();
    exact(checkpoint.output(), &output);
    let checkpoint = checkpoint.backward(&seed).unwrap();
    gradients_equal(&full, &checkpoint);
    assert_eq!(full.statistics.retained_activation_bytes, 99_328);
    assert_eq!(checkpoint.statistics.retained_activation_bytes, 8192);
    assert_eq!(checkpoint.statistics.peak_activation_bytes(), 22_528);
    assert_eq!(checkpoint.statistics.replayed_layers, 48);
    assert_eq!(checkpoint.statistics.checkpoints, 8);
    let budget = Limits {
        max_activation_bytes: 22_528,
        ..Limits::default()
    };
    assert!(matches!(
        model.forward(&x, CheckpointPolicy::SaveAll, budget),
        Err(Error::Limit(_))
    ));
    assert!(
        model
            .forward(&x, CheckpointPolicy::Every(7), budget)
            .is_ok()
    );
    println!(
        "48x dense: full {:?}; checkpoint {:?}",
        full.statistics, checkpoint.statistics
    );
}
fn step(
    model: &Sequential,
    x: &Tensor,
    y: &Tensor,
    policy: CheckpointPolicy,
    lr: f64,
) -> (Sequential, f64) {
    let run = model.forward(x, policy, Limits::default()).unwrap();
    let delta = ops::sub(run.output(), y).unwrap();
    let sq = ops::mul(&delta, &delta).unwrap();
    let loss = values(&sq).iter().sum::<f64>() / sq.numel() as f64;
    let seed = ops::mul(
        &delta,
        &Tensor::full(&[], DType::F64, 2. / sq.numel() as f64).unwrap(),
    )
    .unwrap();
    let g = run.backward(&seed).unwrap();
    (model.sgd(&g, lr).unwrap(), loss)
}
#[test]
fn same_input_training_steps_exact() {
    let start = Sequential::new(vec![
        layer(2, 4, 0, Activation::Tanh),
        layer(4, 1, 3, Activation::Identity),
    ])
    .unwrap();
    let x = tensor(vec![-1., 0.2, 0.5, 1., 1.5, -0.4, -0.4, -0.7], &[4, 2]);
    let y = tensor(
        values(&x)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| 0.8 * v[0] - 0.4 * v[1] + 0.3)
            .collect(),
        &[4, 1],
    );
    let mut a = start.clone();
    let mut b = start;
    let mut first = 0.;
    let mut last = 0.;
    for i in 0..250 {
        let (next_a, la) = step(&a, &x, &y, CheckpointPolicy::SaveAll, 0.1);
        let (next_b, lb) = step(&b, &x, &y, CheckpointPolicy::Every(1), 0.1);
        assert_eq!(la.to_bits(), lb.to_bits());
        if i == 0 {
            first = la;
        }
        last = la;
        for (a, b) in next_a.layers().iter().zip(next_b.layers()) {
            exact(a.weight(), b.weight());
            exact(a.bias(), b.bias());
        }
        a = next_a;
        b = next_b;
    }
    assert!(last < first * 0.005, "{first} -> {last}");
    println!("250 exact checkpoint/saved SGD steps loss {first:.12e} -> {last:.12e}");
}
#[test]
fn identity_alias_and_noncontiguous_input_storage() {
    let model = Sequential::new(vec![
        layer(2, 2, 1, Activation::Identity),
        layer(2, 2, 2, Activation::Identity),
    ])
    .unwrap();
    let source = Tensor::ones(&[6, 2], DType::F64).unwrap();
    let x = source.slice(0, 0, 2, 1).unwrap();
    assert_eq!(x.storage_bytes(), 96);
    let seed = Tensor::ones(&[2, 2], DType::F64).unwrap();
    let p = model
        .plan(&x, CheckpointPolicy::SaveAll, Limits::default())
        .unwrap();
    assert_eq!(p.retained_activation_bytes, 96 + 2 * 32);
    let run = model
        .forward(&x, CheckpointPolicy::SaveAll, Limits::default())
        .unwrap();
    assert_eq!(
        run.statistics().retained_activation_bytes,
        p.retained_activation_bytes
    );
    let base = run.backward(&seed).unwrap();
    let run = model
        .forward(&x, CheckpointPolicy::Every(2), Limits::default())
        .unwrap();
    assert_eq!(run.statistics().retained_activation_bytes, 128);
    gradients_equal(&base, &run.backward(&seed).unwrap());
}
#[test]
fn preflight_limits_and_invalids() {
    let m = mixed();
    let x = input();
    assert!(matches!(
        m.plan(&x, CheckpointPolicy::Every(0), Limits::default()),
        Err(Error::Invalid(_))
    ));
    for l in [
        Limits {
            max_layers: 4,
            ..Limits::default()
        },
        Limits {
            max_tensor_elements: 5,
            ..Limits::default()
        },
        Limits {
            max_parameter_elements: 10,
            ..Limits::default()
        },
        Limits {
            max_macs: 1,
            ..Limits::default()
        },
        Limits {
            max_activation_bytes: 1,
            ..Limits::default()
        },
    ] {
        assert!(matches!(
            m.forward(&x, CheckpointPolicy::Every(2), l),
            Err(Error::Limit(_))
        ));
    }
    let plan = m
        .plan(&x, CheckpointPolicy::Every(2), Limits::default())
        .unwrap();
    let exact_bound = Limits {
        max_activation_bytes: plan.peak_activation_bytes,
        ..Limits::default()
    };
    assert!(
        m.forward(&x, CheckpointPolicy::Every(2), exact_bound)
            .is_ok()
    );
    let bad = Limits {
        max_activation_bytes: plan.peak_activation_bytes - 1,
        ..Limits::default()
    };
    assert!(m.forward(&x, CheckpointPolicy::Every(2), bad).is_err());
    assert!(
        m.forward(
            &Tensor::ones(&[2, 3], DType::F32).unwrap(),
            CheckpointPolicy::SaveAll,
            Limits::default()
        )
        .is_err()
    );
    assert!(
        m.forward(
            &Tensor::ones(&[0, 3], DType::F64).unwrap(),
            CheckpointPolicy::SaveAll,
            Limits::default()
        )
        .is_err()
    );
    let run = m
        .forward(&x, CheckpointPolicy::Every(1), Limits::default())
        .unwrap();
    assert!(
        run.backward(&Tensor::ones(&[2, 3], DType::F64).unwrap())
            .is_err()
    );
    let wrong = Tensor::full(&[2, 3], DType::F64, f64::NAN).unwrap();
    assert!(matches!(
        m.forward(&wrong, CheckpointPolicy::SaveAll, Limits::default()),
        Err(Error::NonFinite(_))
    ));
    assert!(
        Sequential::new(vec![
            layer(2, 3, 0, Activation::Identity),
            layer(4, 2, 1, Activation::Identity)
        ])
        .is_err()
    );
}
