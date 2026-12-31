use aixr_autograd::{sgd_step, AdamW, AdamWConfig, AdamWState, Sgd, Tape};
use aixr_core::{DType, Error, Result, Tensor};

fn tensor(data: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(data.to_vec(), shape).unwrap()
}
fn scalar(v: f64) -> Tensor {
    tensor(&[v], &[])
}
fn close(actual: &Tensor, expected: &[f64], tolerance: f64) {
    let data = actual.to_vec_f64().unwrap();
    assert_eq!(data.len(), expected.len());
    for (a, b) in data.iter().zip(expected) {
        assert!(
            (a - b).abs() <= tolerance + tolerance * b.abs(),
            "actual={a}, expected={b}, tolerance={tolerance}"
        );
    }
}

#[test]
fn sgd_known_update_and_original_snapshot_unchanged() -> Result<()> {
    let original = tensor(&[3.0, -1.5], &[2]);
    let gradient = tensor(&[2.0, -0.4], &[2]);
    let updated = sgd_step(&original, &gradient, 0.2)?;
    close(&updated, &[2.6, -1.42], 1e-14);
    close(&original, &[3.0, -1.5], 0.0);

    let coupled = Sgd::new(0.2)?.with_weight_decay(0.5)?;
    let step = coupled.step(&original, &gradient)?;
    close(&step, &[2.3, -1.27], 1e-14);
    assert!(Sgd::new(f64::NAN).is_err());
    assert!(Sgd::new(-1.0).is_err());
    assert!(coupled.step(&original, &scalar(1.0)).is_err());
    Ok(())
}

#[test]
fn actual_autograd_sgd_linear_regression_converges_to_known_fixture() -> Result<()> {
    // Independent regression fixture y=2*x+1. The feature mean is zero,
    // so the loss optimum and its Hessian are known exactly.
    let inputs = tensor(&[-2., -1., 1., 2.], &[4]);
    let labels = tensor(&[-3., -1., 3., 5.], &[4]);
    let mut weight = scalar(-0.75);
    let mut bias = scalar(3.0);
    let optimizer = Sgd::new(0.05)?;
    let mut previous = f64::INFINITY;
    let mut first_loss = 0.;
    for step in 0..180 {
        let mut tape = Tape::new();
        let w = tape.variable(weight.clone())?;
        let b = tape.variable(bias.clone())?;
        let x = tape.constant(inputs.clone())?;
        let target = tape.constant(labels.clone())?;
        let weighted = tape.mul(&x, &w)?;
        let predicted = tape.add(&weighted, &b)?;
        let error = tape.sub(&predicted, &target)?;
        let squared = tape.square(&error)?;
        let loss = tape.mean_all(&squared)?;
        let l = tape.value(&loss)?.to_vec_f64()?[0];
        if step == 0 {
            first_loss = l;
        }
        assert!(
            l <= previous + 1e-14,
            "loss increased from {previous} to {l}"
        );
        let gradients = tape.backward(&loss)?;
        let dw = gradients.get(&w)?.unwrap();
        let db = gradients.get(&b)?.unwrap();
        // Independent analytic gradient for this dataset:
        // dMSE/dw = 5(w-2), dMSE/db = 2(b-1).
        let prior_w = weight.to_vec_f64()?[0];
        let prior_b = bias.to_vec_f64()?[0];
        close(dw, &[5.0 * (prior_w - 2.0)], 1e-14);
        close(db, &[2.0 * (prior_b - 1.0)], 1e-14);
        weight = optimizer.step(&weight, dw)?;
        bias = optimizer.step(&bias, db)?;
        close(tape.value(&w)?, &[prior_w], 0.);
        close(tape.value(&b)?, &[prior_b], 0.);
        previous = l;
    }
    close(&weight, &[2.0], 1e-8);
    close(&bias, &[1.0], 1e-8);
    assert!(previous < 1e-14);
    println!("SGD real native training: initial loss {first_loss:.12e}, final loss {previous:.12e}, w={:.12}, b={:.12}",weight.to_vec_f64()?[0],bias.to_vec_f64()?[0]);
    Ok(())
}

#[test]
fn adamw_multistep_matches_independent_scalar_equations() -> Result<()> {
    let config = AdamWConfig {
        learning_rate: 0.03,
        beta1: 0.8,
        beta2: 0.92,
        epsilon: 1e-7,
        weight_decay: 0.07,
    };
    let mut parameter = tensor(&[1.2, -0.6, 2.1], &[3]);
    let mut optimizer = AdamW::new(&parameter, config)?;
    let reference_gradients = [
        [0.1, -0.3, 2.],
        [-0.4, 0.6, -0.1],
        [1.0, 0., -0.2],
        [-0.1, 0.2, 0.4],
    ];
    let mut p = [1.2, -0.6, 2.1];
    let mut m = [0.; 3];
    let mut v = [0.; 3];
    for (step, g) in reference_gradients.iter().enumerate() {
        let t = (step + 1) as i32;
        for i in 0..3 {
            m[i] = config.beta1 * m[i] + (1. - config.beta1) * g[i];
            v[i] = config.beta2 * v[i] + (1. - config.beta2) * g[i] * g[i];
            let mh = m[i] / (1. - config.beta1.powi(t));
            let vh = v[i] / (1. - config.beta2.powi(t));
            p[i] = p[i] * (1. - config.learning_rate * config.weight_decay)
                - config.learning_rate * mh / (vh.sqrt() + config.epsilon);
        }
        parameter = optimizer.step(&parameter, &tensor(g, &[3]))?;
        close(&parameter, &p, 1e-13);
        close(optimizer.state().first_moment(), &m, 1e-13);
        close(optimizer.state().second_moment(), &v, 1e-13);
        assert_eq!(optimizer.state().step_count(), (step + 1) as u64);
    }
    println!("AdamW four-step parameter: {:?}", parameter.to_vec_f64()?);
    Ok(())
}

#[test]
fn adamw_restore_and_failures_do_not_change_state() -> Result<()> {
    let config = AdamWConfig::default();
    let initial = tensor(&[1.0, -0.5], &[2]);
    let gradient = tensor(&[0.25, -0.4], &[2]);
    let mut a = AdamW::new(&initial, config)?;
    let current = a.step(&initial, &gradient)?;
    let saved = a.state().clone();
    let mut restored = AdamW::from_state(config, saved.clone())?;
    let output1 = a.step(&current, &gradient)?;
    let output2 = restored.step(&current, &gradient)?;
    assert_eq!(output1.to_vec_f64()?, output2.to_vec_f64()?);
    assert_eq!(
        a.state().first_moment().to_vec_f64()?,
        restored.state().first_moment().to_vec_f64()?
    );

    let before = restored.state().clone();
    assert!(restored.step(&current, &scalar(0.1)).is_err());
    assert_eq!(before.step_count(), restored.state().step_count());
    assert_eq!(
        before.first_moment().to_vec_f64()?,
        restored.state().first_moment().to_vec_f64()?
    );
    assert_eq!(
        before.second_moment().to_vec_f64()?,
        restored.state().second_moment().to_vec_f64()?
    );

    assert!(AdamWState::from_parts(scalar(1.0), scalar(-1.0), 1).is_err());
    assert!(AdamWState::from_parts(scalar(1.0), scalar(0.0), 0).is_err());
    let max_step = AdamWState::from_parts(
        saved.first_moment().clone(),
        saved.second_moment().clone(),
        u64::MAX,
    )?;
    let mut overflow = AdamW::from_state(config, max_step)?;
    assert!(matches!(
        overflow.step(&current, &gradient),
        Err(Error::Overflow)
    ));
    assert_eq!(overflow.state().step_count(), u64::MAX);
    Ok(())
}

#[test]
fn adamw_f32_and_invalid_hyperparameters() -> Result<()> {
    let p = Tensor::from_f32(vec![1.0, -2.0], &[2])?;
    let g = Tensor::from_f32(vec![0.1, -0.2], &[2])?;
    let config = AdamWConfig {
        learning_rate: 0.1,
        beta1: 0.,
        beta2: 0.,
        epsilon: 1e-6,
        weight_decay: 0.,
    };
    let mut optimizer = AdamW::new(&p, config)?;
    let updated = optimizer.step(&p, &g)?;
    assert_eq!(updated.dtype(), DType::F32);
    close(
        &updated,
        &[
            1. - 0.1 * 0.1 / (0.1 + 1e-6),
            -2. + 0.1 * 0.2 / (0.2 + 1e-6),
        ],
        2e-6,
    );
    let invalid = AdamWConfig {
        beta1: 1.0,
        ..config
    };
    assert!(AdamW::new(&p, invalid).is_err());
    let invalid = AdamWConfig {
        epsilon: 1e-100,
        ..config
    };
    assert!(AdamW::new(&p, invalid).is_err());
    let wrong_dtype = tensor(&[0.1, -0.2], &[2]);
    assert!(matches!(
        optimizer.step(&updated, &wrong_dtype),
        Err(Error::DType(_))
    ));
    Ok(())
}
