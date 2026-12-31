use aixr_autograd::{AdamWConfig, Tape};
use aixr_core::{DType, Error, Result, Tensor};
use aixr_nn::{
    Activation, Batch, Dataset, Mode, OptimizerConfig, SeededRng, Sequential, Targets, Trainer,
};

fn tensor(data: &[f64], shape: &[usize]) -> Tensor {
    Tensor::from_f64(data.to_vec(), shape).unwrap()
}
fn close(t: &Tensor, shape: &[usize], expected: &[f64], tol: f64) {
    assert_eq!(t.shape(), shape);
    let actual = t.to_vec_f64().unwrap();
    assert_eq!(actual.len(), expected.len());
    for (x, y) in actual.iter().zip(expected) {
        assert!(
            (x - y).abs() <= tol + tol * y.abs(),
            "actual {x:.16e}, expected {y:.16e}"
        );
    }
}
fn param(model: &Sequential, name: &str) -> Vec<f64> {
    let id = model.parameters().find(name).unwrap();
    model
        .parameters()
        .get(&id)
        .unwrap()
        .value()
        .to_vec_f64()
        .unwrap()
}
fn set(model: &mut Sequential, name: &str, value: Tensor) -> Result<()> {
    let id = model.parameters().find(name).unwrap();
    model.replace_parameter(&id, value)
}

#[test]
fn splitmix64_golden_seed_and_order_permutation() -> Result<()> {
    let mut rng = SeededRng::new(0);
    assert_eq!(rng.next_u64(), 0xe220a8397b1dcdaf);
    assert_eq!(rng.next_u64(), 0x6e789e6aa1b965f4);
    assert_eq!(rng.next_u64(), 0x06c45d188009454f);
    let state = rng.state();
    assert_eq!(rng.next_u64(), SeededRng::from_state(state).next_u64());
    let before = rng.state();
    assert!(rng.index(0).is_err());
    assert_eq!(rng.state(), before);
    for _ in 0..1000 {
        assert!(rng.index(17)? < 17);
    }
    let mut a: Vec<usize> = (0..100).collect();
    let mut b = a.clone();
    SeededRng::new(99).shuffle(&mut a)?;
    SeededRng::new(99).shuffle(&mut b)?;
    assert_eq!(a, b);
    assert_ne!(a, (0..100).collect::<Vec<_>>());
    a.sort_unstable();
    assert_eq!(a, (0..100).collect::<Vec<_>>());
    Ok(())
}

#[test]
fn xavier_weights_deterministic_and_parameter_order_stable() -> Result<()> {
    let build = |seed| -> Result<Sequential> {
        let mut m = Sequential::new(3, DType::F32, seed)?;
        m.add_linear(4, true)?;
        m.add_activation(Activation::Relu)?;
        m.add_linear(2, false)?;
        Ok(m)
    };
    let a = build(123)?;
    let b = build(123)?;
    let c = build(124)?;
    let an: Vec<_> = a
        .parameters()
        .iter()
        .map(|(_, p)| p.name().to_owned())
        .collect();
    assert_eq!(an, ["layers.0.weight", "layers.0.bias", "layers.2.weight"]);
    for ((_, pa), (_, pb)) in a.parameters().iter().zip(b.parameters().iter()) {
        assert_eq!(pa.value().dtype(), DType::F32);
        assert_eq!(pa.value().to_vec_f32()?, pb.value().to_vec_f32()?);
    }
    assert_ne!(param(&a, "layers.0.weight"), param(&c, "layers.0.weight"));
    let limit = (6.0f64 / 7.0).sqrt();
    assert!(param(&a, "layers.0.weight")
        .iter()
        .all(|v| v.abs() <= limit));
    assert_eq!(param(&a, "layers.0.bias"), vec![0.; 4]);
    Ok(())
}

#[test]
fn dense_linear_native_tape_forward_and_gradients_match_scalar_fixture() -> Result<()> {
    let mut m = Sequential::new(2, DType::F64, 1)?;
    m.add_linear(2, true)?;
    set(
        &mut m,
        "layers.0.weight",
        tensor(&[1., 2., 3., 4.], &[2, 2]),
    )?;
    set(&mut m, "layers.0.bias", tensor(&[0.5, -1.], &[2]))?;
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[2., -1., 0., 3.], &[2, 2]))?;
    let pass = m.forward(&mut tape, &x, Mode::Train, &mut SeededRng::new(0))?;
    close(
        tape.value(&pass.output)?,
        &[2, 2],
        &[-0.5, -1., 9.5, 11.],
        0.,
    );
    let grads = tape.backward_with_seed(&pass.output, &tensor(&[1., 2., 3., 4.], &[2, 2]))?;
    let w = m.parameters().find("layers.0.weight").unwrap();
    let b = m.parameters().find("layers.0.bias").unwrap();
    close(
        grads.get(pass.parameter_var(&w)?)?.unwrap(),
        &[2, 2],
        &[2., 4., 8., 10.],
        0.,
    );
    close(
        grads.get(pass.parameter_var(&b)?)?.unwrap(),
        &[2],
        &[4., 6.],
        0.,
    );
    close(grads.get(&x)?.unwrap(), &[2, 2], &[5., 11., 11., 25.], 0.);
    close(
        &m.predict(tape.value(&x)?)?,
        &[2, 2],
        &[-0.5, -1., 9.5, 11.],
        0.,
    );
    Ok(())
}

#[test]
fn parameter_tape_binding_identity_and_freeze_are_explicit() -> Result<()> {
    let mut model = Sequential::new(2, DType::F64, 1)?;
    model.add_linear(1, true)?;
    let weight = model.parameters().find("layers.0.weight").unwrap();
    let bias = model.parameters().find("layers.0.bias").unwrap();
    model.set_trainable(&bias, false)?;
    let mut foreign = Sequential::new(2, DType::F64, 1)?;
    foreign.add_linear(1, true)?;
    let foreign_id = foreign.parameters().find("layers.0.weight").unwrap();
    assert!(model.parameters().get(&foreign_id).is_err());
    assert!(model.set_trainable(&foreign_id, false).is_err());
    assert!(model
        .replace_parameter(&weight, tensor(&[1.], &[1]))
        .is_err());
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&[1., 2.], &[1, 2]))?;
    let train = model.forward(&mut tape, &x, Mode::Train, &mut SeededRng::new(0))?;
    assert!(tape.requires_grad(train.parameter_var(&weight)?)?);
    assert!(!tape.requires_grad(train.parameter_var(&bias)?)?);
    assert!(train.parameter_var(&foreign_id).is_err());
    let loss = tape.sum_all(&train.output)?;
    let gradients = tape.backward(&loss)?;
    assert!(gradients.get(train.parameter_var(&weight)?)?.is_some());
    assert!(gradients.get(train.parameter_var(&bias)?)?.is_none());
    let eval = model.forward(&mut tape, &x, Mode::Eval, &mut SeededRng::new(0))?;
    assert!(!tape.requires_grad(eval.parameter_var(&weight)?)?);
    assert!(tape.requires_grad(&eval.output)?); // input x itself still differentiable
    Ok(())
}

#[test]
fn inverted_dropout_mode_rng_and_backward_are_deterministic() -> Result<()> {
    let mut model = Sequential::new(4, DType::F64, 0)?;
    model.add_dropout(0.5)?;
    let data = [1., 2., 3., 4., 5., 6., 7., 8.];
    let mut tape = Tape::new();
    let x = tape.variable(tensor(&data, &[2, 4]))?;
    let mut rng = SeededRng::new(18);
    let mut oracle = rng;
    let mask: Vec<f64> = (0..8)
        .map(|_| if oracle.uniform01() >= 0.5 { 2. } else { 0. })
        .collect();
    let expected: Vec<f64> = data.iter().zip(&mask).map(|(x, m)| x * m).collect();
    let pass = model.forward(&mut tape, &x, Mode::Train, &mut rng)?;
    close(tape.value(&pass.output)?, &[2, 4], &expected, 0.);
    assert_eq!(rng.state(), oracle.state());
    let seed = Tensor::ones(&[2, 4], DType::F64)?;
    let grads = tape.backward_with_seed(&pass.output, &seed)?;
    close(grads.get(&x)?.unwrap(), &[2, 4], &mask, 0.);
    let before = rng.state();
    let eval = model.forward(&mut tape, &x, Mode::Eval, &mut rng)?;
    close(tape.value(&eval.output)?, &[2, 4], &data, 0.);
    assert_eq!(rng.state(), before);

    let mut identity = Sequential::new(4, DType::F64, 0)?;
    identity.add_dropout(0.)?;
    let output = identity.forward(&mut tape, &x, Mode::Train, &mut rng)?;
    close(tape.value(&output.output)?, &[2, 4], &data, 0.);
    assert_eq!(rng.state(), before);
    assert!(identity.add_dropout(1.).is_err());
    assert!(identity.add_dropout(f64::NAN).is_err());
    Ok(())
}

#[test]
fn batch_selection_noncontiguous_features_and_validation() -> Result<()> {
    let view = tensor(&[1., 2., 3., 4., 5., 6.], &[2, 3]).transpose(0, 1)?;
    assert!(!view.is_contiguous());
    let dataset = Dataset::new(view, Targets::Classes(vec![2, 1, 0]))?;
    let batch = dataset.batch(&[2, 0, 2])?;
    close(batch.features(), &[3, 2], &[3., 6., 1., 4., 3., 6.], 0.);
    assert!(matches!(batch.targets(),Targets::Classes(v) if v==&vec![0,2,0]));
    assert!(dataset.batch(&[]).is_err());
    assert!(dataset.batch(&[3]).is_err());
    assert!(Dataset::new(tensor(&[1., 2.], &[2]), Targets::Classes(vec![0, 1])).is_err());
    assert!(Dataset::new(tensor(&[1., 2.], &[2, 1]), Targets::Classes(vec![0])).is_err());
    Ok(())
}

fn simple_linear(seed: u64, dtype: DType) -> Result<Sequential> {
    let mut m = Sequential::new(1, dtype, seed)?;
    m.add_linear(1, true)?;
    Ok(m)
}
fn regression() -> Result<Batch> {
    Batch::new(
        tensor(&[1., 2.], &[2, 1]),
        Targets::Regression(tensor(&[3., 5.], &[2, 1])),
    )
}

#[test]
fn actual_sgd_training_step_exact_and_frozen_parameter_not_updated() -> Result<()> {
    let mut m = simple_linear(1, DType::F64)?;
    set(&mut m, "layers.0.weight", tensor(&[0.], &[1, 1]))?;
    set(&mut m, "layers.0.bias", tensor(&[0.], &[1]))?;
    let mut trainer = Trainer::new(
        m,
        OptimizerConfig::Sgd {
            learning_rate: 0.1,
            weight_decay: 0.,
        },
        99,
    )?;
    let batch = regression()?;
    let before = trainer.rng_state();
    let first = trainer.train_batch(&batch)?;
    assert_eq!(first.loss, 17.);
    assert!((param(trainer.model(), "layers.0.weight")[0] - 1.3).abs() < 1e-14);
    assert!((param(trainer.model(), "layers.0.bias")[0] - 0.8).abs() < 1e-14);
    assert!((trainer.evaluate(&batch)?.loss - 1.685).abs() < 1e-12);
    assert_eq!(trainer.rng_state(), before);
    let bias = trainer.model().parameters().find("layers.0.bias").unwrap();
    trainer.set_trainable(&bias, false)?;
    let old = param(trainer.model(), "layers.0.bias");
    trainer.train_batch(&batch)?;
    assert_eq!(param(trainer.model(), "layers.0.bias"), old);
    trainer.set_trainable(&bias, true)?;
    trainer.train_batch(&batch)?;
    assert_ne!(param(trainer.model(), "layers.0.bias"), old);
    Ok(())
}

#[test]
fn adamw_whole_model_first_step_matches_independent_formula() -> Result<()> {
    let mut model = simple_linear(2, DType::F64)?;
    set(&mut model, "layers.0.weight", tensor(&[1.], &[1, 1]))?;
    set(&mut model, "layers.0.bias", tensor(&[0.5], &[1]))?;
    let c = AdamWConfig {
        learning_rate: 0.1,
        beta1: 0.0,
        beta2: 0.0,
        epsilon: 1e-8,
        weight_decay: 0.01,
    };
    let mut trainer = Trainer::new(model, OptimizerConfig::AdamW(c), 2)?;
    let batch = Batch::new(
        tensor(&[2.], &[1, 1]),
        Targets::Regression(tensor(&[0.], &[1, 1])),
    )?;
    assert_eq!(trainer.train_batch(&batch)?.loss, 6.25);
    let expected_w =
        1. * (1. - c.learning_rate * c.weight_decay) - c.learning_rate * 10. / (10. + c.epsilon);
    let expected_b =
        0.5 * (1. - c.learning_rate * c.weight_decay) - c.learning_rate * 5. / (5. + c.epsilon);
    assert!((param(trainer.model(), "layers.0.weight")[0] - expected_w).abs() < 1e-13);
    assert!((param(trainer.model(), "layers.0.bias")[0] - expected_b).abs() < 1e-13);
    Ok(())
}

#[test]
fn failed_batch_preserves_entire_checkpoint_state_and_rng() -> Result<()> {
    let mut model = simple_linear(1, DType::F64)?;
    model.add_dropout(0.5)?;
    let mut trainer = Trainer::new(model, OptimizerConfig::AdamW(AdamWConfig::default()), 123)?;
    let before = trainer.to_checkpoint_bytes(Default::default())?;
    let invalid = Batch::new(
        tensor(&[1., 2.], &[2, 1]),
        Targets::Regression(tensor(&[f64::NAN, 1.], &[2, 1])),
    )?;
    assert!(trainer.train_batch(&invalid).is_err());
    assert_eq!(trainer.to_checkpoint_bytes(Default::default())?, before);
    let wrong = Batch::new(tensor(&[1., 2.], &[2, 1]), Targets::Classes(vec![1, 0]))?;
    assert!(matches!(trainer.train_batch(&wrong), Err(Error::Bounds(_))));
    assert_eq!(trainer.to_checkpoint_bytes(Default::default())?, before);
    Ok(())
}

#[test]
fn epoch_partial_batch_loss_weighted_by_samples() -> Result<()> {
    let mut model = simple_linear(1, DType::F64)?;
    set(&mut model, "layers.0.weight", tensor(&[0.], &[1, 1]))?;
    set(&mut model, "layers.0.bias", tensor(&[0.], &[1]))?;
    let dataset = Dataset::new(
        tensor(&[0.; 5], &[5, 1]),
        Targets::Regression(tensor(&[1., 2., 3., 4., 5.], &[5, 1])),
    )?;
    let mut trainer = Trainer::new(
        model,
        OptimizerConfig::Sgd {
            learning_rate: 0.,
            weight_decay: 0.,
        },
        2,
    )?;
    let m = trainer.train_epoch(&dataset, 2, false)?;
    assert_eq!(m.samples, 5);
    assert_eq!(m.steps, 3);
    assert_eq!(m.mean_loss, 11.);
    assert_eq!(trainer.step_count(), 3);
    assert_eq!(trainer.epoch_count(), 1);
    assert!(trainer.train_epoch(&dataset, 0, false).is_err());
    Ok(())
}

fn xor_dataset() -> Result<Dataset> {
    Dataset::new(
        tensor(&[0., 0., 0., 1., 1., 0., 1., 1.], &[4, 2]),
        Targets::Classes(vec![0, 1, 1, 0]),
    )
}
fn xor_model(dropout: Option<f64>) -> Result<Sequential> {
    let mut m = Sequential::new(2, DType::F64, 42)?;
    m.add_linear(8, true)?;
    m.add_activation(Activation::Tanh)?;
    if let Some(p) = dropout {
        m.add_dropout(p)?;
    }
    m.add_linear(2, true)?;
    Ok(m)
}
fn xor_optimizer() -> OptimizerConfig {
    OptimizerConfig::AdamW(AdamWConfig {
        learning_rate: 0.05,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-8,
        weight_decay: 0.0,
    })
}

#[test]
fn deterministic_native_xor_training_learns_nonlinear_classifier() -> Result<()> {
    let dataset = xor_dataset()?;
    let mut trainer = Trainer::new(xor_model(None)?, xor_optimizer(), 777)?;
    let initial = trainer.evaluate(dataset.full_batch())?;
    for _ in 0..220 {
        trainer.train_epoch(&dataset, 3, true)?;
    }
    let final_metrics = trainer.evaluate(dataset.full_batch())?;
    assert_eq!(final_metrics.correct, Some(4));
    assert!(
        final_metrics.loss < 0.05,
        "final loss {}",
        final_metrics.loss
    );
    assert!(final_metrics.loss < initial.loss / 10.);
    assert_eq!(trainer.step_count(), 440);
    assert_eq!(trainer.epoch_count(), 220);
    println!(
        "Native XOR MLP: loss {:.12e} -> {:.12e}, accuracy {:?}, {} steps",
        initial.loss,
        final_metrics.loss,
        final_metrics.accuracy(),
        trainer.step_count()
    );
    Ok(())
}

#[test]
fn exact_checkpoint_continuation_with_adamw_dropout_shuffle_and_frozen_state() -> Result<()> {
    let data = xor_dataset()?;
    let mut original = Trainer::new(xor_model(Some(0.15))?, xor_optimizer(), 712)?;
    for _ in 0..50 {
        original.train_epoch(&data, 2, true)?;
    }
    let first_bias = original.model().parameters().find("layers.0.bias").unwrap();
    original.set_trainable(&first_bias, false)?;
    let bytes = original.to_checkpoint_bytes(Default::default())?;
    let mut restored = Trainer::from_checkpoint_bytes(&bytes, Default::default())?;
    assert_eq!(restored.to_checkpoint_bytes(Default::default())?, bytes);
    assert_eq!(
        restored.evaluate(data.full_batch())?,
        original.evaluate(data.full_batch())?
    );
    let b = restored.model().parameters().find("layers.0.bias").unwrap();
    assert!(!restored.model().parameters().get(&b)?.trainable());
    assert!(restored.set_trainable(&first_bias, true).is_err());
    for _ in 0..25 {
        let a = original.train_epoch(&data, 2, true)?;
        let b = restored.train_epoch(&data, 2, true)?;
        assert_eq!(a, b);
    }
    // Exact serialized bits establish equality of all model parameters,
    // moment buffers, per-parameter step counters, RNG and global counts.
    let a = original.to_checkpoint_bytes(Default::default())?;
    let b = restored.to_checkpoint_bytes(Default::default())?;
    assert_eq!(a, b);
    assert_eq!(original.step_count(), 150);
    println!(
        "Checkpoint continuation: exact equality after {} steps, {} bytes",
        original.step_count(),
        a.len()
    );
    Ok(())
}
