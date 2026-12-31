use aixr_autograd::AdamWConfig;
use aixr_checkpoint_grad::{Activation, CheckpointPolicy, DenseLayer, Sequential};
use aixr_core::Tensor;
use aixr_training_runtime::{Config, Dataset, Limits, OptimizerConfig, Session};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let values = [
        -1., 0.2, 0.5, 1., 1.5, -0.4, -0.4, -0.7, 1.1, 1.2, -0.8, -0.1, 0.3, -0.9,
    ];
    let target = values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| 0.8 * v[0] - 0.4 * v[1] + 0.3)
        .collect();
    let limits = Limits::default();
    let dataset = Dataset::new(
        Tensor::from_f64(values.to_vec(), &[7, 2])?,
        Tensor::from_f64(target, &[7, 1])?,
        limits,
    )?;
    let model = Sequential::new(vec![
        DenseLayer::new(
            Tensor::from_f64(vec![0.1, -0.4, 0.5, 0.2, 0.3, -0.1], &[2, 3])?,
            Tensor::from_f64(vec![0.1, -0.2, 0.15], &[3])?,
            Activation::Tanh,
        )?,
        DenseLayer::new(
            Tensor::from_f64(vec![0.2, -0.1, 0.25], &[3, 1])?,
            Tensor::from_f64(vec![0.05], &[1])?,
            Activation::Identity,
        )?,
    ])?;
    let config = Config {
        batch_size: 4,
        micro_batch_size: 3,
        shuffle: true,
        checkpoint_policy: CheckpointPolicy::Every(1),
        optimizer: OptimizerConfig::AdamW(AdamWConfig {
            learning_rate: 0.03,
            weight_decay: 0.001,
            ..Default::default()
        }),
        clip_global_norm: Some(2.),
    };
    let mut session = Session::new(model, dataset.clone(), config, 74, limits)?;
    let full = |s: &Session| -> aixr_training_runtime::Result<f64> {
        Ok((s.batch_gradient(&[0, 1, 2, 3])?.mean_squared_error * 4.
            + s.batch_gradient(&[4, 5, 6])?.mean_squared_error * 3.)
            / 7.)
    };
    println!("Initial complete-dataset MSE {:.12e}", full(&session)?);
    for _ in 0..31 {
        session.step()?;
    }
    let bytes = session.to_bytes()?;
    println!(
        "Saved {} bytes at step {}, epoch {}, offset {}",
        bytes.len(),
        session.steps(),
        session.epoch(),
        session.row_offset()
    );
    let mut resumed = Session::from_bytes(&bytes, dataset, limits)?;
    for _ in 31..161 {
        let a = session.step()?;
        let b = resumed.step()?;
        assert_eq!(a, b);
    }
    assert_eq!(session.to_bytes()?, resumed.to_bytes()?);
    println!(
        "After {} steps complete-dataset MSE {:.12e}; exact resumed checkpoint",
        session.steps(),
        full(&session)?
    );
    Ok(())
}
