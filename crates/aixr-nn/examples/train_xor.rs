use aixr_autograd::AdamWConfig;
use aixr_core::{DType, Result, Tensor};
use aixr_nn::{Activation, Dataset, OptimizerConfig, Sequential, Targets, Trainer};
use std::path::PathBuf;

fn main() -> Result<()> {
    let dataset = Dataset::new(
        Tensor::from_f64(vec![0., 0., 0., 1., 1., 0., 1., 1.], &[4, 2])?,
        Targets::Classes(vec![0, 1, 1, 0]),
    )?;
    let mut model = Sequential::new(2, DType::F64, 42)?;
    model.add_linear(8, true)?;
    model.add_activation(Activation::Tanh)?;
    model.add_linear(2, true)?;
    let config = OptimizerConfig::AdamW(AdamWConfig {
        learning_rate: 0.05,
        beta1: 0.9,
        beta2: 0.99,
        epsilon: 1e-8,
        weight_decay: 0.0,
    });
    let mut trainer = Trainer::new(model, config, 777)?;
    let initial = trainer.evaluate(dataset.full_batch())?;
    for _ in 0..220 {
        trainer.train_epoch(&dataset, 3, true)?;
    }
    let final_metrics = trainer.evaluate(dataset.full_batch())?;
    println!(
        "native CPU training steps={} initial_loss={:.12} final_loss={:.12} accuracy={:.3}",
        trainer.step_count(),
        initial.loss,
        final_metrics.loss,
        final_metrics.accuracy().unwrap_or(0.0)
    );
    println!(
        "logits={:?}",
        trainer
            .model()
            .predict(dataset.full_batch().features())?
            .to_vec_f64()?
    );
    if let Some(path) = std::env::args_os().nth(1).map(PathBuf::from) {
        trainer.save_checkpoint(&path)?;
        let restored = Trainer::load_checkpoint(&path)?;
        if restored.to_checkpoint_bytes(Default::default())?
            != trainer.to_checkpoint_bytes(Default::default())?
        {
            return Err(aixr_core::Error::InvalidArgument(
                "restored checkpoint differs from trained state".into(),
            ));
        }
        println!("checkpoint roundtrip exact");
    }
    Ok(())
}
