use aixr_checkpoint_grad::{Activation, CheckpointPolicy, DenseLayer, Limits, Sequential};
use aixr_core::{DType, Tensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut layers = Vec::new();
    for i in 0..48 {
        let w = Tensor::from_f64(
            (0..256)
                .map(|j| (((j * 13 + i * 5) % 23) as f64 - 11.) / 160.)
                .collect(),
            &[16, 16],
        )?;
        let b = Tensor::from_f64(
            (0..16)
                .map(|j| 0.2 + ((j * 7 + i) % 11) as f64 * 0.04)
                .collect(),
            &[16],
        )?;
        layers.push(DenseLayer::new(w, b, Activation::Tanh)?);
    }
    let model = Sequential::new(layers)?;
    let input = Tensor::full(&[8, 16], DType::F64, 0.25)?;
    let seed = Tensor::ones(&[8, 16], DType::F64)?;
    for policy in [CheckpointPolicy::SaveAll, CheckpointPolicy::Every(7)] {
        let plan = model.plan(&input, policy, Limits::default())?;
        let run = model.forward(&input, policy, Limits::default())?;
        let checksum: f64 = run.output().to_vec_f64()?.iter().sum();
        let gradient = run.backward(&seed)?;
        let grad_checksum: f64 = gradient
            .layers
            .last()
            .unwrap()
            .weight
            .to_vec_f64()?
            .iter()
            .sum();
        println!(
            "{policy:?}: output sum {checksum:.15}, last weight gradient sum {grad_checksum:.15}"
        );
        println!("  plan {plan:?}\n  observed {:?}", gradient.statistics);
    }
    Ok(())
}
