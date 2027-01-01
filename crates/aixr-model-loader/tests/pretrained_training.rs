//! Optional pinned real same-file TinyStories training. No downloaded model
//! data is committed; the SHA256 is checked before decoding any weight.
use aixr_decoder::training::{
    causal_loss_gradient, widen_model, CausalExample, CausalTrainer, EmbeddingMode, Optimizer,
    TrainingLimits,
};
use aixr_decoder::{Config, Model, Weights};
use sha2::{Digest, Sha256};
use std::io::Read;

fn groups(w: &Weights<f64>, mode: EmbeddingMode) -> Vec<&[f64]> {
    let mut a = vec![w.embedding.as_slice(), w.final_norm.as_slice()];
    if mode == EmbeddingMode::Untied {
        a.push(&w.output);
    }
    for l in &w.layers {
        a.extend([
            l.attention_norm.as_slice(),
            l.query.as_slice(),
            l.key.as_slice(),
            l.value.as_slice(),
            l.attention_out.as_slice(),
            l.ffn_norm.as_slice(),
            l.gate.as_slice(),
            l.up.as_slice(),
            l.down.as_slice(),
        ]);
    }
    a
}
fn change(w: &mut Weights<f64>, mode: EmbeddingMode, tensor: usize, index: usize, v: f64) {
    let offset = if mode == EmbeddingMode::Tied { 2 } else { 3 };
    if tensor == 0 {
        w.embedding[index] += v;
        if mode == EmbeddingMode::Tied {
            w.output[index] += v;
        }
    } else if tensor == 1 {
        w.final_norm[index] += v;
    } else if tensor == 2 && mode == EmbeddingMode::Untied {
        w.output[index] += v;
    } else {
        let l = &mut w.layers[(tensor - offset) / 9];
        let x = match (tensor - offset) % 9 {
            0 => &mut l.attention_norm,
            1 => &mut l.query,
            2 => &mut l.key,
            3 => &mut l.value,
            4 => &mut l.attention_out,
            5 => &mut l.ffn_norm,
            6 => &mut l.gate,
            7 => &mut l.up,
            _ => &mut l.down,
        };
        x[index] += v;
    }
}
fn reference(c: &Config, w: Weights<f64>, examples: &[CausalExample]) -> f64 {
    let model = Model::new(c.clone(), w).unwrap();
    let mut loss = 0.;
    let mut n = 0;
    for e in examples {
        for (logits, label) in model
            .prefill(&e.tokens)
            .unwrap()
            .iter()
            .zip(e.labels.iter().skip(1))
        {
            if let Some(t) = label {
                let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                loss += m - logits[*t] + logits.iter().map(|x| (x - m).exp()).sum::<f64>().ln();
                n += 1;
            }
        }
    }
    loss / n as f64
}

#[test]
#[ignore = "actual checksum-pinned public pretrained GGUF; set AIXR_TINYSTORIES_260K"]
fn actual_pinned_tinystories_full_decoder_training() {
    let path = std::env::var("AIXR_TINYSTORIES_260K").expect("explicit fixture path");
    let f = std::fs::File::open(path).unwrap();
    let mut bytes = Vec::new();
    f.take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.len() <= 16 * 1024 * 1024);
    let hash = format!("{:x}", Sha256::digest(&bytes));
    assert_eq!(
        hash,
        "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"
    );
    let loaded =
        aixr_model_loader::load_llama(&bytes, &aixr_model_loader::Limits::default()).unwrap();
    let mode = if loaded.report.tied_output {
        EmbeddingMode::Tied
    } else {
        EmbeddingMode::Untied
    };
    let model = widen_model(&loaded.model).unwrap();
    let c = model.config().clone();
    let weights = model.weights().clone();
    let batch = [
        CausalExample {
            tokens: vec![1, 2, 7, 12, 7],
            labels: vec![None, Some(2), None, Some(12), Some(7)],
        },
        CausalExample::next_token(vec![1, 15, 37, 18, 15]),
    ];
    let limits = TrainingLimits::default();
    let grad = causal_loss_gradient(&model, &batch, mode, limits).unwrap();
    assert_eq!(grad.target_count, 7);
    let reference_loss = reference(&c, weights.clone(), &batch);
    assert!((grad.loss - reference_loss).abs() < 1e-10);
    // Same loaded model, independent uncached F64 inference loss and scalar
    // perturbations from each parameter tensor (largest absolute gradient).
    let mut compared = 0;
    let mut max_absolute = 0f64;
    for (i, g) in groups(&grad.parameters, mode).iter().enumerate() {
        let index = g
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap()
            .0;
        let eps = 1e-6;
        let mut pos = weights.clone();
        let mut neg = weights.clone();
        change(&mut pos, mode, i, index, eps);
        change(&mut neg, mode, i, index, -eps);
        let approx = (reference(&c, pos, &batch) - reference(&c, neg, &batch)) / (2. * eps);
        let exact = g[index];
        let error = (approx - exact).abs();
        max_absolute = max_absolute.max(error);
        assert!(
            error < 1e-5 + 1e-4 * exact.abs().max(approx.abs()),
            "tensor {i} {index}: exact {exact:e}, fd {approx:e}"
        );
        compared += 1;
    }
    // A genuine fine-tuning step updates every layer, not just a frozen
    // trunk head. Independent same-file logical reference validates loss.
    let optimizer = Optimizer::AdamW {
        learning_rate: 1e-4,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: 0.,
    };
    let mut trainer = CausalTrainer::new(model, mode, optimizer, Some(1.), limits).unwrap();
    let mut losses = Vec::new();
    for _ in 0..3 {
        losses.push(trainer.train_step(&batch).unwrap().loss);
    }
    let saved = trainer.checkpoint().unwrap();
    let mut resumed = CausalTrainer::restore(&c, &saved, limits).unwrap();
    assert_eq!(saved, resumed.checkpoint().unwrap());
    let next = trainer.train_step(&batch).unwrap();
    assert_eq!(next, resumed.train_step(&batch).unwrap());
    assert_eq!(trainer.checkpoint().unwrap(), resumed.checkpoint().unwrap());
    let final_loss = reference(&c, trainer.model().weights().clone(), &batch);
    assert!(final_loss < losses[0], "{} -> {}", losses[0], final_loss);
    assert!((final_loss - trainer.loss_gradient(&batch).unwrap().loss).abs() < 1e-10);
    for (old, new) in groups(&weights, mode)
        .iter()
        .zip(groups(trainer.model().weights(), mode))
    {
        assert!(
            old.iter().zip(new).any(|(a, b)| a != b),
            "all parameter tensors should change"
        );
    }
    let n: usize = groups(&weights, mode).iter().map(|s| s.len()).sum();
    println!("TinyStories actual sha {hash}, {} layers, width {}, {:?}, {} canonical parameters, {compared} same-file FD samples, max error {max_absolute:e}; 4 updates loss {} -> {}; checkpoint {} bytes exact resumed",c.layers,c.width,mode,n,losses[0],final_loss,saved.len());
}

#[test]
#[ignore = "actual checksum-pinned public pretrained GGUF; set AIXR_TINYSTORIES_260K"]
fn actual_pinned_tinystories_all_layer_adapter_training() {
    use aixr_decoder::training::lora::*;
    let path = std::env::var("AIXR_TINYSTORIES_260K").expect("explicit fixture path");
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .unwrap()
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)
        .unwrap();
    assert!(bytes.len() <= 16 * 1024 * 1024);
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"
    );
    let loaded =
        aixr_model_loader::load_llama(&bytes, &aixr_model_loader::Limits::default()).unwrap();
    let mode = if loaded.report.tied_output {
        EmbeddingMode::Tied
    } else {
        EmbeddingMode::Untied
    };
    let base = widen_model(&loaded.model).unwrap();
    let c = base.config().clone();
    let weights = base.weights().clone();
    let mut adapters = Vec::new();
    for layer in 0..c.layers {
        for projection in Projection::ALL {
            let (out, input) = projection.dimensions(&c).unwrap();
            let rank = 2;
            // Deterministic seed with both factors nonzero: the test exercises
            // VJP for A and B on the initial native loss, not only B.
            let a = (0..rank * input)
                .map(|i| ((i * 7 + layer * 5) % 21) as f64 / 700. - 0.015)
                .collect();
            let b = (0..out * rank)
                .map(|i| ((i * 11 + layer * 3) % 23) as f64 / 900. - 0.012)
                .collect();
            adapters.push(Adapter {
                target: Target { layer, projection },
                rank,
                alpha: 2.,
                a,
                b,
            });
        }
    }
    let set = AdapterSet::new(&c, adapters).unwrap();
    let batch = [
        CausalExample::next_token(vec![1, 15, 37, 18, 15]),
        CausalExample {
            tokens: vec![1, 2, 7, 12, 7],
            labels: vec![None, Some(2), None, Some(12), Some(7)],
        },
    ];
    let limits = TrainingLimits::default();
    let g = adapter_loss_gradient(&base, &set, &batch, mode, limits).unwrap();
    let effective_loss = |adapters: Vec<Adapter>| {
        let effective = AdapterSet::new(&c, adapters)
            .unwrap()
            .effective_model(&base, limits.max_step_macs)
            .unwrap();
        reference(&c, effective.weights().clone(), &batch)
    };
    assert!((g.loss - effective_loss(set.adapters().to_vec())).abs() < 1e-10);
    let mut max_error = 0f64;
    let mut samples = 0;
    for (i, g) in g.gradients.iter().enumerate() {
        for (is_b, factor) in [(false, &g.a), (true, &g.b)] {
            let (j, &exact) = factor
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .unwrap();
            let mut pos = set.adapters().to_vec();
            let mut neg = pos.clone();
            let eps = 1e-5;
            if is_b {
                pos[i].b[j] += eps;
                neg[i].b[j] -= eps;
            } else {
                pos[i].a[j] += eps;
                neg[i].a[j] -= eps;
            }
            let fd = (effective_loss(pos) - effective_loss(neg)) / (2. * eps);
            let error = (fd - exact).abs();
            max_error = max_error.max(error);
            assert!(
                error < 2e-6 + 2e-4 * exact.abs().max(fd.abs()),
                "adapter {i} factor {is_b} {j}: {fd} != {exact}"
            );
            samples += 1;
        }
    }
    let opt = Optimizer::AdamW {
        learning_rate: 0.001,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: 0.,
    };
    let mut trainer = AdapterTrainer::new(&base, mode, set.clone(), opt, Some(1.), limits).unwrap();
    for _ in 0..4 {
        trainer.train_step(&batch).unwrap();
    }
    let final_loss = effective_loss(trainer.adapters().adapters().to_vec());
    assert!(final_loss < g.loss, "{} -> {}", g.loss, final_loss);
    for (a, b) in groups(&weights, mode)
        .into_iter()
        .zip(groups(base.weights(), mode))
    {
        assert_eq!(a, b);
    }
    for (a, b) in set.adapters().iter().zip(trainer.adapters().adapters()) {
        assert_ne!(a.a, b.a);
        assert_ne!(a.b, b.b);
    }
    assert_eq!(trainer.moments().0.len(), set.parameter_count());
    println!("TinyStories frozen native base, {} all-layer projection adapters, {} factor params / {} AdamW moment scalars, {samples} same-file FD max {max_error:e}, 4 updates loss {} -> {final_loss}",set.adapters().len(),set.parameter_count(),2*trainer.moments().0.len(),g.loss);
}
