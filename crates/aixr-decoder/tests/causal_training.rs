use aixr_decoder::training::*;
use aixr_decoder::{Config, Error, LayerWeights, Model, Weights};

fn config(q: usize, k: usize) -> Config {
    Config {
        vocab: 7,
        width: 8,
        layers: 2,
        query_heads: q,
        kv_heads: k,
        hidden: 9,
        max_sequence: 9,
        rope_base: 10_000.,
        epsilon: 1e-5,
        max_elements: 50_000,
    }
}
struct Rng(u64);
impl Rng {
    fn values(&mut self, n: usize, center: f64) -> Vec<f64> {
        (0..n)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(2862933555777941757)
                    .wrapping_add(3037000493);
                center + 0.4 * ((self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5)
            })
            .collect()
    }
}
fn fixture(c: &Config, mode: EmbeddingMode, seed: u64) -> Weights<f64> {
    let mut r = Rng(seed);
    let d = c.width;
    let k = c.kv_width().unwrap();
    let h = c.hidden;
    let embedding = r.values(c.vocab * d, 0.);
    let output = if mode == EmbeddingMode::Tied {
        embedding.clone()
    } else {
        r.values(c.vocab * d, 0.)
    };
    Weights {
        embedding,
        output,
        final_norm: r.values(d, 1.),
        layers: (0..c.layers)
            .map(|_| LayerWeights {
                attention_norm: r.values(d, 1.),
                query: r.values(d * d, 0.),
                key: r.values(k * d, 0.),
                value: r.values(k * d, 0.),
                attention_out: r.values(d * d, 0.),
                ffn_norm: r.values(d, 1.),
                gate: r.values(h * d, 0.),
                up: r.values(h * d, 0.),
                down: r.values(d * h, 0.),
            })
            .collect(),
    }
}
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
fn edit(w: &mut Weights<f64>, mode: EmbeddingMode, i: usize, j: usize, delta: f64) {
    let offset = if mode == EmbeddingMode::Tied { 2 } else { 3 };
    match i {
        0 => {
            w.embedding[j] += delta;
            if mode == EmbeddingMode::Tied {
                w.output[j] += delta;
            }
        }
        1 => w.final_norm[j] += delta,
        2 if mode == EmbeddingMode::Untied => w.output[j] += delta,
        _ => {
            let l = &mut w.layers[(i - offset) / 9];
            let slot = match (i - offset) % 9 {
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
            slot[j] += delta;
        }
    }
}
fn batch() -> Vec<CausalExample> {
    vec![
        CausalExample {
            tokens: vec![1, 2, 1, 6, 3],
            labels: vec![None, Some(2), None, Some(4), Some(3)],
        },
        CausalExample::padded(
            &[2, 2, 5, usize::MAX],
            &[Some(4), Some(2), Some(1), None],
            3,
        )
        .unwrap(),
        CausalExample {
            tokens: vec![3, 1],
            labels: vec![None, None],
        },
    ]
}
/// Independent entry point: native uncached inference logits and independent
/// shifted log-softmax, not the differentiated training forward pass.
fn objective(c: &Config, w: Weights<f64>, batch: &[CausalExample]) -> f64 {
    let model = Model::new(c.clone(), w).unwrap();
    let mut loss = 0.;
    let mut count = 0;
    for b in batch {
        let seq = model.prefill(&b.tokens).unwrap();
        for (scores, y) in seq.iter().zip(b.labels.iter().skip(1)) {
            if let Some(y) = y {
                let peak = scores.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
                loss +=
                    peak - scores[*y] + scores.iter().map(|&v| (v - peak).exp()).sum::<f64>().ln();
                count += 1;
            }
        }
    }
    loss / count as f64
}
fn close(a: f64, b: f64, abs: f64, rel: f64) {
    assert!(
        (a - b).abs() <= abs + rel * a.abs().max(b.abs()),
        "{a:.15e} != {b:.15e}"
    );
}

#[test]
fn finite_difference_every_parameter_tied_and_untied_gqa() {
    let mut compared = 0;
    let mut max: f64 = 0.;
    for (q, k, mode) in [
        (2, 1, EmbeddingMode::Untied),
        (4, 2, EmbeddingMode::Tied),
        (2, 2, EmbeddingMode::Tied),
    ] {
        let c = config(q, k);
        let w = fixture(&c, mode, 17);
        let b = batch();
        let g = causal_loss_gradient(
            &Model::new(c.clone(), w.clone()).unwrap(),
            &b,
            mode,
            TrainingLimits::default(),
        )
        .unwrap();
        assert_eq!(g.target_count, 5);
        close(g.loss, objective(&c, w.clone(), &b), 4e-15, 4e-15);
        if mode == EmbeddingMode::Tied {
            assert!(g.parameters.output.iter().all(|&x| x == 0.));
        }
        // Central difference all canonical weights, including each norm,
        // attention projection, feedforward, and embedding row.
        for (i, slot) in groups(&g.parameters, mode).iter().enumerate() {
            for (j, &backward) in slot.iter().enumerate() {
                let mut plus = w.clone();
                let mut minus = w.clone();
                let eps = 1e-5;
                edit(&mut plus, mode, i, j, eps);
                edit(&mut minus, mode, i, j, -eps);
                let numeric = (objective(&c, plus, &b) - objective(&c, minus, &b)) / (2. * eps);
                max = max.max((numeric - backward).abs());
                close(numeric, backward, 2e-8, 2e-6);
                compared += 1;
            }
        }
    }
    println!(
        "full decoder gradient: {compared} individual scalar finite differences; max abs={max:e}"
    );
}
#[test]
fn global_token_average_and_no_target_context_behavior() {
    let c = config(2, 1);
    let mode = EmbeddingMode::Untied;
    let w = fixture(&c, mode, 99);
    let m = Model::new(c, w).unwrap();
    let b = batch();
    let run =
        |b: &[CausalExample]| causal_loss_gradient(&m, b, mode, TrainingLimits::default()).unwrap();
    let combined = run(&b);
    let a = run(&b[..1]);
    let other = run(&b[1..2]);
    close(
        combined.loss,
        (3. * a.loss + 2. * other.loss) / 5.,
        1e-15,
        1e-15,
    );
    for ((c, a), other) in groups(&combined.parameters, mode)
        .iter()
        .zip(groups(&a.parameters, mode))
        .zip(groups(&other.parameters, mode))
    {
        for ((&c, &a), &other) in c.iter().zip(a).zip(other) {
            close(c, (3. * a + 2. * other) / 5., 2e-15, 1e-13);
        }
    }
    // A label may be masked while its token still contributes to future
    // prediction. Padding, in contrast, is entirely absent from attention.
    let mut changed = b.clone();
    changed[0].labels[0] = Some(5);
    let ignore_first = run(&changed);
    assert_eq!(combined.loss.to_bits(), ignore_first.loss.to_bits());
    changed[0].tokens[2] = 4;
    let changed_context = run(&changed);
    assert_ne!(combined.loss.to_bits(), changed_context.loss.to_bits());
    let mut b2 = b.clone();
    b2[0].tokens[4] = usize::MAX;
    assert!(matches!(
        causal_loss_gradient(&m, &b2, mode, TrainingLimits::default()),
        Err(Error::Token(_))
    ));
}
#[test]
fn native_full_steps_reduce_loss_and_checkpoint_is_exact() {
    let mode = EmbeddingMode::Tied;
    let c = config(2, 1);
    let w = fixture(&c, mode, 273);
    let opt = Optimizer::AdamW {
        learning_rate: 0.012,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: 0.005,
    };
    let limit = TrainingLimits::default();
    let b = batch();
    let mut t = CausalTrainer::new(
        Model::new(c.clone(), w.clone()).unwrap(),
        mode,
        opt,
        Some(0.7),
        limit,
    )
    .unwrap();
    let initial = t.loss_gradient(&b).unwrap();
    let first = t.train_step(&b).unwrap();
    assert!(first.clip.scale <= 1.);
    let n: usize = groups(&w, mode).iter().map(|g| g.len()).sum();
    assert_eq!(first.canonical_parameters, n);
    assert_eq!(t.moments().0.len(), n);
    for ((old, grad), new) in groups(&w, mode)
        .into_iter()
        .zip(groups(&initial.parameters, mode))
        .zip(groups(t.model().weights(), mode))
    {
        for ((&old, &g), &new) in old.iter().zip(grad).zip(new) {
            let g = g * first.clip.scale;
            let expected = old * (1. - 0.012 * 0.005) - 0.012 * g / (g.abs() + 1e-8);
            close(new, expected, 2e-15, 2e-14);
        }
    }
    for _ in 0..4 {
        t.train_step(&b).unwrap();
    }
    let checkpoint = t.checkpoint().unwrap();
    let mut restored = CausalTrainer::restore(&c, &checkpoint, limit).unwrap();
    assert_eq!(checkpoint, restored.checkpoint().unwrap());
    for _ in 0..7 {
        assert_eq!(t.train_step(&b).unwrap(), restored.train_step(&b).unwrap());
        assert_eq!(t.checkpoint().unwrap(), restored.checkpoint().unwrap());
    }
    let final_loss = t.loss_gradient(&b).unwrap().loss;
    assert!(
        final_loss < initial.loss * 0.8,
        "{} -> {}",
        initial.loss,
        final_loss
    );
    assert_eq!(t.model().weights().embedding, t.model().weights().output);
    for (old, new) in groups(&w, mode)
        .iter()
        .zip(groups(t.model().weights(), mode))
    {
        assert!(
            old.iter().zip(new).any(|(o, n)| o != n),
            "every decoder tensor must be trained"
        );
    }
    println!(
        "12 updates, loss {} -> {}, {} canonical parameters, {} checkpoint bytes",
        initial.loss,
        final_loss,
        n,
        checkpoint.len()
    );
}
#[test]
fn atomic_rejection_finite_workspace_and_hostile_checkpoint() {
    let mode = EmbeddingMode::Untied;
    let c = config(2, 1);
    let w = fixture(&c, mode, 722);
    let b = batch();
    let lim = TrainingLimits::default();
    let sg = Optimizer::Sgd {
        learning_rate: 0.02,
        weight_decay: 0.,
    };
    let mut t = CausalTrainer::new(
        Model::new(c.clone(), w.clone()).unwrap(),
        mode,
        sg,
        None,
        lim,
    )
    .unwrap();
    let before = t.checkpoint().unwrap();
    let mut bad = b.clone();
    bad[0].labels.pop();
    assert!(t.train_step(&bad).is_err());
    assert_eq!(t.checkpoint().unwrap(), before);
    assert!(t
        .train_step(&[CausalExample {
            tokens: vec![1],
            labels: vec![None]
        }])
        .is_err());
    assert_eq!(t.checkpoint().unwrap(), before);
    let tiny = TrainingLimits {
        max_step_macs: 12,
        ..lim
    };
    let mut t2 = CausalTrainer::new(
        Model::new(c.clone(), w.clone()).unwrap(),
        mode,
        sg,
        None,
        tiny,
    )
    .unwrap();
    assert!(matches!(t2.train_step(&b), Err(Error::Limit)));
    assert_eq!(t2.step_count(), 0);
    let maxstep = TrainingLimits {
        max_steps: 0,
        ..lim
    };
    let mut t3 = CausalTrainer::new(
        Model::new(c.clone(), w.clone()).unwrap(),
        mode,
        sg,
        None,
        maxstep,
    )
    .unwrap();
    assert!(t3.train_step(&b).is_err());
    assert_eq!(t3.checkpoint().unwrap(), before);
    let mut huge = w.clone();
    huge.embedding.iter_mut().for_each(|x| *x = f64::MAX / 2.);
    let mut t4 =
        CausalTrainer::new(Model::new(c.clone(), huge).unwrap(), mode, sg, None, lim).unwrap();
    let huge_before = t4.checkpoint().unwrap();
    assert!(matches!(t4.train_step(&b), Err(Error::Nonfinite)));
    assert_eq!(t4.checkpoint().unwrap(), huge_before);
    for len in 0..before.len() {
        assert!(CausalTrainer::restore(&c, &before[..len], lim).is_err());
    }
    for i in [0, 5, 78, before.len() - 1] {
        let mut corrupt = before.clone();
        corrupt[i] ^= 1;
        assert!(CausalTrainer::restore(&c, &corrupt, lim).is_err());
    }
    assert!(CausalTrainer::restore(&config(4, 2), &before, lim).is_err());
    assert!(CausalTrainer::restore(
        &c,
        &before,
        TrainingLimits {
            max_workspace_elements: 1,
            ..lim
        }
    )
    .is_err());
    assert!(CausalTrainer::new(
        Model::new(c, w).unwrap(),
        EmbeddingMode::Tied,
        sg,
        None,
        lim
    )
    .is_err());
}
#[test]
fn norm_consensus_split_shards_extremes_and_bad_rank() {
    let chunks = [
        vec![3., 4., 0.],
        vec![],
        vec![12., -84.],
        vec![0.2, 0.1, -0.3, 88.],
    ];
    let total: Vec<_> = chunks.iter().flatten().copied().collect();
    let oracle = total.iter().map(|v| v * v).sum::<f64>().sqrt();
    let summary = chunks
        .iter()
        .try_fold(NormSummary::default(), |a, x| {
            a.merge(NormSummary::from_slice(x)?)
        })
        .unwrap();
    assert_eq!(summary.elements(), total.len());
    let decision = summary.clip(Some(1.5)).unwrap();
    close(decision.unclipped_norm, oracle, 2e-13, 2e-15);
    close(decision.scale, 1.5 / oracle, 1e-15, 1e-15);
    let bad = summary
        .merge(NormSummary::from_slice(&[f64::NAN]).unwrap())
        .unwrap();
    assert!(bad.nonfinite());
    assert!(bad.clip(Some(1.)).is_err());
    let extreme = NormSummary::from_slice(&[f64::MAX, f64::MAX]).unwrap();
    assert!(extreme.clip(None).is_err());
    let scaled = extreme.clip(Some(1e150)).unwrap();
    assert!(scaled.unclipped_norm.is_infinite());
    close(f64::MAX * scaled.scale, 1e150 / 2f64.sqrt(), 1e135, 1e-15);
    println!("rank-local norm summaries: {} elements, independent direct norm, nonfinite consensus and overflow scaling",total.len());
}

#[test]
fn all_decoder_projection_lora_factor_finite_difference_and_frozen_base() {
    use aixr_decoder::training::lora::*;
    let c = config(4, 2);
    let mode = EmbeddingMode::Tied;
    let w = fixture(&c, mode, 127);
    let base = Model::new(c.clone(), w.clone()).unwrap();
    let batch = batch();
    let limits = TrainingLimits::default();
    let mut rng = Rng(873);
    let mut adapters = Vec::new();
    for layer in 0..c.layers {
        for (index, projection) in Projection::ALL.into_iter().enumerate() {
            let (out, input) = projection.dimensions(&c).unwrap();
            let rank = 1 + ((index + layer) % 2);
            adapters.push(Adapter {
                target: Target { layer, projection },
                rank,
                alpha: 2.5,
                a: rng.values(input * rank, 0.),
                b: rng.values(out * rank, 0.),
            });
        }
    }
    // Stable canonical order independent of input ordering.
    adapters.reverse();
    let set = AdapterSet::new(&c, adapters).unwrap();
    let analytic = adapter_loss_gradient(&base, &set, &batch, mode, limits).unwrap();
    let objective_adapters = |a: Vec<Adapter>| {
        let effective = AdapterSet::new(&c, a)
            .unwrap()
            .effective_model(&base, limits.max_step_macs)
            .unwrap();
        objective(&c, effective.weights().clone(), &batch)
    };
    close(
        analytic.loss,
        objective_adapters(set.adapters().to_vec()),
        1e-13,
        1e-13,
    );
    let mut comparisons = 0;
    let mut max_error = 0f64;
    for (i, gradient) in analytic.gradients.iter().enumerate() {
        for (b_factor, factor) in [(false, &gradient.a), (true, &gradient.b)] {
            for (j, &exact) in factor.iter().enumerate() {
                let eps = 1e-5;
                let mut pos = set.adapters().to_vec();
                let mut neg = pos.clone();
                if b_factor {
                    pos[i].b[j] += eps;
                    neg[i].b[j] -= eps;
                } else {
                    pos[i].a[j] += eps;
                    neg[i].a[j] -= eps;
                }
                let numeric = (objective_adapters(pos) - objective_adapters(neg)) / (2. * eps);
                max_error = max_error.max((numeric - exact).abs());
                close(numeric, exact, 2e-8, 2e-6);
                comparisons += 1;
            }
        }
    }
    assert_eq!(comparisons, set.parameter_count());
    let optimizer = Optimizer::AdamW {
        learning_rate: 0.02,
        beta1: 0.9,
        beta2: 0.999,
        epsilon: 1e-8,
        weight_decay: 0.,
    };
    let mut trainer =
        AdapterTrainer::new(&base, mode, set.clone(), optimizer, Some(1.), limits).unwrap();
    let mut last = analytic.loss;
    for _ in 0..12 {
        last = trainer.train_step(&batch).unwrap().loss;
    }
    assert!(last < analytic.loss * 0.9, "{} -> {last}", analytic.loss);
    assert_eq!(trainer.moments().0.len(), set.parameter_count());
    for (before, after) in set.adapters().iter().zip(trainer.adapters().adapters()) {
        assert_ne!(before.a, after.a);
        assert_ne!(before.b, after.b);
    }
    for (a, b) in groups(&w, mode)
        .into_iter()
        .zip(groups(base.weights(), mode))
    {
        assert_eq!(a, b);
    }
    let effective = trainer
        .adapters()
        .effective_model(&base, limits.max_step_macs)
        .unwrap();
    assert_eq!(effective.weights().embedding, w.embedding);
    assert_eq!(effective.weights().output, w.output);
    let invalid = [CausalExample {
        tokens: vec![1],
        labels: vec![],
    }];
    let before = trainer.adapters().clone();
    let first = trainer.moments().0.to_vec();
    assert!(trainer.train_step(&invalid).is_err());
    assert_eq!(before, *trainer.adapters());
    assert_eq!(first, trainer.moments().0);
    assert!(adapter_loss_gradient(
        &base,
        &set,
        &batch,
        mode,
        TrainingLimits {
            max_step_macs: 1,
            ..limits
        }
    )
    .is_err());
    assert!(set
        .effective_model(&base, set.materialize_macs() - 1)
        .is_err());
    let mut duplicate = set.adapters().to_vec();
    duplicate.push(duplicate[0].clone());
    assert!(AdapterSet::new(&c, duplicate).is_err());
    let mut malformed = set.adapters().to_vec();
    malformed[0].a[0] = f64::NAN;
    assert!(AdapterSet::new(&c, malformed).is_err());
    println!("14 projection adapters, {comparisons} independent factor finite differences max {max_error:e}; 12 adapter-only updates loss {} -> {last}, base frozen",analytic.loss);
}
