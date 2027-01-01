use aixr_compact_decoder::hybrid::{
    selective_step, AttentionParams, HybridLimits, HybridModel, Layer, LayerKind, Parameters,
    SelectiveParams,
};
use sha2::{Digest, Sha256};
const W: usize = 6;
const V: usize = 13;
fn vals(seed: usize, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 41 + seed * 19 + i / 13 * 7) % 101) as f32 / 50. - 1.)
        .map(|x| x * scale)
        .collect()
}
fn att(seed: usize) -> Layer {
    Layer::Attention(AttentionParams {
        heads: 2,
        query: vals(seed, W * W, 0.35),
        key: vals(seed + 1, W * W, 0.3),
        value: vals(seed + 2, W * W, 0.25),
        output: vals(seed + 3, W * W, 0.4),
    })
}
fn rec(seed: usize, kernel: usize, state_width: usize) -> Layer {
    Layer::SelectiveScan(SelectiveParams {
        state_width,
        kernel,
        conv: vals(seed, W * kernel, 0.7),
        conv_bias: vals(seed + 1, W, 0.1),
        decay: vals(seed + 2, W * state_width, 0.6)
            .iter()
            .map(|x| -x.abs() - 0.01)
            .collect(),
        delta: vals(seed + 3, W * W, 0.4),
        delta_bias: vals(seed + 4, W, 0.5),
        b: vals(seed + 5, W * state_width, 0.6),
        c: vals(seed + 6, W * state_width, 0.5),
        skip: vals(seed + 7, W, 0.4),
        output: vals(seed + 8, W * W, 0.45),
    })
}
fn params(reverse: bool) -> Parameters {
    let mut layers = vec![rec(1, 3, 3), att(11), rec(21, 2, 4), att(31)];
    if reverse {
        layers.reverse();
    }
    Parameters {
        width: W,
        vocab: V,
        embedding: vals(40, W * V, 0.9),
        output: vals(41, W * V, 0.7),
        layers,
    }
}
fn oracle_mv(a: &[f32], x: &[f64], rows: usize) -> Vec<f64> {
    (0..rows)
        .map(|i| {
            (0..x.len())
                .map(|j| f64::from(a[i * x.len() + j]) * x[j])
                .sum()
        })
        .collect()
}
// Independent time-major reference retains the complete activation history
// for convolution and attention. It does not use native ring/cache/scan.
fn oracle(p: &Parameters, tokens: &[usize]) -> Vec<Vec<f64>> {
    let mut sequence = tokens
        .iter()
        .map(|&t| {
            p.embedding[t * W..(t + 1) * W]
                .iter()
                .map(|&x| f64::from(x))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    for layer in &p.layers {
        let prior = sequence.clone();
        match layer {
            Layer::SelectiveScan(s) => {
                let mut state = vec![0.; W * s.state_width];
                for (time, x) in prior.iter().enumerate() {
                    let z: Vec<_> = (0..W)
                        .map(|i| {
                            let raw = f64::from(s.conv_bias[i])
                                + (0..s.kernel.min(time + 1))
                                    .map(|lag| {
                                        f64::from(s.conv[i * s.kernel + lag]) * prior[time - lag][i]
                                    })
                                    .sum::<f64>();
                            raw / (1. + (-raw).exp())
                        })
                        .collect();
                    let mut dt = oracle_mv(&s.delta, &z, W);
                    for (x, b) in dt.iter_mut().zip(&s.delta_bias) {
                        *x += f64::from(*b);
                    }
                    let b = oracle_mv(&s.b, &z, s.state_width);
                    let c = oracle_mv(&s.c, &z, s.state_width);
                    let mut y = vec![0.; W];
                    for channel in 0..W {
                        let tau = (1. + dt[channel].exp()).ln();
                        let mut sum = f64::from(s.skip[channel]) * z[channel];
                        for j in 0..s.state_width {
                            let at = channel * s.state_width + j;
                            state[at] = state[at] * (tau * f64::from(s.decay[at])).exp()
                                + tau * z[channel] * b[j];
                            sum += state[at] * c[j];
                        }
                        y[channel] = sum;
                    }
                    let y = oracle_mv(&s.output, &y, W);
                    for channel in 0..W {
                        sequence[time][channel] = x[channel] + y[channel];
                    }
                }
            }
            Layer::Attention(a) => {
                let keys: Vec<_> = prior.iter().map(|x| oracle_mv(&a.key, x, W)).collect();
                let values: Vec<_> = prior.iter().map(|x| oracle_mv(&a.value, x, W)).collect();
                let head = W / a.heads;
                for (time, x) in prior.iter().enumerate() {
                    let q = oracle_mv(&a.query, x, W);
                    let mut y = vec![0.; W];
                    for h in 0..a.heads {
                        let lo = h * head;
                        let hi = lo + head;
                        let weights = (0..=time)
                            .map(|j| {
                                ((lo..hi).map(|i| q[i] * keys[j][i]).sum::<f64>()
                                    / (head as f64).sqrt())
                                .exp()
                            })
                            .collect::<Vec<_>>();
                        let sum = weights.iter().sum::<f64>();
                        for i in lo..hi {
                            y[i] = (0..=time).map(|j| weights[j] * values[j][i]).sum::<f64>() / sum;
                        }
                    }
                    let y = oracle_mv(&a.output, &y, W);
                    for channel in 0..W {
                        sequence[time][channel] = x[channel] + y[channel];
                    }
                }
            }
        }
    }
    sequence
        .iter()
        .map(|x| oracle_mv(&p.output, x, V))
        .collect()
}
fn compare(a: &[Vec<f32>], b: &[Vec<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut max = 0f64;
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.len(), b.len());
        for (&a, &b) in a.iter().zip(b) {
            let e = (f64::from(a) - b).abs();
            assert!(e <= 2e-5 + 2e-5 * b.abs(), "{a} vs {b}: {e}");
            max = max.max(e);
        }
    }
    max
}
#[test]
fn exact_full_step_fork_checkpoint_and_independent_reference() {
    let mut max = 0f64;
    let mut count = 0usize;
    for reverse in [false, true] {
        let p = params(reverse);
        let model = HybridModel::new(p.clone(), Default::default()).unwrap();
        let tokens: Vec<_> = (0..51).map(|i| (i * 7 + i / 5) % V).collect();
        let mut full = model.session().unwrap();
        let logits = full.append(&tokens).unwrap();
        max = max.max(compare(&logits, &oracle(&p, &tokens)));
        count += tokens.len() * V;
        let mut stepped = model.session().unwrap();
        for (i, &token) in tokens.iter().enumerate() {
            assert_eq!(stepped.append(&[token]).unwrap()[0], logits[i]);
        }
        assert_eq!(
            full.checkpoint(1 << 20).unwrap(),
            stepped.checkpoint(1 << 20).unwrap()
        );
        let mut prefix = model.session().unwrap();
        assert_eq!(prefix.append(&tokens[..23]).unwrap(), logits[..23]);
        let checkpoint = prefix.checkpoint(1 << 20).unwrap();
        let report = prefix.report().unwrap();
        assert_eq!(report.recurrent_bytes, (W * (3 + 3) + W * (2 + 4)) * 4);
        assert_eq!(report.attention_logical_bytes, 2 * 23 * W * 8);
        assert_eq!(report.attention_pages, 4);
        assert_eq!(report.attention_backing_bytes, 2 * 32 * W * 8);
        assert_eq!(
            checkpoint.len(),
            48 + 32 + report.recurrent_bytes + report.attention_logical_bytes
        );
        assert_eq!(
            full.report().unwrap().attention_backing_bytes,
            2 * 64 * W * 8
        );
        let mut restored = model.restore_checkpoint(&checkpoint, 1 << 20).unwrap();
        assert_eq!(restored.checkpoint(1 << 20).unwrap(), checkpoint);
        assert_eq!(restored.append(&tokens[23..]).unwrap(), logits[23..]);
        let future = restored.checkpoint(1 << 20).unwrap();
        restored.rewind_to_checkpoint(&checkpoint, 1 << 20).unwrap();
        assert_eq!(restored.position(), 23);
        assert!(restored.rewind_to_checkpoint(&future, 1 << 20).is_err());
        assert_eq!(restored.checkpoint(1 << 20).unwrap(), checkpoint);
        assert_eq!(restored.append(&tokens[23..]).unwrap(), logits[23..]);
        let mut branches = Vec::new();
        for seed in 0..8 {
            branches.push((seed, prefix.fork().unwrap()));
        }
        assert_eq!(prefix.report().unwrap().attention_shared_pages, 4);
        let outcomes = std::thread::scope(|scope| {
            let mut jobs = vec![];
            for (seed, mut branch) in branches {
                let prefix_ids = &tokens[..23];
                let p = &p;
                jobs.push(scope.spawn(move || {
                    let suffix: Vec<_> = (0..29).map(|i| (seed * 11 + i * 3) % V).collect();
                    let actual = branch.append(&suffix).unwrap();
                    let mut all = prefix_ids.to_vec();
                    all.extend(suffix);
                    let error = compare(&actual, &oracle(p, &all)[23..]);
                    assert_eq!(branch.report().unwrap().attention_shared_pages, 2);
                    (error, actual.len() * V)
                }));
            }
            jobs.into_iter()
                .map(|j| j.join().unwrap())
                .collect::<Vec<_>>()
        });
        for (e, n) in outcomes {
            max = max.max(e);
            count += n;
        }
        assert_eq!(prefix.checkpoint(1 << 20).unwrap(), checkpoint);
        std::thread::scope(|scope| {
            let mut one = prefix.fork().unwrap();
            let old = checkpoint.clone();
            let mut two = prefix.fork().unwrap();
            let token_suffix = &tokens[23..];
            let expected = &logits[23..];
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
            let gate = barrier.clone();
            let a = scope.spawn(move || {
                gate.wait();
                let mut tick = 0;
                assert!(one
                    .append_with_cancel(token_suffix, || {
                        tick += 1;
                        tick == 7
                    })
                    .is_err());
                assert_eq!(one.checkpoint(1 << 20).unwrap(), old);
            });
            let b = scope.spawn(move || {
                barrier.wait();
                assert_eq!(two.append(token_suffix).unwrap(), expected);
            });
            a.join().unwrap();
            b.join().unwrap();
        });
        assert_eq!(
            full.report().unwrap().recurrent_bytes,
            report.recurrent_bytes
        );
        assert!(full.report().unwrap().attention_backing_bytes > report.attention_backing_bytes);
    }
    println!(
        "hybrid independent F64 {count} logits max_abs={max:.12e}; full/step/fork/checkpoint exact"
    );
}
#[test]
fn atomic_cancel_nonfinite_shape_cap_and_corruption() {
    let p = params(false);
    let model = HybridModel::new(p.clone(), Default::default()).unwrap();
    let mut s = model.session().unwrap();
    s.append(&[1, 2, 3, 4]).unwrap();
    let before = s.checkpoint(1 << 20).unwrap();
    for cancel_at in 1..=20 {
        let mut tick = 0;
        assert!(s
            .append_with_cancel(&[5, 6, 7, 8], || {
                tick += 1;
                tick == cancel_at
            })
            .is_err());
        assert_eq!(s.position(), 4);
        assert_eq!(s.checkpoint(1 << 20).unwrap(), before);
    }
    assert!(s.append(&[2, V]).is_err());
    assert_eq!(s.checkpoint(1 << 20).unwrap(), before);
    assert!(s.checkpoint(before.len() - 1).is_err());
    for i in [0, 8, 40, 49, before.len() - 1] {
        let mut broken = before.clone();
        broken[i] ^= 0x80;
        assert!(model.restore_checkpoint(&broken, 1 << 20).is_err());
    }
    // An integrity-correct malicious or erroneous nonfinite state is still rejected.
    let mut broken = before.clone();
    broken[48..52].copy_from_slice(&f32::NAN.to_le_bytes());
    let end = broken.len() - 32;
    let hash = Sha256::digest(&broken[..end]);
    broken[end..].copy_from_slice(&hash);
    assert!(model.restore_checkpoint(&broken, 1 << 20).is_err());
    let mut modified = p.clone();
    modified.embedding[0] += 0.01;
    let other = HybridModel::new(modified, Default::default()).unwrap();
    assert!(other.restore_checkpoint(&before, 1 << 20).is_err());
    let fixed = s.report().unwrap().recurrent_bytes;
    let limited = HybridModel::new(
        p.clone(),
        HybridLimits {
            max_state_bytes: fixed + 2 * 16 * W * 8,
            ..Default::default()
        },
    )
    .unwrap();
    let mut ls = limited.session().unwrap();
    ls.append(&[1; 16]).unwrap();
    let old = ls.checkpoint(1 << 20).unwrap();
    assert!(ls.append(&[2]).is_err());
    assert_eq!(ls.checkpoint(1 << 20).unwrap(), old);
    let work = HybridModel::new(
        p.clone(),
        HybridLimits {
            max_work: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(work.session().unwrap().append(&[1]).is_err());
    let mut bad = p.clone();
    if let Layer::SelectiveScan(s) = &mut bad.layers[0] {
        s.decay[0] = 1.;
    }
    assert!(HybridModel::new(bad, Default::default()).is_err());
    assert!(LayerKind::parse("unknown-gated-recurrence").is_err());
    assert_eq!(
        LayerKind::parse("selective-scan-v1").unwrap(),
        LayerKind::SelectiveScan
    );
    let mut state = vec![0.; 6];
    let original = state.clone();
    assert!(selective_step(
        &mut state,
        &[f32::MAX; 2],
        &[20.; 2],
        &[-0.2; 6],
        &[0.1; 3],
        &[1.; 3]
    )
    .is_err());
    assert_eq!(state, original);
}
