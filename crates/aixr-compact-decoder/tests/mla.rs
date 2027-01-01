use aixr_compact_decoder::mla::*;
fn vecw(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 13 + seed * 23) % 67) as f32 - 33.) / 100.)
        .collect()
}
fn geom() -> Geometry {
    Geometry {
        width: 7,
        heads: 3,
        content: 5,
        rotary: 4,
        value: 6,
        rank: 3,
        theta: 10000.,
        epsilon: 1e-5,
    }
}
fn weights(g: Geometry, low: bool) -> Weights {
    let q = g.heads * (g.content + g.rotary);
    Weights {
        query: if low {
            Query::LowRank {
                rank: 4,
                down: vecw(4 * g.width, 1),
                norm: vecw(4, 5).iter().map(|v| 1. + v).collect(),
                up: vecw(q * 4, 7),
            }
        } else {
            Query::Direct(vecw(q * g.width, 6))
        },
        kv_down: vecw((g.rank + g.rotary) * g.width, 11),
        kv_norm: vecw(g.rank, 13).iter().map(|v| 1. + v).collect(),
        kv_up: vecw(g.heads * (g.content + g.value) * g.rank, 17),
        output: vecw(g.width * g.heads * g.value, 19),
    }
}
fn limits() -> Limits {
    Limits {
        max_tokens: 96,
        max_cache_bytes: 1 << 20,
        max_weights: 1 << 24,
        max_work: 1 << 30,
    }
}
fn mat(a: &[f32], x: &[f64]) -> Vec<f64> {
    a.chunks_exact(x.len())
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(i, &a)| f64::from(a) * x[i])
                .sum()
        })
        .collect()
}
fn norm(x: &[f64], a: &[f32], eps: f64) -> Vec<f64> {
    let div = (x.iter().map(|x| x * x).sum::<f64>() / x.len() as f64 + eps).sqrt();
    x.iter()
        .zip(a)
        .map(|(&x, &a)| x * f64::from(a) / div)
        .collect()
}
fn rotate(x: &mut [f64], g: Geometry, pos: usize) {
    for i in 0..x.len() / 2 {
        let t = (pos as f64) / g.theta.powf(i as f64 / (x.len() / 2) as f64);
        let a = x[2 * i];
        let b = x[2 * i + 1];
        x[2 * i] = a * t.cos() - b * t.sin();
        x[2 * i + 1] = a * t.sin() + b * t.cos();
    }
}
/// Independent materialized expanded K/V, full score vectors and conventional softmax.
fn expanded(g: Geometry, w: &Weights, history: &[Vec<f32>]) -> Vec<f64> {
    let h: Vec<Vec<f64>> = history
        .iter()
        .map(|r| r.iter().map(|&v| f64::from(v)).collect())
        .collect();
    expanded64(g, w, &h)
}
fn expanded64(g: Geometry, w: &Weights, history: &[Vec<f64>]) -> Vec<f64> {
    let pos = history.len() - 1;
    let x = &history[pos];
    let q = match &w.query {
        Query::Direct(a) => mat(a, x),
        Query::LowRank {
            down, norm: n, up, ..
        } => mat(up, &norm(&mat(down, x), n, g.epsilon)),
    };
    let mut all = Vec::new();
    for (i, x) in history.iter().enumerate() {
        let c = mat(&w.kv_down, x);
        let mut p = c[g.rank..].to_vec();
        rotate(&mut p, g, i);
        let k = mat(&w.kv_up, &norm(&c[..g.rank], &w.kv_norm, g.epsilon));
        all.push((k, p));
    }
    let mut joined = Vec::new();
    let qdim = g.content + g.rotary;
    for h in 0..g.heads {
        let mut qr = q[h * qdim..(h + 1) * qdim].to_vec();
        rotate(&mut qr[g.content..], g, pos);
        let off = h * (g.content + g.value);
        let mut scores = Vec::new();
        for (k, p) in &all {
            let expanded: Vec<_> = k[off..off + g.content].iter().chain(p).copied().collect();
            scores.push(
                qr.iter().zip(expanded).map(|(a, b)| a * b).sum::<f64>() / (qdim as f64).sqrt(),
            );
        }
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let probs: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum = probs.iter().sum::<f64>();
        for j in 0..g.value {
            joined.push(
                all.iter()
                    .zip(&probs)
                    .map(|((k, _), p)| p * k[off + g.content + j] / sum)
                    .sum::<f64>(),
            );
        }
    }
    mat(&w.output, &joined)
}
fn check(y: &[f32], r: &[f64]) -> f64 {
    let e = y
        .iter()
        .zip(r)
        .map(|(a, b)| (f64::from(*a) - b).abs())
        .fold(0., f64::max);
    assert_eq!(y.len(), r.len());
    assert!(e < 3e-6, "error {e}");
    e
}
#[test]
fn compressed_attention_parity_fork_rewind() {
    let mut max = 0f64;
    let mut n = 0;
    for low in [false, true] {
        for heads in [1, 2, 3, 5] {
            for rank in [1, 3, 7] {
                let mut g = geom();
                g.heads = heads;
                g.rank = rank;
                let w = weights(g, low);
                let model = Attention::new(g, w.clone(), limits()).unwrap();
                let mut s = model.session();
                let mut history = Vec::new();
                for i in 0..33 {
                    let x = vecw(g.width, i + 22);
                    history.push(x.clone());
                    max = max.max(check(&s.step(&x).unwrap(), &expanded(g, &w, &history)));
                    n += g.width;
                }
                let report = s.report().unwrap();
                assert_eq!(report.logical_bytes, 33 * (rank + g.rotary) * 4);
                assert_eq!(report.retained_payload_bytes, report.logical_bytes);
                assert_eq!(
                    report.expanded_equivalent_bytes,
                    33 * heads * (g.content + g.rotary + g.value) * 4
                );
                let mut fork = s.fork().unwrap();
                assert_eq!(fork.report().unwrap().shared_rows, 33);
                fork.rewind(18).unwrap();
                history.truncate(18);
                let x = vecw(g.width, 111);
                history.push(x.clone());
                max = max.max(check(&fork.step(&x).unwrap(), &expanded(g, &w, &history)));
                n += g.width;
                assert_eq!(s.position(), 33);
                assert_eq!(fork.report().unwrap().shared_rows, 18);
                assert!(fork.step(&[f32::NAN; 7]).is_err());
                assert_eq!(fork.position(), 19);
                let batch = vecw(g.width * 3, 91);
                let mut split = fork.fork().unwrap();
                let y = fork.prefill(&batch).unwrap();
                assert_eq!(
                    y,
                    batch
                        .chunks_exact(g.width)
                        .flat_map(|x| split.step(x).unwrap())
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    eprintln!("MLA independent expanded: {n} scalars max {max:e}");
}
#[test]
fn decoder_prefix_logits_and_atomic_failure() {
    let g = geom();
    let make = |seed| DecoderLayer {
        attention: Attention::new(g, weights(g, seed % 2 == 0), limits()).unwrap(),
        input_norm: vec![1.; g.width],
        ff_norm: vec![0.9; g.width],
        intermediate: 9,
        gate: vecw(g.width * 9, seed),
        up: vecw(g.width * 9, seed + 1),
        down: vecw(g.width * 9, seed + 2),
    };
    let model = Decoder::new(
        g.width,
        13,
        vec![make(2), make(7)],
        vecw(g.width * 13, 10),
        vec![1.; g.width],
        vecw(g.width * 13, 19),
        g.epsilon,
        limits(),
    )
    .unwrap();
    let mut s = model.session();
    let mut t = model.session();
    let seq = [1, 3, 8, 4, 2, 9, 11, 6];
    let y = s.prefill(&seq).unwrap();
    assert_eq!(
        y,
        seq.iter().map(|&x| t.step(x).unwrap()).collect::<Vec<_>>()
    );
    let mut f = s.fork().unwrap();
    assert_eq!(f.report().unwrap()[0].shared_rows, 8);
    assert!(f.prefill(&[3, 14, 4]).is_err());
    assert_eq!(f.position(), 8);
    f.rewind(4).unwrap();
    assert_eq!(f.prefill(&seq[4..]).unwrap(), y[4..]);
    assert_eq!(s.position(), 8);
    assert!(Attention::new(
        g,
        weights(g, true),
        Limits {
            max_cache_bytes: 1,
            ..limits()
        }
    )
    .is_err());
}
#[test]
#[ignore = "external pinned HF tiny random DeepseekV2 attention weights"]
fn actual_hf_checkpoint_attention() {
    let path = std::env::var("AIXR_TEST_MLA_HF").unwrap();
    let raw = std::fs::read(path).unwrap();
    let file = aixr_model_loader::safetensors::parse_file(&raw, &Default::default()).unwrap();
    let g = Geometry {
        width: 32,
        heads: 2,
        content: 64,
        rotary: 64,
        value: 128,
        rank: 32,
        theta: 10000.,
        epsilon: 1e-6,
    };
    let mut max = 0f64;
    let mut count = 0;
    for layer in 0..2 {
        let p = format!("model.layers.{layer}.self_attn.");
        let get = |name: &str| {
            let t = &file.tensors[&format!("{p}{name}.weight")];
            match t.dtype {
                aixr_gguf::Type::F32 => t
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect::<Vec<_>>(),
                aixr_gguf::Type::F16 => t
                    .bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| aixr_precision::F16::from_bits(u16::from_le_bytes(*b)).to_f32())
                    .collect(),
                aixr_gguf::Type::Bf16 => t
                    .bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| aixr_precision::Bf16::from_bits(u16::from_le_bytes(*b)).to_f32())
                    .collect(),
                _ => panic!("unexpected dtype"),
            }
        };
        let w = Weights {
            query: Query::LowRank {
                rank: 16,
                down: get("q_a_proj"),
                norm: get("q_a_layernorm"),
                up: get("q_b_proj"),
            },
            kv_down: get("kv_a_proj_with_mqa"),
            kv_norm: get("kv_a_layernorm"),
            kv_up: get("kv_b_proj"),
            output: get("o_proj"),
        };
        let m = load_hf_attention(&file, layer, g, Some(16), limits()).unwrap();
        let mut s = m.session();
        let mut h = Vec::new();
        for i in 0..41 {
            let x = vecw(g.width, i + layer * 43);
            h.push(x.clone());
            max = max.max(check(&s.step(&x).unwrap(), &expanded(g, &w, &h)));
            count += g.width;
        }
        let r = s.report().unwrap();
        assert_eq!(r.logical_bytes, 41 * 96 * 4);
        assert_eq!(r.expanded_equivalent_bytes, 41 * 2 * 256 * 4);
        let f = s.fork().unwrap();
        assert_eq!(f.report().unwrap().shared_rows, 41);
    }
    eprintln!("actual HF random checkpoint {count} scalars, max {max:e}");
}

#[test]
fn multilayer_decoder_expanded_history_oracle() {
    let g = geom();
    let layers = [weights(g, false), weights(g, true), weights(g, false)];
    let hidden = 9;
    let vocab = 17;
    let embedding = vecw(vocab * g.width, 22);
    let output = vecw(vocab * g.width, 29);
    let scale = vec![1.; g.width];
    let make = |i: usize| DecoderLayer {
        attention: Attention::new(g, layers[i].clone(), limits()).unwrap(),
        input_norm: scale.clone(),
        ff_norm: scale.clone(),
        intermediate: hidden,
        gate: vecw(hidden * g.width, 40 + i),
        up: vecw(hidden * g.width, 45 + i),
        down: vecw(hidden * g.width, 50 + i),
    };
    let model = Decoder::new(
        g.width,
        vocab,
        (0..3).map(make).collect(),
        embedding.clone(),
        scale.clone(),
        output.clone(),
        g.epsilon,
        limits(),
    )
    .unwrap();
    let mut native = model.session();
    let mut histories: Vec<Vec<Vec<f32>>> = vec![Vec::new(); 3];
    let mut peak = 0f64;
    for i in 0..31 {
        let token = (i * 3 + 1) % vocab;
        let mut x: Vec<_> = embedding[token * g.width..(token + 1) * g.width]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        for j in 0..3 {
            histories[j].push(
                norm(&x, &scale, g.epsilon)
                    .iter()
                    .map(|v| *v as f32)
                    .collect(),
            );
            let a = expanded(g, &layers[j], &histories[j]);
            for (x, a) in x.iter_mut().zip(a) {
                *x += a;
            }
            let u = norm(&x, &scale, g.epsilon);
            let gate = mat(&vecw(hidden * g.width, 40 + j), &u);
            let up = mat(&vecw(hidden * g.width, 45 + j), &u);
            let z: Vec<_> = gate
                .iter()
                .zip(up)
                .map(|(g, u)| g / (1. + (-g).exp()) * u)
                .collect();
            let d = mat(&vecw(hidden * g.width, 50 + j), &z);
            for (x, d) in x.iter_mut().zip(d) {
                *x += d;
            }
        }
        peak = peak.max(check(
            &native.step(token).unwrap(),
            &mat(&output, &norm(&x, &scale, g.epsilon)),
        ));
    }
    eprintln!(
        "MLA full decoder independ. expanded oracle {} logits, maximum {peak:e}",
        31 * vocab
    );
}

#[test]
fn native_group_routing_guards_and_choice() {
    use aixr_compact_decoder::mla::moe::*;
    let base = Routing {
        experts: 8,
        top_k: 2,
        groups: 4,
        selected_groups: 2,
        scoring: Scoring::Sigmoid,
        normalize: true,
        scale: 1.7,
        correction: true,
    };
    let logits = [0.4, -0.7, 1.2, 2., -2., -1., 0., 0.1];
    let correction = [0., 0., -0.8, -0.8, 2., 2., 0.2, 0.2];
    let route = base.select(&logits, Some(&correction)).unwrap();
    assert_eq!(route.iter().map(|v| v.0).collect::<Vec<_>>(), [5, 4]);
    let sigmoid = |x: f64| 1. / (1. + (-x).exp());
    let z = sigmoid(-1.) + sigmoid(-2.);
    assert!((route[0].1 - 1.7 * sigmoid(-1.) / z).abs() < 1e-12);
    assert!((route[1].1 - 1.7 * sigmoid(-2.) / z).abs() < 1e-12);
    assert!(base.select(&logits, None).is_err());
    assert!(base.select(&[f32::NAN; 8], Some(&correction)).is_err());
    assert!(Routing { groups: 3, ..base }
        .select(&logits, Some(&correction))
        .is_err());
    assert!(Routing { top_k: 5, ..base }
        .select(&logits, Some(&correction))
        .is_err());
    let s = Routing {
        scoring: Scoring::Softmax,
        normalize: false,
        scale: 1.,
        correction: false,
        groups: 1,
        selected_groups: 1,
        ..base
    }
    .select(&[0.; 8], None)
    .unwrap();
    assert_eq!(s, vec![(0, 0.125), (1, 0.125)]);
}

fn full_checkpoint_oracle(
    raw: &[u8],
    config: aixr_compact_decoder::mla::moe::Config<'_>,
    token_ids: &[usize],
) -> (usize, f64) {
    use aixr_compact_decoder::mla::moe::*;
    let file = aixr_model_loader::safetensors::parse_file(raw, &Default::default()).unwrap();
    let get = |key: &str| {
        let t = &file.tensors[key];
        assert_eq!(t.dtype, aixr_gguf::Type::F32);
        t.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect::<Vec<_>>()
    };
    let g = config.geometry;
    let limits = Limits {
        max_tokens: 24,
        max_weights: 32 << 20,
        max_work: 1 << 31,
        max_cache_bytes: 1 << 20,
    };
    let model = Model::load(&file, config, limits).unwrap();
    assert_eq!(
        model.weight_elements(),
        file.tensors
            .values()
            .map(|t| t.shape.iter().product::<usize>())
            .sum::<usize>()
    );
    let embedding = get("model.embed_tokens.weight");
    let output = if config.tied {
        embedding.clone()
    } else {
        get("lm_head.weight")
    };
    let final_norm = get("model.norm.weight");
    let attn: Vec<_> = config
        .kinds
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let p = format!("model.layers.{i}.self_attn");
            let a = |s: &str| get(&format!("{p}.{s}.weight"));
            Weights {
                query: Query::LowRank {
                    rank: config.query_rank.unwrap(),
                    down: a("q_a_proj"),
                    norm: a("q_a_layernorm"),
                    up: a("q_b_proj"),
                },
                kv_down: a("kv_a_proj_with_mqa"),
                kv_norm: a("kv_a_layernorm"),
                kv_up: a("kv_b_proj"),
                output: a("o_proj"),
            }
        })
        .collect();
    // Independent direct full-history score and full output projections.
    // Expert activation for GELU uses numerical Gaussian quadrature (rather
    // than the runtime's polynomial approximation).
    let activation = |a: f64| match config.activation {
        Activation::Silu => a / (1. + (-a).exp()),
        Activation::Gelu => {
            let t = a / 2f64.sqrt();
            let n = 64;
            let h = t / n as f64;
            let sum = (0..=n)
                .map(|i| {
                    let v = (-(h * i as f64).powi(2)).exp();
                    v * if i == 0 || i == n {
                        1.
                    } else if i % 2 == 0 {
                        2.
                    } else {
                        4.
                    }
                })
                .sum::<f64>();
            a * 0.5 * (1. + 2. / std::f64::consts::PI.sqrt() * h * sum / 3.)
        }
    };
    let expert = |p: &str, x: &[f64]| {
        let gate = mat(&get(&format!("{p}.gate_proj.weight")), x);
        let up = mat(&get(&format!("{p}.up_proj.weight")), x);
        let h: Vec<_> = gate
            .into_iter()
            .zip(up)
            .map(|(g, u)| activation(g) * u)
            .collect();
        mat(&get(&format!("{p}.down_proj.weight")), &h)
    };
    let mut histories: Vec<Vec<Vec<f64>>> = vec![vec![]; config.kinds.len()];
    let mut session = model.session();
    let mut max = 0f64;
    let mut n = 0;
    for &token in token_ids {
        let mut x: Vec<_> = embedding[token * g.width..(token + 1) * g.width]
            .iter()
            .map(|&v| f64::from(v))
            .collect();
        let mut routes = Vec::new();
        for (i, kind) in config.kinds.iter().enumerate() {
            let p = format!("model.layers.{i}");
            histories[i].push(norm(
                &x,
                &get(&format!("{p}.input_layernorm.weight")),
                g.epsilon,
            ));
            let a = expanded64(g, &attn[i], &histories[i]);
            for (x, a) in x.iter_mut().zip(a) {
                *x += a;
            }
            let u = norm(
                &x,
                &get(&format!("{p}.post_attention_layernorm.weight")),
                g.epsilon,
            );
            let p = format!("{p}.mlp");
            let ff = match kind {
                LayerKind::Dense => {
                    routes.push(vec![]);
                    expert(&p, &u)
                }
                LayerKind::Routed => {
                    let logits = mat(&get(&format!("{p}.gate.weight")), &u);
                    let mut scores: Vec<f64> = logits
                        .iter()
                        .map(|&v| match config.routing.scoring {
                            Scoring::Softmax => v.exp(),
                            Scoring::Sigmoid => 1. / (1. + (-v).exp()),
                        })
                        .collect();
                    if matches!(config.routing.scoring, Scoring::Softmax) {
                        let sum = scores.iter().sum::<f64>();
                        scores.iter_mut().for_each(|s| *s /= sum);
                    }
                    let corr = if config.routing.correction {
                        get(&format!("{p}.gate.e_score_correction_bias"))
                    } else {
                        vec![0.; scores.len()]
                    };
                    // Independent exhaustive repeated maximum, no native sorting or selector.
                    assert_eq!(config.routing.groups, 1);
                    let mut selected = vec![];
                    for _ in 0..config.routing.top_k {
                        let mut best = None;
                        for j in 0..scores.len() {
                            if selected.contains(&j) {
                                continue;
                            }
                            let value = scores[j] + f64::from(corr[j]);
                            if best
                                .is_none_or(|(k, v): (usize, f64)| value > v || value == v && j < k)
                            {
                                best = Some((j, value));
                            }
                        }
                        selected.push(best.unwrap().0);
                    }
                    let z = if config.routing.normalize {
                        selected.iter().map(|&j| scores[j]).sum::<f64>()
                    } else {
                        1.
                    };
                    let mut out = if config.shared_experts == 0 {
                        vec![0.; g.width]
                    } else {
                        expert(&format!("{p}.shared_experts"), &u)
                    };
                    for &j in &selected {
                        let v = expert(&format!("{p}.experts.{j}"), &u);
                        for (o, v) in out.iter_mut().zip(v) {
                            *o += v * scores[j] / z * config.routing.scale;
                        }
                    }
                    routes.push(selected);
                    out
                }
            };
            for (x, f) in x.iter_mut().zip(ff) {
                *x += f;
            }
        }
        let expected = mat(&output, &norm(&x, &final_norm, g.epsilon));
        let step = session.step(token).unwrap();
        assert_eq!(step.routes, routes);
        for (a, b) in step.logits.iter().zip(&expected) {
            let e = (f64::from(*a) - b).abs();
            assert!(e < 2e-4 + 2e-5 * b.abs(), "{a} {b} {e}");
            max = max.max(e);
            n += 1;
        }
        let a = step
            .logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        let b = expected
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(a, b);
    }
    let pos = session.position();
    let reports = session.report().unwrap();
    assert!(reports
        .iter()
        .all(|r| r.logical_bytes == pos * (g.rank + g.rotary) * 4));
    assert!(reports
        .iter()
        .all(|r| r.retained_payload_bytes == r.logical_bytes));
    let mut fork = session.fork().unwrap();
    assert!(fork.report().unwrap().iter().all(|r| r.shared_rows == pos));
    assert!(fork.prefill(&[2, config.vocab]).is_err());
    assert_eq!(fork.position(), pos);
    fork.rewind(pos - 1).unwrap();
    let a = fork.step(token_ids[pos - 1]).unwrap();
    session.rewind(pos - 1).unwrap();
    let b = session.step(token_ids[pos - 1]).unwrap();
    assert_eq!(a.logits, b.logits);
    assert_eq!(a.routes, b.routes);
    assert!(Model::load(
        &file,
        config,
        Limits {
            max_weights: model.weight_elements() - 1,
            ..limits
        }
    )
    .is_err());
    eprintln!("whole checkpoint: {} weights, {n} F64 logits, max {max:e}, cache {}/{} bytes/layer, exact fork",model.weight_elements(),reports[0].logical_bytes,reports[0].expanded_equivalent_bytes);
    (n, max)
}
#[test]
#[ignore = "pinned Apache-2.0 pretrained DeepSeek tiny and random V2 checkpoints"]
fn actual_complete_mla_moe_checkpoint_logits() {
    use aixr_compact_decoder::mla::moe::*;
    use sha2::{Digest, Sha256};
    let random = std::fs::read(std::env::var("AIXR_TEST_MLA_HF").unwrap()).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&random)),
        "492d6957141ca0d9c1f021a493813e974036aae2fc6364174381ca71182de37d"
    );
    let cfg = Config {
        geometry: Geometry {
            width: 32,
            heads: 2,
            content: 64,
            rotary: 64,
            value: 128,
            rank: 32,
            theta: 10000.,
            epsilon: 1e-6,
        },
        vocab: 100002,
        query_rank: Some(16),
        kinds: &[LayerKind::Routed; 2],
        dense_intermediate: 32,
        expert_intermediate: 16,
        shared_experts: 2,
        activation: Activation::Gelu,
        routing: Routing {
            experts: 8,
            top_k: 2,
            groups: 1,
            selected_groups: 1,
            scoring: Scoring::Softmax,
            normalize: false,
            scale: 1.,
            correction: false,
        },
        tied: false,
    };
    let (n, _) = full_checkpoint_oracle(&random, cfg, &[1, 34, 1000, 50256]);
    assert_eq!(n, 400008);
    let trained = std::fs::read(std::env::var("AIXR_TEST_MLA_TRAINED").unwrap()).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&trained)),
        "e33b8f75205b4b7721663e348a51e10c000dd3309ad1b2ce59b79990cfd448a7"
    );
    let cfg = Config {
        geometry: Geometry {
            width: 256,
            heads: 8,
            content: 0,
            rotary: 32,
            value: 32,
            rank: 64,
            theta: 10000.,
            epsilon: 1e-6,
        },
        vocab: 50257,
        query_rank: Some(96),
        kinds: &[
            LayerKind::Dense,
            LayerKind::Routed,
            LayerKind::Routed,
            LayerKind::Routed,
            LayerKind::Routed,
            LayerKind::Routed,
        ],
        dense_intermediate: 1024,
        expert_intermediate: 128,
        shared_experts: 1,
        activation: Activation::Silu,
        routing: Routing {
            experts: 4,
            top_k: 2,
            groups: 1,
            selected_groups: 1,
            scoring: Scoring::Sigmoid,
            normalize: true,
            scale: 1.,
            correction: true,
        },
        tied: true,
    };
    let (n, _) = full_checkpoint_oracle(&trained, cfg, &[464, 2068, 7586, 318, 257]);
    assert_eq!(n, 251285);
}
