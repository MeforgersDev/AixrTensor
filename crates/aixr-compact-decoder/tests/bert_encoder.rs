use aixr_compact_decoder::bert::{BertConfig, BertLimits, BertModel, BertPooling};
use std::collections::BTreeMap;
#[derive(Clone)]
struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}
fn cfg() -> BertConfig {
    BertConfig {
        vocab: 7,
        width: 4,
        heads: 2,
        intermediate: 6,
        layers: 2,
        max_positions: 8,
        type_vocab: 2,
        layer_norm_epsilon: 1e-5,
        allow_unused_tensors: false,
    }
}
fn fixture() -> BTreeMap<String, Tensor> {
    let c = cfg();
    let mut tensors = BTreeMap::new();
    let mut serial = 0usize;
    let mut make = |name: &str, shape: Vec<usize>, norm: bool| {
        let data = (0..shape.iter().product())
            .map(|i| {
                let x = ((i * 17 + serial * 13) % 37) as f32 / 37. - 0.5;
                if norm {
                    x * 0.2 + 1.
                } else {
                    x * 0.7
                }
            })
            .collect();
        serial += 1;
        tensors.insert(name.to_owned(), Tensor { shape, data });
    };
    for (name, n) in [
        ("word_embeddings", c.vocab),
        ("position_embeddings", c.max_positions),
        ("token_type_embeddings", c.type_vocab),
    ] {
        make(
            &format!("bert.embeddings.{name}.weight"),
            vec![n, c.width],
            false,
        );
    }
    for field in ["weight", "bias"] {
        make(
            &format!("bert.embeddings.LayerNorm.{field}"),
            vec![c.width],
            field == "weight",
        );
    }
    for layer in 0..c.layers {
        let prefix = format!("bert.encoder.layer.{layer}");
        for (name, out, input) in [
            ("attention.self.query", c.width, c.width),
            ("attention.self.key", c.width, c.width),
            ("attention.self.value", c.width, c.width),
            ("attention.output.dense", c.width, c.width),
            ("intermediate.dense", c.intermediate, c.width),
            ("output.dense", c.width, c.intermediate),
        ] {
            make(&format!("{prefix}.{name}.weight"), vec![out, input], false);
            make(&format!("{prefix}.{name}.bias"), vec![out], false);
        }
        for norm in ["attention.output.LayerNorm", "output.LayerNorm"] {
            for field in ["weight", "bias"] {
                make(
                    &format!("{prefix}.{norm}.{field}"),
                    vec![c.width],
                    field == "weight",
                );
            }
        }
    }
    make("bert.pooler.dense.weight", vec![c.width, c.width], false);
    make("bert.pooler.dense.bias", vec![c.width], false);
    tensors
}
fn bytes(tensors: &BTreeMap<String, Tensor>) -> Vec<u8> {
    let mut payload = Vec::new();
    let mut header = Vec::new();
    for (name, t) in tensors {
        let start = payload.len();
        for x in &t.data {
            payload.extend(x.to_le_bytes());
        }
        header.push(format!(
            r#""{name}":{{"dtype":"F32","shape":{:?},"data_offsets":[{start},{}]}}"#,
            t.shape,
            payload.len()
        ));
    }
    let json = format!("{{{}}}", header.join(","));
    let mut out = (json.len() as u64).to_le_bytes().to_vec();
    out.extend(json.bytes());
    out.extend(payload);
    out
}
fn vector(t: &BTreeMap<String, Tensor>, name: &str) -> Vec<f64> {
    t[name].data.iter().map(|&v| f64::from(v)).collect()
}
fn project(t: &BTreeMap<String, Tensor>, name: &str, row: &[f64]) -> Vec<f64> {
    let w = vector(t, &format!("{name}.weight"));
    let b = vector(t, &format!("{name}.bias"));
    w.chunks_exact(row.len())
        .zip(b)
        .map(|(w, b)| b + w.iter().zip(row).map(|(x, y)| x * y).sum::<f64>())
        .collect()
}
fn normalize(t: &BTreeMap<String, Tensor>, name: &str, row: &mut [f64], epsilon: f64) {
    let w = vector(t, &format!("{name}.weight"));
    let b = vector(t, &format!("{name}.bias"));
    let mean = row.iter().sum::<f64>() / row.len() as f64;
    let var = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / row.len() as f64;
    for ((v, w), b) in row.iter_mut().zip(w).zip(b) {
        *v = (*v - mean) * w / (var + epsilon).sqrt() + b;
    }
}
// Simpson quadrature of normal PDF, independent of runtime erf approximation.
fn exact_gelu(x: f64) -> f64 {
    let step = x.abs() / 512.;
    let integral = (0..=512)
        .map(|i| {
            let factor = if i == 0 || i == 512 {
                1.
            } else if i % 2 == 0 {
                2.
            } else {
                4.
            };
            factor * (-0.5 * (i as f64 * step).powi(2)).exp()
        })
        .sum::<f64>()
        * step
        / (3. * (2. * std::f64::consts::PI).sqrt());
    x * (0.5 + x.signum() * integral)
}
fn oracle(
    t: &BTreeMap<String, Tensor>,
    tokens: &[usize],
    types: &[usize],
    mask: &[bool],
    c: BertConfig,
) -> Vec<Vec<f64>> {
    let n = tokens.len();
    let d = c.width / c.heads;
    let embedding = vector(t, "bert.embeddings.word_embeddings.weight");
    let position = vector(t, "bert.embeddings.position_embeddings.weight");
    let typ = vector(t, "bert.embeddings.token_type_embeddings.weight");
    let mut hidden = (0..n)
        .map(|i| {
            let mut x = (0..c.width)
                .map(|j| {
                    embedding[tokens[i] * c.width + j]
                        + position[i * c.width + j]
                        + typ[types[i] * c.width + j]
                })
                .collect::<Vec<_>>();
            normalize(t, "bert.embeddings.LayerNorm", &mut x, c.layer_norm_epsilon);
            x
        })
        .collect::<Vec<_>>();
    for layer in 0..c.layers {
        let p = format!("bert.encoder.layer.{layer}");
        let q = hidden
            .iter()
            .map(|x| project(t, &format!("{p}.attention.self.query"), x))
            .collect::<Vec<_>>();
        let k = hidden
            .iter()
            .map(|x| project(t, &format!("{p}.attention.self.key"), x))
            .collect::<Vec<_>>();
        let v = hidden
            .iter()
            .map(|x| project(t, &format!("{p}.attention.self.value"), x))
            .collect::<Vec<_>>();
        for i in 0..n {
            let mut attention = Vec::new();
            for h in 0..c.heads {
                let weights = (0..n)
                    .map(|j| {
                        if mask[j] {
                            ((0..d)
                                .map(|dim| q[i][h * d + dim] * k[j][h * d + dim])
                                .sum::<f64>()
                                / (d as f64).sqrt())
                            .exp()
                        } else {
                            0.
                        }
                    })
                    .collect::<Vec<_>>();
                let total = weights.iter().sum::<f64>();
                for dim in 0..d {
                    attention.push(
                        weights
                            .iter()
                            .zip(&v)
                            .map(|(weight, row)| weight * row[h * d + dim] / total)
                            .sum::<f64>(),
                    );
                }
            }
            let out = project(t, &format!("{p}.attention.output.dense"), &attention);
            for (x, y) in hidden[i].iter_mut().zip(out) {
                *x += y;
            }
            normalize(
                t,
                &format!("{p}.attention.output.LayerNorm"),
                &mut hidden[i],
                c.layer_norm_epsilon,
            );
            let act = project(t, &format!("{p}.intermediate.dense"), &hidden[i])
                .into_iter()
                .map(exact_gelu)
                .collect::<Vec<_>>();
            let out = project(t, &format!("{p}.output.dense"), &act);
            for (x, y) in hidden[i].iter_mut().zip(out) {
                *x += y;
            }
            normalize(
                t,
                &format!("{p}.output.LayerNorm"),
                &mut hidden[i],
                c.layer_norm_epsilon,
            );
        }
    }
    hidden
}
#[test]
fn actual_native_bert_independent_bidirectional_pooling_oracle() {
    let weights = fixture();
    let raw = bytes(&weights);
    let model = BertModel::load(&raw, "bert.", cfg(), BertLimits::default()).unwrap();
    let mut checked = 0;
    let mut max = 0f64;
    for n in 1..=6 {
        let tokens = (0..n).map(|i| (i * 3 + n) % 7).collect::<Vec<_>>();
        let types = (0..n).map(|i| i % 2).collect::<Vec<_>>();
        for bits in 1..1 << n {
            let mask = (0..n).map(|i| bits & (1 << i) != 0).collect::<Vec<_>>();
            let expected = oracle(&weights, &tokens, &types, &mask, cfg());
            for pool in [BertPooling::Mean, BertPooling::Cls, BertPooling::Pooler] {
                if pool != BertPooling::Mean && !mask[0] {
                    continue;
                }
                for norm in [false, true] {
                    let got = model.encode(&tokens, &types, &mask, pool, norm).unwrap();
                    let mut want = match pool {
                        BertPooling::Mean => (0..cfg().width)
                            .map(|j| {
                                expected
                                    .iter()
                                    .zip(&mask)
                                    .filter(|(_, m)| **m)
                                    .map(|(x, _)| x[j])
                                    .sum::<f64>()
                                    / got.unmasked_tokens as f64
                            })
                            .collect::<Vec<_>>(),
                        BertPooling::Cls => expected[0].clone(),
                        BertPooling::Pooler => project(&weights, "bert.pooler.dense", &expected[0])
                            .into_iter()
                            .map(f64::tanh)
                            .collect(),
                    };
                    if norm {
                        let l = want.iter().map(|x| x * x).sum::<f64>().sqrt();
                        for x in &mut want {
                            *x /= l;
                        }
                    }
                    for (&a, b) in got
                        .hidden
                        .iter()
                        .zip(expected.iter().flatten())
                        .chain(got.embedding.iter().zip(&want))
                    {
                        let error = (a as f64 - b).abs();
                        max = max.max(error);
                        assert!(error < 8e-6, "{a} {b}");
                        checked += 1;
                    }
                }
            }
        }
    }
    println!("actual synthetic SafeTensors BERT {checked} independent scalar checks maximum absolute error {max:e}");
}
#[test]
fn causal_influence_mask_invariance_and_bounds() {
    let raw = bytes(&fixture());
    let model = BertModel::load(&raw, "bert.", cfg(), BertLimits::default()).unwrap();
    let a = model
        .encode(
            &[1, 2, 3],
            &[0, 0, 1],
            &[true, true, true],
            BertPooling::Cls,
            false,
        )
        .unwrap();
    let b = model
        .encode(
            &[1, 2, 4],
            &[0, 0, 1],
            &[true, true, true],
            BertPooling::Cls,
            false,
        )
        .unwrap();
    assert_ne!(a.embedding, b.embedding);
    let a = model
        .encode(
            &[1, 2, 3],
            &[0, 0, 1],
            &[true, true, false],
            BertPooling::Mean,
            true,
        )
        .unwrap();
    let b = model
        .encode(
            &[1, 2, 4],
            &[0, 0, 1],
            &[true, true, false],
            BertPooling::Mean,
            true,
        )
        .unwrap();
    assert_eq!(a.embedding, b.embedding);
    assert_eq!(&a.hidden[..8], &b.hidden[..8]);
    assert!(model
        .encode(&[1], &[0], &[false], BertPooling::Mean, false)
        .is_err());
    assert!(model
        .encode(&[1, 2], &[0, 0], &[false, true], BertPooling::Cls, false)
        .is_err());
    assert!(model
        .encode(&[9], &[0], &[true], BertPooling::Mean, false)
        .is_err());
    assert!(model
        .encode(&[1], &[2], &[true], BertPooling::Mean, false)
        .is_err());
    let tiny = BertModel::load(
        &raw,
        "bert.",
        cfg(),
        BertLimits {
            max_multiply_adds: 1,
            ..BertLimits::default()
        },
    )
    .unwrap();
    assert!(tiny
        .encode(&[1], &[0], &[true], BertPooling::Mean, false)
        .is_err());
    let mut broken = fixture();
    broken
        .get_mut("bert.encoder.layer.0.attention.self.key.weight")
        .unwrap()
        .data[1] = f32::NAN;
    assert!(BertModel::load(&bytes(&broken), "bert.", cfg(), BertLimits::default()).is_err());
}

#[test]
#[ignore = "actual pinned pretrained Google BERT SafeTensors; set AIXR_BERT_TINY"]
fn actual_pretrained_google_bert_and_independent_scalar_math() {
    use sha2::{Digest, Sha256};
    let path = std::env::var("AIXR_BERT_TINY").expect("explicit fixture");
    let raw = std::fs::read(path).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&raw)),
        "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414"
    );
    let config = BertConfig {
        vocab: 30522,
        width: 128,
        heads: 2,
        intermediate: 512,
        layers: 2,
        max_positions: 512,
        type_vocab: 2,
        layer_norm_epsilon: 1e-12,
        allow_unused_tensors: true,
    };
    let model = BertModel::load(&raw, "bert.", config, BertLimits::default()).unwrap();
    let parsed =
        aixr_model_loader::safetensors::parse_file(&raw, &aixr_model_loader::Limits::default())
            .unwrap();
    let mut weights = BTreeMap::new();
    for (name, t) in parsed
        .tensors
        .into_iter()
        .filter(|(n, _)| n.starts_with("bert."))
    {
        assert_eq!(t.dtype, aixr_gguf::Type::F32);
        let data = t
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        weights.insert(
            name,
            Tensor {
                shape: t.shape,
                data,
            },
        );
    }
    let mut count = 0;
    let mut max = 0f64;
    let mut actual_embeddings = Vec::new();
    let mut oracle_embeddings = Vec::new();
    for (tokens, types, mask) in [
        (
            vec![101, 7592, 2088, 102],
            vec![0, 0, 0, 0],
            vec![true, true, true, true],
        ),
        (vec![101, 7592, 2045, 102], vec![0; 4], vec![true; 4]),
        (vec![101, 1045, 2066, 3185, 102], vec![0; 5], vec![true; 5]),
        (
            vec![101, 2023, 2003, 1037, 102, 0],
            vec![0, 0, 0, 1, 1, 0],
            vec![true, true, true, true, true, false],
        ),
    ] {
        let expected = oracle(&weights, &tokens, &types, &mask, config);
        let got = model
            .encode(&tokens, &types, &mask, BertPooling::Mean, true)
            .unwrap();
        let count_mask = mask.iter().filter(|&&m| m).count() as f64;
        let want = (0..config.width)
            .map(|j| {
                expected
                    .iter()
                    .zip(&mask)
                    .filter(|(_, m)| **m)
                    .map(|(row, _)| row[j])
                    .sum::<f64>()
                    / count_mask
            })
            .collect::<Vec<_>>();
        let norm = want.iter().map(|x| x * x).sum::<f64>().sqrt();
        let want = want.into_iter().map(|x| x / norm).collect::<Vec<_>>();
        for (&a, b) in got
            .hidden
            .iter()
            .zip(expected.iter().flatten())
            .chain(got.embedding.iter().zip(&want))
        {
            let e = (f64::from(a) - b).abs();
            max = max.max(e);
            assert!(e < 2e-4, "{a} {b} {e}");
            count += 1;
        }
        actual_embeddings.push(
            got.embedding
                .iter()
                .map(|&x| f64::from(x))
                .collect::<Vec<_>>(),
        );
        oracle_embeddings.push(want);
    }
    let similarities = |vectors: &[Vec<f64>]| {
        vectors
            .iter()
            .map(|v| v.iter().zip(&vectors[0]).map(|(a, b)| a * b).sum::<f64>())
            .collect::<Vec<_>>()
    };
    let actual = similarities(&actual_embeddings);
    let expected = similarities(&oracle_embeddings);
    for (a, b) in actual.iter().zip(&expected) {
        assert!((a - b).abs() < 1e-5);
        count += 1;
    }
    let rank = |scores: &[f64]| {
        let mut ids = (0..scores.len()).collect::<Vec<_>>();
        ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        ids
    };
    assert_eq!(rank(&actual), rank(&expected));
    println!(
        "native pretrained BERT numeric cosine retrieval ranking {:?}",
        rank(&actual)
    );
    println!("actual Google pretrained BERT {} encoded model bytes, {} unused task head tensors; {count} independent F64 comparisons max abs {max:e}",model.encoded_weight_bytes(),model.unused_tensors());
}
