#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod support;
use aixr_compact_decoder::{load_llama, native_prompt::*};
use aixr_gguf::{
    writer::{self, TensorSpec},
    Type, Value,
};
use std::collections::BTreeMap;
use support::*;

type W<'a> = BTreeMap<&'a str, (Vec<usize>, Vec<f32>)>;
fn encode(meta: BTreeMap<&str, Value<'_>>, w: &W<'_>) -> Vec<u8> {
    let specs = w
        .iter()
        .map(|(&name, (dimensions, _))| TensorSpec {
            name,
            dimensions: dimensions.clone(),
            dtype: Type::F32,
        })
        .collect();
    let plan = writer::plan(&meta, specs, &Default::default(), 1 << 20).unwrap();
    let mut bytes = vec![];
    plan.write_to(&mut bytes, |t, sink| {
        for a in &w[t.name].1 {
            sink.write_all(&a.to_le_bytes())?;
        }
        Ok(())
    })
    .unwrap();
    bytes
}
fn vals(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 17 + seed * 11) % 37) as f32 - 18.) / 32.)
        .collect()
}
fn put<'a>(w: &mut W<'a>, name: &'a str, shape: &[usize], seed: usize) {
    w.insert(name, (shape.to_vec(), vals(shape.iter().product(), seed)));
}
fn proj_fixture(width: usize) -> (Vec<u8>, W<'static>) {
    let mut w = W::new();
    w.insert("pixel.mean", (vec![3], vec![0.2, 0.4, 0.6]));
    w.insert("pixel.scale", (vec![3], vec![1., 2., 3.]));
    for (name, shape, seed) in [
        ("patch.weight", vec![12, 5], 1),
        ("patch.bias", vec![5], 2),
        ("project.weight", vec![5, width], 3),
        ("project.bias", vec![width], 4),
    ] {
        put(&mut w, name, &shape, seed);
    }
    let meta = BTreeMap::from([
        ("general.architecture", Value::String("aixr-rgb-patch-v1")),
        ("aixr.patch", Value::U32(2)),
        ("aixr.hidden", Value::U32(5)),
        ("aixr.width", Value::U32(width as u32)),
    ]);
    (encode(meta, &w), w)
}
fn dot64(a: &[f64], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * f64::from(*b)).sum()
}
fn product(x: &[f64], t: &Tensor) -> Vec<f64> {
    t.values
        .chunks_exact(x.len())
        .map(|r| dot64(x, r))
        .collect()
}
fn norm(x: &[f64], w: &Tensor) -> Vec<f64> {
    let d = (x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64 + EPS).sqrt();
    x.iter()
        .zip(&w.values)
        .map(|(x, s)| x / d * f64::from(*s))
        .collect()
}
fn rotate64(x: &mut [f64], axes: [usize; 3]) {
    let hd = D / Q;
    for head in x.chunks_exact_mut(hd) {
        for (j, pair) in head.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let theta = axes[j % 3] as f64 * BASE.powf(-2. * j as f64 / hd as f64);
            let (s, c) = theta.sin_cos();
            let (a, b) = (pair[0], pair[1]);
            pair[0] = a * c - b * s;
            pair[1] = a * s + b * c;
        }
    }
}
fn oracle(f: &Fixture, items: &[Positioned], roots: &[usize]) -> Vec<Vec<f64>> {
    let mut rows = items
        .iter()
        .map(|item| match &item.item {
            PromptItem::Token(t) => f.tensors["token_embd.weight"].values[t * D..(t + 1) * D]
                .iter()
                .map(|&x| f64::from(x))
                .collect::<Vec<_>>(),
            PromptItem::Media(m) => m.values.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
        })
        .collect::<Vec<_>>();
    let mut ks: Vec<Vec<Vec<f64>>> = vec![];
    let mut vs = ks.clone();
    // Independent layer-major oracle duplicates source payloads explicitly.
    for (layer, &root) in roots.iter().enumerate() {
        let tensor = |name: &str| &f.tensors[&format!("blk.{layer}.{name}.weight")];
        let normalized = rows
            .iter()
            .map(|r| norm(r, tensor("attn_norm")))
            .collect::<Vec<_>>();
        let query = normalized
            .iter()
            .zip(items)
            .map(|(r, item)| {
                let mut q = product(r, tensor("attn_q"));
                rotate64(&mut q, item.position);
                q
            })
            .collect::<Vec<_>>();
        if root == layer {
            ks.push(
                normalized
                    .iter()
                    .zip(items)
                    .map(|(r, item)| {
                        let mut k = product(r, tensor("attn_k"));
                        rotate64(&mut k, item.position);
                        k
                    })
                    .collect(),
            );
            vs.push(
                normalized
                    .iter()
                    .map(|r| product(r, tensor("attn_v")))
                    .collect(),
            );
        } else {
            ks.push(ks[root].clone());
            vs.push(vs[root].clone());
        }
        let hd = D / Q;
        for pos in 0..rows.len() {
            let mut out = vec![];
            for h in 0..Q {
                let kh = h * f.kv_heads / Q;
                let scores = (0..=pos)
                    .map(|t| {
                        query[pos][h * hd..(h + 1) * hd]
                            .iter()
                            .zip(&ks[layer][t][kh * hd..(kh + 1) * hd])
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            / (hd as f64).sqrt()
                    })
                    .collect::<Vec<_>>();
                let den = scores.iter().map(|s| s.exp()).sum::<f64>();
                for d in 0..hd {
                    out.push(
                        (0..=pos)
                            .map(|t| scores[t].exp() / den * vs[layer][t][kh * hd + d])
                            .sum(),
                    );
                }
            }
            let r = rows[pos]
                .iter()
                .zip(product(&out, tensor("attn_output")))
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>();
            let n = norm(&r, tensor("ffn_norm"));
            let act = product(&n, tensor("ffn_gate"))
                .iter()
                .zip(product(&n, tensor("ffn_up")))
                .map(|(a, b)| a / (1. + (-a).exp()) * b)
                .collect::<Vec<_>>();
            rows[pos] = r
                .iter()
                .zip(product(&act, tensor("ffn_down")))
                .map(|(a, b)| a + b)
                .collect();
        }
    }
    rows.iter()
        .map(|r| {
            product(
                &norm(r, &f.tensors["output_norm.weight"]),
                &f.tensors["output.weight"],
            )
        })
        .collect()
}
fn compare(actual: &[Vec<f32>], expected: &[Vec<f64>]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    let mut max = 0f64;
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.len(), b.len());
        for (&a, &b) in a.iter().zip(b) {
            max = max.max((f64::from(a) - b).abs());
        }
    }
    assert!(max < 2e-5, "max={max}");
    max
}
#[test]
fn native_projector_independent_patch_and_decoder_math() {
    let (bytes, w) = proj_fixture(D);
    let p = Projector::load(&bytes, Limits::default()).unwrap();
    let image = (0..4 * 14)
        .map(|i| ((i * 19 + 3) % 256) as u8)
        .collect::<Vec<_>>();
    let mut max = 0f64;
    let patches = p
        .encode(
            RgbImage {
                width: 4,
                height: 4,
                row_stride: 14,
                bytes: &image,
            },
            || false,
        )
        .unwrap();
    for patch in &patches {
        let mut tile = vec![];
        for y in 0..2 {
            for x in 0..2 {
                for c in 0..3 {
                    tile.push(
                        (f64::from(image[(patch.row * 2 + y) * 14 + (patch.col * 2 + x) * 3 + c])
                            / 255.
                            - f64::from(w["pixel.mean"].1[c]))
                            * f64::from(w["pixel.scale"].1[c]),
                    );
                }
            }
        }
        let h = w["patch.weight"]
            .1
            .as_chunks::<12>()
            .0
            .iter()
            .zip(&w["patch.bias"].1)
            .map(|(r, b)| {
                let v = dot64(&tile, r) + f64::from(*b);
                0.5 * v
                    * (1.
                        + ((2. / std::f64::consts::PI).sqrt() * (v + 0.044715 * v.powi(3))).tanh())
            })
            .collect::<Vec<_>>();
        for (i, &a) in patch.values.iter().enumerate() {
            max = max.max(
                (f64::from(a)
                    - dot64(&h, &w["project.weight"].1[i * 5..(i + 1) * 5])
                    - f64::from(w["project.bias"].1[i]))
                .abs(),
            );
        }
    }
    assert!(max < 1e-6);
    let f = fixture(false, K);
    let file = f.encode();
    let m = load_llama(&file, &Default::default()).unwrap();
    let items = position_spans(
        &[Span::Text(&[1]), Span::Image(&patches), Span::Text(&[3, 4])],
        8,
        8,
    )
    .unwrap();
    assert_eq!(
        items.iter().map(|x| x.position).collect::<Vec<_>>(),
        [
            [0; 3],
            [1, 1, 1],
            [1, 1, 2],
            [1, 2, 1],
            [1, 2, 2],
            [3; 3],
            [4; 3]
        ]
    );
    let mut session = m.session().unwrap();
    let logits = session.append_positioned(&items, || false).unwrap();
    let error = compare(&logits, &oracle(&f, &items, &[0, 1]));
    let mut stepped = m.session().unwrap();
    assert_eq!(
        stepped.append_positioned(&items[..3], || false).unwrap(),
        logits[..3]
    );
    assert!(stepped.append_positioned(&items[3..], || true).is_err());
    assert_eq!(stepped.position(), 3);
    assert_eq!(
        stepped.append_positioned(&items[3..], || false).unwrap(),
        logits[3..]
    );
    assert!(p
        .encode(
            RgbImage {
                width: 4,
                height: 4,
                row_stride: 11,
                bytes: &image
            },
            || false
        )
        .is_err());
    assert!(p
        .encode(
            RgbImage {
                width: 4,
                height: 4,
                row_stride: 14,
                bytes: &image[..53]
            },
            || false
        )
        .is_err());
    assert!(p
        .encode(
            RgbImage {
                width: 4,
                height: 4,
                row_stride: 14,
                bytes: &image
            },
            || true
        )
        .is_err());
    let mut malformed = patches.clone();
    malformed[2].col = 1;
    assert!(position_spans(&[Span::Image(&malformed)], 8, 8).is_err());
    let mut malformed = items[..1].to_vec();
    malformed[0].position = [999; 3];
    assert!(stepped.append_positioned(&malformed, || false).is_err());
    eprintln!("native RGB 32 independent patch values max={max:e}; 63 actual decoder logits max={error:e}");
}
#[test]
fn actual_cross_layer_cache_source_and_independent_expanded_oracle() {
    let mut n = 0;
    let mut max = 0f64;
    for tied in [false, true] {
        for heads in [K, Q] {
            let mut f = fixture(tied, heads);
            // Independent oracle output tensor always explicit.
            if tied {
                f.tensors.insert(
                    "output.weight".into(),
                    f.tensors["token_embd.weight"].clone(),
                );
            }
            let file = f.encode();
            let m = load_llama(&file, &Default::default()).unwrap();
            for source in [[0, 0], [0, 1]] {
                let mut session = SharedKv::new(&m, &source, Limits::default()).unwrap();
                let items = position_spans(&[Span::Text(&TOKENS)], 8, 8).unwrap();
                let expected = oracle(&f, &items, &source);
                let actual = session.append(&TOKENS, || false).unwrap();
                max = max.max(compare(&actual, &expected));
                n += actual.len() * V;
                let r = session.report().unwrap();
                assert_eq!(
                    r.resident_payload_bytes,
                    r.logical_bytes / (if source[1] == 0 { 2 } else { 1 })
                );
                if source[1] == 0 {
                    assert_eq!(r.pages, 1)
                } else {
                    assert_eq!(r.pages, 2)
                }
                let mut child = session.fork().unwrap();
                assert!(child.report().unwrap().shared_prefix_pages > 0);
                child.rewind(2).unwrap();
                assert_eq!(child.append(&TOKENS[2..], || false).unwrap(), actual[2..]);
                assert_eq!(session.position(), 6);
                assert!(child.append(&[1], || true).is_err());
                assert_eq!(child.position(), 6);
                assert!(SharedKv::new(&m, &[1, 0], Limits::default()).is_err());
                let mut tiny = SharedKv::new(
                    &m,
                    &source,
                    Limits {
                        max_cache_bytes: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
                assert!(tiny.append(&[1], || false).is_err());
                assert_eq!(tiny.position(), 0);
            }
        }
    }
    eprintln!("cross-layer reference duplicated keys/values: {n} exact-scope independent f64 logits max={max:e}");
}
fn predictor_fixture(model: &aixr_compact_decoder::Model<'_>, preferred: usize) -> Vec<u8> {
    let width = model.config().width;
    let vocab = model.config().vocab;
    let hidden = 5;
    let mut w = W::new();
    w.insert("nextn.enorm", (vec![width], vec![1.; width]));
    w.insert("nextn.hnorm", (vec![width], vec![1.; width]));
    for (name, shape, seed) in [
        ("nextn.eh_proj", vec![2 * width, width], 1),
        ("nextn.eh_bias", vec![width], 2),
        ("nextn.gate", vec![width, hidden], 3),
        ("nextn.up", vec![width, hidden], 4),
        ("nextn.down", vec![hidden, width], 5),
        ("nextn.output", vec![width, vocab], 6),
    ] {
        put(&mut w, name, &shape, seed);
    }
    let mut bias = vec![0.; vocab];
    bias[preferred] = 100.;
    w.insert("nextn.output_bias", (vec![vocab], bias));
    let identity = Predictor::trunk_identity(model);
    encode(
        BTreeMap::from([
            ("general.architecture", Value::String("aixr-nextn-v1")),
            ("aixr.width", Value::U32(width as u32)),
            ("aixr.hidden", Value::U32(hidden as u32)),
            ("aixr.vocab", Value::U32(vocab as u32)),
            ("aixr.trunk.sha256", Value::String(&identity)),
        ]),
        &w,
    )
}
fn argmax(x: &[f32]) -> usize {
    (0..x.len())
        .max_by(|&a, &b| x[a].total_cmp(&x[b]).then_with(|| b.cmp(&a)))
        .unwrap()
}
#[test]
fn learned_predictor_actual_target_accept_reject_replay() {
    let f = fixture(false, K);
    let file = f.encode();
    let model = load_llama(&file, &Default::default()).unwrap();
    let mut reference = model.session().unwrap();
    let initial = reference.append(&[1, 3]).unwrap().pop().unwrap();
    let correct = argmax(&initial);
    for preferred in [correct, (correct + 1) % V] {
        let bytes = predictor_fixture(&model, preferred);
        let predictor = Predictor::load(&bytes, &model, Limits::default()).unwrap();
        let mut session = NextNSession::new(&model, &predictor, &[1, 3]).unwrap();
        assert_eq!(session.logits(), initial);
        let mut reference = model.session().unwrap();
        let mut logits = reference.append(&[1, 3]).unwrap().pop().unwrap();
        let mut count = 0;
        for _ in 0..2 {
            let block = session.verify(2, || false).unwrap();
            assert_eq!(block.proposed, vec![preferred; 2]);
            assert!(!block.committed.is_empty());
            for (&t, row) in block.committed.iter().zip(&block.target_logits) {
                assert_eq!(t, argmax(&logits));
                assert_eq!(row, &logits);
                logits = reference.decode(t).unwrap();
                count += 1;
            }
            assert_eq!(session.logits(), logits);
            assert_eq!(session.position(), reference.position());
        }
        let pos = session.position();
        assert!(session.verify(1, || true).is_err());
        assert_eq!(session.position(), pos);
        eprintln!("MTP verified target exact {count} tokens; draft preferred={preferred} initial target={correct}");
    }
    let bytes = predictor_fixture(&model, correct);
    let other = fixture(false, Q).encode();
    let other = load_llama(&other, &Default::default()).unwrap();
    assert!(Predictor::load(&bytes, &other, Limits::default()).is_err());
}

#[test]
fn ragged_prompt_session_complete_span_rewind_and_next_axis() {
    let (bytes, _) = proj_fixture(D);
    let p = Projector::load(&bytes, Limits::default()).unwrap();
    let image = vec![83u8; 48];
    let patches = p
        .encode(
            RgbImage {
                width: 4,
                height: 4,
                row_stride: 12,
                bytes: &image,
            },
            || false,
        )
        .unwrap();
    let f = fixture(false, K);
    let file = f.encode();
    let m = load_llama(&file, &Default::default()).unwrap();
    let spans = [Span::Text(&[1]), Span::Image(&patches), Span::Text(&[3, 4])];
    let items = position_spans(&spans, 8, 8).unwrap();
    let expected = m
        .session()
        .unwrap()
        .append_positioned(&items, || false)
        .unwrap();
    let mut session = PromptSession::new(&m).unwrap();
    assert_eq!(session.append(&spans, || false).unwrap(), expected);
    assert_eq!((session.position(), session.next_axis()), (7, 5));
    let mut fork = session.fork().unwrap();
    assert!(fork.rewind(2).is_err());
    assert_eq!(fork.position(), 7);
    fork.rewind(5).unwrap();
    assert_eq!(fork.next_axis(), 3);
    assert_eq!(
        fork.append(&[Span::Text(&[3, 4])], || false).unwrap(),
        expected[5..]
    );
    let mut segmented = PromptSession::new(&m).unwrap();
    assert_eq!(
        segmented.append(&spans[..2], || false).unwrap(),
        expected[..5]
    );
    assert!(segmented.append(&spans[2..], || true).is_err());
    assert_eq!((segmented.position(), segmented.next_axis()), (5, 3));
    assert_eq!(
        segmented.append(&spans[2..], || false).unwrap(),
        expected[5..]
    );
    let mut expected_items = items.clone();
    expected_items.push(Positioned {
        item: PromptItem::Token(5),
        position: [5; 3],
    });
    let next = segmented.append(&[Span::Text(&[5])], || false).unwrap();
    let full = m
        .session()
        .unwrap()
        .append_positioned(&expected_items, || false)
        .unwrap();
    assert_eq!(next, full[7..]);
}
fn kv_plan(model: &aixr_compact_decoder::Model<'_>, profile: &str, sources: &[u32]) -> Vec<u8> {
    let identity = Predictor::trunk_identity(model);
    encode(
        BTreeMap::from([
            ("general.architecture", Value::String("aixr-shared-kv-v1")),
            ("aixr.kv.profile", Value::String(profile)),
            ("aixr.trunk.sha256", Value::String(&identity)),
            (
                "aixr.kv.sources",
                Value::Array {
                    kind: 4,
                    items: sources.iter().copied().map(Value::U32).collect(),
                },
            ),
        ]),
        &W::new(),
    )
}
#[test]
fn architecture_bound_kv_descriptor_and_unused_projection_rejection() {
    let mut f = fixture(false, K);
    let file = f.encode();
    let model = load_llama(&file, &Default::default()).unwrap();
    let plan = kv_plan(&model, "uniform-causal", &[0, 0]);
    let mut session = SharedKv::load_plan(&model, &plan, Limits::default()).unwrap();
    let logits = session.append(&TOKENS, || false).unwrap();
    let stats = session.report().unwrap();
    assert_eq!(stats.physical_backing_bytes, 8 * T * K * (D / Q));
    assert!(SharedKv::load_plan(
        &model,
        &kv_plan(&model, "sliding-window", &[0, 0]),
        Limits::default()
    )
    .is_err());
    assert!(SharedKv::load_plan(
        &model,
        &kv_plan(&model, "uniform-causal", &[1, 0]),
        Limits::default()
    )
    .is_err());
    // Change only unused consumer KV matrices. Shared-source output must
    // remain bit exact, but a conventional distinct source must change.
    for t in ["blk.1.attn_k.weight", "blk.1.attn_v.weight"] {
        f.tensors.get_mut(t).unwrap().values.fill(3.);
    }
    let second = f.encode();
    let other = load_llama(&second, &Default::default()).unwrap();
    assert!(SharedKv::load_plan(&other, &plan, Limits::default()).is_err());
    let mut other_s = SharedKv::load_plan(
        &other,
        &kv_plan(&other, "uniform-causal", &[0, 0]),
        Limits::default(),
    )
    .unwrap();
    assert_eq!(other_s.append(&TOKENS, || false).unwrap(), logits);
    assert_ne!(
        model.session().unwrap().append(&TOKENS).unwrap(),
        other.session().unwrap().append(&TOKENS).unwrap()
    );
}
#[test]
fn fitted_predictor_independent_block_math_gradient_and_export() {
    let f = fixture(false, K);
    let file = f.encode();
    let model = load_llama(&file, &Default::default()).unwrap();
    let bytes = predictor_fixture(&model, 0);
    let mut p = Predictor::load(&bytes, &model, Limits::default()).unwrap();
    let x = vals(D, 10);
    let h = vals(D, 11);
    let (actual_state, actual_logits) = p.predict(&x, &h).unwrap();
    let g = aixr_gguf::parse(&bytes, &Default::default()).unwrap();
    let load = |n: &str| g.tensor(n).unwrap().decode().unwrap();
    let rms = |x: &[f32], scale: Vec<f32>| {
        let d = (x.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / D as f64 + 1e-5).sqrt();
        x.iter()
            .zip(scale)
            .map(|(x, s)| f64::from(*x) * f64::from(s) / d)
            .collect::<Vec<_>>()
    };
    let aff = |n: &str, b: &[f32], x: &[f64]| {
        load(n)
            .chunks_exact(x.len())
            .zip(b)
            .map(|(w, b)| dot64(x, w) + f64::from(*b))
            .collect::<Vec<_>>()
    };
    let mut joined = rms(&x, load("nextn.enorm"));
    joined.extend(rms(&h, load("nextn.hnorm")));
    let y = aff("nextn.eh_proj", &load("nextn.eh_bias"), &joined);
    let gate = aff("nextn.gate", &[0.; 5], &y);
    let up = aff("nextn.up", &[0.; 5], &y);
    let act = gate
        .iter()
        .zip(up)
        .map(|(g, u)| g / (1. + (-g).exp()) * u)
        .collect::<Vec<_>>();
    let expected_state = y
        .iter()
        .zip(aff("nextn.down", &[0.; D], &act))
        .map(|(a, b)| a + b)
        .collect::<Vec<_>>();
    let expected_logits = aff("nextn.output", &load("nextn.output_bias"), &expected_state);
    let state_error = compare(&[actual_state], &[expected_state]);
    let logit_error = compare(&[actual_logits], &[expected_logits]);
    let before = p.export().unwrap();
    let old = p.fingerprint();
    let cfg = FitConfig {
        epochs: 8,
        learning_rate: 0.1,
        max_examples: 32,
        max_terms: 100_000_000,
    };
    assert!(p
        .fit_classifier(&model, &[&[1, 3, 4], &[1, 4, 5]], cfg, || true)
        .is_err());
    assert_eq!(p.export().unwrap(), before);
    assert_eq!(p.fingerprint(), old);
    // Deliberately wrong/big draft bias may need longer for this toy fixture;
    // actual teacher training must at least improve the actual CE.
    let report = p
        .fit_classifier(&model, &[&[1, 3, 4], &[1, 4, 5]], cfg, || false)
        .unwrap();
    assert!(report.final_loss < report.initial_loss);
    let trained = p.export().unwrap();
    assert_ne!(trained, before);
    let restored = Predictor::load(&trained, &model, Limits::default()).unwrap();
    assert_eq!(
        restored.predict(&x, &h).unwrap(),
        p.predict(&x, &h).unwrap()
    );
    eprintln!("independent predictor block {state_error:e}/{logit_error:e}; CE train {report:?}");
}

#[test]
fn typed_standard_provenance_metadata_never_relaxes_architecture_keys() {
    let mut f = fixture(false, K);
    f.set("general.base_model.count", Meta::U(1));
    f.set("general.base_model.0.name", Meta::s("example base"));
    f.set("general.dataset.count", Meta::U(1));
    f.set(
        "general.dataset.0.repo_url",
        Meta::s("https://example.invalid/dataset"),
    );
    f.set(
        "general.tags",
        Meta::Strings(vec!["image-text-to-text".into()]),
    );
    f.set("general.languages", Meta::Strings(vec!["en".into()]));
    assert!(load_llama(&f.encode(), &Default::default()).is_ok());
    let mut bad = f.clone();
    bad.set("general.base_model.1.name", Meta::s("out of range"));
    assert!(load_llama(&bad.encode(), &Default::default()).is_err());
    let mut bad = f.clone();
    bad.set("general.dataset.0.repo_url", Meta::U(4));
    assert!(load_llama(&bad.encode(), &Default::default()).is_err());
    let mut bad = f.clone();
    bad.set("general.unsafe_extension", Meta::s("unknown"));
    assert!(load_llama(&bad.encode(), &Default::default()).is_err());
}

#[test]
fn sampled_learned_proposal_probability_identity_and_target_state() {
    let f = fixture(false, K);
    let file = f.encode();
    let model = load_llama(&file, &Default::default()).unwrap();
    let mut bytes = predictor_fixture(&model, 0);
    // Train away the extreme proposal bias with native teacher feedback.
    let mut p = Predictor::load(&bytes, &model, Limits::default()).unwrap();
    p.fit_classifier(
        &model,
        &[&[1, 3, 4], &[1, 4, 5]],
        FitConfig {
            epochs: 100,
            learning_rate: 0.1,
            max_examples: 16,
            max_terms: 100_000_000,
        },
        || false,
    )
    .unwrap();
    bytes = p.export().unwrap();
    let p = Predictor::load(&bytes, &model, Limits::default()).unwrap();
    let mut counts = [0usize; V];
    let mut expected = vec![];
    let mut accepted = 0;
    for seed in 0..1024 {
        let mut s = NextNSession::new(&model, &p, &[1, 3]).unwrap();
        let mut rng = SpecRng::seeded(seed);
        let old = rng;
        assert!(s.verify_sampled(2, &mut rng, || true).is_err());
        assert_eq!(rng, old);
        assert_eq!(s.position(), 2);
        let block = s.verify_sampled(2, &mut rng, || false).unwrap();
        counts[block.committed[0]] += 1;
        accepted += block.accepted;
        let mut native = model.session().unwrap();
        let mut logits = native.append(&[1, 3]).unwrap().pop().unwrap();
        for (i, &t) in block.committed.iter().enumerate() {
            assert_eq!(logits, block.target_logits[i]);
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mass = logits
                .iter()
                .map(|x| (f64::from(*x) - f64::from(max)).exp())
                .collect::<Vec<_>>();
            let sum = mass.iter().sum::<f64>();
            let prob = mass.iter().map(|x| x / sum).collect::<Vec<_>>();
            if seed == 0 && i == 0 {
                expected = prob.clone();
            }
            let mut total = 0f64;
            for (j, &target) in prob.iter().enumerate() {
                let q = block.draft_probabilities[i][j];
                // Independent marginal identity for acceptance + residual.
                let accepted_mass = if q == 0. {
                    0.
                } else {
                    q * (target / q).min(1.)
                };
                let residual = (target - q).max(0.);
                assert!((accepted_mass + residual - target).abs() < 1e-15);
                assert!((block.target_probabilities[i][j] - target).abs() < 1e-15);
                total += block.target_probabilities[i][j];
            }
            assert!((total - 1.).abs() < 1e-14);
            logits = native.decode(t).unwrap();
        }
        assert_eq!(s.logits(), logits);
    }
    let max = counts
        .iter()
        .zip(expected)
        .map(|(&n, p)| (n as f64 / 1024. - p).abs())
        .fold(0., f64::max);
    assert!(max < 0.07, "first marginal error {max}");
    eprintln!("actual learned speculative sampling 1024 deterministic seeds, accepted={accepted}, first-token marginal max={max:e}");
}

#[test]
fn cross_layer_and_draft_snapshots_retain_unique_payload_and_replay() {
    let f = fixture(false, K);
    let file = f.encode();
    let model = load_llama(&file, &Default::default()).unwrap();
    let mut shared = SharedKv::new(&model, &[0, 0], Limits::default()).unwrap();
    shared.append(&TOKENS[..3], || false).unwrap();
    let report = shared.report().unwrap();
    let bytes = shared.snapshot(1 << 20).unwrap();
    assert_eq!(bytes.len(), 56 + 2 * 8 + report.resident_payload_bytes + 32);
    let mut restored =
        SharedKv::restore(&model, &[0, 0], Limits::default(), &bytes, 1 << 20).unwrap();
    assert_eq!(
        shared.append(&TOKENS[3..], || false).unwrap(),
        restored.append(&TOKENS[3..], || false).unwrap()
    );
    assert!(SharedKv::restore(&model, &[0, 1], Limits::default(), &bytes, 1 << 20).is_err());
    let mut bad = bytes.clone();
    bad[80] ^= 1;
    assert!(SharedKv::restore(&model, &[0, 0], Limits::default(), &bad, 1 << 20).is_err());
    let bytes = predictor_fixture(&model, 1);
    let p = Predictor::load(&bytes, &model, Limits::default()).unwrap();
    let mut session = NextNSession::new(&model, &p, &[1, 3]).unwrap();
    let checkpoint = session.snapshot(1 << 20).unwrap();
    let mut restored = NextNSession::restore(&model, &p, &checkpoint, 1 << 20).unwrap();
    let mut fork = session.fork().unwrap();
    let mut rng = SpecRng::seeded(42);
    let mut other_rng = rng;
    let expected = session.verify_sampled(2, &mut rng, || false).unwrap();
    let actual = restored
        .verify_sampled(2, &mut other_rng, || false)
        .unwrap();
    assert_eq!(expected.committed, actual.committed);
    assert_eq!(expected.target_logits, actual.target_logits);
    assert_eq!(rng, other_rng);
    assert_eq!(session.logits(), restored.logits());
    let mut rng = SpecRng::seeded(42);
    assert_eq!(
        fork.verify_sampled(2, &mut rng, || false)
            .unwrap()
            .committed,
        expected.committed
    );
    let wrong = Predictor::load(&predictor_fixture(&model, 2), &model, Limits::default()).unwrap();
    assert!(NextNSession::restore(&model, &wrong, &checkpoint, 1 << 20).is_err());
    let mut damaged = checkpoint.clone();
    damaged[100] ^= 1;
    assert!(NextNSession::restore(&model, &p, &damaged, 1 << 20).is_err());
}
#[test]
fn actual_pixel_unshuffle_padding_and_geometry() {
    use aixr_compact_decoder::native_prompt::siglip::merge_patches;
    for rows in 1..=5 {
        for cols in 1..=7 {
            for width in [1, 3, 8] {
                for block in [2, 3, 4] {
                    let input = (0..rows * cols * width)
                        .map(|x| x as f32 + 1.)
                        .collect::<Vec<_>>();
                    let result = merge_patches(&input, rows, cols, width, block).unwrap();
                    let mut expected = vec![];
                    for r in 0..rows.div_ceil(block) {
                        for c in 0..cols.div_ceil(block) {
                            for dy in 0..block {
                                for dx in 0..block {
                                    let y = r * block + dy;
                                    let x = c * block + dx;
                                    if y < rows && x < cols {
                                        expected.extend_from_slice(
                                            &input[(y * cols + x) * width
                                                ..(y * cols + x + 1) * width],
                                        )
                                    } else {
                                        expected.extend(vec![0.; width]);
                                    }
                                }
                            }
                        }
                    }
                    assert_eq!(result, expected);
                }
            }
        }
    }
    assert!(merge_patches(&[1.], 1, 1, 1, 0).is_err());
    assert!(merge_patches(&[f32::NAN], 1, 1, 1, 2).is_err());
}

#[path = "support/vision_fixture.rs"]
mod vision_fixture;

#[test]
fn native_image_tile_marker_splice_and_decoder_oracle() {
    use aixr_compact_decoder::native_prompt::{
        image_tiles as it, marker_splice as ms, siglip::VisionModel,
    };
    let w = vision_fixture::vision_weights(D);
    let vm = VisionModel::load(&w, Default::default()).unwrap();
    let lim = it::ImageLimits::default();
    let ml = ms::MarkerLimits::default();
    let mut count = 0;
    let mut max = 0f64;
    for seed in 0..8 {
        let make = |salt: usize| {
            let mut b = b"P6\n4 4\n255\n".to_vec();
            b.extend((0..48).map(|i| ((i * 31 + salt * 19) % 256) as u8));
            it::decode_ppm(&b, lim).unwrap()
        };
        let encode = |img: it::Image| {
            let tiled = it::tile(&img, 4, 4, lim).unwrap();
            let projected = it::encode(&vm, &tiled, lim, || false).unwrap();
            ms::collect_tile_embeddings(projected, D, ml).unwrap()
        };
        let a = encode(make(seed));
        let b = encode(make(seed + 13));
        assert_eq!(a.len(), 2);
        assert_eq!(b.len(), 2);
        let marker = 8;
        let tokens = [1, marker, marker, 3, marker, marker, 4];
        let expected = [
            PromptItem::Token(1),
            PromptItem::Media(a[0].clone()),
            PromptItem::Media(a[1].clone()),
            PromptItem::Token(3),
            PromptItem::Media(b[0].clone()),
            PromptItem::Media(b[1].clone()),
            PromptItem::Token(4),
            PromptItem::Token(7),
        ]
        .into_iter()
        .enumerate()
        .map(|(i, item)| Positioned {
            item,
            position: [i; 3],
        })
        .collect::<Vec<_>>();
        let f = fixture(false, if seed % 2 == 0 { K } else { Q });
        let bytes = f.encode();
        let model = load_llama(&bytes, &Default::default()).unwrap();
        let mut session = model.session().unwrap();
        let (logits, report) = session
            .append_marked(&tokens, marker, &[&a, &b], ml, || false)
            .unwrap();
        assert_eq!(
            report,
            ms::MarkerReport {
                image_runs: 2,
                text_tokens: 3,
                replaced_tokens: 4,
                embedding_scalars: 4 * D
            }
        );
        assert_eq!(session.position(), 7);
        let mut all = logits.clone();
        all.push(session.decode(7).unwrap());
        let error = compare(&all, &oracle(&f, &expected, &[0, 1]));
        max = max.max(error);
        count += all.len() * V;
        // Split execution and immutable fork produce exact same resident logits.
        let mut staged = model.session().unwrap();
        let first = staged
            .append_marked(&tokens[..3], marker, &[&a], ml, || false)
            .unwrap()
            .0;
        assert_eq!(first, logits[..3]);
        let mut fork = staged.fork().unwrap();
        let before = staged.cache_bytes().unwrap();
        assert!(staged
            .append_marked(&tokens[3..], marker, &[&b], ml, || true)
            .is_err());
        assert!(staged
            .append_marked(&tokens[3..], marker, &[&a, &b], ml, || false)
            .is_err());
        assert_eq!(staged.position(), 3);
        assert_eq!(staged.cache_bytes().unwrap(), before);
        assert_eq!(
            staged
                .append_marked(&tokens[3..], marker, &[&b], ml, || false)
                .unwrap()
                .0,
            logits[3..]
        );
        assert_eq!(
            fork.append_marked(&tokens[3..], marker, &[&b], ml, || false)
                .unwrap()
                .0,
            logits[3..]
        );
        assert_eq!(staged.decode(7).unwrap(), all[7]);
        assert_eq!(fork.decode(7).unwrap(), all[7]);
        // Unmarked token lookup (including marker's own vocab row) is a different computation.
        let mut plain = model.session().unwrap();
        assert_ne!(plain.append(&tokens).unwrap(), logits);
        let mut malformed = b.clone();
        malformed[0].values[0] = f32::NAN;
        for (t, groups) in [
            (&tokens[..], vec![&a[..], &malformed[..]]),
            (&tokens[..], vec![&a[..1], &b[..]]),
            (&[1, 9][..], vec![]),
        ] {
            let mut guard = model.session().unwrap();
            assert!(guard
                .append_marked(t, marker, &groups, ml, || false)
                .is_err());
            assert_eq!(guard.position(), 0);
        }
        assert!(ms::splice_markers(
            &tokens,
            marker,
            &[&a, &b],
            ms::MarkerGeometry {
                vocab: V,
                width: D,
                start: 0,
                max_position: T
            },
            ms::MarkerLimits {
                max_embedding_scalars: 1,
                ..ml
            }
        )
        .is_err());
    }
    eprintln!("native full synthetic image tile -> marker -> decoder: {count} independent F64 logits, max={max:e}");
}

#[test]
#[ignore = "requires pinned actual SmolVLM-256M text and mmproj GGUF"]
fn actual_smolvlm_crop_marker_text_decoder() {
    use aixr_compact_decoder::native_prompt::{
        image_tiles as it, marker_splice as ms, siglip::VisionModel,
    };
    use aixr_compact_decoder::Limits as DecoderLimits;
    let text = std::fs::read(std::env::var_os("AIXR_SMOL_TEXT").unwrap()).unwrap();
    let vis = std::fs::read(std::env::var_os("AIXR_SMOL_VISION").unwrap()).unwrap();
    let parsed = aixr_gguf::parse(&text, &Default::default()).unwrap();
    let marker = match &parsed.metadata["tokenizer.ggml.tokens"] {
        Value::Array { items, .. } => {
            let ids = items
                .iter()
                .enumerate()
                .filter_map(|(i, v)| matches!(v,Value::String(s) if *s=="<image>").then_some(i))
                .collect::<Vec<_>>();
            assert_eq!(ids.len(), 1);
            ids[0]
        }
        _ => panic!("token metadata"),
    };
    drop(parsed);
    let model = load_llama(
        &text,
        &DecoderLimits {
            loader: aixr_model_loader::Limits {
                max_sequence: 32768,
                max_weight_elements: 600_000_000,
                max_cache_elements: 600_000_000,
                ..Default::default()
            },
            max_dot_terms: 4_000_000_000,
        },
    )
    .unwrap();
    let vision = VisionModel::load(
        &vis,
        Limits {
            max_weights: 120_000_000,
            max_work: 2_000_000_000,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(vision.geometry().output_width, model.config().width);
    let mut bytes = b"P6\n64 64\n255\n".to_vec();
    bytes.extend((0..64 * 64 * 3).map(|i| ((i * 13 + i / 64) % 256) as u8));
    let image = it::decode_ppm(&bytes, it::ImageLimits::default()).unwrap();
    let v = vision.encode_crop(image.view(), [0, 0], || false).unwrap();
    assert_eq!(v.embeddings.len(), 1);
    let tokens = [1, marker, 3];
    let ml = ms::MarkerLimits::default();
    let mut a = model.session().unwrap();
    let (logits, report) = a
        .append_marked(&tokens, marker, &[&v.embeddings], ml, || false)
        .unwrap();
    assert_eq!(report.replaced_tokens, 1);
    let mut b = model.session().unwrap();
    let explicit = [
        Positioned {
            item: PromptItem::Token(1),
            position: [0; 3],
        },
        Positioned {
            item: PromptItem::Media(v.embeddings[0].clone()),
            position: [1; 3],
        },
        Positioned {
            item: PromptItem::Token(3),
            position: [2; 3],
        },
    ];
    assert_eq!(b.append_positioned(&explicit, || false).unwrap(), logits);
    let next = logits
        .last()
        .unwrap()
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap()
        .0;
    let step = a.decode(next).unwrap();
    assert_eq!(step, b.decode(next).unwrap());
    assert!(step.iter().all(|v| v.is_finite()));
    let n = logits.iter().map(Vec::len).sum::<usize>() + step.len();
    eprintln!("actual pretrained vision crop and text decoder with token metadata marker={marker}, width={}, next_token={next}, {n} bit-exact marker vs explicit embedding continuation logits",model.config().width);
}

#[test]
fn fixed_vision_arithmetic_native_checkpoint_path() {
    use aixr_compact_decoder::native_prompt::{
        image_tiles as it,
        siglip::{VisionAttention, VisionModel, VisionNormalization},
    };
    let bytes = vision_fixture::vision_weights_with_geometry(32, 64, 2, 96);
    let mut input = b"P6\n4 4\n255\n".to_vec();
    input.extend((0..48).map(|i| ((i * 29 + 11) % 256) as u8));
    let image = it::decode_ppm(&input, it::ImageLimits::default()).unwrap();
    let native = VisionModel::load(&bytes, Default::default()).unwrap();
    let candidate = VisionModel::load(&bytes, Default::default())
        .unwrap()
        .with_normalization(VisionNormalization::RoundedF32Group8)
        .with_attention(VisionAttention::FixedFma32);
    let a = native.encode_crop(image.view(), [0, 0], || false).unwrap();
    let b = candidate
        .encode_crop(image.view(), [0, 0], || false)
        .unwrap();
    assert_eq!(a.features.len(), 4 * 64);
    assert_eq!(b.embeddings.len(), 1);
    assert_eq!(a.stats.linear_calls, b.stats.linear_calls);
    assert_eq!(a.stats.attention_scores, b.stats.attention_scores);
    for (&a, &b) in a.features.iter().zip(&b.features) {
        assert!((a - b).abs() < 3e-5, "{a} != {b}");
    }
    for (&a, &b) in a.embeddings[0].values.iter().zip(&b.embeddings[0].values) {
        assert!((a - b).abs() < 3e-5, "{a} != {b}");
    }
    let small = vision_fixture::vision_weights(32);
    let unsupported = VisionModel::load(&small, Default::default())
        .unwrap()
        .with_attention(VisionAttention::FixedFma32);
    assert!(unsupported
        .encode_crop(image.view(), [0, 0], || false)
        .is_err());
}
