use aixr_compact_decoder::*;
use aixr_decoder::Config;
use aixr_model_loader::expected_shapes;
fn config() -> Config {
    Config {
        vocab: 5,
        width: 64,
        layers: 2,
        query_heads: 2,
        kv_heads: 1,
        hidden: 32,
        max_sequence: 8,
        rope_base: 10000.,
        epsilon: 1e-5,
        max_elements: 100_000,
    }
}
struct FixtureTensor {
    name: String,
    dims: Vec<usize>,
    dtype: u32,
    payload: Vec<u8>,
}
fn put32(v: &mut Vec<u8>, n: u32) {
    v.extend(n.to_le_bytes());
}
fn put64(v: &mut Vec<u8>, n: u64) {
    v.extend(n.to_le_bytes());
}
fn string(v: &mut Vec<u8>, s: &str) {
    put64(v, s.len() as u64);
    v.extend(s.as_bytes());
}
fn pad(v: &mut Vec<u8>) {
    v.resize(v.len().div_ceil(32) * 32, 0);
}
fn tensors(c: &Config, seed: u64) -> Vec<FixtureTensor> {
    let mut rng = seed;
    let mut next = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (rng >> 32) as u32
    };
    expected_shapes(c)
        .unwrap()
        .into_iter()
        .map(|(name, dims)| {
            let count: usize = dims.iter().product();
            let dtype = if dims.len() == 1 {
                if name.contains("output_norm") {
                    30
                } else {
                    1
                }
            } else if name.contains("token_embd")
                || name.contains("attn_q")
                || name.contains("ffn_down")
            {
                2
            } else if name == "output.weight" || name.contains("attn_k") || name.contains("ffn_up")
            {
                8
            } else if name.contains("attn_v") {
                1
            } else if name.contains("attn_output") {
                30
            } else {
                0
            };
            let mut payload = Vec::new();
            match dtype {
                2 => {
                    for _ in 0..count / 32 {
                        payload.extend(0x2400u16.to_le_bytes());
                        for _ in 0..16 {
                            payload.push(next() as u8);
                        }
                    }
                }
                8 => {
                    for _ in 0..count / 32 {
                        payload.extend(0x2400u16.to_le_bytes());
                        for _ in 0..32 {
                            payload.push(((next() % 15) as i8 - 7) as u8);
                        }
                    }
                }
                1 => {
                    for _ in 0..count {
                        let bits = if dims.len() == 1 {
                            0x3c00u16
                        } else {
                            [0x2c00, 0xac00, 0x2800, 0xa800][(next() % 4) as usize]
                        };
                        payload.extend(bits.to_le_bytes());
                    }
                }
                30 => {
                    for _ in 0..count {
                        let bits = if dims.len() == 1 {
                            0x3f80u16
                        } else {
                            [0x3d80, 0xbd80, 0x3d00, 0xbd00][(next() % 4) as usize]
                        };
                        payload.extend(bits.to_le_bytes());
                    }
                }
                0 => {
                    for _ in 0..count {
                        payload.extend(((next() % 15) as f32 / 128. - 7. / 128.).to_le_bytes());
                    }
                }
                _ => unreachable!(),
            }
            FixtureTensor {
                name,
                dims,
                dtype,
                payload,
            }
        })
        .collect()
}
fn serialize(c: &Config, ts: &[FixtureTensor], architecture: &str, rope: &str) -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    put32(&mut v, 3);
    put64(&mut v, ts.len() as u64);
    put64(&mut v, 13);
    for (key, s) in [
        ("general.architecture", architecture),
        ("aixr.rope_layout", rope),
    ] {
        string(&mut v, key);
        put32(&mut v, 8);
        string(&mut v, s);
    }
    for (key, n) in [
        ("general.alignment", 32),
        ("aixr.dialect_version", 1),
        ("aixr.vocab_size", c.vocab),
        ("aixr.embedding_length", c.width),
        ("aixr.block_count", c.layers),
        ("aixr.attention.head_count", c.query_heads),
        ("aixr.attention.head_count_kv", c.kv_heads),
        ("aixr.feed_forward_length", c.hidden),
        ("aixr.context_length", c.max_sequence),
    ] {
        string(&mut v, key);
        put32(&mut v, 4);
        put32(&mut v, n as u32);
    }
    for (key, x) in [
        ("aixr.rope.freq_base", c.rope_base),
        ("aixr.rms_epsilon", c.epsilon),
    ] {
        string(&mut v, key);
        put32(&mut v, 12);
        v.extend(x.to_le_bytes());
    }
    let mut offset = 0;
    for t in ts {
        string(&mut v, &t.name);
        put32(&mut v, t.dims.len() as u32);
        for &d in &t.dims {
            put64(&mut v, d as u64);
        }
        put32(&mut v, t.dtype);
        put64(&mut v, offset as u64);
        offset += t.payload.len().div_ceil(32) * 32;
    }
    pad(&mut v);
    for t in ts {
        v.extend(&t.payload);
        pad(&mut v);
    }
    v
}
fn fixture(c: &Config, seed: u64) -> Vec<u8> {
    serialize(
        c,
        &tensors(c, seed),
        "aixr-decoder",
        "adjacent-pairs-unscaled",
    )
}

#[test]
fn mixed_packed_full_model_matches_dense_loader() {
    for seed in 1..=12 {
        let c = config();
        let raw = fixture(&c, seed);
        let compact = load(&raw, &Limits::default()).unwrap();
        let dense = aixr_model_loader::load(&raw, &aixr_model_loader::Limits::default()).unwrap();
        let tokens = [0, 3, 1, 4, 2, 1];
        let mut session = compact.session().unwrap();
        let actual = session.append(&tokens).unwrap();
        let expected = dense.model.prefill(&tokens).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(
            session.cache_bytes().unwrap(),
            6 * c.layers * c.kv_width().unwrap() * 2 * 4
        );
        let r = compact.weight_report();
        assert!(
            r.q4_matrices > 0
                && r.q8_matrices > 0
                && r.f16_matrices > 0
                && r.bf16_matrices > 0
                && r.f32_matrices > 0
        );
        assert_eq!(r.dense_equivalent_bytes, dense.report.dense_weight_bytes);
        assert_eq!(r.encoded_weight_bytes, dense.report.encoded_weight_bytes);
        assert!(r.borrowed_matrix_bytes + r.owned_norm_bytes < r.dense_equivalent_bytes);
        assert_eq!(r.owned_norm_bytes, (2 * c.layers + 1) * c.width * 4);
        assert_eq!(r.max_cache_bytes, dense.report.max_cache_bytes);
        session.rewind(2).unwrap();
        let suffix = session.append(&[4, 0]).unwrap();
        assert_eq!(suffix, dense.model.prefill(&[0, 3, 4, 0]).unwrap()[2..]);
        session.reset();
        assert_eq!(session.decode(0).unwrap(), expected[0]);
        assert_ne!(expected[2], dense.model.prefill(&[2, 3, 1]).unwrap()[2]);
    }
}

#[test]
fn analytic_zero_projections_with_quantized_embeddings_and_logits() {
    let c = config();
    let mut ts = tensors(&c, 3);
    for t in &mut ts {
        if t.name == "token_embd.weight" {
            for b in t.payload.as_chunks_mut::<18>().0 {
                b[..2].copy_from_slice(&0x3800u16.to_le_bytes());
                b[2..].fill(0x99);
            }
        } else if t.name == "output.weight" {
            for b in t.payload.as_chunks_mut::<34>().0 {
                b[..2].copy_from_slice(&0x3800u16.to_le_bytes());
                b[2..].fill(2);
            }
        } else if t.dims.len() == 2 {
            t.payload.fill(0);
        }
    }
    let raw = serialize(&c, &ts, "aixr-decoder", "adjacent-pairs-unscaled");
    let compact = load(&raw, &Limits::default()).unwrap();
    let actual = compact.session().unwrap().decode(0).unwrap();
    let expected = (c.width as f64 * 0.5) / (0.25 + c.epsilon).sqrt();
    for x in actual {
        assert!((f64::from(x) - expected).abs() < 1e-4);
    }
}
#[test]
fn invalid_formats_missing_budget_and_truncation() {
    let c = config();
    let ts = tensors(&c, 1);
    assert!(matches!(
        load(
            &serialize(&c, &ts, "llama", "adjacent-pairs-unscaled"),
            &Limits::default()
        ),
        Err(Error::Metadata("general.architecture"))
    ));
    assert!(matches!(
        load(
            &serialize(&c, &ts, "aixr-decoder", "split-half"),
            &Limits::default()
        ),
        Err(Error::Metadata("aixr.rope_layout"))
    ));
    assert!(matches!(
        load(
            &serialize(
                &c,
                &ts[..ts.len() - 1],
                "aixr-decoder",
                "adjacent-pairs-unscaled"
            ),
            &Limits::default()
        ),
        Err(Error::Tensor(_))
    ));
    let raw = fixture(&c, 1);
    assert!(load(&raw[..raw.len() - 1], &Limits::default()).is_err());
    for loader in [
        aixr_model_loader::Limits {
            max_file_bytes: raw.len() - 1,
            ..Default::default()
        },
        aixr_model_loader::Limits {
            max_weight_elements: 1,
            ..Default::default()
        },
        aixr_model_loader::Limits {
            max_cache_elements: 1,
            ..Default::default()
        },
        aixr_model_loader::Limits {
            max_layers: 1,
            ..Default::default()
        },
    ] {
        assert!(load(
            &raw,
            &Limits {
                loader,
                ..Limits::default()
            }
        )
        .is_err());
    }
    let model = load(
        &raw,
        &Limits {
            max_dot_terms: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s = model.session().unwrap();
    assert!(matches!(s.decode(0), Err(Error::Limit("dot terms"))));
    assert_eq!(s.position(), 0);
    assert_eq!(s.cache_bytes().unwrap(), 0);
}

#[test]
fn failures_rollback_partial_append_and_preserve_prefix() {
    let c = config();
    let mut ts = tensors(&c, 42);
    let embedding = ts
        .iter_mut()
        .find(|t| t.name == "token_embd.weight")
        .unwrap();
    embedding.dtype = 0;
    embedding.payload = vec![0; 4 * c.width * c.vocab];
    for (i, b) in embedding
        .payload
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .enumerate()
    {
        *b = if i / c.width == 2 {
            f32::MAX
        } else {
            0.01 * (i % 7 + 1) as f32
        }
        .to_le_bytes();
    }
    let raw = serialize(&c, &ts, "aixr-decoder", "adjacent-pairs-unscaled");
    let m = load(&raw, &Limits::default()).unwrap();
    let mut s = m.session().unwrap();
    s.decode(1).unwrap();
    let used = s.cache_bytes().unwrap();
    assert!(matches!(s.append(&[3, 2]), Err(Error::Nonfinite)));
    assert_eq!(s.position(), 1);
    assert_eq!(s.cache_bytes().unwrap(), used);
    assert!(matches!(s.append(&[3, 99]), Err(Error::InvalidToken(99))));
    assert_eq!(s.position(), 1);
    let mut fresh = m.session().unwrap();
    fresh.decode(1).unwrap();
    assert_eq!(s.decode(3).unwrap(), fresh.decode(3).unwrap());
}
#[test]
fn invalid_quant_scale_and_norm() {
    let c = config();
    let mut ts = tensors(&c, 1);
    let t = ts.iter_mut().find(|t| t.dtype == 2).unwrap();
    t.payload[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(matches!(
        load(
            &serialize(&c, &ts, "aixr-decoder", "adjacent-pairs-unscaled"),
            &Limits::default()
        ),
        Err(Error::Matrix(_))
    ));
    let mut ts = tensors(&c, 1);
    let t = ts.iter_mut().find(|t| t.dims.len() == 1).unwrap();
    t.dtype = 2;
    t.payload = vec![0; 36];
    assert!(matches!(
        load(
            &serialize(&c, &ts, "aixr-decoder", "adjacent-pairs-unscaled"),
            &Limits::default()
        ),
        Err(Error::Tensor(_))
    ));
}

#[test]
fn actual_mixed_checkpoint_file_cli() {
    let c = config();
    let raw = fixture(&c, 42);
    let path = std::env::temp_dir().join(format!(
        "aixr-compact-decoder-test-{}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, &raw).unwrap();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-compact-decoder"))
        .arg(&path)
        .args(["0", "3", "1"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(output.status.success(), "{:?}", output.stderr);
    let text = String::from_utf8(output.stdout).unwrap();
    let model = load(&raw, &Limits::default()).unwrap();
    let report = model.weight_report();
    assert!(text.contains(&format!("weights={report:?}")));
    let logits = model.session().unwrap().append(&[0, 3, 1]).unwrap();
    assert!(text.contains(&format!("position=2 token=1 logits={:?}", logits[2])));
    assert!(text.contains(&format!(
        "cache_payload_bytes={}",
        3 * c.layers * c.kv_width().unwrap() * 2 * 4
    )));
    println!("{text}");
}
