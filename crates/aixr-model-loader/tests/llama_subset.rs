#[path = "support/llama.rs"]
mod support;
use aixr_model_loader::{load, load_llama, Error, Limits};
use support::*;

#[test]
fn standard_llama_gqa_full_and_incremental_independent_math_tied_and_untied() {
    let mut max: f64 = 0.;
    for tied in [false, true] {
        for kv_heads in [K, Q] {
            let f = fixture(tied, kv_heads);
            let oracle = f.oracle(&TOKENS, true);
            let without_rope = f.oracle(&TOKENS, false);
            assert!(
                oracle
                    .iter()
                    .flatten()
                    .zip(without_rope.iter().flatten())
                    .any(|(a, b)| (a - b).abs() > 1e-4),
                "nontrivial rotary signal"
            );
            let bytes = f.encode();
            assert!(load(&bytes, &Limits::default()).is_err(), "explicit opt-in");
            let loaded = load_llama(&bytes, &Limits::default()).unwrap();
            assert_eq!(loaded.report.tied_output, tied);
            assert_eq!(loaded.model.config().kv_heads, kv_heads);
            assert_eq!(loaded.report.encoded_weight_bytes, f.encoded_elements() * 4);
            assert_eq!(
                loaded.report.dense_weight_bytes,
                (f.encoded_elements() + if tied { D * V } else { 0 }) * 4
            );
            assert_eq!(
                loaded.report.max_cache_bytes,
                2 * kv_heads * (D / Q) * T * L * 4
            );
            let actual = loaded.model.prefill(&TOKENS).unwrap();
            max = max.max(assert_oracle(&actual, &oracle));
            let mut session = loaded.model.session().unwrap();
            assert_eq!(
                actual,
                session
                    .append(&TOKENS[..3])
                    .unwrap()
                    .into_iter()
                    .chain(session.append(&TOKENS[3..]).unwrap())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                session.cache_bytes().unwrap(),
                2 * kv_heads * (D / Q) * TOKENS.len() * L * 4
            );
            assert_eq!(
                actual,
                loaded.model.session().unwrap().append(&TOKENS).unwrap()
            );
        }
    }
    eprintln!("dense standard GGUF native max absolute vs independent F64: {max:.12e}");
}

#[test]
fn standard_metadata_defaults_and_vocab_cardinality() {
    let mut f = fixture(false, Q);
    f.token_array();
    for key in [
        "llama.vocab_size",
        "llama.attention.head_count_kv",
        "llama.rope.dimension_count",
        "llama.rope.freq_base",
        "llama.rope.scaling.type",
        "llama.rope.scaling.factor",
        "llama.attention.key_length",
        "llama.attention.value_length",
    ] {
        f.meta.remove(key);
    }
    let loaded = load_llama(&f.encode(), &Limits::default()).unwrap();
    assert_eq!(loaded.model.config().vocab, V);
    assert_eq!(loaded.model.config().kv_heads, Q);
    assert_eq!(loaded.model.config().rope_base, 10000.);
    assert_oracle(
        &loaded.model.prefill(&TOKENS).unwrap(),
        &f.oracle(&TOKENS, true),
    );
    f.set("llama.vocab_size", Meta::U(V as u32 + 1));
    assert!(matches!(
        load_llama(&f.encode(), &Limits::default()),
        Err(Error::InvalidMetadata("tokenizer.ggml.tokens"))
    ));
}

#[test]
fn rejects_semantic_metadata_unknown_geometry_type_scaling_and_moe() {
    let bad = [
        ("general.architecture", Meta::s("qwen2")),
        ("general.type", Meta::s("adapter")),
        ("llama.attention.sliding_window", Meta::U(4)),
        ("llama.attention.head_count", Meta::Uints(vec![2, 2])),
        ("llama.attention.head_count", Meta::U(0)),
        ("llama.attention.head_count_kv", Meta::U(3)),
        ("llama.rope.dimension_count", Meta::U(2)),
        ("llama.attention.key_length", Meta::U(8)),
        ("llama.attention.value_length", Meta::U(8)),
        ("llama.rope.scaling.type", Meta::s("yarn")),
        ("llama.rope.scaling.factor", Meta::F(2.)),
        ("llama.rope.scale_linear", Meta::F(0.5)),
        ("llama.rope.scaling.finetuned", Meta::B(true)),
        ("llama.rope.scaling.original_context_length", Meta::U(1)),
        ("llama.expert_count", Meta::U(4)),
        ("llama.expert_used_count", Meta::U(2)),
        ("llama.rope.freq_base", Meta::F(f32::NAN)),
        ("llama.attention.layer_norm_rms_epsilon", Meta::F(0.)),
        ("llama.attention.layer_norm_rms_epsilon", Meta::U(1)),
    ];
    for (k, v) in bad {
        let mut f = fixture(false, K);
        f.set(k, v);
        assert!(load_llama(&f.encode(), &Limits::default()).is_err(), "{k}");
    }
    let mut f = fixture(false, K);
    f.meta.remove("llama.embedding_length");
    assert!(matches!(
        load_llama(&f.encode(), &Limits::default()),
        Err(Error::MissingMetadata("llama.embedding_length"))
    ));

    let mut f = fixture(false, K);
    f.token_array();
    f.set("tokenizer.ggml.scores", Meta::Scores(vec![f32::NAN; V]));
    assert!(load_llama(&f.encode(), &Limits::default()).is_err());
    f.token_array();
    f.set("tokenizer.ggml.token_type", Meta::Ints(vec![1; V - 1]));
    assert!(load_llama(&f.encode(), &Limits::default()).is_err());
    f.token_array();
    f.set("tokenizer.ggml.eos_token_id", Meta::U(V as u32));
    assert!(load_llama(&f.encode(), &Limits::default()).is_err());
}

#[test]
fn strict_tensor_membership_missing_shape_unsupported_bias_rotary_and_budgets() {
    let limits = Limits::default();
    let mut f = fixture(true, K);
    let bytes = f.encode();
    assert!(load_llama(
        &bytes,
        &Limits {
            max_weight_elements: f.encoded_elements(),
            ..limits.clone()
        }
    )
    .is_err());
    assert!(load_llama(
        &bytes,
        &Limits {
            max_weight_elements: f.encoded_elements() + D * V,
            ..limits.clone()
        }
    )
    .is_ok());
    assert!(load_llama(
        &bytes,
        &Limits {
            max_sequence: T - 1,
            ..limits.clone()
        }
    )
    .is_err());
    assert!(load_llama(
        &bytes,
        &Limits {
            max_cache_elements: 2 * (D / Q) * T * L - 1,
            ..limits.clone()
        }
    )
    .is_err());
    for n in [0, 1, 4, 16, 32, bytes.len() / 2] {
        assert!(load_llama(&bytes[..n], &limits).is_err());
    }
    f.tensors.remove("blk.0.attn_k.weight");
    assert!(matches!(
        load_llama(&f.encode(), &limits),
        Err(Error::MissingTensor(_))
    ));
    let mut f = fixture(false, K);
    let t = f.tensors.get_mut("output.weight").unwrap();
    t.shape = vec![V, D];
    assert!(matches!(
        load_llama(&f.encode(), &limits),
        Err(Error::Shape(_))
    ));
    for key in [
        "blk.0.attn_q.bias",
        "rope_freqs.weight",
        "blk.0.ffn_gate_exps.weight",
    ] {
        let mut f = fixture(true, K);
        f.tensors.insert(
            key.into(),
            Tensor {
                shape: vec![D],
                dtype: 0,
                values: vec![0.; D],
            },
        );
        assert!(matches!(
            load_llama(&f.encode(), &limits),
            Err(Error::UnexpectedTensor(_))
        ));
    }
    let mut f = fixture(true, K);
    f.tensors.get_mut("token_embd.weight").unwrap().values[0] = f32::NAN;
    assert!(load_llama(&f.encode(), &limits).is_err());
}

#[test]
fn standard_llama_mixed_precision_values_without_tied_output_expansion_mismatch() {
    let mut f = fixture(true, K);
    f.mixed_precision();
    let loaded = load_llama(&f.encode(), &Limits::default()).unwrap();
    assert_eq!(loaded.report.f16_tensors, 2);
    assert_eq!(loaded.report.bf16_tensors, 2);
    assert_eq!(
        loaded.report.encoded_weight_bytes,
        f.encoded_payload_bytes()
    );
    assert_eq!(
        loaded.report.dense_weight_bytes,
        (f.encoded_elements() + D * V) * 4
    );
    assert_oracle(
        &loaded.model.prefill(&TOKENS).unwrap(),
        &f.oracle(&TOKENS, true),
    );
}
