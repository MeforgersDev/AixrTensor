#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod support;
use aixr_compact_decoder::{load, load_llama, Limits};
use support::*;

#[test]
fn compact_standard_llama_exact_same_file_dense_and_scalar_gqa() {
    let mut max: f64 = 0.;
    for tied in [false, true] {
        for heads in [K, Q] {
            let f = fixture(tied, heads);
            let bytes = f.encode();
            assert!(load(&bytes, &Limits::default()).is_err());
            let compact = load_llama(&bytes, &Limits::default()).unwrap();
            let actual = compact.session().unwrap().append(&TOKENS).unwrap();
            let dense = aixr_model_loader::load_llama(&bytes, &Default::default()).unwrap();
            let reference = dense.model.prefill(&TOKENS).unwrap();
            // Compact dot-product accumulation can differ in rounding.
            assert!(actual
                .iter()
                .flatten()
                .zip(reference.iter().flatten())
                .all(|(a, b)| (a - b).abs() <= 2e-6));
            max = max.max(assert_oracle(&actual, &f.oracle(&TOKENS, true)));
            let report = compact.weight_report();
            assert_eq!(report.tied_output, tied);
            assert_eq!(report.encoded_weight_bytes, f.encoded_elements() * 4);
            assert_eq!(
                report.dense_equivalent_bytes,
                (f.encoded_elements() + if tied { D * V } else { 0 }) * 4
            );
            assert_eq!(report.owned_norm_bytes, (1 + 2 * L) * D * 4);
            assert_eq!(
                report.owned_norm_bytes + report.borrowed_matrix_bytes,
                report.encoded_weight_bytes
            );
            let mut session = compact.session().unwrap();
            assert_eq!(session.append(&TOKENS[..2]).unwrap(), actual[..2]);
            assert!(session.append(&[V]).is_err());
            assert_eq!(session.position(), 2);
            assert_eq!(session.append(&TOKENS[2..]).unwrap(), actual[2..]);
            assert_eq!(
                session.cache_bytes().unwrap(),
                2 * heads * (D / Q) * TOKENS.len() * L * 4
            );
            session.rewind(2).unwrap();
            assert_eq!(session.append(&TOKENS[2..]).unwrap(), actual[2..]);
        }
    }
    eprintln!("compact standard GGUF native max absolute vs independent F64: {max:.12e}");
}
#[test]
fn tied_output_logical_work_is_not_free() {
    let f = fixture(true, K);
    let bytes = f.encode();
    let projection_terms = f
        .tensors
        .iter()
        .filter(|(name, t)| t.shape.len() == 2 && name.as_str() != "token_embd.weight")
        .map(|(_, t)| t.values.len())
        .sum::<usize>()
        + D * V;
    let one_step_terms = projection_terms + 2 * D * L;
    let allowed = load_llama(
        &bytes,
        &Limits {
            max_dot_terms: one_step_terms,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(allowed.session().unwrap().decode(1).is_ok());
    let denied = load_llama(
        &bytes,
        &Limits {
            max_dot_terms: one_step_terms - 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut session = denied.session().unwrap();
    assert!(session.decode(1).is_err());
    assert_eq!(session.position(), 0);
    assert_eq!(session.cache_bytes().unwrap(), 0);
}
#[test]
fn standard_llama_cli_and_legacy_rejection() {
    let f = fixture(true, K);
    let path = std::env::temp_dir().join(format!("aixr-llama-compact-{}.gguf", std::process::id()));
    std::fs::write(&path, f.encode()).unwrap();
    let run = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-compact-decoder"))
        .arg("--llama-token-ids")
        .arg(&path)
        .args(TOKENS.map(|n| n.to_string()))
        .output()
        .unwrap();
    assert!(run.status.success(), "{:?}", run);
    let stdout = String::from_utf8(run.stdout).unwrap();
    assert!(stdout.contains("tied_output: true"));
    assert_eq!(
        stdout.lines().filter(|s| s.contains("logits=")).count(),
        TOKENS.len()
    );
    assert!(stdout.contains(&format!(
        "cache_payload_bytes={}",
        2 * K * (D / Q) * TOKENS.len() * L * 4
    )));
    let rejected = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-compact-decoder"))
        .arg(&path)
        .arg("1")
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn standard_tied_mixed_precision_compact_matrix_payload_is_not_duplicated() {
    let mut f = fixture(true, K);
    f.mixed_precision();
    let bytes = f.encode();
    let model = load_llama(&bytes, &Limits::default()).unwrap();
    let report = model.weight_report();
    assert!(report.tied_output);
    assert_eq!(report.f16_matrices, 2);
    assert_eq!(report.bf16_matrices, 1);
    assert_eq!(report.encoded_weight_bytes, f.encoded_payload_bytes());
    assert_eq!(report.owned_norm_bytes, (1 + 2 * L) * D * 4);
    // One BF16 norm expands from 16 to 32 bytes; matrices remain encoded.
    assert_eq!(
        report.borrowed_matrix_bytes + report.owned_norm_bytes,
        report.encoded_weight_bytes + D * 2
    );
    assert_oracle(
        &model.session().unwrap().append(&TOKENS).unwrap(),
        &f.oracle(&TOKENS, true),
    );
}

#[test]
fn pretrained_legacy_optional_token_id_sentinel_does_not_relax_required_id_bounds() {
    let mut f = fixture(true, K);
    f.set("tokenizer.ggml.padding_token_id", Meta::U(u32::MAX));
    f.set("tokenizer.ggml.seperator_token_id", Meta::U(u32::MAX));
    let bytes = f.encode();
    let model = load_llama(&bytes, &Limits::default()).unwrap();
    assert_oracle(
        &model.session().unwrap().append(&TOKENS).unwrap(),
        &f.oracle(&TOKENS, true),
    );
    f.set("tokenizer.ggml.separator_token_id", Meta::U(2));
    assert!(load_llama(&f.encode(), &Limits::default()).is_err());
    f.set("tokenizer.ggml.separator_token_id", Meta::U(u32::MAX));
    f.set("tokenizer.ggml.bos_token_id", Meta::U(u32::MAX));
    assert!(load_llama(&f.encode(), &Limits::default()).is_err());
}
