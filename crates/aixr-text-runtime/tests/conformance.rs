use aixr_text_runtime::*;
use aixr_tokenizer::{DecodeSpecial, EncodeSpecial};
fn u32v(v: &mut Vec<u8>, n: u32) {
    v.extend(n.to_le_bytes());
}
fn u64v(v: &mut Vec<u8>, n: u64) {
    v.extend(n.to_le_bytes());
}
fn string(v: &mut Vec<u8>, s: &str) {
    u64v(v, s.len() as u64);
    v.extend(s.as_bytes());
}
fn strval(v: &mut Vec<u8>, k: &str, s: &str) {
    string(v, k);
    u32v(v, 8);
    string(v, s);
}
fn uint(v: &mut Vec<u8>, k: &str, n: u32) {
    string(v, k);
    u32v(v, 4);
    u32v(v, n);
}
fn strings(v: &mut Vec<u8>, k: &str, s: &[String]) {
    string(v, k);
    u32v(v, 9);
    u32v(v, 8);
    u64v(v, s.len() as u64);
    for s in s {
        string(v, s);
    }
}
fn ints(v: &mut Vec<u8>, k: &str, a: &[u32]) {
    string(v, k);
    u32v(v, 9);
    u32v(v, 4);
    u64v(v, a.len() as u64);
    for &n in a {
        u32v(v, n);
    }
}
fn pad(v: &mut Vec<u8>) {
    v.resize(v.len().div_ceil(32) * 32, 0);
}
const EOS: u32 = 257;
const CTRL: u32 = 258;
fn fixture(winner: u32, eos: u32, vocab: u32) -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    u32v(&mut v, 3);
    u64v(&mut v, 12);
    u64v(&mut v, 19);
    strval(&mut v, "general.architecture", "aixr-decoder");
    strval(&mut v, "aixr.rope_layout", "adjacent-pairs-unscaled");
    for (k, n) in [
        ("general.alignment", 32),
        ("aixr.dialect_version", 1),
        ("aixr.vocab_size", vocab),
        ("aixr.embedding_length", 32),
        ("aixr.block_count", 1),
        ("aixr.attention.head_count", 1),
        ("aixr.attention.head_count_kv", 1),
        ("aixr.feed_forward_length", 32),
        ("aixr.context_length", 8),
    ] {
        uint(&mut v, k, n);
    }
    for (k, n) in [
        ("aixr.rope.freq_base", 10000f64),
        ("aixr.rms_epsilon", 0.25),
    ] {
        string(&mut v, k);
        u32v(&mut v, 12);
        v.extend(n.to_le_bytes());
    }
    strval(&mut v, "aixr.tokenizer.model", "aixr-byte-bpe-v1");
    let mut pieces: Vec<_> = (0..=255u8).map(|b| format!("{b:02x}")).collect();
    pieces.extend(["6162".into(), "".into(), "".into()]);
    strings(&mut v, "aixr.tokenizer.pieces_hex", &pieces);
    ints(&mut v, "aixr.tokenizer.special_ids", &[EOS, CTRL]);
    strings(
        &mut v,
        "aixr.tokenizer.special_labels",
        &["<e>".into(), "<ctrl>".into()],
    );
    ints(&mut v, "aixr.tokenizer.merges", &[97, 98, 256]);
    uint(&mut v, "aixr.generation.eos_id", eos);
    let mut data = Vec::new();
    let mut offset = 0;
    for (name, dims, dtype) in [
        ("token_embd.weight", vec![32, vocab], 2),
        ("output_norm.weight", vec![32], 1),
        ("output.weight", vec![32, vocab], 8),
        ("blk.0.attn_norm.weight", vec![32], 1),
        ("blk.0.attn_q.weight", vec![32, 32], 2),
        ("blk.0.attn_k.weight", vec![32, 32], 2),
        ("blk.0.attn_v.weight", vec![32, 32], 2),
        ("blk.0.attn_output.weight", vec![32, 32], 2),
        ("blk.0.ffn_norm.weight", vec![32], 1),
        ("blk.0.ffn_gate.weight", vec![32, 32], 2),
        ("blk.0.ffn_up.weight", vec![32, 32], 2),
        ("blk.0.ffn_down.weight", vec![32, 32], 2),
    ] {
        string(&mut v, name);
        u32v(&mut v, dims.len() as u32);
        for d in &dims {
            u64v(&mut v, u64::from(*d));
        }
        u32v(&mut v, dtype);
        u64v(&mut v, offset);
        let mut payload = Vec::new();
        if dims.len() == 1 {
            for _ in 0..32 {
                payload.extend(0x3c00u16.to_le_bytes());
            }
        } else if dtype == 2 {
            for _ in 0..dims[1] {
                payload.extend(0x3800u16.to_le_bytes());
                payload.extend(
                    [if name == "token_embd.weight" {
                        0x99
                    } else {
                        0x88
                    }; 16],
                );
            }
        } else {
            for row in 0..vocab {
                payload.extend(0x3800u16.to_le_bytes());
                let q = if row == CTRL {
                    6
                } else if row == winner {
                    2
                } else {
                    0
                };
                payload.extend([q; 32]);
            }
        }
        pad(&mut payload);
        offset += payload.len() as u64;
        data.extend(payload);
    }
    pad(&mut v);
    v.extend(data);
    v
}
#[test]
fn greedy_text_eos_control_and_dense_parity() {
    let bytes = fixture(u32::from(b'x'), EOS, 259);
    let r = Runtime::load(&bytes, Limits::default()).unwrap();
    let output = r.generate_text("ab", EncodeSpecial::Reject, 3).unwrap();
    assert_eq!(output.prompt_tokens, vec![256]);
    assert_eq!(output.generated_tokens, vec![120; 3]);
    assert_eq!(output.text().unwrap(), "xxx");
    assert_eq!(output.stop, Stop::TokenLimit);
    assert_eq!(output.cache_payload_bytes, 4 * 32 * 2 * 4);
    let tokens = r.generate_tokens(&[256], 3).unwrap();
    assert_eq!(tokens, output);
    let dense = aixr_model_loader::load_allow_text_metadata(&bytes, &Default::default()).unwrap();
    let mut session = dense.model.session().unwrap();
    let mut logits = session.decode(256).unwrap();
    for _ in 0..3 {
        assert!(logits[CTRL as usize] > logits[120]); // control must be masked
        let (id, _) = logits
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != CTRL as usize)
            .max_by(|(a, x), (b, y)| x.total_cmp(y).then_with(|| b.cmp(a)))
            .unwrap();
        assert_eq!(id, 120);
        logits = session.decode(id).unwrap();
    }
    assert_eq!(output.next_logits, logits);
    assert_eq!(
        r.generate_text("ab", EncodeSpecial::Reject, 3).unwrap(),
        output
    ); // fresh cache
    assert!(aixr_model_loader::load(&bytes, &Default::default()).is_err());
    assert!(aixr_compact_decoder::load(&bytes, &Default::default()).is_err());
}
#[test]
fn stop_and_limits() {
    let bytes = fixture(EOS, EOS, 259);
    let r = Runtime::load(&bytes, Limits::default()).unwrap();
    let out = r.generate_text("ab", EncodeSpecial::Reject, 3).unwrap();
    assert_eq!(out.generated_tokens, [EOS]);
    assert_eq!(out.stop, Stop::Eos);
    assert_eq!(out.cache_payload_bytes, 256);
    assert!(out.generated_bytes.is_empty());
    assert!(matches!(
        r.generate_text("", EncodeSpecial::Reject, 1),
        Err(Error::EmptyPrompt)
    ));
    assert!(matches!(
        r.generate_tokens(&[EOS], 1),
        Err(Error::PromptEos)
    ));
    assert!(matches!(
        r.generate_tokens(&[900], 1),
        Err(Error::Tokenizer(_))
    ));
    assert!(matches!(
        r.generate_text("ab", EncodeSpecial::Reject, 8),
        Err(Error::Limit("context"))
    ));
    assert!(r.generate_text("<ctrl>", EncodeSpecial::Reject, 1).is_err());
    assert_eq!(
        r.generate_text("<ctrl>", EncodeSpecial::Recognize, 0)
            .unwrap()
            .prompt_tokens,
        [CTRL]
    );
    let bytes = fixture(120, EOS, 259);
    let r = Runtime::load(
        &bytes,
        Limits {
            max_generated_bytes: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let out = r.generate_text("a", EncodeSpecial::Reject, 3).unwrap();
    assert_eq!(out.stop, Stop::ByteLimit);
    assert_eq!(out.generated_tokens, [120]);
    assert_eq!(out.cache_payload_bytes, 512);
}
#[test]
fn malformed_metadata_and_raw_utf8() {
    assert!(matches!(
        Runtime::load(&fixture(120, 120, 259), Limits::default()),
        Err(Error::Metadata("EOS must be special"))
    ));
    assert!(matches!(
        Runtime::load(&fixture(120, EOS, 258), Limits::default()),
        Err(Error::VocabMismatch)
    ));
    let bytes = fixture(255, EOS, 259);
    let r = Runtime::load(&bytes, Limits::default()).unwrap();
    let out = r.generate_text("ab", EncodeSpecial::Literal, 1).unwrap();
    assert_eq!(out.generated_bytes, vec![255]);
    assert!(out.text().is_err());
    assert_eq!(
        r.tokenizer()
            .decode_bytes(&out.generated_tokens, DecodeSpecial::Skip)
            .unwrap(),
        [255]
    );
    assert!(Runtime::load(&bytes[..bytes.len() - 1], Limits::default()).is_err());
    let mut invalid = bytes.clone();
    let i = invalid
        .windows(b"aixr.tokenizer.model".len())
        .position(|x| x == b"aixr.tokenizer.model")
        .unwrap();
    invalid[i] = b'X';
    assert!(Runtime::load(&invalid, Limits::default()).is_err());
}
#[test]
fn actual_cli_file() {
    let path = std::env::temp_dir().join(format!("aixr-text-runtime-{}.gguf", std::process::id()));
    std::fs::write(&path, fixture(120, EOS, 259)).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_aixr-text-runtime"))
        .arg(&path)
        .args(["3", "ab"])
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(out.status.success(), "{:?}", out.stderr);
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(
        stdout.contains("prompt_tokens=[256]")
            && stdout.contains("generated_tokens=[120, 120, 120]")
            && stdout.contains("text=\"xxx\"")
    );
    println!("{stdout}");
}

#[test]
fn compatible_external_prompt_and_total_work_limit() {
    let bytes = fixture(120, EOS, 259);
    let r = Runtime::load(&bytes, Limits::default()).unwrap();
    let output = r.generate_text("aab", EncodeSpecial::Reject, 2).unwrap();
    // Prior executed tiktoken reference (pinned source, observed fixture
    // line 3) emitted [97,256] with the same byte/ab IDs.
    assert_eq!(output.prompt_tokens, [97, 256]);
    assert_eq!(output, r.generate_tokens(&[97, 256], 2).unwrap());
    let r = Runtime::load(
        &bytes,
        Limits {
            max_total_dot_terms: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        r.generate_text("ab", EncodeSpecial::Reject, 1),
        Err(Error::Limit("total dot terms"))
    ));
}
