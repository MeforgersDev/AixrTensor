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
pub const EOS: u32 = 257;
pub const CTRL: u32 = 258;
pub fn fixture(winner: u32, eos: u32, vocab: u32) -> Vec<u8> {
    fixture_inner(winner, eos, vocab, false)
}
#[allow(dead_code)]
pub fn varied_fixture() -> Vec<u8> {
    fixture_inner(120, EOS, 259, true)
}
fn fixture_inner(winner: u32, eos: u32, vocab: u32, varied: bool) -> Vec<u8> {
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
            for row in 0..dims[1] {
                payload.extend(0x3800u16.to_le_bytes());
                if varied {
                    // Real nonzero Q/K/V and feed-forward matrices, with
                    // distinct token embeddings and signed Q4 coefficients.
                    for col in 0..16u32 {
                        let phase = if name == "token_embd.weight" {
                            row + col
                        } else {
                            row * 3 + col
                        };
                        let lo = 6 + phase % 5;
                        let hi = 5 + (phase * 7 + 3) % 7;
                        payload.push((lo | (hi << 4)) as u8);
                    }
                } else {
                    payload.extend(
                        [if name == "token_embd.weight" {
                            if row == 33 {
                                0x77
                            } else {
                                0x99
                            }
                        } else {
                            0x88
                        }; 16],
                    );
                }
            }
        } else {
            for row in 0..vocab {
                payload.extend(0x3800u16.to_le_bytes());
                let q = if row == CTRL {
                    6
                } else if row == winner {
                    2
                } else if row == EOS {
                    254
                } else {
                    0
                };
                if varied {
                    for col in 0..32u32 {
                        payload.push(((row * 7 + col * 13) % 15) as i8 as u8);
                    }
                } else {
                    payload.extend([q; 32]);
                }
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
