#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
use aixr_compact_decoder::{load_gemma, load_llama, load_qwen2, load_qwen3, Limits};
use fixture::*;
#[test]
fn independent_full_causal_explicit_heads_and_native_snapshot() {
    let mut count = 0;
    let mut max: f64 = 0.;
    for arch in ["qwen3", "gemma"] {
        let load = if arch == "qwen3" {
            load_qwen3
        } else {
            load_gemma
        };
        for hd in [2, 4, 6, 8] {
            for kv in [1, 2] {
                for tied in [false, true] {
                    if arch == "gemma" && !tied {
                        continue;
                    }
                    let mut f = new_family_fixture(arch, tied, kv, hd, false);
                    f.mixed_precision();
                    let bytes = f.encode();
                    let m = load(&bytes, &Limits::default()).unwrap();
                    assert_eq!(m.head_dim(), hd);
                    assert_eq!(m.query_width().unwrap(), Q * hd);
                    assert_eq!(m.kv_width().unwrap(), kv * hd);
                    assert!(load_llama(&bytes, &Limits::default()).is_err());
                    assert!(load_qwen2(&bytes, &Limits::default()).is_err());
                    let mut s = m.session().unwrap();
                    let full = s.append(&TOKENS).unwrap();
                    max = max.max(assert_oracle(&full, &f.oracle(&TOKENS, true)));
                    count += full.len() * full[0].len();
                    assert_eq!(s.cache_bytes().unwrap(), L * TOKENS.len() * kv * hd * 2 * 4);
                    s.rewind(3).unwrap();
                    let checkpoint = s.snapshot(100000).unwrap();
                    let mut restored = m.restore_snapshot(&checkpoint, 100000).unwrap();
                    assert_eq!(restored.append(&TOKENS[3..]).unwrap(), full[3..]);
                    assert_eq!(s.append(&TOKENS[3..]).unwrap(), full[3..]);
                }
            }
        }
    }
    println!("native Qwen3/Gemma explicit-head independent F64 logits={count} max_abs={max:e}");
}
#[test]
fn reject_false_architecture_missing_required_norm_and_invalid_head_dimensions() {
    let l = Limits::default();
    let mut f = new_family_fixture("qwen3", true, 1, 6, false);
    f.tensors.remove("blk.0.attn_q_norm.weight");
    assert!(load_qwen3(&f.encode(), &l).is_err());
    let f = new_family_fixture("qwen3", true, 1, 6, false);
    for (key, value) in [
        ("qwen3.attention.key_length", 0),
        ("qwen3.attention.key_length", 5),
        ("qwen3.attention.value_length", 4),
        ("qwen3.rope.dimension_count", 4),
    ] {
        let mut bad = f.clone();
        bad.set(key, Meta::U(value));
        assert!(load_qwen3(&bad.encode(), &l).is_err(), "{key}");
    }
    let mut f = new_family_fixture("gemma", true, 1, 6, false);
    f.tensors.insert(
        "output.weight".into(),
        f.tensors["token_embd.weight"].clone(),
    );
    assert!(load_gemma(&f.encode(), &l).is_err());
    let bytes = new_family_fixture("qwen3", true, 1, 6, false).encode();
    let mut smaller = l.clone();
    smaller.loader.max_cache_elements = 1;
    assert!(load_qwen3(&bytes, &smaller).is_err());
}
