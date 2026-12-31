#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
use aixr_compact_decoder::{load_llama, load_qwen2, Limits};
use fixture::{assert_oracle, qwen2_fixture, Meta, D, K, Q, TOKENS};
#[test]
fn qwen2_biases_split_half_gqa_and_mha_exact_native_oracle() {
    let mut count = 0;
    let mut max_abs = 0f64;
    for tied in [false, true] {
        for heads in [K, Q] {
            for biases in [false, true] {
                let f = qwen2_fixture(tied, heads, biases);
                let mut mixed = f.clone();
                mixed.mixed_precision();
                for f in [f, mixed] {
                    let bytes = f.encode();
                    assert!(load_llama(&bytes, &Limits::default()).is_err());
                    let model = load_qwen2(&bytes, &Limits::default()).unwrap();
                    assert_eq!(model.weight_report().tied_output, tied);
                    assert_eq!(model.weight_report().owned_bias_bytes > 0, biases);
                    let actual = model.session().unwrap().append(&TOKENS).unwrap();
                    max_abs = max_abs.max(assert_oracle(&actual, &f.oracle(&TOKENS, true)));
                    count += actual.iter().map(Vec::len).sum::<usize>();
                    // At nonzero positions split-half rotation is essential.
                    assert!(actual
                        .iter()
                        .zip(f.oracle(&TOKENS, false))
                        .skip(1)
                        .any(|(a, b)| a
                            .iter()
                            .zip(b)
                            .any(|(&x, y)| (f64::from(x) - y).abs() > 1e-5)));
                    let mut prefix = model.session().unwrap();
                    prefix.append(&TOKENS[..3]).unwrap();
                    let mut snapshot = model
                        .restore_snapshot(&prefix.snapshot(4096).unwrap(), 4096)
                        .unwrap();
                    assert_eq!(snapshot.append(&TOKENS[3..]).unwrap(), actual[3..]);
                }
            }
        }
    }
    println!("Qwen2 native independent oracle count={count} max_abs={max_abs:.12e}");
}
#[test]
fn qwen2_strict_schema_unsupported_and_limit_rejection() {
    let mut variants = vec![];
    let f = qwen2_fixture(false, K, true);
    let mut g = f.clone();
    g.set("general.architecture", Meta::s("gemma"));
    variants.push(g);
    let mut g = f.clone();
    g.set("qwen2.rope.dimension_count", Meta::U(2));
    variants.push(g);
    let mut g = f.clone();
    g.set("qwen2.attention.sliding_window", Meta::U(2));
    variants.push(g);
    let mut g = f.clone();
    g.set("qwen2.rope.scaling.factor", Meta::F(2.));
    variants.push(g);
    let mut g = f.clone();
    g.tensors.get_mut("blk.0.attn_k.bias").unwrap().shape = vec![2, D / Q / 2];
    variants.push(g);
    let mut g = f.clone();
    let t = g.tensors.get_mut("blk.1.attn_q.bias").unwrap();
    t.values[0] = f32::INFINITY;
    variants.push(g);
    for f in variants {
        assert!(load_qwen2(&f.encode(), &Limits::default()).is_err())
    }
    let bytes = f.encode();
    let mut l = Limits::default();
    l.loader.max_weight_elements = 4;
    assert!(load_qwen2(&bytes, &l).is_err());
}
