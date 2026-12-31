#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
use aixr_tokenizer::{from_gpt2_gguf, DecodeSpecial, EncodeSpecial, Limits, Tokenizer};
fn token(pre: &str) -> Tokenizer {
    let bytes = fixture::bpe_fixture(pre, pre == "qwen2").encode();
    let g = aixr_gguf::parse(&bytes, &Default::default()).unwrap();
    from_gpt2_gguf(&g, Limits::default()).unwrap()
}
#[test]
fn real_ranked_merge_boundaries_differ_by_named_pretokenizer() {
    let gpt = token("gpt-2");
    let ll3 = token("llama3");
    let qwen = token("qwen2");
    let encode = |t: &Tokenizer, text: &str| t.encode(text, EncodeSpecial::Literal).unwrap();
    assert_eq!(encode(&gpt, "1234").len(), 1);
    assert_eq!(encode(&ll3, "1234").len(), 2);
    assert_eq!(
        encode(&qwen, "1234"),
        b"1234".iter().map(|b| u32::from(*b)).collect::<Vec<_>>()
    );
    assert_eq!(encode(&gpt, "!abc").len(), 2);
    assert_eq!(encode(&qwen, "!abc").len(), 2); // Earlier ab merge outranks !a.
    assert_eq!(encode(&ll3, "!abc").len(), 1);
    assert_eq!(encode(&gpt, "a1"), [97, 49]);
    assert_eq!(encode(&qwen, "a1"), [97, 49]);
    for t in [&gpt, &ll3, &qwen] {
        let raw = "ğüşıİ 😀 漢字  1234?\r\n'RE<eot>";
        let ids = encode(t, raw);
        assert_eq!(
            t.decode_bytes(&ids, DecodeSpecial::Reject).unwrap(),
            raw.as_bytes()
        );
        let special = t.encode("abc<eot>", EncodeSpecial::Recognize).unwrap();
        assert_eq!(special.last(), Some(&259));
        assert!(t.encode("abc<eot>", EncodeSpecial::Reject).is_err());
        let with = t
            .encode_with_model_specials("abc", EncodeSpecial::Literal)
            .unwrap();
        if std::ptr::eq(t, &ll3) {
            assert_eq!(with[0], 257)
        } else {
            assert_ne!(with[0], 257)
        }
    }
}
#[test]
fn strict_metadata_and_work_caps() {
    use fixture::Meta;
    let mut invalid = vec![];
    let mut f = fixture::bpe_fixture("qwen2", true);
    f.set("tokenizer.ggml.pre", Meta::s("unsupported"));
    invalid.push(f);
    let mut f = fixture::bpe_fixture("gpt-2", false);
    f.set("tokenizer.ggml.clean_spaces", Meta::B(true));
    invalid.push(f);
    let mut f = fixture::bpe_fixture("llama3", false);
    if let Meta::Strings(r) = f.meta.get_mut("tokenizer.ggml.merges").unwrap() {
        r[0] = "a b c".into()
    }
    invalid.push(f);
    let mut f = fixture::bpe_fixture("gpt-2", false);
    f.set("tokenizer.ggml.eos_token_id", Meta::U(1));
    invalid.push(f);
    for f in invalid {
        let bytes = f.encode();
        let g = aixr_gguf::parse(&bytes, &Default::default()).unwrap();
        assert!(from_gpt2_gguf(&g, Limits::default()).is_err());
    }
    let bytes = fixture::bpe_fixture("qwen2", true).encode();
    let g = aixr_gguf::parse(&bytes, &Default::default()).unwrap();
    let tokenizer = from_gpt2_gguf(
        &g,
        Limits {
            max_work: 3,
            ..Limits::default()
        },
    )
    .unwrap();
    assert!(tokenizer.encode("abc", EncodeSpecial::Literal).is_err());
}
