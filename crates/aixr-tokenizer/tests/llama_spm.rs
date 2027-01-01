#[path = "../../aixr-model-loader/tests/support/llama.rs"]
mod fixture;
use aixr_tokenizer::{from_llama_gguf, DecodeSpecial, EncodeSpecial, Error, Limits, Piece};
use fixture::{spm_fixture, Meta};
fn tokenizer(prefix: bool) -> aixr_tokenizer::Tokenizer {
    let bytes = spm_fixture(false, prefix).encode();
    let gguf = aixr_gguf::parse(&bytes, &Default::default()).unwrap();
    from_llama_gguf(&gguf, Limits::default()).unwrap()
}
#[test]
fn exact_scored_merges_byte_fallback_and_special_roles() {
    let t = tokenizer(true);
    // Explicit independently derived expected IDs: highest-scored ▁a,
    // then ▁ab, then ▁abc. Duplicate-space token never consumes other data.
    assert_eq!(t.encode("abc", EncodeSpecial::Literal).unwrap(), [19]);
    assert_eq!(t.encode("hello", EncodeSpecial::Literal).unwrap(), [24]);
    assert_eq!(
        t.encode_with_model_specials("abc", EncodeSpecial::Literal)
            .unwrap(),
        [1, 19]
    );
    assert_eq!(
        t.encode_with_model_specials("", EncodeSpecial::Literal)
            .unwrap(),
        [1]
    );
    assert_eq!(
        t.encode("abc<eot>hello", EncodeSpecial::Recognize).unwrap(),
        [19, 3, 24]
    );
    assert!(matches!(
        t.encode("abc<eot>hello", EncodeSpecial::Reject),
        Err(Error::SpecialToken(3))
    ));
    assert_ne!(t.encode("<eot>", EncodeSpecial::Literal).unwrap(), [3]);
    assert_eq!(t.decode_bytes(&[19], DecodeSpecial::Skip).unwrap(), b" abc");
    assert_eq!(
        t.detokenize(&[1, 19], DecodeSpecial::Skip, true).unwrap(),
        b"abc"
    );
    let ids = t.special_ids().unwrap();
    assert!(
        ids.is_stop(2) && ids.is_stop(3) && ids.is_stop(4) && !ids.is_stop(1) && !ids.is_stop(5)
    );
    let fallback = t.len() - 256;
    let token = t.encode("漢", EncodeSpecial::Literal).unwrap();
    assert_eq!(
        token,
        [
            6,
            (fallback + 0xe6) as u32,
            (fallback + 0xbc) as u32,
            (fallback + 0xa2) as u32
        ]
    );
    for b in 0..256 {
        assert!(
            matches!(t.piece((fallback+b) as u32).unwrap(),Piece::Bytes(v) if v==&vec![b as u8])
        );
    }
    assert!(matches!(
        t.encode_bytes(&[0xff], EncodeSpecial::Literal),
        Err(Error::Utf8)
    ));
    assert_eq!(
        t.detokenize(&token, DecodeSpecial::Skip, true).unwrap(),
        "漢".as_bytes()
    );
    assert_eq!(
        tokenizer(false)
            .encode("abc", EncodeSpecial::Literal)
            .unwrap(),
        [16]
    );
    assert_eq!(
        tokenizer(false)
            .encode("aaa", EncodeSpecial::Literal)
            .unwrap(),
        [34]
    );
}
#[test]
fn independent_round_trip_mixed_unicode_and_limits() {
    let t = tokenizer(true);
    for seed in 0..96 {
        let alphabet = [
            "abc", "hello", "ğüşı", "😀", "漢字", "\r\n", "\t", " ", "!!", "aaa", "é", "e\u{301}",
        ];
        let text = (0..(seed % 7 + 1))
            .map(|i| alphabet[(seed * 17 + i * 13) % alphabet.len()])
            .collect::<String>();
        let ids = t.encode(&text, EncodeSpecial::Literal).unwrap();
        assert_eq!(
            t.detokenize(&ids, DecodeSpecial::Skip, true).unwrap(),
            text.as_bytes()
        );
    }
    let bytes = spm_fixture(false, true).encode();
    let g = aixr_gguf::parse(&bytes, &Default::default()).unwrap();
    let limited = from_llama_gguf(
        &g,
        Limits {
            max_work: 3,
            ..Limits::default()
        },
    )
    .unwrap();
    assert!(matches!(
        limited.encode("abc", EncodeSpecial::Literal),
        Err(Error::Limit(_))
    ));
    let limited = from_llama_gguf(
        &g,
        Limits {
            max_output_tokens: 1,
            ..Limits::default()
        },
    )
    .unwrap();
    assert!(matches!(
        limited.encode_with_model_specials("abc", EncodeSpecial::Literal),
        Err(Error::Limit(_))
    ));
}
#[test]
fn strict_reject_unsupported_and_malformed_metadata() {
    let mut variants = vec![];
    let mut f = spm_fixture(false, true);
    f.set("tokenizer.ggml.model", Meta::s("gpt2"));
    variants.push(f);
    let mut f = spm_fixture(false, true);
    f.set("tokenizer.ggml.remove_extra_whitespaces", Meta::B(true));
    variants.push(f);
    let mut f = spm_fixture(false, true);
    f.set("tokenizer.ggml.pre", Meta::s("llama3"));
    variants.push(f);
    let mut f = spm_fixture(false, true);
    f.set("tokenizer.ggml.eos_token_id", Meta::U(6));
    variants.push(f);
    let mut f = spm_fixture(false, true);
    if let Meta::Scores(v) = f.meta.get_mut("tokenizer.ggml.scores").unwrap() {
        v[9] = f32::NAN;
    }
    variants.push(f);
    let mut f = spm_fixture(false, true);
    if let Meta::Strings(v) = f.meta.get_mut("tokenizer.ggml.tokens").unwrap() {
        v.pop();
    }
    variants.push(f);
    let mut f = spm_fixture(false, true);
    if let Meta::Ints(v) = f.meta.get_mut("tokenizer.ggml.token_type").unwrap() {
        v[10] = 4;
    }
    variants.push(f);
    let mut f = spm_fixture(false, true);
    if let Meta::Strings(v) = f.meta.get_mut("tokenizer.ggml.tokens").unwrap() {
        let n = v.len();
        v[n - 1] = "<0xff>".into();
    }
    variants.push(f);
    for f in variants {
        let bytes = f.encode();
        let g = aixr_gguf::parse(&bytes, &Default::default()).unwrap();
        assert!(from_llama_gguf(&g, Limits::default()).is_err());
    }
}

#[test]
fn legacy_absent_padding_and_separator_alias_are_checked() {
    let mut f = spm_fixture(false, true);
    f.set("tokenizer.ggml.padding_token_id", Meta::U(u32::MAX));
    f.set("tokenizer.ggml.seperator_token_id", Meta::U(u32::MAX));
    let bytes = f.encode();
    let g = aixr_gguf::parse(&bytes, &Default::default()).unwrap();
    assert_eq!(
        from_llama_gguf(&g, Limits::default())
            .unwrap()
            .special_ids()
            .unwrap()
            .padding,
        None
    );
    f.set("tokenizer.ggml.separator_token_id", Meta::U(3));
    let bytes = f.encode();
    let g = aixr_gguf::parse(&bytes, &Default::default()).unwrap();
    assert!(from_llama_gguf(&g, Limits::default()).is_err());
    f.set("tokenizer.ggml.separator_token_id", Meta::U(u32::MAX));
    f.set("tokenizer.ggml.padding_token_id", Meta::U(u32::MAX - 1));
    let bytes = f.encode();
    let g = aixr_gguf::parse(&bytes, &Default::default()).unwrap();
    assert!(from_llama_gguf(&g, Limits::default()).is_err());
}
