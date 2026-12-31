use aixr_tokenizer::*;
fn pieces() -> Vec<Piece> {
    let mut p: Vec<_> = (0..=255u8).map(|b| Piece::Bytes(vec![b])).collect();
    p.extend([
        Piece::Bytes(b"ab".to_vec()),
        Piece::Bytes(b"ba".to_vec()),
        Piece::Bytes(b"aba".to_vec()),
        Piece::Bytes(b"abab".to_vec()),
        Piece::Bytes(vec![0xc3, 0xa9]),
        Piece::Bytes(b"aa".to_vec()),
        Piece::Special("<e>".into()),
        Piece::Special("<e><e>".into()),
    ]);
    p
}
fn rules() -> Vec<Merge> {
    vec![
        Merge {
            left: 97,
            right: 98,
            result: 256,
        },
        Merge {
            left: 98,
            right: 97,
            result: 257,
        },
        Merge {
            left: 256,
            right: 97,
            result: 258,
        },
        Merge {
            left: 256,
            right: 256,
            result: 259,
        },
        Merge {
            left: 195,
            right: 169,
            result: 260,
        },
        Merge {
            left: 97,
            right: 97,
            result: 261,
        },
    ]
}
fn make() -> Tokenizer {
    Tokenizer::new(pieces(), &rules(), Limits::default()).unwrap()
}
fn slow(bytes: &[u8]) -> Vec<TokenId> {
    let rules = rules();
    let mut ids: Vec<_> = bytes.iter().map(|&b| u32::from(b)).collect();
    loop {
        let candidate = ids
            .windows(2)
            .enumerate()
            .filter_map(|(i, w)| {
                rules
                    .iter()
                    .enumerate()
                    .find(|(_, m)| m.left == w[0] && m.right == w[1])
                    .map(|(rank, m)| (rank, i, m.result))
            })
            .min();
        if let Some((_, i, id)) = candidate {
            ids[i] = id;
            ids.remove(i + 1);
        } else {
            break;
        }
    }
    ids
}
#[test]
fn golden_rank_overlap_and_tie() {
    let t = make();
    for (input, expected) in [
        ("abab", vec![259]),
        ("aba", vec![258]),
        ("aab", vec![97, 256]),
        ("aaaaa", vec![261, 261, 97]),
        ("baba", vec![98, 258]),
        ("é", vec![260]),
    ] {
        assert_eq!(t.encode(input, EncodeSpecial::Literal).unwrap(), expected);
    }
}
#[test]
fn exhaustive_rank_reference() {
    let t = make();
    for n in 0..=13 {
        for value in 0..(1usize << n) {
            let input: Vec<_> = (0..n)
                .map(|i| if value & (1 << i) == 0 { b'a' } else { b'b' })
                .collect();
            let ids = t.encode_bytes(&input, EncodeSpecial::Literal).unwrap();
            assert_eq!(ids, slow(&input));
            assert_eq!(t.decode_bytes(&ids, DecodeSpecial::Reject).unwrap(), input);
        }
    }
}
#[test]
fn seeded_bytes_unicode_and_invalid_utf8() {
    let t = make();
    let mut state = 3u64;
    for n in 0..200 {
        let bytes: Vec<_> = (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                (state >> 32) as u8
            })
            .collect();
        let ids = t.encode_bytes(&bytes, EncodeSpecial::Literal).unwrap();
        assert_eq!(ids, slow(&bytes));
        assert_eq!(t.decode_bytes(&ids, DecodeSpecial::Reject).unwrap(), bytes);
    }
    for text in [
        "Türkçe: ç, ğ, İ, ş, ı",
        "你好🌏",
        "aéa\0\n",
        "e\u{301}",
        "\r\n\t ",
    ] {
        let ids = t.encode(text, EncodeSpecial::Literal).unwrap();
        assert_eq!(t.decode(&ids, DecodeSpecial::Reject).unwrap(), text);
    }
    assert_eq!(t.decode(&[255], DecodeSpecial::Reject), Err(Error::Utf8));
    assert_eq!(
        t.decode_bytes(&[255], DecodeSpecial::Reject).unwrap(),
        vec![255]
    );
}
#[test]
fn special_label_longest_and_policy() {
    let t = make();
    let text = "ab<e><e>aba<e>";
    let literal = t.encode(text, EncodeSpecial::Literal).unwrap();
    assert!(!literal.contains(&262) && !literal.contains(&263));
    assert_eq!(t.decode(&literal, DecodeSpecial::Reject).unwrap(), text);
    let recognized = t.encode(text, EncodeSpecial::Recognize).unwrap();
    assert_eq!(recognized, vec![256, 263, 258, 262]);
    assert_eq!(t.decode(&recognized, DecodeSpecial::Render).unwrap(), text);
    assert_eq!(t.decode(&recognized, DecodeSpecial::Skip).unwrap(), "ababa");
    assert_eq!(
        t.decode(&recognized, DecodeSpecial::Reject),
        Err(Error::SpecialToken(263))
    );
    assert_eq!(
        t.encode(text, EncodeSpecial::Reject),
        Err(Error::SpecialToken(263))
    );
    assert_eq!(
        t.encode("<e", EncodeSpecial::Recognize).unwrap(),
        vec![60, 101]
    );
    assert_eq!(
        t.decode_bytes(&[999], DecodeSpecial::Render),
        Err(Error::InvalidId(999))
    );
}
#[test]
fn validation_bounds_and_metadata_errors() {
    let mut p = pieces();
    p[0] = Piece::Bytes(vec![1]);
    assert!(Tokenizer::new(p, &rules(), Limits::default()).is_err());
    let mut p = pieces();
    p[0] = Piece::Special("null".into());
    assert_eq!(
        Tokenizer::new(p, &rules(), Limits::default()).unwrap_err(),
        Error::MissingByte(0)
    );
    let mut p = pieces();
    p[263] = Piece::Special("<e>".into());
    assert!(Tokenizer::new(p, &rules(), Limits::default()).is_err());
    let mut r = rules();
    r[0].result = 258;
    assert_eq!(
        Tokenizer::new(pieces(), &r, Limits::default()).unwrap_err(),
        Error::Invalid("merge result bytes")
    );
    let mut r = rules();
    r.swap(0, 2);
    assert_eq!(
        Tokenizer::new(pieces(), &r, Limits::default()).unwrap_err(),
        Error::Invalid("merge dependency order")
    );
    let mut r = rules();
    r.push(r[0]);
    assert_eq!(
        Tokenizer::new(pieces(), &r, Limits::default()).unwrap_err(),
        Error::Invalid("duplicate merge pair")
    );
    assert!(Tokenizer::new(pieces(), &rules()[..5], Limits::default()).is_err());
    let t = Tokenizer::new(
        pieces(),
        &rules(),
        Limits {
            max_input_bytes: 4,
            max_output_tokens: 2,
            max_decoded_bytes: 3,
            ..Limits::default()
        },
    )
    .unwrap();
    assert_eq!(
        t.encode("aaaaa", EncodeSpecial::Literal),
        Err(Error::Limit("input bytes"))
    );
    assert_eq!(
        t.encode("xyz", EncodeSpecial::Literal),
        Err(Error::Limit("output tokens"))
    );
    assert_eq!(
        t.decode_bytes(&[259], DecodeSpecial::Skip),
        Err(Error::Limit("decoded bytes"))
    );
    let t = Tokenizer::new(
        pieces(),
        &rules(),
        Limits {
            max_work: 1,
            ..Limits::default()
        },
    )
    .unwrap();
    assert_eq!(
        t.encode("ab", EncodeSpecial::Literal),
        Err(Error::Limit("encoding work"))
    );
    assert!(Tokenizer::new(
        pieces(),
        &rules(),
        Limits {
            max_total_vocab_bytes: 10,
            ..Limits::default()
        }
    )
    .is_err());
}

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
fn strings(v: &mut Vec<u8>, key: &str, values: &[String]) {
    string(v, key);
    u32v(v, 9);
    u32v(v, 8);
    u64v(v, values.len() as u64);
    for s in values {
        string(v, s);
    }
}
fn ints(v: &mut Vec<u8>, key: &str, values: &[u32]) {
    string(v, key);
    u32v(v, 9);
    u32v(v, 4);
    u64v(v, values.len() as u64);
    for &n in values {
        u32v(v, n);
    }
}
fn fixture(model: &str, invalid_hex: bool) -> Vec<u8> {
    let mut v = b"GGUF".to_vec();
    u32v(&mut v, 3);
    u64v(&mut v, 0);
    u64v(&mut v, 5);
    string(&mut v, "aixr.tokenizer.model");
    u32v(&mut v, 8);
    string(&mut v, model);
    let mut hex: Vec<_> = pieces()
        .into_iter()
        .map(|p| match p {
            Piece::Bytes(b) => b
                .iter()
                .map(|x| format!("{x:02x}"))
                .collect::<Vec<_>>()
                .join(""),
            Piece::Special(_) => String::new(),
        })
        .collect();
    if invalid_hex {
        hex[0] = "GG".into();
    }
    strings(&mut v, "aixr.tokenizer.pieces_hex", &hex);
    ints(&mut v, "aixr.tokenizer.special_ids", &[262, 263]);
    strings(
        &mut v,
        "aixr.tokenizer.special_labels",
        &["<e>".into(), "<e><e>".into()],
    );
    let flat: Vec<_> = rules()
        .iter()
        .flat_map(|m| [m.left, m.right, m.result])
        .collect();
    ints(&mut v, "aixr.tokenizer.merges", &flat);
    v
}
#[test]
fn actual_gguf_vocabulary() {
    let raw = fixture("aixr-byte-bpe-v1", false);
    let g = aixr_gguf::parse(&raw, &aixr_gguf::Limits::default()).unwrap();
    let t = from_gguf(&g, Limits::default()).unwrap();
    assert_eq!(t.len(), 264);
    let text = "ab<e><e>é Türkçe";
    let ids = t.encode(text, EncodeSpecial::Recognize).unwrap();
    assert_eq!(&ids[..3], &[256, 263, 260]);
    assert_eq!(t.decode(&ids, DecodeSpecial::Render).unwrap(), text);
    let invalid = fixture("gpt2", false);
    assert_eq!(
        from_gguf(
            &aixr_gguf::parse(&invalid, &Default::default()).unwrap(),
            Limits::default()
        )
        .unwrap_err(),
        Error::Metadata("aixr.tokenizer.model")
    );
    let invalid = fixture("aixr-byte-bpe-v1", true);
    assert_eq!(
        from_gguf(
            &aixr_gguf::parse(&invalid, &Default::default()).unwrap(),
            Limits::default()
        )
        .unwrap_err(),
        Error::Metadata("hex digit")
    );
    for n in 0..raw.len() {
        assert!(aixr_gguf::parse(&raw[..n], &Default::default()).is_err());
    }
}

#[test]
fn executed_tiktoken_reference_golden() {
    let t = make();
    let long = "ab".repeat(70);
    let texts = [
        "abab",
        "aba",
        "aab",
        "aaaaa",
        "baba",
        "é",
        "Türkçe: ç, ğ, İ, ş, ı",
        "你好🌏",
        "e\u{301}",
        "aéa\0\n",
        long.as_str(),
    ];
    let lines: Vec<_> = include_str!("tiktoken-observed.txt").lines().collect();
    assert_eq!(lines.len(), texts.len());
    for (text, line) in texts.into_iter().zip(lines) {
        let expected: Vec<u32> = line
            .trim_matches(['[', ']'])
            .split(", ")
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(t.encode(text, EncodeSpecial::Literal).unwrap(), expected);
    }
}
