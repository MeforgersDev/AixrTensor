use aixr_tokenizer::{
    DecodeSpecial, EncodeSpecial, Limits, Piece, Tokenizer, WordPieceOptions, WordPieceToken,
    WordPieceTokenizer,
};
fn model() -> (Vec<Piece>, Vec<Option<f64>>) {
    let mut pieces = (0..=255).map(|b| Piece::Bytes(vec![b])).collect::<Vec<_>>();
    let mut scores = vec![Some(-3.); 256];
    for (p, s) in [
        (b"ab".as_slice(), -2.),
        (b"aba".as_slice(), -5.),
        (b"ba".as_slice(), -1.),
        (b"aa".as_slice(), -3.),
        (b"bb".as_slice(), -2.),
    ] {
        pieces.push(Piece::Bytes(p.to_vec()));
        scores.push(Some(s));
    }
    pieces.push(Piece::Special("<stop>".into()));
    scores.push(None);
    (pieces, scores)
}
fn exhaustive(bytes: &[u8], pieces: &[Piece], scores: &[Option<f64>]) -> (f64, Vec<u32>) {
    if bytes.is_empty() {
        return (0., vec![]);
    }
    let mut best = None;
    for (i, p) in pieces.iter().enumerate() {
        if let Piece::Bytes(p) = p {
            if bytes.starts_with(p) {
                let (tail, mut ids) = exhaustive(&bytes[p.len()..], pieces, scores);
                ids.insert(0, i as u32);
                let candidate = (tail + scores[i].unwrap(), ids);
                if best.as_ref().is_none_or(|(s, ids): &(f64, Vec<u32>)| {
                    candidate.0 > *s || (candidate.0 == *s && candidate.1 < *ids)
                }) {
                    best = Some(candidate);
                }
            }
        }
    }
    best.unwrap()
}
#[test]
fn weighted_unigram_matches_exhaustive_segmentation() {
    let (pieces, scores) = model();
    let tok = Tokenizer::new_unigram(pieces.clone(), scores.clone(), Limits::default()).unwrap();
    let mut count = 0;
    for n in 0..=9 {
        for bits in 0..(1 << n) {
            let raw = (0..n)
                .map(|i| if bits & (1 << i) == 0 { b'a' } else { b'b' })
                .collect::<Vec<_>>();
            let (_, expected) = exhaustive(&raw, &pieces, &scores);
            let got = tok.encode_bytes(&raw, EncodeSpecial::Literal).unwrap();
            assert_eq!(got, expected);
            assert_eq!(tok.decode_bytes(&got, DecodeSpecial::Reject).unwrap(), raw);
            count += 1;
        }
    }
    let text = "é\0☃";
    let ids = tok.encode(text, EncodeSpecial::Literal).unwrap();
    assert_eq!(tok.decode(&ids, DecodeSpecial::Reject).unwrap(), text);
    assert!(tok.encode("a<stop>b", EncodeSpecial::Reject).is_err());
    let ids = tok.encode("a<stop>b", EncodeSpecial::Recognize).unwrap();
    assert!(ids.contains(&261));
    println!("unigram exhaustive score/path oracle {count} cases");
}
#[test]
fn unigram_rejects_nonfinite_scores_and_work_overrun() {
    let (pieces, mut scores) = model();
    scores[0] = Some(f64::NAN);
    assert!(Tokenizer::new_unigram(pieces.clone(), scores, Limits::default()).is_err());
    let (_, scores) = model();
    let t = Tokenizer::new_unigram(
        pieces,
        scores,
        Limits {
            max_work: 3,
            ..Limits::default()
        },
    )
    .unwrap();
    assert!(t.encode("abab", EncodeSpecial::Literal).is_err());
}
#[test]
fn wordpiece_normalized_offsets_and_atomic_unknown() {
    let v = [
        "[UNK]", "hello", "world", "##s", "!", "中", "文", "i", "##x", "e", "##a", "a",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let t = WordPieceTokenizer::new(
        v,
        0,
        "##".into(),
        WordPieceOptions {
            strip_combining_marks: true,
            ..WordPieceOptions::default()
        },
        Limits::default(),
    )
    .unwrap();
    let input = "HELLO worlds! 中文 İx e\u{301} xyz";
    let got = t.encode(input).unwrap();
    let expected = [
        (1, "HELLO"),
        (2, "world"),
        (3, "s"),
        (4, "!"),
        (5, "中"),
        (6, "文"),
        (7, "İ"),
        (8, "x"),
        (9, "e"),
        (0, "xyz"),
    ];
    assert_eq!(got.len(), expected.len());
    for (g, (id, part)) in got.iter().zip(expected) {
        assert_eq!(g.id, id);
        assert_eq!(&input[g.bytes.clone()], part);
    }
    assert_eq!(
        t.encode("axz").unwrap(),
        vec![WordPieceToken { id: 0, bytes: 0..3 }]
    );
    assert_eq!(t.decode(&[1, 2, 3, 4]).unwrap(), "hello worlds !");
}
