mod support;
use aixr_text_session::{Budget, CfgGrammar, CfgLimits, CfgSession, Engine, Limits, Status};
#[test]
fn exhaustive_balanced_and_nullable_left_recursive() {
    let grammar = CfgGrammar::from_gbnf(
        r#"root ::= root "(" root ")" | """#,
        "root",
        CfgLimits::default(),
    )
    .unwrap();
    let mut cases = 0;
    for n in 0..=11 {
        for bits in 0..(1 << n) {
            let bytes = (0..n)
                .map(|i| if bits & (1 << i) == 0 { b'(' } else { b')' })
                .collect::<Vec<_>>();
            let mut depth = 0i32;
            let mut valid = true;
            for b in &bytes {
                depth += if *b == b'(' { 1 } else { -1 };
                if depth < 0 {
                    valid = false;
                }
            }
            assert_eq!(
                grammar.accepts(&bytes).unwrap(),
                valid && depth == 0,
                "{bytes:?}"
            );
            cases += 1;
        }
    }
    println!("cfg independent exhaustive Dyck oracle {cases} cases");
}
#[test]
fn recursive_json_like_and_utf8_quantifiers() {
    let g = CfgGrammar::from_gbnf(
        r#"
root ::= ws value ws
value ::= "[" ws (value (ws "," ws value)*)? ws "]" | "true" | "false" | number | "\"é\""
number ::= "-"? [0-9]+
ws ::= [ \t\n\r]*
"#,
        "root",
        CfgLimits::default(),
    )
    .unwrap();
    for text in ["[]", "[[1,2], true, -4]", " [\"é\",false,[0]] "] {
        assert!(g.accepts(text.as_bytes()).unwrap(), "{text}");
    }
    for text in ["[", "[true,]", "[1 false]", "[[0]", "tru", "[\"x\"]"] {
        assert!(!g.accepts(text.as_bytes()).unwrap(), "{text}");
    }
    let g = CfgGrammar::from_gbnf("root ::= \"é\"", "root", CfgLimits::default()).unwrap();
    let s = g.start().unwrap();
    let t = s.try_piece(&[195]).unwrap().unwrap();
    assert!(!t.accepted());
    assert_eq!(s.consumed_bytes(), 0);
    assert!(t.try_piece(b"x").unwrap().is_none());
    assert!(t.try_piece(&[169]).unwrap().unwrap().accepted());
}
#[test]
fn dead_rules_ambiguity_and_limits_fail_closed() {
    let g = CfgGrammar::from_gbnf(
        "root ::= dead | \"a\"\ndead ::= \"b\" dead",
        "root",
        CfgLimits::default(),
    )
    .unwrap();
    assert!(g.start().unwrap().try_piece(b"b").unwrap().is_none());
    assert!(CfgGrammar::from_gbnf("root ::= root", "root", CfgLimits::default()).is_err());
    for malformed in [
        "root ::= missing",
        "root ::= [z-a]",
        "root ::= (\"a\"",
        "root ::= [é-a]",
        "root ::= \"\\q\"",
        "root ::= \"a\"{2,1}",
    ] {
        assert!(
            CfgGrammar::from_gbnf(malformed, "root", CfgLimits::default()).is_err(),
            "{malformed}"
        );
    }
    let g = CfgGrammar::from_gbnf(
        "root ::= \"a\"+",
        "root",
        CfgLimits {
            max_input_bytes: 2,
            ..CfgLimits::default()
        },
    )
    .unwrap();
    let s = g.start().unwrap();
    assert!(s.try_piece(b"aaa").is_err());
    assert_eq!(s.consumed_bytes(), 0);
}
#[test]
fn actual_native_session_masks_multi_byte_and_stop() {
    let model = support::fixture(256, support::EOS, 259);
    let e = Engine::load(&model, Limits::default()).unwrap();
    let g = CfgGrammar::from_gbnf("root ::= \"ab\"", "root", CfgLimits::default()).unwrap();
    let mut s = CfgSession::new(
        e.start_tokens(
            &[34],
            Budget {
                max_new_tokens: 6,
                max_new_bytes: 8,
            },
        )
        .unwrap(),
        &g,
    )
    .unwrap();
    let mask = s.allowed_mask().unwrap();
    assert!(mask[97]);
    assert!(mask[256]);
    assert!(!mask[120]);
    assert!(!mask[support::EOS as usize]);
    assert_eq!(s.step().unwrap(), Some(256));
    assert_eq!(s.generated_bytes(), b"ab");
    assert!(s.accepted());
    assert_eq!(s.run().unwrap(), Status::Eos);
    assert_eq!(s.generated(), [256, support::EOS]);
    let g = CfgGrammar::from_gbnf(
        "root ::= \"ab\"",
        "root",
        CfgLimits {
            max_candidate_work: 1,
            ..CfgLimits::default()
        },
    )
    .unwrap();
    let mut s = CfgSession::new(
        e.start_tokens(
            &[34],
            Budget {
                max_new_tokens: 6,
                max_new_bytes: 8,
            },
        )
        .unwrap(),
        &g,
    )
    .unwrap();
    assert!(s.step().is_err());
    assert!(s.generated().is_empty());
}

#[test]
fn typed_json_schema_and_strict_utf8() {
    use aixr_text_session::JsonGrammarSchema as J;
    let schema = J::Object(vec![
        ("kind".into(), J::StringEnum(vec!["a".into(), "é".into()])),
        (
            "items".into(),
            J::Array {
                items: Box::new(J::Integer),
                min: 1,
                max: 3,
            },
        ),
    ]);
    let g = CfgGrammar::from_json_schema(&schema, CfgLimits::default()).unwrap();
    for s in [
        r#"{"kind":"a","items":[1]}"#,
        r#" { "kind": "é", "items":[0,-20,33] } "#,
    ] {
        assert!(g.accepts(s.as_bytes()).unwrap(), "{s}");
    }
    for s in [
        r#"{"kind":"x","items":[1]}"#,
        r#"{"kind":"a","items":[]}"#,
        r#"{"kind":"a","items":[1,2,3,4]}"#,
        r#"{"kind":"a","items":[1.2]}"#,
        r#"{"items":[1],"kind":"a"}"#,
        r#"{"kind":"a","items":[1],"x":true}"#,
    ] {
        assert!(!g.accepts(s.as_bytes()).unwrap(), "{s}");
    }
    let g = CfgGrammar::from_json_schema(&J::Any, CfgLimits::default()).unwrap();
    for s in [
        r#"{"x":[null,true,{"é":"😀"}],"n":-1.2e+3}"#,
        r#""\u0041""#,
        r#""\"""#,
    ] {
        assert!(g.accepts(s.as_bytes()).unwrap(), "{s}");
    }
    for b in [
        b"01".as_slice(),
        b"1.".as_slice(),
        b"[1,]".as_slice(),
        &[b'"', 0xc0, 0x80, b'"'],
        &[b'"', 0xed, 0xa0, 0x80, b'"'],
    ] {
        assert!(!g.accepts(b).unwrap(), "{b:?}");
    }
}

#[test]
fn unicode_scalar_ranges_and_quantifiers() {
    let samples = [
        0x1, 0x30, 0x7f, 0x80, 0xff, 0x100, 0x7ff, 0x800, 0xd7ff, 0xe000, 0xffff, 0x10000,
        0x10ffff, 0x1f600, 0x1f64f, 0x1f680, 0x3041, 0x30a0, 0xe9, 0xf1,
    ];
    let mut checks = 0;
    for lo in samples {
        for hi in samples {
            if lo > hi {
                continue;
            }
            let grammar = CfgGrammar::from_gbnf(
                &format!("root ::= [\\U{lo:08x}-\\U{hi:08x}]"),
                "root",
                CfgLimits::default(),
            )
            .unwrap();
            for cp in samples {
                let c = char::from_u32(cp).unwrap();
                let mut b = [0; 4];
                assert_eq!(
                    grammar.accepts(c.encode_utf8(&mut b).as_bytes()).unwrap(),
                    lo <= cp && cp <= hi
                );
                checks += 1;
            }
        }
    }
    let g = CfgGrammar::from_gbnf(r#"root ::= [^é😀]{1,3}"#, "root", CfgLimits::default()).unwrap();
    for x in ["a", "汉", "ह日", "日本語", "😀", "é", "abé", "", "abcd"] {
        assert_eq!(
            g.accepts(x.as_bytes()).unwrap(),
            (1..=3).contains(&x.chars().count()) && !x.contains(['é', '😀'])
        );
    }
    let g = CfgGrammar::from_gbnf(
        "root ::= (\n  \"a\" # comment\n  | \"b\"\n ){2,}\n",
        "root",
        CfgLimits::default(),
    )
    .unwrap();
    for x in ["aa", "ab", "ba", "baba"] {
        assert!(g.accepts(x.as_bytes()).unwrap());
    }
    for x in ["", "a", "abc"] {
        assert!(!g.accepts(x.as_bytes()).unwrap());
    }
    let g = CfgGrammar::from_gbnf(r#"root ::= .{1}"#, "root", CfgLimits::default()).unwrap();
    for x in [
        [0xed, 0xa0, 0x80],
        [0xe0, 0x80, 0x80],
        [0xf5, 0x80, 0x80],
        [0xc0, 0x80, 0x80],
    ] {
        assert!(!g.accepts(&x).unwrap());
    }
    let s = g.start().unwrap();
    let s = s.try_piece(&[0xf0, 0x9f]).unwrap().unwrap();
    assert!(!s.accepted());
    assert!(s.try_piece(&[0x98, 0x80]).unwrap().unwrap().accepted());
    println!("Unicode interval oracle: {checks} scalar comparisons and strict UTF-8 prefix checks");
}

#[test]
fn optional_conservative_piece_mode_preserves_full_scalar_language() {
    use aixr_text_session::CfgMaskMode;
    let g =
        CfgGrammar::from_gbnf(r#"root ::= [^é😀] | "😀!""#, "root", CfgLimits::default()).unwrap();
    let native = g.start().unwrap();
    let strict = g
        .start_with_mask_mode(CfgMaskMode::LlamaConservativeNegation)
        .unwrap();
    assert!(native.try_piece(&[0xc3]).unwrap().is_some());
    assert!(strict.try_piece(&[0xc3]).unwrap().is_none());
    assert!(strict
        .try_piece("è".as_bytes())
        .unwrap()
        .unwrap()
        .accepted());
    assert!(strict.try_piece("é".as_bytes()).unwrap().is_none());
    // Positive alternative keeps its own viable path despite an excluded
    // candidate in the negative class.
    let strict = strict.try_piece(&[0xf0, 0x9f]).unwrap().unwrap();
    assert!(strict.try_piece(&[0x98, 0x81]).unwrap().is_none());
    assert!(strict
        .try_piece(&[0x98, 0x80, b'!'])
        .unwrap()
        .unwrap()
        .accepted());
    assert!(g.accepts("😁".as_bytes()).unwrap());
    assert!(g.accepts("😀!".as_bytes()).unwrap());
}
