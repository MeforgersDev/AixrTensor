use aixr_text_session::{CfgGrammar, CfgLimits, CfgMaskMode, JsonGrammarSchema as J};
use std::{
    io::Write,
    process::{Command, Stdio},
};
fn hex(b: &[u8]) -> String {
    if b.is_empty() {
        return "-".into();
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}
#[test]
#[ignore = "requires pinned llama.cpp grammar reference executable"]
fn actual_llama_cfg_token_piece_masks() {
    run(CfgMaskMode::ExactPrefix, 74);
    run(CfgMaskMode::LlamaConservativeNegation, 0);
}
fn run(mode: CfgMaskMode, expected_divergences: usize) {
    let reference = std::env::var("AIXR_GRAMMAR_REFERENCE").expect("reference executable");
    let cases: [(&str, &[&[u8]]); 7] = [
        (
            r#"root ::= "(" root ")" root | """#,
            &[b"", b"(", b"((", b"()", b"(()", b"(())", b"()()"],
        ),
        (
            r#"root ::= [\u00e0-\u00ff\U0001f600-\U0001f64f]{1,3}"#,
            &[
                b"",
                "é".as_bytes(),
                "😀".as_bytes(),
                "é😀".as_bytes(),
                &[0xc3],
                &[0xf0, 0x9f],
            ],
        ),
        (
            r#"root ::= [^é😀]{0,3}"#,
            &[
                b"",
                b"a",
                "中".as_bytes(),
                "日本語".as_bytes(),
                &[0xe4],
                &[0xf0, 0x9f],
            ],
        ),
        (
            "root ::= (\n \"a\"\n | \"b\" # inline\n ) {1,3}\n",
            &[b"", b"a", b"ab", b"abb"],
        ),
        (
            r#"root ::= "[" ws (value (ws "," ws value)*)? ws "]"
value ::= "true" | "null" | [0-9]{1,3} | "[" ws (value (ws "," ws value)*)? ws "]"
ws ::= [ \t\n]*
"#,
            &[
                b"", b"[", b"[1", b"[1,", b"[true", b"[[", b"[[1]", b"[]", b"[null, ",
            ],
        ),
        (
            r#"root ::= [\x01-\u00e8\u00ea-\U0001f5ff\U0001f601-\U0010ffff]{0,3}"#,
            &[
                b"",
                b"a",
                "中".as_bytes(),
                "日本語".as_bytes(),
                &[0xe4],
                &[0xf0, 0x9f],
            ],
        ),
        (
            r#"root ::= ws "{" ws "\"kind\"" ws ":" ws ("\"a\"" | "\"é\"") ws "," ws "\"items\"" ws ":" ws "[" ws jint (ws "," ws jint){0,2} ws "]" ws "}" ws
ws ::= [ \t\n\r]*
jint ::= "-"? ("0" | [1-9] [0-9]*)
"#,
            &[
                b"",
                b"{",
                b"{\"kind\":",
                b"{\"kind\":\"a\",",
                b"{\"kind\":\"a\",\"items\":[",
                b"{\"kind\":\"a\",\"items\":[1",
                b"{\"kind\":\"a\",\"items\":[1,2,3]}",
                b"{\"kind\":\"x\"",
            ],
        ),
    ];
    let pieces: Vec<Vec<u8>> = [
        b"".as_slice(),
        b"a",
        b"b",
        b"(",
        b")",
        b"()",
        b"(()",
        b"[",
        b"]",
        b"[1]",
        b",",
        b" ",
        b"true",
        b"null",
        b"1",
        b"123",
        b"1234",
        "é".as_bytes(),
        "è".as_bytes(),
        "😀".as_bytes(),
        "😁".as_bytes(),
        "中".as_bytes(),
        "日本".as_bytes(),
        &[0xc3],
        &[0xa9],
        &[0xa8],
        &[0xf0, 0x9f],
        &[0x98, 0x80],
        &[0x98, 0x81],
        &[0xb8, 0xad],
        &[0xe4],
    ]
    .iter()
    .map(|x| x.to_vec())
    .collect();
    let mut checks = 0;
    let mut split = 0;
    let mut divergences = 0;
    for (case, (grammar, prefixes)) in cases.into_iter().enumerate() {
        let g = if case == 6 {
            CfgGrammar::from_json_schema(
                &J::Object(vec![
                    ("kind".into(), J::StringEnum(vec!["a".into(), "é".into()])),
                    (
                        "items".into(),
                        J::Array {
                            items: Box::new(J::Integer),
                            min: 1,
                            max: 3,
                        },
                    ),
                ]),
                CfgLimits::default(),
            )
            .unwrap()
        } else {
            CfgGrammar::from_gbnf(grammar, "root", CfgLimits::default()).unwrap()
        };
        let mut candidates = pieces.clone();
        if case == 6 {
            candidates.extend(
                [
                    b"{".as_slice(),
                    b"\"kind\"",
                    b":",
                    b"\"a\"",
                    b"\"items\"",
                    b"}",
                    b"-",
                    b"0",
                    b"01",
                    b"1,2,3]}",
                    b"1,2,3,4",
                    b"]}",
                ]
                .iter()
                .map(|p| p.to_vec()),
            );
        }
        let mut child = Command::new(&reference)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut input = format!("{}\n", hex(grammar.as_bytes()));
        let mut expected = Vec::new();
        for prefix in prefixes {
            // Whole prefix and per-byte fragments. Valid partial semantic
            // differences are exposed rather than coercing either engine.
            for fragments in [false, true] {
                let mut s = g.start_with_mask_mode(mode).unwrap();
                let mut live = true;
                let parts = if fragments {
                    prefix.iter().map(std::slice::from_ref).collect::<Vec<_>>()
                } else {
                    vec![*prefix]
                };
                for part in &parts {
                    if part.is_empty() {
                        continue;
                    }
                    match s.try_piece(part).unwrap() {
                        Some(next) => s = next,
                        None => {
                            live = false;
                            break;
                        }
                    }
                }
                let prefix_wire = if parts.is_empty() {
                    "-".to_owned()
                } else {
                    parts.iter().map(|p| hex(p)).collect::<Vec<_>>().join(",")
                };
                for p in &candidates {
                    input.push_str(&format!("{prefix_wire} {}\n", hex(p)));
                    let out = if !live {
                        (-1, -1)
                    } else if p.is_empty() {
                        let b = i32::from(s.accepted());
                        (b, b)
                    } else {
                        match s.try_piece(p).unwrap() {
                            Some(next) => (1, i32::from(next.accepted())),
                            None => (0, 0),
                        }
                    };
                    expected.push((out, prefix_wire.clone(), hex(p)));
                    if fragments {
                        split += 1;
                    }
                }
            }
        }
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success(), "reference failed {grammar}");
        let stdout = String::from_utf8(output.stdout).unwrap();
        let rows: Vec<_> = stdout.lines().collect();
        assert_eq!(rows.len(), expected.len());
        for (row, (out, prefix, piece)) in rows.iter().zip(expected) {
            let got: Vec<i32> = row.split_whitespace().map(|x| x.parse().unwrap()).collect();
            if got != [out.0, out.1] {
                assert_eq!(
                    case, 2,
                    "unanticipated reference mismatch {grammar} {prefix} {piece} {got:?} {out:?}"
                );
                let strict_partial = matches!(prefix.as_str(), "f09f" | "f0,9f") && got == [-1, -1];
                let strict_candidate =
                    matches!(prefix.as_str(), "-" | "61" | "e4b8ad" | "e4,b8,ad")
                        && matches!(piece.as_str(), "c3" | "f09f")
                        && got == [0, 0]
                        && out == (1, 0);
                assert!(
                    strict_partial || strict_candidate,
                    "unexpected negative-class mismatch {prefix} {piece} {got:?} {out:?}"
                );
                divergences += 1;
            }
            checks += 1;
        }
    }
    assert_eq!(divergences, expected_divergences);
    println!("Actual pinned llama.cpp {mode:?} piece mask/accept: {checks} comparisons ({split} fragmented-prefix cases), {} exact; {divergences} documented negative-class conservative UTF8 differences",checks-divergences);
}
