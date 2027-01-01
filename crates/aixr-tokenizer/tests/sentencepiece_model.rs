use aixr_tokenizer::{sentencepiece_model::SentencePieceModel, Limits};
use std::{
    io::Write,
    process::{Command, Stdio},
};
fn run(exe: &str, model: &str, args: &[&str], input: &str) -> Vec<String> {
    let mut child = Command::new(exe)
        .arg(format!("--model={model}"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let input = input.to_owned();
    let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .split_terminator('\n')
        .map(str::to_owned)
        .collect()
}
fn run_offsets(exe: &str, model: &str, input: &str) -> Vec<String> {
    let mut child = Command::new(exe)
        .arg(model)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let input = input.to_owned();
    let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .split_terminator('\n')
        .map(str::to_owned)
        .collect()
}
#[test]
fn malformed_proto_rejects() {
    let l = Limits::default();
    for b in [
        vec![],
        vec![0],
        vec![10, 99],
        vec![10, 128],
        vec![10, 2, 0, 0],
        vec![0xff; 12],
        vec![15, 0],
        vec![10, 1, 0],
    ] {
        assert!(SentencePieceModel::load(&b, l).is_err(), "{b:?}");
    }
}
#[test]
#[ignore = "requires pinned SentencePiece CLI and official T5 ModelProto"]
fn official_t5_same_model_cli() {
    let path = std::env::var("AIXR_SPM_MODEL").unwrap();
    let encode = std::env::var("AIXR_SPM_ENCODE").unwrap();
    let decode = std::env::var("AIXR_SPM_DECODE").unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let model = SentencePieceModel::load(&bytes, Limits::default()).unwrap();
    assert!(model.pieces().len() >= 32000);
    println!("settings {:?}", model.settings());
    let words = [
        "Hello",
        "world",
        "  ",
        "\t",
        "İstanbul",
        "Çağrı",
        "Eskişehir",
        "ş",
        "I\u{307}",
        "é",
        "e\u{301}",
        "Cafe\u{301}",
        "Ⅳ",
        "１２３",
        "ｶﾀｶﾅ",
        "中文",
        "にほんご",
        "안녕하세요",
        "مرحبا",
        "Привет",
        "😀",
        "🦊🦄",
        "👨‍👩‍👧",
        "a\u{200b}b",
        "a\u{00a0}b",
        "a\u{202f}b",
        "ﬁ",
        "ﬃ",
        "½",
        "㍑",
        "가",
        "a▁b",
        "\u{3000}",
        "<unk>",
        "</s>",
        "\u{0001}",
        "\u{200d}",
        "",
        "مرحبا بالعالم",
        "a   b",
        "İyi günler!",
    ];
    let mut lines = vec![String::new(), " ".to_string(), "\t\t".to_string()];
    for (i, w) in words.iter().enumerate() {
        lines.push(w.to_string());
        lines.push(format!("  {w}\t"));
        for (j, v) in words.iter().enumerate() {
            if (i * 7 + j * 11) % 3 == 0 {
                lines.push(format!("{w} {v}"));
                lines.push(format!("{w}{v}"));
            }
        }
    }
    let input = format!("{}\n", lines.join("\n"));
    let expected = run(&encode, &path, &["--output_format=id"], &input);
    assert_eq!(expected.len(), lines.len());
    let mut count = 0;
    for (i, text) in lines.iter().enumerate() {
        let actual = model.encode(text).unwrap();
        let ids = expected[i]
            .split_whitespace()
            .map(|s| s.parse::<u32>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            actual,
            ids,
            "case {i} {text:?}, normalized {:?}",
            model.normalize(text)
        );
        count += ids.len();
    }
    if let Ok(offsets) = std::env::var("AIXR_SPM_OFFSETS") {
        let reference = run_offsets(&offsets, &path, &input);
        assert_eq!(reference.len(), lines.len());
        let mut offset_count = 0;
        for (i, text) in lines.iter().enumerate() {
            let actual = model
                .encode_with_offsets(text)
                .unwrap()
                .into_iter()
                .map(|p| format!("{}:{}:{}", p.id, p.begin, p.end))
                .collect::<Vec<_>>()
                .join(" ");
            assert_eq!(
                actual,
                reference[i],
                "offset case {i} {text:?}, normalized {:?}",
                model.normalize(text)
            );
            offset_count += reference[i].split_whitespace().count() * 2;
        }
        println!("{offset_count} original UTF-8 byte offsets exact");
    }
    let decoded = run(
        &decode,
        &path,
        &["--input_format=id"],
        &format!("{}\n", expected.join("\n")),
    );
    assert_eq!(decoded.len(), lines.len());
    for (i, exp) in expected.iter().enumerate() {
        let ids = exp
            .split_whitespace()
            .map(|s| s.parse::<u32>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            model.decode(&ids).unwrap(),
            decoded[i],
            "decode case {i} {:?}",
            lines[i]
        );
    }
    println!(
        "official SentencePiece CLI {} lines, {} exact token IDs, {} decoded UTF-8 outputs",
        lines.len(),
        count,
        decoded.len()
    );
}
fn varint(mut x: u64) -> Vec<u8> {
    let mut out = vec![];
    while x >= 128 {
        out.push(x as u8 | 128);
        x >>= 7;
    }
    out.push(x as u8);
    out
}
fn field_int(out: &mut Vec<u8>, f: u32, x: u64) {
    out.extend(varint(u64::from(f) << 3));
    out.extend(varint(x));
}
fn field_bytes(out: &mut Vec<u8>, f: u32, x: &[u8]) {
    out.extend(varint((u64::from(f) << 3) | 2));
    out.extend(varint(x.len() as u64));
    out.extend(x);
}
fn add_piece(out: &mut Vec<u8>, s: &str, score: f32, kind: u32) {
    let mut p = vec![];
    field_bytes(&mut p, 1, s.as_bytes());
    p.push(21);
    p.extend(score.to_le_bytes());
    field_int(&mut p, 3, u64::from(kind));
    field_bytes(out, 1, &p);
}
fn synthetic_model(fallback: bool) -> Vec<u8> {
    let mut out = vec![];
    for (s, score, kind) in [
        ("<unk>", 0., 2),
        ("<s>", 0., 3),
        ("</s>", 0., 3),
        ("▁", -1., 1),
        ("a", -2., 1),
        ("b", -2., 1),
        ("ab", -1., 1),
        ("<z>", 0., 4),
    ] {
        add_piece(&mut out, s, score, kind);
    }
    if fallback {
        for b in 0..=255 {
            add_piece(&mut out, &format!("<0x{b:02X}>"), 0., 6);
        }
    }
    let mut trainer = vec![];
    field_int(&mut trainer, 35, u64::from(fallback));
    field_bytes(&mut out, 2, &trainer);
    let mut norm = vec![];
    field_bytes(&mut norm, 1, b"identity");
    field_bytes(&mut out, 3, &norm);
    out
}
#[test]
fn protobuf_options_budget_unknown_byte_and_user() {
    for fallback in [false, true] {
        let raw = synthetic_model(fallback);
        let m = SentencePieceModel::load(&raw, Limits::default()).unwrap();
        assert_eq!(m.normalize("  ab  ").unwrap(), "▁ab");
        assert_eq!(m.encode("  ab  ").unwrap(), vec![3, 6]);
        assert_eq!(m.encode("<z>").unwrap(), vec![3, 7]);
        assert_eq!(m.decode(&[1, 3, 6, 2]).unwrap(), "ab");
        if fallback {
            let ids = m.encode("🦊").unwrap();
            assert_eq!(ids, vec![3, 8 + 0xf0, 8 + 0x9f, 8 + 0xa6, 8 + 0x8a]);
            assert_eq!(m.decode(&ids).unwrap(), "🦊");
        } else {
            assert_eq!(m.encode("🦊😀").unwrap(), vec![3, 0]);
            assert_eq!(m.decode(&[3, 0]).unwrap(), " ⁇ ");
        }
        assert!(m.decode(&[999999]).is_err());
        let small = SentencePieceModel::load(
            &raw,
            Limits {
                max_work: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(small.encode("ab").is_err());
        let mut bad = raw.clone();
        field_bytes(&mut bad, 2, &[]);
        assert!(SentencePieceModel::load(&bad, Limits::default()).is_err());
        let mut bad = raw.clone();
        field_bytes(&mut bad, 5, &[]);
        assert!(SentencePieceModel::load(&bad, Limits::default()).is_err());
        let truncated = &raw[..raw.len() - 1];
        assert!(SentencePieceModel::load(truncated, Limits::default()).is_err());
    }
}
