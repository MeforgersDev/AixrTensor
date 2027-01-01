use aixr_compact_decoder::native_prompt::{
    idefics3::Idefics3Template, marker_splice::MarkerLimits,
};
#[test]
fn row_major_tiles_then_overview_exact_tokens() {
    let labels = [
        "notused",
        "<image>",
        "<fake_token_around_image>",
        "<global-img>",
        "Ċ",
        "ĊĊ",
        "<row_1_col_1>",
        "<row_1_col_2>",
        "<row_2_col_1>",
        "<row_2_col_2>",
        "prefix",
        "suffix",
    ];
    let t = Idefics3Template::from_gpt2_labels(&labels).unwrap();
    let p = t
        .prepare(2, 2, 3, &[10], &[11], MarkerLimits::default())
        .unwrap();
    assert_eq!(p.image_order, [1, 2, 3, 4, 0]);
    assert_eq!(p.marker, 1);
    assert_eq!(
        p.tokens,
        [
            10, 2, 6, 1, 1, 1, 2, 7, 1, 1, 1, 4, 2, 8, 1, 1, 1, 2, 9, 1, 1, 1, 5, 2, 3, 1, 1, 1, 2,
            11
        ]
    );
    assert!(t
        .prepare(2, 3, 3, &[], &[], MarkerLimits::default())
        .is_err());
    assert!(t
        .prepare(1, 1, 3, &[1], &[], MarkerLimits::default())
        .is_err());
    assert!(t
        .prepare(
            1,
            1,
            100,
            &[],
            &[],
            MarkerLimits {
                max_items: 40,
                ..Default::default()
            }
        )
        .is_err());
}
#[test]
#[ignore = "pinned actual SmolVLM GGUF and independent MTMD reference"]
fn actual_smolvlm_vocabulary_template_matches_reference_image_island() {
    let text = std::fs::read(std::env::var("AIXR_SMOL_TEXT").unwrap()).unwrap();
    let g = aixr_gguf::parse(&text, &Default::default()).unwrap();
    let t = Idefics3Template::from_gpt2_gguf(&g).unwrap();
    let raw = std::fs::read(std::env::var("AIXR_MTMD_ACTUAL").unwrap()).unwrap();
    assert!(raw.starts_with(b"AXMTMD01"));
    let mut offset = 8;
    fn word(raw: &[u8], offset: &mut usize) -> usize {
        let n = u32::from_le_bytes(raw[*offset..*offset + 4].try_into().unwrap()) as usize;
        *offset += 4;
        n
    }
    let width = word(&raw, &mut offset);
    let _vocab = word(&raw, &mut offset);
    let n = word(&raw, &mut offset);
    let mut full = Vec::new();
    let mut counts = vec![];
    for _ in 0..n {
        let kind = word(&raw, &mut offset);
        let count = word(&raw, &mut offset);
        if kind == 0 {
            for _ in 0..count {
                full.push(word(&raw, &mut offset));
            }
        } else {
            assert_eq!(kind, 1);
            counts.push(count);
            full.extend(std::iter::repeat_n(t.marker(), count));
            offset += width * count * 4;
        }
    }
    assert_eq!(counts, [64, 64]);
    let island = t
        .prepare(1, 1, 64, &[], &[], MarkerLimits::default())
        .unwrap();
    // Compare exactly the full tokenizer island, excluding caller-specific
    // BOS and subsequent prompt text. Independent MTMD has two media chunks.
    assert!(full
        .windows(island.tokens.len())
        .any(|w| w == island.tokens));
    assert_eq!(island.image_order, [1, 0]);
    println!("Actual pinned SmolVLM tokenizer and MTMD matched {} image-island items exactly, including 128 vector positions.",island.tokens.len());
}
