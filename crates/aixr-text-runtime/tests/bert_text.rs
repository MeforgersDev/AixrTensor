use aixr_compact_decoder::bert::{BertConfig, BertLimits, BertModel, BertPooling};
use aixr_text_runtime::bert::BertTextEncoder;
use aixr_tokenizer::{Limits, WordPieceOptions, WordPieceTokenizer};

#[test]
#[ignore = "actual pinned Google BERT and vocabulary: AIXR_BERT_TINY and AIXR_BERT_VOCAB"]
fn actual_native_wordpiece_to_pretrained_embedding() {
    let model_bytes = std::fs::read(std::env::var("AIXR_BERT_TINY").unwrap()).unwrap();
    let vocab = std::fs::read_to_string(std::env::var("AIXR_BERT_VOCAB").unwrap()).unwrap();
    let tokenizer = WordPieceTokenizer::new(
        vocab.lines().map(str::to_owned).collect(),
        100,
        "##".into(),
        WordPieceOptions::default(),
        Limits::default(),
    )
    .unwrap();
    let config = BertConfig {
        vocab: 30522,
        width: 128,
        heads: 2,
        intermediate: 512,
        layers: 2,
        max_positions: 512,
        type_vocab: 2,
        layer_norm_epsilon: 1e-12,
        allow_unused_tensors: true,
    };
    let model = BertModel::load(&model_bytes, "bert.", config, BertLimits::default()).unwrap();
    let native = model
        .encode(
            &[101, 7592, 2088, 999, 102],
            &[0; 5],
            &[true; 5],
            BertPooling::Mean,
            true,
        )
        .unwrap();
    let runtime = BertTextEncoder::new(model, tokenizer, 101, 102, 64).unwrap();
    let actual = runtime
        .encode("Hello WORLD!", BertPooling::Mean, true)
        .unwrap();
    assert_eq!(actual.token_ids, [101, 7592, 2088, 999, 102]);
    assert_eq!(
        &"Hello WORLD!"[actual.offsets[1].as_ref().unwrap().bytes.clone()],
        "Hello"
    );
    assert_eq!(actual.encoder.embedding, native.embedding);
    let pair = runtime
        .encode_pair("Hello", Some("world"), BertPooling::Cls, false)
        .unwrap();
    assert_eq!(pair.token_ids, [101, 7592, 102, 2088, 102]);
    assert_eq!(pair.token_types, [0, 0, 0, 1, 1]);
    assert_eq!(pair.offsets[3].as_ref().unwrap().sequence, 1);
    println!("native WordPiece -> pretrained BERT exact 128-wide text embedding, known token IDs and segment offsets");
}
