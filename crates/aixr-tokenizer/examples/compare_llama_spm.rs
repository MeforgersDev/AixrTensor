use aixr_tokenizer::{from_gpt2_gguf, from_llama_gguf, DecodeSpecial, EncodeSpecial};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let executable = args.next().ok_or("comparator")?;
    let file = args.next().ok_or("fixture")?;
    if args.next().is_some() {
        return Err("extra args".into());
    }
    let bytes = std::fs::read(&file)?;
    let gguf = aixr_gguf::parse(&bytes, &Default::default())?;
    let bpe = gguf.metadata.get("tokenizer.ggml.model") == Some(&aixr_gguf::Value::String("gpt2"));
    let t = if bpe {
        from_gpt2_gguf(&gguf, Default::default())?
    } else {
        from_llama_gguf(&gguf, Default::default())?
    };
    let alphabet = [
        "a",
        "b",
        "c",
        "hello",
        "ğüşıİ",
        "😀",
        "漢字",
        "!",
        "?",
        " ",
        "\t",
        "\n",
        "\r\n",
        "<eot>",
        "<s>",
        "</s>",
        "é",
        "e\u{301}",
        "aaa",
        "<unk>",
        "▁",
        "1234",
        "!abc",
        "a1",
        " 12",
        "aaa!",
        "'RE",
        "'re",
        "?\r\n",
        "\tletter",
        "¼",
        "Ⅻ",
        "<eom>",
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|reserved_special_token_0|>",
    ];
    let alphabet = if t.len() > 4096 {
        &alphabet[..]
    } else {
        &alphabet[..alphabet.len() - 6]
    };
    let mut corpus = vec![
        "".to_owned(),
        "abc".into(),
        "hello".into(),
        "abc<eot>hello".into(),
        "  abc  ".into(),
    ];
    corpus.extend(alphabet.iter().map(|x| x.to_string()));
    for seed in 0..256usize {
        corpus.push(
            (0..(seed % 9 + 1))
                .map(|j| alphabet[(seed * 17 + j * 13 + j * j) % alphabet.len()])
                .collect::<String>(),
        );
    }
    let result = std::process::Command::new(executable)
        .arg(file)
        .args(&corpus)
        .output()?;
    if !result.status.success() {
        return Err(format!(
            "reference failed: {}",
            String::from_utf8_lossy(&result.stderr)
        )
        .into());
    }
    let mut token_sequences = 0;
    let mut token_ids = 0;
    let mut piece_count = 0;
    let mut reconstruction_count = 0;
    let mut previous: Option<(usize, u32, Vec<u32>)> = None;
    for line in std::str::from_utf8(&result.stdout)?.lines() {
        let fields = line.split(',').collect::<Vec<_>>();
        if fields[0] == "decoded" {
            let index = fields[1].parse::<usize>()?;
            let flags = fields[2].parse::<u32>()?;
            let (prior_index, prior_flags, ids) =
                previous.take().ok_or("missing predecessor tokens")?;
            assert_eq!((index, flags), (prior_index, prior_flags));
            let bytes = if bpe {
                t.detokenize_reference_bpe(&ids, DecodeSpecial::Render)?
            } else {
                t.detokenize(&ids, DecodeSpecial::Render, true)?
            };
            let hex = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
            if hex != fields[3] {
                return Err(format!(
                    "decoded mismatch index {index} input {:?} flags {flags}: {hex} vs {}",
                    corpus[index], fields[3]
                )
                .into());
            }
            reconstruction_count += 1;
        } else if fields[0] == "piece" {
            let id = fields[1].parse::<u32>()?;
            let bytes = t.decode_bytes(&[id], DecodeSpecial::Render)?;
            let hex = bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
            if hex != fields[2] {
                return Err(format!("piece mismatch {id}: {hex} vs {}", fields[2]).into());
            }
            piece_count += 1;
        } else {
            let index = fields[0].parse::<usize>()?;
            let flags = fields[1].parse::<u32>()?;
            let expected = fields[2..]
                .iter()
                .map(|x| x.parse::<u32>())
                .collect::<Result<Vec<_>, _>>()?;
            let policy = if flags & 2 != 0 {
                EncodeSpecial::Recognize
            } else {
                EncodeSpecial::Literal
            };
            let actual = if bpe {
                t.encode_reference_bpe(&corpus[index], flags & 1 != 0, flags & 2 != 0)?
            } else if flags & 1 != 0 {
                t.encode_with_model_specials(&corpus[index], policy)?
            } else {
                t.encode(&corpus[index], policy)?
            };
            if expected != actual {
                return Err(format!(
                    "token mismatch input {:?} flags {flags}: {actual:?} vs {expected:?}",
                    corpus[index]
                )
                .into());
            }
            token_sequences += 1;
            token_ids += actual.len();
            previous = Some((index, flags, actual));
        }
    }
    if token_sequences != corpus.len() * 4
        || piece_count != t.len()
        || reconstruction_count != token_sequences
    {
        return Err("incomplete comparator rows".into());
    }
    println!("actual pinned llama.cpp native vocabulary exact sequences={token_sequences} token_ids={token_ids} pieces={piece_count} reconstructed_sequences={reconstruction_count}");
    Ok(())
}
