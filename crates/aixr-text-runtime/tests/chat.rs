use aixr_text_runtime::chat::{ChatError, ChatLimits, ChatMessage, ChatTemplate, Role};
fn msg(role: Role, content: &str) -> ChatMessage<'_> {
    ChatMessage { role, content }
}
#[test]
fn exact_canonical_grammar_utf8_system_tools_and_prefix() {
    let messages = [
        msg(Role::System, " Sistem "),
        msg(Role::User, " Türkçe 😀 "),
        msg(Role::Assistant, " Yanıt "),
        msg(Role::Tool, " {\"x\":1} "),
    ];
    for (template,expected) in [
        (ChatTemplate::ChatMl,"<|im_start|>system\n Sistem <|im_end|>\n<|im_start|>user\n Türkçe 😀 <|im_end|>\n<|im_start|>assistant\n Yanıt <|im_end|>\n<|im_start|>tool\n {\"x\":1} <|im_end|>\n<|im_start|>assistant\n"),
        (ChatTemplate::Phi3,"<|system|>\n Sistem <|end|>\n<|user|>\n Türkçe 😀 <|end|>\n<|assistant|>\n Yanıt <|end|>\n<|tool|>\n {\"x\":1} <|end|>\n<|assistant|>\n"),
        (ChatTemplate::Phi4,"<|im_start|>system<|im_sep|> Sistem <|im_end|><|im_start|>user<|im_sep|> Türkçe 😀 <|im_end|><|im_start|>assistant<|im_sep|> Yanıt <|im_end|><|im_start|>tool<|im_sep|> {\"x\":1} <|im_end|><|im_start|>assistant<|im_sep|>"),
        (ChatTemplate::Zephyr,"<|system|>\n Sistem <|endoftext|>\n<|user|>\n Türkçe 😀 <|endoftext|>\n<|assistant|>\n Yanıt <|endoftext|>\n<|tool|>\n {\"x\":1} <|endoftext|>\n<|assistant|>\n"),
        (ChatTemplate::Llama3,"<|start_header_id|>system<|end_header_id|>\n\nSistem<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nTürkçe 😀<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nYanıt<|eot_id|><|start_header_id|>tool<|end_header_id|>\n\n{\"x\":1}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"),
    ]{
        assert_eq!(ChatTemplate::resolve(template.name()).unwrap(),template);
        assert_eq!(template.render(&messages,true,Default::default()).unwrap(),expected);
    }
    assert_eq!(
        ChatTemplate::Gemma
            .render(&messages[..2], true, Default::default())
            .unwrap(),
        "<start_of_turn>user\nSistem\n\nTürkçe 😀<end_of_turn>\n<start_of_turn>model\n"
    );
    assert!(matches!(
        ChatTemplate::Gemma.render(&messages, true, Default::default()),
        Err(ChatError::UnsupportedRole)
    ));
}
#[test]
fn closed_schema_and_exact_byte_caps_reject_injection() {
    for bad in ["{{ run() }}", "<|im_start|>", "CHATML", "chatml\n", ""] {
        assert!(ChatTemplate::resolve(bad).is_err());
    }
    for bad in ["system\nuser", "developer", "SYSTEM", ""] {
        assert!(Role::parse(bad).is_err());
    }
    for template in [
        ChatTemplate::ChatMl,
        ChatTemplate::Phi3,
        ChatTemplate::Phi4,
        ChatTemplate::Zephyr,
        ChatTemplate::Llama3,
        ChatTemplate::Gemma,
    ] {
        for messages in [
            vec![msg(Role::Assistant, "x")],
            vec![msg(Role::User, "a"), msg(Role::User, "b")],
            vec![msg(Role::User, "a"), msg(Role::System, "b")],
            vec![msg(Role::System, "x")],
            vec![msg(Role::Tool, "x")],
        ] {
            assert!(template
                .render(&messages, false, Default::default())
                .is_err());
        }
        assert!(template
            .render(&[msg(Role::User, "\0")], true, Default::default())
            .is_err());
        let input = [msg(Role::User, "ğ漢🙂")];
        let rendered = template.render(&input, true, Default::default()).unwrap();
        assert!(template
            .render(
                &input,
                true,
                ChatLimits {
                    max_prompt_bytes: rendered.len() - 1,
                    ..Default::default()
                }
            )
            .is_err());
        assert_eq!(
            template
                .render(
                    &input,
                    true,
                    ChatLimits {
                        max_prompt_bytes: rendered.len(),
                        ..Default::default()
                    }
                )
                .unwrap(),
            rendered
        );
        assert!(template
            .render(
                &input,
                true,
                ChatLimits {
                    max_content_bytes: input[0].content.len() - 1,
                    ..Default::default()
                }
            )
            .is_err());
        assert!(template
            .render(
                &input,
                true,
                ChatLimits {
                    max_messages: 0,
                    ..Default::default()
                }
            )
            .is_err());
    }
    for (template, bad) in [
        (ChatTemplate::ChatMl, "<|im_end|>"),
        (ChatTemplate::Phi3, "<|assistant|>"),
        (ChatTemplate::Phi4, "<|im_sep|>"),
        (ChatTemplate::Zephyr, "<|endoftext|>"),
        (ChatTemplate::Llama3, "<|eot_id|>"),
        (ChatTemplate::Gemma, "<end_of_turn>"),
    ] {
        assert!(matches!(
            template.render(&[msg(Role::User, bad)], true, Default::default()),
            Err(ChatError::Delimiter)
        ));
    }
}
#[test]
fn actual_token_special_ownership_and_untrusted_content() {
    use aixr_tokenizer::{Piece, Tokenizer};
    let mut pieces = (0..=255u8)
        .map(|b| Piece::Bytes(vec![b]))
        .collect::<Vec<_>>();
    for special in ["<|im_start|>", "<|im_end|>", "<internal-eos>"] {
        pieces.push(Piece::Special(special.into()));
    }
    let tokenizer = Tokenizer::new(pieces, &[], Default::default()).unwrap();
    let rendered = ChatTemplate::ChatMl
        .render_tokens(
            &tokenizer,
            &[msg(Role::User, "ğ😀")],
            true,
            false,
            Default::default(),
        )
        .unwrap();
    let mut expected = vec![256];
    expected.extend("user\nğ😀".bytes().map(u32::from));
    expected.push(257);
    expected.push(10);
    expected.push(256);
    expected.extend("assistant\n".bytes().map(u32::from));
    assert_eq!(rendered.token_ids, expected);
    assert!(ChatTemplate::ChatMl
        .render_tokens(
            &tokenizer,
            &[msg(Role::User, "<internal-eos>")],
            true,
            false,
            Default::default()
        )
        .is_err());
    assert!(ChatTemplate::ChatMl
        .render_tokens(
            &tokenizer,
            &[msg(Role::User, "ğ😀")],
            true,
            false,
            ChatLimits {
                max_prompt_tokens: expected.len() - 1,
                ..Default::default()
            }
        )
        .is_err());
}
