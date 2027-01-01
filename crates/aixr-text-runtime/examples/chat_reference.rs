use aixr_text_runtime::chat::{ChatMessage, ChatTemplate, Role};
fn message(role: Role, content: &str) -> ChatMessage<'_> {
    ChatMessage { role, content }
}
fn label(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let comparator = args.next().ok_or("comparator")?;
    let fixture = args.next().ok_or("fixture")?;
    let bytes = std::fs::read(&fixture)?;
    let gguf = aixr_gguf::parse(&bytes, &Default::default())?;
    let tokenizer =
        if gguf.metadata.get("tokenizer.ggml.model") == Some(&aixr_gguf::Value::String("gpt2")) {
            aixr_tokenizer::from_gpt2_gguf(&gguf, Default::default())?
        } else {
            aixr_tokenizer::from_llama_gguf(&gguf, Default::default())?
        };
    let inputs = [
        "",
        "hello",
        " Türkçe  ",
        "漢字😀",
        " a\r\nb\t",
        "é e\u{301}",
        "{{ literal }}",
        "{\"key\":false}",
        "   ",
        "? 1234",
    ];
    let mut cases = Vec::new();
    for template in [
        ChatTemplate::ChatMl,
        ChatTemplate::Phi3,
        ChatTemplate::Phi4,
        ChatTemplate::Zephyr,
        ChatTemplate::Llama3,
        ChatTemplate::Gemma,
    ] {
        for seed in 0..20 {
            let user = message(Role::User, inputs[(seed * 3) % inputs.len()]);
            let system = message(Role::System, inputs[(seed + 1) % inputs.len()]);
            let assistant = message(Role::Assistant, inputs[(seed * 7 + 1) % inputs.len()]);
            let next = message(Role::User, inputs[(seed + 4) % inputs.len()]);
            let tool = message(Role::Tool, inputs[(seed + 5) % inputs.len()]);
            let messages = match seed % 5 {
                0 => vec![user],
                1 => vec![system, user],
                2 => vec![user, assistant, next],
                3 if template != ChatTemplate::Gemma => vec![system, user, assistant, tool],
                3 => vec![system, user, assistant, next],
                _ => vec![system, user, assistant],
            };
            let add = messages.last().unwrap().role != Role::Assistant && seed % 2 == 0;
            cases.push((template, messages, add));
        }
    }
    let mut count = 0;
    let mut total_bytes = 0;
    let mut ids = 0;
    // Bound OS argument size even with long corpus.
    for chunk in cases.chunks(30) {
        let mut cmd = std::process::Command::new(&comparator);
        cmd.arg(&fixture);
        for (template, messages, add) in chunk {
            cmd.arg(template.name())
                .arg(if *add { "1" } else { "0" })
                .arg(messages.len().to_string());
            for m in messages {
                cmd.arg(label(m.role)).arg(m.content);
            }
        }
        let result = cmd.output()?;
        if !result.status.success() {
            return Err(format!(
                "reference failed: {}",
                String::from_utf8_lossy(&result.stderr)
            )
            .into());
        }
        let text = std::str::from_utf8(&result.stdout)?;
        assert_eq!(text.lines().count(), chunk.len());
        for ((template, messages, add), line) in chunk.iter().zip(text.lines()) {
            let mut fields = line.split('|');
            let expected_bytes = fields.next().ok_or("bytes")?;
            for flag in [false, true] {
                let prompt =
                    template.render_tokens(&tokenizer, messages, *add, flag, Default::default())?;
                let hex = prompt
                    .formatted
                    .as_bytes()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>();
                assert_eq!(
                    hex, expected_bytes,
                    "template {:?} case {:?}",
                    template, messages
                );
                let csv = fields.next().ok_or("ids")?;
                let expected = if csv.is_empty() {
                    vec![]
                } else {
                    csv.split(',')
                        .map(str::parse::<u32>)
                        .collect::<Result<Vec<_>, _>>()?
                };
                assert_eq!(
                    prompt.token_ids, expected,
                    "template {:?} flag {flag}",
                    template
                );
                ids += expected.len();
                count += 1;
                if !flag {
                    total_bytes += prompt.formatted.len();
                }
            }
            assert!(fields.next().is_none());
        }
    }
    println!("native named chat templates: {} exact byte prompts/{} bytes, {count} token sequences/{ids} exact IDs",cases.len(),total_bytes);
    Ok(())
}
