use aixr_text_runtime::chat::ChatTemplate;
use aixr_text_session::{
    http::{bind_loopback, serve_connection, HttpConfig},
    Engine, Limits,
};
use std::{io::Read, time::Duration};
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() != 5 {
        return Err("usage: aixr-http FILE FAMILY LOOPBACK_ADDR MODEL_NAME TEMPLATE_OR_NONE; AIXR_HTTP_BEARER env required".into());
    }
    let cfg = HttpConfig {
        model: a[3].clone(),
        bearer: std::env::var("AIXR_HTTP_BEARER")?,
        chat_template: if a[4] == "none" {
            None
        } else {
            Some(ChatTemplate::resolve(&a[4])?)
        },
        model_specials: a[1] != "custom",
        max_header_bytes: 16384,
        max_body_bytes: 262144,
        max_new_tokens: 256,
        max_new_bytes: 65536,
        request_timeout: Duration::from_secs(120),
    };
    cfg.validate()?;
    let listener = bind_loopback(a[2].parse()?)?;
    let limits = Limits::default();
    let mut bytes = Vec::new();
    std::fs::File::open(&a[0])?
        .take(limits.runtime.decoder.loader.max_file_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    let engine = match a[1].as_str() {
        "custom" => Engine::load(&bytes, limits),
        "llama" => Engine::load_llama(&bytes, limits),
        "llama-bpe" => Engine::load_llama_bpe(&bytes, limits),
        "qwen2" => Engine::load_qwen2(&bytes, limits),
        "qwen3" => Engine::load_qwen3(&bytes, limits),
        "gemma" => Engine::load_gemma(&bytes, limits),
        _ => return Err("unsupported family".into()),
    }?;
    eprintln!("listening on {}", listener.local_addr()?);
    for connection in listener.incoming() {
        let s = connection?;
        if let Err(e) = serve_connection(&engine, &cfg, s) {
            eprintln!("connection ended: {}", e.kind());
        }
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
