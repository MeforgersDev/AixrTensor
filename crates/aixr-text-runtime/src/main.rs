use aixr_text_runtime::{Limits, Runtime};
use aixr_tokenizer::EncodeSpecial;
use std::io::Read;
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .ok_or("usage: aixr-text-runtime FILE MAX_NEW_TOKENS PROMPT")?;
    let max = args.next().ok_or("missing max tokens")?;
    let max = max.to_str().ok_or("invalid max tokens")?.parse::<usize>()?;
    let prompt = args.next().ok_or("missing prompt")?;
    if args.next().is_some() {
        return Err("quote the prompt as a single argument".into());
    }
    let limits = Limits::default();
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(limits.decoder.loader.max_file_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    let r = Runtime::load(&bytes, limits)?;
    let output = r.generate_text(
        prompt.to_str().ok_or("prompt must be UTF-8")?,
        EncodeSpecial::Reject,
        max,
    )?;
    println!("weights={:?}", r.weight_report());
    println!("prompt_tokens={:?}", output.prompt_tokens);
    println!("generated_tokens={:?}", output.generated_tokens);
    println!("generated_bytes={:?}", output.generated_bytes);
    if let Ok(text) = output.text() {
        println!("text={text:?}");
    }
    println!(
        "stop={:?} cache_payload_bytes={}",
        output.stop, output.cache_payload_bytes
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
