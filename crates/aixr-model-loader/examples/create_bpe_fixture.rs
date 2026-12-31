#[path = "../tests/support/llama.rs"]
mod fixture;
use std::io::Write;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .ok_or("usage: create_bpe_fixture FILE gpt-2|llama3|qwen2")?;
    let pre = args.next().ok_or("pretokenizer")?;
    let pre = pre.to_str().ok_or("invalid pretokenizer")?;
    if !matches!(pre, "gpt-2" | "llama3" | "qwen2") || args.next().is_some() {
        return Err("invalid arguments".into());
    }
    let bytes = fixture::bpe_fixture(pre, pre == "qwen2").encode();
    std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?
        .write_all(&bytes)?;
    println!(
        "native generated {pre} byte BPE fixture bytes={}",
        bytes.len()
    );
    Ok(())
}
