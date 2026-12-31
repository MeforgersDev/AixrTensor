#[path = "../tests/support/llama.rs"]
mod fixture;
use std::io::Write;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .ok_or("usage: FILE qwen3|gemma tied|untied [text]")?;
    let arch = args
        .next()
        .and_then(|x| x.into_string().ok())
        .ok_or("architecture")?;
    let tied = match args.next().and_then(|x| x.into_string().ok()).as_deref() {
        Some("tied") => true,
        Some("untied") => false,
        _ => return Err("output mode".into()),
    };
    let text = match args.next().and_then(|x| x.into_string().ok()).as_deref() {
        Some("text") => true,
        None => false,
        _ => return Err("text mode".into()),
    };
    if args.next().is_some()
        || !matches!(arch.as_str(), "qwen3" | "gemma")
        || arch == "gemma" && !tied
    {
        return Err("unsupported fixture".into());
    }
    let f = fixture::new_family_fixture(&arch, tied, fixture::K, 6, text);
    let bytes = f.encode();
    std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?
        .write_all(&bytes)?;
    println!(
        "native {arch} explicit head 6 fixture: {} bytes",
        bytes.len()
    );
    Ok(())
}
