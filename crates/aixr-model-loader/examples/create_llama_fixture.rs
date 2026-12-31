//! Emit original tiny standard Llama GGUF token-ID fixture, explicitly save.
#[path = "../tests/support/llama.rs"]
mod fixture;
use std::io::Write;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .ok_or("usage: create_llama_fixture FILE [tied]")?;
    let tied = match args.next() {
        None => false,
        Some(x) if x == "tied" => true,
        _ => return Err("optional argument must be tied".into()),
    };
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let f = fixture::fixture(tied, fixture::K);
    let bytes = f.encode();
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?
        .write_all(&bytes)?;
    println!(
        "wrote {} bytes, tied_output={tied}; token IDs {:?}",
        bytes.len(),
        fixture::TOKENS
    );
    Ok(())
}
