#[path = "../tests/support/llama.rs"]
mod fixture;
use std::io::Write;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .ok_or("usage: create_qwen2_fixture FILE [tied]")?;
    let tied = match args.next() {
        None => false,
        Some(x) if x == "tied" => true,
        _ => return Err("invalid optional arg".into()),
    };
    if args.next().is_some() {
        return Err("extra args".into());
    }
    let bytes = fixture::qwen2_fixture(tied, fixture::K, true).encode();
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?
        .write_all(&bytes)?;
    println!("native Qwen2 fixture {} bytes tied={tied}", bytes.len());
    Ok(())
}
