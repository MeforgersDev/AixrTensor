#[path = "../tests/support/llama.rs"]
mod fixture;
use std::io::Write;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .ok_or("usage: create_spm_fixture FILE [no-prefix]")?;
    let prefix = match args.next() {
        None => true,
        Some(v) if v == "no-prefix" => false,
        _ => return Err("unknown argument".into()),
    };
    if args.next().is_some() {
        return Err("extra arguments".into());
    }
    let bytes = fixture::spm_fixture(false, prefix).encode();
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?
        .write_all(&bytes)?;
    println!(
        "native synthetic fixture bytes={} prefix={prefix}",
        bytes.len()
    );
    Ok(())
}
