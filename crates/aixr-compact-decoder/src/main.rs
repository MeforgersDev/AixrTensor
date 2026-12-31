use aixr_compact_decoder::{load, Limits};
use std::io::Read;
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .ok_or("usage: aixr-compact-decoder FILE TOKEN [TOKEN...]")?;
    let l = Limits::default();
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(l.loader.max_file_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    let mut tokens = Vec::new();
    for arg in args {
        if tokens.len() >= l.loader.max_sequence {
            return Err("token limit".into());
        }
        tokens.push(
            arg.to_str()
                .ok_or("invalid token UTF-8")?
                .parse::<usize>()?,
        );
    }
    if tokens.is_empty() {
        return Err("provide integer token IDs".into());
    }
    let m = load(&bytes, &l)?;
    println!("weights={:?}", m.weight_report());
    let mut session = m.session()?;
    for token in tokens {
        let logits = session.decode(token)?;
        println!(
            "position={} token={} logits={:?}",
            session.position() - 1,
            token,
            logits
        );
    }
    println!("cache_payload_bytes={}", session.cache_bytes()?);
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
