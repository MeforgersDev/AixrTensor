//! Explicit shard paths, no dynamic filename discovery. Safe owned input is
//! default; mmap opt-in is only for immutable caller-owned files.
use aixr_compact_decoder::{load_shards, Limits, StandardFamily};
use aixr_gguf::MappedFiles;
use std::{io::Read, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let mode = args
        .next()
        .and_then(|x| x.into_string().ok())
        .ok_or("usage: owned|immutable-mmap FAMILY SHARD_COUNT SHARD... TOKEN...")?;
    let family = match args.next().and_then(|x| x.into_string().ok()).as_deref() {
        Some("llama") => StandardFamily::Llama,
        Some("qwen2") => StandardFamily::Qwen2,
        Some("qwen3") => StandardFamily::Qwen3,
        Some("gemma") => StandardFamily::Gemma,
        _ => return Err("architecture".into()),
    };
    let n = args
        .next()
        .and_then(|x| x.into_string().ok())
        .ok_or("count")?
        .parse::<usize>()?;
    if !(2..=64).contains(&n) {
        return Err("shard count".into());
    }
    let paths: Vec<PathBuf> = args.by_ref().take(n).map(PathBuf::from).collect();
    if paths.len() != n {
        return Err("missing paths".into());
    }
    let limits = Limits::default();
    let tokens: Vec<usize> = args
        .take(limits.loader.max_sequence + 1)
        .map(|t| {
            t.into_string()
                .map_err(|_| "token UTF8")?
                .parse()
                .map_err(|_| "token format")
        })
        .collect::<Result<_, _>>()?;
    if tokens.is_empty() || tokens.len() > limits.loader.max_sequence {
        return Err("token count".into());
    }
    let mut owned = Vec::new();
    let mapped;
    let parts = if mode == "owned" {
        let mut remaining = limits.loader.max_file_bytes;
        for path in &paths {
            let mut file = Vec::new();
            std::fs::File::open(path)?
                .take(remaining as u64 + 1)
                .read_to_end(&mut file)?;
            remaining = remaining
                .checked_sub(file.len())
                .ok_or("aggregate file cap")?;
            owned.push(file);
        }
        owned.iter().map(Vec::as_slice).collect()
    } else if mode == "immutable-mmap" {
        eprintln!(
            "Caller must guarantee all mappings remain externally immutable until process exit."
        );
        // SAFETY: the explicit CLI mode is a promise by the invoking owner.
        // Safe owned input is available for arbitrary/untrusted file sources.
        mapped = unsafe { MappedFiles::open_immutable(&paths, 64, limits.loader.max_file_bytes)? };
        mapped.as_slices()
    } else {
        return Err("mode".into());
    };
    let decoder = load_shards(&parts, family, &limits, 64)?;
    println!("weights={:?}", decoder.weight_report());
    let mut session = decoder.session()?;
    for token in tokens {
        let logits = session.decode(token)?;
        println!(
            "pos={} token={token} logits={logits:?}",
            session.position() - 1
        );
    }
    Ok(())
}
