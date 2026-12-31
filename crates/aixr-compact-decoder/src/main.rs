use aixr_compact_decoder::{load, load_gemma, load_llama, load_qwen2, load_qwen3, Limits};
use std::io::Read;
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let first = args.next().ok_or(
        "usage: aixr-compact-decoder [--llama-token-ids|--qwen2-token-ids|--qwen3-token-ids|--gemma-token-ids|--gemma-fp16-gelu-token-ids] FILE TOKEN [TOKEN...]",
    )?;
    let standard_llama = first == "--llama-token-ids";
    let standard_qwen2 = first == "--qwen2-token-ids";
    let standard_qwen3 = first == "--qwen3-token-ids";
    let gemma_half = first == "--gemma-fp16-gelu-token-ids";
    let standard_gemma = first == "--gemma-token-ids" || gemma_half;
    let path = if standard_llama || standard_qwen2 || standard_qwen3 || standard_gemma {
        args.next().ok_or("missing model file")?
    } else {
        first
    };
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
    let m = if standard_qwen3 {
        load_qwen3(&bytes, &l)?
    } else if standard_gemma {
        let model = load_gemma(&bytes, &l)?;
        if gemma_half {
            model.with_gemma_fp16_gelu()?
        } else {
            model
        }
    } else if standard_qwen2 {
        load_qwen2(&bytes, &l)?
    } else if standard_llama {
        load_llama(&bytes, &l)?
    } else {
        load(&bytes, &l)?
    };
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
