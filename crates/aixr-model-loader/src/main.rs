use aixr_model_loader::{load_file, load_llama_file, Limits};
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let first = args
        .next()
        .ok_or("usage: aixr-model-loader [--llama-token-ids] FILE TOKEN [TOKEN...]")?;
    let standard_llama = first == "--llama-token-ids";
    let file = if standard_llama {
        args.next().ok_or("missing model file")?
    } else {
        first
    };
    let limits = Limits::default();
    let mut tokens = Vec::new();
    for arg in args {
        if tokens.len() == limits.max_sequence {
            return Err("token limit exceeded".into());
        }
        tokens.push(
            arg.to_str()
                .ok_or("token must be UTF-8")?
                .parse::<usize>()?,
        );
    }
    if tokens.is_empty() {
        return Err("provide at least one integer token ID".into());
    }
    let loaded = if standard_llama {
        load_llama_file(file, &limits)?
    } else {
        load_file(file, &limits)?
    };
    println!("weights={:?}", loaded.report);
    let mut session = loaded.model.session()?;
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
