use aixr_text_session::{
    disaggregate::{accept_lease, transfer_and_release, LeaseConfig},
    http::bind_loopback,
    Budget, Engine, Limits, Sampling,
};
use aixr_tokenizer::EncodeSpecial;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    time::{Duration, Instant},
};

fn hex(s: &str) -> Result<[u8; 32], Box<dyn std::error::Error>> {
    if s.len() != 64 || !s.is_ascii() {
        return Err("expected 32-byte hex".into());
    }
    let mut out = [0; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)?;
    }
    Ok(out)
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 4 {
        return Err("usage: aixr-kv-lease decode FILE FAMILY ADDR | prefill FILE FAMILY ADDR PROMPT SEED TOKENS PRESTEPS".into());
    }
    let cfg = LeaseConfig {
        secret: hex(&std::env::var("AIXR_KV_SECRET")?)?,
        lease: hex(&std::env::var("AIXR_KV_LEASE")?)?,
        max_snapshot_bytes: Limits::default().max_checkpoint_bytes,
        timeout: Duration::from_secs(30),
    };
    let limits = Limits::default();
    let mut bytes = Vec::new();
    std::fs::File::open(&a[1])?
        .take(limits.runtime.decoder.loader.max_file_bytes as u64 + 1)
        .read_to_end(&mut bytes)?;
    let engine = match a[2].as_str() {
        "custom" => Engine::load(&bytes, limits),
        "llama" => Engine::load_llama(&bytes, limits),
        "llama-bpe" => Engine::load_llama_bpe(&bytes, limits),
        "qwen2" => Engine::load_qwen2(&bytes, limits),
        "qwen3" => Engine::load_qwen3(&bytes, limits),
        "gemma" => Engine::load_gemma(&bytes, limits),
        _ => return Err("unsupported family".into()),
    }?;
    let addr: SocketAddr = a[3].parse()?;
    if !addr.ip().is_loopback() {
        return Err("loopback only".into());
    }
    match a[0].as_str() {
        "decode" if a.len() == 4 => {
            let listener = bind_loopback(addr)?;
            listener.set_nonblocking(true)?;
            println!("{}", listener.local_addr()?);
            std::io::stdout().flush()?;
            let end = Instant::now() + cfg.timeout;
            let socket = loop {
                match listener.accept() {
                    Ok((s, _)) => break s,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < end =>
                    {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => return Err(e.into()),
                }
            };
            let (mut session, report) = accept_lease(&engine, socket, &cfg)?;
            let initial_logits = session
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>();
            let rng = session.rng_state();
            session.run()?;
            let checksum = Sha256::digest(session.checkpoint_native()?);
            println!(
                "{}",
                json!({"pid":std::process::id(),"bytes":report.snapshot_bytes,"prompt_tokens":report.prompt_tokens,"committed_tokens":report.committed_tokens,"initial_logits":initial_logits,"initial_rng":rng,"tokens":session.generated(),"final_logits":session.logits().iter().map(|x|x.to_bits()).collect::<Vec<_>>(),"final_digest":format!("{checksum:x}")})
            );
        }
        "prefill" if a.len() == 8 => {
            let seed = a[5].parse()?;
            let tokens = a[6].parse()?;
            let steps: usize = a[7].parse()?;
            let mut session = engine.start_text_with_sampling(
                &a[4],
                EncodeSpecial::Literal,
                Budget {
                    max_new_tokens: tokens,
                    max_new_bytes: 65536,
                },
                Sampling::Sample {
                    temperature: 0.75,
                    top_k: Some(5),
                    top_p: 0.8,
                    seed,
                },
            )?;
            if steps >= tokens {
                return Err("presteps must be below token budget".into());
            }
            for _ in 0..steps {
                session.step()?;
            }
            let socket = TcpStream::connect_timeout(&addr, cfg.timeout)?;
            let report = transfer_and_release(session, socket, &cfg)?;
            println!(
                "{}",
                json!({"pid":std::process::id(),"bytes":report.snapshot_bytes,"prompt_tokens":report.prompt_tokens,"committed_tokens":report.committed_tokens})
            );
        }
        _ => return Err("invalid role/arguments".into()),
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
