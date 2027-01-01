//! Native SafeTensors Llama token-ID entry point. Explicit shard list;
//! never trust index file paths for filesystem traversal.
use aixr_compact_decoder::{load_llama_safetensors, Limits};
use aixr_model_loader::safetensors::LlamaSafeModel;
use std::{
    io::Read,
    path::{Path, PathBuf},
};
type E = Box<dyn std::error::Error>;
const USAGE:&str="aixr-safetensors CONFIG_JSON INDEX_JSON_OR_- SHARD [SHARD...] [--export OUTPUT.gguf] -- TOKEN [TOKEN...]";
fn read(path: &Path, max: usize) -> Result<Vec<u8>, E> {
    let file = std::fs::File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err("regular file required".into());
    }
    let mut data = Vec::new();
    file.take(u64::try_from(max)?.checked_add(1).ok_or("byte cap")?)
        .read_to_end(&mut data)?;
    if data.len() > max {
        return Err("file byte limit".into());
    }
    Ok(data)
}
fn main() -> Result<(), E> {
    let mut args = std::env::args_os().skip(1);
    let config_path = args.next().ok_or(USAGE)?;
    if config_path == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let index_path = args.next().ok_or(USAGE)?;
    let limits = Limits::default();
    let config = read(
        Path::new(&config_path),
        limits.loader.container.max_header_bytes,
    )?;
    let index = if index_path == "-" {
        None
    } else {
        Some(read(
            Path::new(&index_path),
            limits.loader.container.max_header_bytes,
        )?)
    };
    let mut shards = Vec::new();
    let mut export = None;
    let mut remain = limits.loader.max_file_bytes;
    let mut ended = false;
    while let Some(arg) = args.next() {
        if arg == "--" {
            ended = true;
            break;
        }
        if arg == "--export" {
            if export.is_some() {
                return Err("duplicate --export".into());
            }
            export = Some(PathBuf::from(args.next().ok_or("missing export path")?));
            continue;
        }
        if shards.len() >= 1024 {
            return Err("shard count limit".into());
        }
        let path = PathBuf::from(arg);
        let file_name = path
            .file_name()
            .and_then(|p| p.to_str())
            .ok_or("shard basename UTF8")?
            .to_owned();
        let bytes = read(&path, remain)?;
        remain -= bytes.len();
        shards.push((file_name, bytes));
    }
    if !ended {
        return Err(USAGE.into());
    }
    let mut tokens = Vec::new();
    for t in args {
        if tokens.len() >= limits.loader.max_sequence {
            return Err("token limit".into());
        }
        tokens.push(t.to_str().ok_or("token UTF8")?.parse::<usize>()?);
    }
    if tokens.is_empty() {
        return Err("token IDs required".into());
    }
    let refs = shards
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice()))
        .collect::<Vec<_>>();
    let parsed = LlamaSafeModel::parse(&config, index.as_deref(), &refs, &limits.loader, 1024)?;
    let model = load_llama_safetensors(&parsed, &limits)?;
    let mut session = model.session()?;
    println!(
        "native HF split-half Llama source shards={} payload={} weights={:?}",
        parsed.file_count(),
        parsed.source_payload_bytes(),
        model.weight_report()
    );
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
    if let Some(path) = export {
        parsed.write_llama_gguf(&path, &limits.loader, limits.loader.max_file_bytes)?;
    }
    Ok(())
}
