//! Explicit trusted-native provider CLI. No implicit discovery or fallback.
use aixr_native_provider::Registry;
use aixr_pipeline_runtime::external_provider;
use aixr_typed_graph as tg;
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
    sync::atomic::AtomicBool,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn read(path: &Path, cap: usize) -> Result<Vec<u8>> {
    let f = File::open(path)?;
    let len = f.metadata()?.len();
    if len > cap as u64 {
        return Err("input byte cap".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len as usize)?;
    f.take(cap as u64 + 1).read_to_end(&mut out)?;
    if out.len() > cap {
        return Err("input exceeded cap while reading".into());
    }
    Ok(out)
}
fn run() -> Result<()> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    if a.len() != 5 || a[0] != "--trusted-library" {
        return Err("usage: aixr-external-provider --trusted-library ABS_LIB GRAPH.json INPUT.axtbin OUTPUT.axtbin".into());
    }
    let lib = Path::new(&a[1]);
    if !lib.is_absolute() {
        return Err("explicit absolute trusted library path required".into());
    }
    let graph = Path::new(&a[2]);
    let feeds = Path::new(&a[3]);
    let output = Path::new(&a[4]);
    if output.exists() {
        return Err("output already exists".into());
    }
    let limits = tg::Limits::default();
    let graph: tg::Graph = serde_json::from_slice(&read(graph, 16 * 1024 * 1024)?)?;
    let feeds = tg::decode_binary(&read(feeds, 128 * 1024 * 1024)?, &limits)?;
    tg::validate(&graph, &limits)?;
    let mut registry = Registry::new();
    // The --trusted-library switch explicitly places this native code and
    // its dependencies within the caller's trust boundary.
    let lease = unsafe { registry.register_trusted(lib) }?;
    let plan = external_provider::compile(lease.clone(), &graph, &limits)?;
    let result = plan.execute(&feeds, &AtomicBool::new(false))?;
    let bytes = tg::encode_binary(&result, &limits)?;
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(output)?;
    if let Err(e) = f.write_all(&bytes).and_then(|_| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(output);
        return Err(e.into());
    }
    registry.release(&lease)?;
    println!(
        "external native provider {}: {} output tensors",
        lease.capabilities().identity,
        result.len()
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
