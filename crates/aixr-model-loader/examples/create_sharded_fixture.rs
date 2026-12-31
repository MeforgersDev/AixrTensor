#[path = "../tests/support/llama.rs"]
mod fixture;
use std::{io::Write, path::PathBuf};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("output directory")?;
    std::fs::create_dir(&dir)?;
    let f = fixture::new_family_fixture("qwen3", true, 1, 6, false);
    for (i, part) in fixture::split_fixture(&f, 3).iter().enumerate() {
        let mut out = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(dir.join(format!("model-{:05}-of-00003.gguf", i + 1)))?;
        out.write_all(&part.encode())?;
    }
    Ok(())
}
