use aixr_graph::{
    io::load_graph,
    oracle::{compare_outputs, reference_outputs},
    schema::{Limits, TensorSet},
    vulkan::{CancellationToken, JobStatus, SessionSelector, VulkanGraphSession},
};
use serde_json::json;
use std::path::Path;

fn uuid(s: &str) -> Result<[u8; 16], &'static str> {
    if s.len() != 32 || !s.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("UUID requires exactly 32 hexadecimal characters");
    }
    let mut out = [0; 16];
    for (i, x) in out.iter_mut().enumerate() {
        *x = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).map_err(|_| "invalid UUID")?;
    }
    if out == [0; 16] {
        return Err("zero UUID unsupported");
    }
    Ok(out)
}
fn main() -> std::process::ExitCode {
    match run() {
        Ok(code) => std::process::ExitCode::from(code),
        Err(e) => {
            eprintln!("aixr-session: {e}");
            std::process::ExitCode::from(2)
        }
    }
}
fn run() -> Result<u8, Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() < 4 {
        return Err(
            "usage: aixr-session UUID CACHE_BYTES CACHE_ENTRIES [--allow-software-vulkan] GRAPH..."
                .into(),
        );
    }
    let id = uuid(&args[0])?;
    let bytes = args[1].parse()?;
    let entries = args[2].parse()?;
    let software = args.get(3).is_some_and(|s| s == "--allow-software-vulkan");
    let files = &args[if software { 4 } else { 3 }..];
    if files.is_empty() {
        return Err("at least one graph required".into());
    }
    let session = VulkanGraphSession::open(SessionSelector::Uuid(id), software, bytes, entries)?;
    let limits = Limits::default();
    for path in files {
        let graph = load_graph(Path::new(path), &limits)?;
        let inputs = TensorSet::new();
        let job = session.run(&graph, &inputs, &limits, &CancellationToken::new())?;
        let verification = if let Some(report) = &job.report {
            let mut check = compare_outputs(
                &report.outputs,
                &reference_outputs(&graph, &inputs, &limits)?,
                None,
            )?;
            check.candidate = report.device.clone();
            Some(check)
        } else {
            None
        };
        let pass = verification.as_ref().is_some_and(|r| r.passed);
        println!(
            "{}",
            serde_json::to_string(&json!({"job":job,"verification":verification}))?
        );
        if job.status != JobStatus::Completed {
            return Ok(2);
        }
        if !pass {
            return Ok(3);
        }
    }
    println!(
        "{}",
        serde_json::to_string(&json!({"session":session.statistics()?}))?
    );
    Ok(0)
}
