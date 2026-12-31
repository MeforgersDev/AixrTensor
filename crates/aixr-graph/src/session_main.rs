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
            "usage: aixr-session UUID CACHE_BYTES CACHE_ENTRIES [--allow-software-vulkan] [--staging-pool BYTES ALLOCATIONS] [--purge-staging] [--device-pool BYTES ALLOCATIONS] [--purge-device-pool] [--suballocation BLOCK_BYTES BLOCKS IDLE_BLOCKS LIVE_SLICES] [--purge-suballocation] GRAPH..."
                .into(),
        );
    }
    let id = uuid(&args[0])?;
    let bytes = args[1].parse()?;
    let entries = args[2].parse()?;
    let mut software = false;
    let mut purge = false;
    let mut staging = aixr_graph::staging::StagingPoolConfig::DISABLED;
    let mut purge_device = false;
    let mut device_pool = aixr_graph::device_pool::DevicePoolConfig::DISABLED;
    let mut suballocation = None;
    let mut purge_suballocation = false;
    let mut pos = 3;
    while let Some(flag) = args.get(pos) {
        match flag.as_str() {
            "--allow-software-vulkan" => {
                software = true;
                pos += 1;
            }
            "--purge-staging" => {
                purge = true;
                pos += 1;
            }
            "--staging-pool" => {
                staging.max_cached_bytes =
                    args.get(pos + 1).ok_or("missing staging bytes")?.parse()?;
                staging.max_cached_allocations = args
                    .get(pos + 2)
                    .ok_or("missing staging allocations")?
                    .parse()?;
                pos += 3;
            }
            "--purge-device-pool" => {
                purge_device = true;
                pos += 1;
            }
            "--device-pool" => {
                device_pool.max_cached_bytes = args
                    .get(pos + 1)
                    .ok_or("missing device pool bytes")?
                    .parse()?;
                device_pool.max_cached_allocations = args
                    .get(pos + 2)
                    .ok_or("missing device pool allocations")?
                    .parse()?;
                pos += 3;
            }
            "--suballocation" => {
                if suballocation.is_some() {
                    return Err("duplicate suballocation config".into());
                }
                suballocation = Some(aixr_graph::suballocation::SuballocationConfig {
                    block_bytes: args.get(pos + 1).ok_or("missing block bytes")?.parse()?,
                    max_blocks: args.get(pos + 2).ok_or("missing max blocks")?.parse()?,
                    max_idle_blocks: args.get(pos + 3).ok_or("missing idle blocks")?.parse()?,
                    max_live_slices: args.get(pos + 4).ok_or("missing live slices")?.parse()?,
                });
                pos += 5;
            }
            "--purge-suballocation" => {
                purge_suballocation = true;
                pos += 1;
            }
            f if f.starts_with("--") => return Err(format!("unknown session option {f}").into()),
            _ => break,
        }
    }
    let files = &args[pos..];
    if files.is_empty() {
        return Err("at least one graph required".into());
    }
    let session = if let Some(config) = suballocation {
        if device_pool != aixr_graph::device_pool::DevicePoolConfig::DISABLED || purge_device {
            return Err(
                "shared suballocation and whole-buffer device cache are mutually exclusive".into(),
            );
        }
        VulkanGraphSession::open_with_suballocation(
            SessionSelector::Uuid(id),
            software,
            bytes,
            entries,
            aixr_vulkan::MemoryBudget::UNLIMITED,
            staging,
            config,
        )?
    } else {
        if purge_suballocation {
            return Err("purge-suballocation requires shared block mode".into());
        }
        VulkanGraphSession::open_with_allocation_pools(
            SessionSelector::Uuid(id),
            software,
            bytes,
            entries,
            aixr_vulkan::MemoryBudget::UNLIMITED,
            staging,
            device_pool,
        )?
    };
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
    let purged = if purge {
        Some(session.purge_staging_pool()?)
    } else {
        None
    };
    let purged_device = if purge_device {
        Some(session.purge_device_pool()?)
    } else {
        None
    };
    let purged_suballocation = if purge_suballocation {
        session.purge_suballocation()?
    } else {
        None
    };
    println!(
        "{}",
        serde_json::to_string(
            &json!({"session":session.statistics()?,"staging_purge":purged,"device_pool_purge":purged_device,"suballocation_purge":purged_suballocation})
        )?
    );
    Ok(0)
}
