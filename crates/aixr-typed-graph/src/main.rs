use aixr_typed_graph::{Graph, Limits, TensorSet};
use std::{fs::File, io::Read, path::Path};
fn load<T: serde::de::DeserializeOwned>(
    p: &Path,
    l: &Limits,
) -> Result<T, Box<dyn std::error::Error>> {
    let limit = u64::try_from(l.max_file_bytes)?;
    let file = File::open(p)?;
    let mut bytes = Vec::new();
    file.take(limit.checked_add(1).ok_or("file limit overflow")?)
        .read_to_end(&mut bytes)?;
    if bytes.len() > l.max_file_bytes {
        return Err("JSON file exceeds limit".into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.first().is_some_and(|s| s == "vulkan-run") {
        #[cfg(feature = "vulkan")]
        return vulkan_run(&a);
        #[cfg(not(feature = "vulkan"))]
        return Err("vulkan-run requires the optional vulkan feature; no CPU fallback".into());
    }
    if a.first().is_some_and(|s| s == "session-run") {
        return session_run(&a);
    }
    if !(2..=3).contains(&a.len()) || !matches!(a[0].as_str(), "inspect" | "run") {
        return Err("usage: aixr-typed-graph inspect GRAPH | run GRAPH [INPUTS]".into());
    }
    let limits = Limits::default();
    let graph: Graph = load(Path::new(&a[1]), &limits)?;
    let validated = aixr_typed_graph::validate(&graph, &limits)?;
    if a[0] == "inspect" {
        if a.len() != 2 {
            return Err("inspect accepts only graph".into());
        }
        println!(
            "{}",
            serde_json::to_string_pretty(
                &serde_json::json!({"values":validated.values(),"order":validated.order(),"total_logical_bytes":validated.total_logical_bytes(),"estimated_scalar_work":validated.estimated_scalar_work(),"node_scalar_work":validated.node_scalar_work()})
            )?
        );
    } else {
        let input: TensorSet = if a.len() == 3 {
            load(Path::new(&a[2]), &limits)?
        } else {
            TensorSet::new()
        };
        println!(
            "{}",
            serde_json::to_string_pretty(&aixr_typed_graph::execute_validated(
                &validated, &input
            )?)?
        );
    }
    Ok(())
}
fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("aixr-typed-graph: {e}");
            std::process::ExitCode::from(2)
        }
    }
}

fn session_run(a: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use aixr_typed_graph::{CancellationToken, SessionConfig, TypedSession, WorkerConfig};
    if a.len() != 7 {
        return Err("usage: aixr-typed-graph session-run GRAPH REQUESTS_JSON WORKERS QUEUE MAX_INFLIGHT_JOBS LOGICAL_BYTES".into());
    }
    let limits = Limits::default();
    let graph: Graph = load(Path::new(&a[1]), &limits)?;
    let requests: Vec<TensorSet> = load(Path::new(&a[2]), &limits)?;
    if requests.len() > 1024 {
        return Err("session request fixture count exceeds 1024".into());
    }
    let config = SessionConfig {
        workers: WorkerConfig {
            workers: a[3].parse()?,
            queue_capacity: a[4].parse()?,
        },
        max_inflight_jobs: a[5].parse()?,
        max_inflight_logical_bytes: a[6].parse()?,
    };
    let session = TypedSession::new(&graph, &limits, config)?;
    // One JSON line per successfully completed job, then final session stats.
    // If a job fails, no result line for that job is emitted.
    for request in requests {
        let job = session.run(request, &CancellationToken::new())?;
        println!("{}", serde_json::to_string(&job)?);
    }
    println!(
        "{}",
        serde_json::to_string(&serde_json::json!({"session_stats":session.stats()}))?
    );
    session.shutdown()?;
    Ok(())
}

#[cfg(feature = "vulkan")]
fn vulkan_run(a: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use aixr_vulkan::{AdapterPolicy, AdapterSelector, MemoryBudget, VulkanBackend};
    // Physical GPU only unless the caller explicitly selects software
    // testing. An index never permits automatic fallback to another device.
    if !(4..=5).contains(&a.len()) || !matches!(a[3].as_str(), "physical" | "allow-software") {
        return Err("usage: aixr-typed-graph vulkan-run GRAPH ADAPTER_INDEX physical|allow-software [INPUTS]".into());
    }
    let limits = Limits::default();
    let graph: Graph = load(Path::new(&a[1]), &limits)?;
    let validated = aixr_typed_graph::validate(&graph, &limits)?;
    let inputs: TensorSet = if a.len() == 5 {
        load(Path::new(&a[4]), &limits)?
    } else {
        TensorSet::new()
    };
    let index = a[2].parse()?;
    let policy = if a[3] == "physical" {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::open_with_memory_budget(
        AdapterSelector::Index(index),
        policy,
        MemoryBudget {
            max_device_bytes: 1024 * 1024 * 1024,
            max_staging_bytes: 256 * 1024 * 1024,
            max_total_bytes: 1280 * 1024 * 1024,
            max_allocations: 8192,
        },
    )?;
    println!(
        "{}",
        serde_json::to_string_pretty(&aixr_typed_graph::execute_vulkan_validated(
            &validated,
            &inputs,
            &gpu,
            1024 * 1024 * 1024,
        )?)?
    );
    Ok(())
}
