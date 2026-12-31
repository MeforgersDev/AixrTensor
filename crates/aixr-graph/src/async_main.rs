//! Explicit native Vulkan fence DAG runner. A separate CLI makes its narrower
//! supported-command set and complete-DAG admission contract opt-in.
use aixr_graph::{
    io::{load_graph, load_inputs, write_outputs},
    schema::{Limits, TensorSet},
    vulkan::native_async::{submit_native_graph, submit_native_graph_windowed, NativeGraphStatus},
    GraphError as E, Result,
};
use aixr_vulkan::{
    AdapterPolicy, AdapterSelector, AsyncLimits, DevicePoolConfig, MemoryBudget,
    SuballocationConfig, VulkanBackend,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    io::{self, Write},
    path::Path,
    process::ExitCode,
    time::Duration,
};

const HELP:&str="aixr-async GRAPH --device vulkan:N [--allow-software-vulkan] [--inputs FILE] [--output FILE] [--max-events N] [--max-pending N] [--windowed] [--max-readback-bytes N] [--max-device-bytes N] [--max-staging-bytes N] [--max-total-bytes N] [--mapped-staging-block N]\n\nSubmits a complete bounded native F32 Vulkan graph without a host worker or intermediate fence waits (unless explicit --windowed bounds pending work and retires dead leases). Unsupported operations and event/device limits fail explicitly. JSON includes actual native event/dependency trace, submission and fence counters. Output file must not exist.";

fn bad(msg: impl Into<String>) -> E {
    E::Validation(msg.into())
}

fn run() -> Result<()> {
    let argv = env::args().skip(1).collect::<Vec<_>>();
    if argv.as_slice() == ["--help"] || argv.as_slice() == ["-h"] {
        println!("{HELP}");
        return Ok(());
    }
    let mut positionals = Vec::new();
    let mut values = BTreeMap::new();
    let mut flags = BTreeSet::new();
    let mut i = 0;
    let mut options = true;
    while i < argv.len() {
        let arg = &argv[i];
        i += 1;
        if options && arg == "--" {
            options = false;
            continue;
        }
        if options && arg.starts_with("--") {
            if matches!(arg.as_str(), "--allow-software-vulkan" | "--windowed") {
                if !flags.insert(arg.as_str()) {
                    return Err(bad(format!("duplicate {arg}")));
                }
            } else if [
                "--device",
                "--inputs",
                "--output",
                "--max-events",
                "--max-pending",
                "--max-readback-bytes",
                "--max-device-bytes",
                "--max-staging-bytes",
                "--max-total-bytes",
                "--mapped-staging-block",
            ]
            .contains(&arg.as_str())
            {
                let value = argv
                    .get(i)
                    .filter(|v| !v.starts_with("--"))
                    .ok_or_else(|| bad(format!("missing value for {arg}")))?;
                i += 1;
                if values.insert(arg.as_str(), value.as_str()).is_some() {
                    return Err(bad(format!("duplicate {arg}")));
                }
            } else {
                return Err(bad(format!("unknown option {arg}")));
            }
        } else {
            positionals.push(arg.as_str());
        }
    }
    let [graph_path] = positionals.as_slice() else {
        return Err(bad("expected one graph path"));
    };
    let index = values
        .get("--device")
        .and_then(|v| v.strip_prefix("vulkan:"))
        .ok_or_else(|| bad("explicit --device vulkan:N required"))?
        .parse::<usize>()
        .map_err(|_| bad("invalid Vulkan index"))?;
    let n = |key: &str, default: u64| -> Result<u64> {
        values.get(key).map_or(Ok(default), |v| {
            v.parse()
                .map_err(|_| bad(format!("{key} requires a nonnegative integer")))
        })
    };
    let usize_n = |key: &str, default: usize| -> Result<usize> {
        usize::try_from(n(key, default as u64)?)
            .map_err(|_| bad(format!("{key} exceeds native usize")))
    };
    let defaults = AsyncLimits::default();
    let async_limits = AsyncLimits {
        max_events: usize_n("--max-events", defaults.max_events)?,
        max_pending_submissions: usize_n("--max-pending", defaults.max_pending_submissions)?,
        max_retained_readback_bytes: n(
            "--max-readback-bytes",
            defaults.max_retained_readback_bytes,
        )?,
    };
    let memory_budget = MemoryBudget {
        max_device_bytes: n("--max-device-bytes", u64::MAX)?,
        max_staging_bytes: n("--max-staging-bytes", u64::MAX)?,
        max_total_bytes: n("--max-total-bytes", u64::MAX)?,
        max_allocations: u64::MAX,
    };
    let policy = if flags.contains("--allow-software-vulkan") {
        AdapterPolicy::AnyVulkan
    } else {
        AdapterPolicy::PhysicalGpuOnly
    };
    let limits = Limits::default();
    let graph = load_graph(Path::new(graph_path), &limits)?;
    let external = values
        .get("--inputs")
        .map_or(Ok(TensorSet::new()), |path| {
            load_inputs(Path::new(path), &limits)
        })?;
    let error = |e: aixr_vulkan::Error| E::Execution {
        node: "Vulkan adapter".into(),
        detail: e.to_string(),
    };
    let backend = if values.contains_key("--mapped-staging-block") {
        let block = n("--mapped-staging-block", 0)?;
        VulkanBackend::open_with_mapped_staging(
            AdapterSelector::Index(index),
            policy,
            memory_budget,
            SuballocationConfig {
                block_bytes: block,
                max_blocks: 128,
                max_idle_blocks: 2,
                max_live_slices: 4096,
            },
            DevicePoolConfig::DISABLED,
        )
        .map_err(error)?
    } else {
        VulkanBackend::open_with_memory_budget(AdapterSelector::Index(index), policy, memory_budget)
            .map_err(error)?
    };
    let mut job = if flags.contains("--windowed") {
        submit_native_graph_windowed(&backend, &graph, &external, &limits, async_limits)?
    } else {
        submit_native_graph(&backend, &graph, &external, &limits, async_limits)?
    };
    loop {
        match job.wait(Duration::MAX)? {
            NativeGraphStatus::Ready => break,
            NativeGraphStatus::Failed => {
                return Err(E::Execution {
                    node: "native async graph".into(),
                    detail: job.failure().unwrap_or("unknown failure").into(),
                })
            }
            NativeGraphStatus::Cancelled => return Err(bad("native graph cancelled")),
            _ => continue,
        }
    }
    let report = job.report()?;
    let json = serde_json::to_vec_pretty(&report)?;
    if json.len() > limits.input_file_bytes {
        return Err(E::Limit(
            "native async JSON report exceeds byte limit".into(),
        ));
    }
    if let Some(path) = values.get("--output") {
        write_outputs(Path::new(path), &report.output, &limits)?;
    }
    let mut stdout = io::stdout().lock();
    stdout.write_all(&json)?;
    stdout.write_all(b"\n")?;
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
