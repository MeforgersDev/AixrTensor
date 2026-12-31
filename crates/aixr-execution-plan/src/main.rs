use aixr_graph::{
    io::{load_graph, load_inputs},
    oracle::{compare_outputs, reference_outputs},
    schema::{Limits, TensorSet},
};
use std::path::Path;
fn main() -> std::process::ExitCode {
    match run() {
        Ok(true) => std::process::ExitCode::SUCCESS,
        Ok(false) => std::process::ExitCode::from(3),
        Err(e) => {
            eprintln!("aixr-execution-plan: {e}");
            std::process::ExitCode::from(2)
        }
    }
}
fn run() -> Result<bool, Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if matches!(
        a.first().map(String::as_str),
        Some(
            "run-parallel"
                | "verify-parallel"
                | "run-packed"
                | "verify-packed"
                | "run-packed-fused"
                | "verify-packed-fused"
                | "run-packed-tuned"
                | "verify-packed-tuned"
        )
    ) {
        return run_parallel(&a);
    }
    if !(2..=4).contains(&a.len()) {
        return Err(
            "usage: aixr-execution-plan inspect GRAPH | run|run-distinct|verify GRAPH ARENA_BYTES [INPUTS]"
                .into(),
        );
    }
    let l = Limits::default();
    let g = load_graph(Path::new(&a[1]), &l)?;
    if a[0] == "inspect" && a.len() == 2 {
        println!(
            "{}",
            serde_json::to_string_pretty(&aixr_execution_plan::plan(&g, &l)?)?
        );
        return Ok(true);
    }
    if a.len() < 3 || !matches!(a[0].as_str(), "run" | "run-distinct" | "verify") {
        return Err("invalid command".into());
    }
    let budget = a[2].parse()?;
    let inputs = if a.len() == 4 {
        load_inputs(Path::new(&a[3]), &l)?
    } else {
        TensorSet::new()
    };
    let report = if a[0] == "run-distinct" {
        aixr_execution_plan::run_distinct(&g, &inputs, &l, budget)?
    } else {
        aixr_execution_plan::run(&g, &inputs, &l, budget)?
    };
    if a[0] == "verify" {
        let mut check =
            compare_outputs(&report.outputs, &reference_outputs(&g, &inputs, &l)?, None)?;
        check.candidate = report.device.into();
        println!("{}", serde_json::to_string_pretty(&check)?);
        Ok(check.passed)
    } else {
        println!("{}", serde_json::to_string_pretty(&report)?);
        Ok(true)
    }
}

fn run_parallel(a: &[String]) -> Result<bool, Box<dyn std::error::Error>> {
    use aixr_execution_plan::{
        CancellationToken, KernelPolicy, PackedExecutionOptions, ParallelConfig, PreparedExecution,
        PreparedPackedConfig, ResidentAlgorithm, ResidentTuneConfig, WorkerConfig,
    };
    let packed = a[0].contains("packed");
    let optimized = a[0].ends_with("-fused") || a[0].ends_with("-tuned");
    let required = if packed { 7 } else { 6 };
    if !(required..=required + 1).contains(&a.len()) {
        return Err("usage: aixr-execution-plan run-parallel|verify-parallel GRAPH ARENA_BYTES SCRATCH_BYTES WORKERS TILE_ELEMENTS [INPUTS] | run-packed|verify-packed GRAPH ARENA_BYTES SCRATCH_BYTES WORKERS TILE_ELEMENTS CACHE_BYTES [INPUTS] | run-packed-fused|verify-packed-fused|run-packed-tuned|verify-packed-tuned same operands; tuned reserves half scratch for trials".into());
    }
    let limits = Limits::default();
    let graph = load_graph(Path::new(&a[1]), &limits)?;
    let workers: usize = a[4].parse()?;
    let config = ParallelConfig {
        arena_budget: a[2].parse()?,
        scratch_budget: a[3].parse()?,
        tile_elements: a[5].parse()?,
        workers: WorkerConfig {
            workers,
            queue_capacity: workers.checked_mul(2).ok_or("worker count overflow")?,
        },
    };
    let inputs = if a.len() == required + 1 {
        load_inputs(Path::new(&a[required]), &limits)?
    } else {
        TensorSet::new()
    };
    let mut prepared = if optimized {
        let tuning = a[0].ends_with("-tuned").then_some(ResidentTuneConfig {
            max_trial_scratch_bytes: config.scratch_budget / 2,
            ..ResidentTuneConfig::default()
        });
        PreparedExecution::new_packed_optimized(
            &graph,
            &limits,
            config,
            PreparedPackedConfig {
                max_cache_bytes: a[6].parse()?,
                kernel: KernelPolicy::Auto,
            },
            PackedExecutionOptions {
                algorithm: ResidentAlgorithm::Blocked { block_k: 64 },
                fuse_epilogues: true,
                tuning,
            },
        )?
    } else if packed {
        PreparedExecution::new_packed(
            &graph,
            &limits,
            config,
            PreparedPackedConfig {
                max_cache_bytes: a[6].parse()?,
                kernel: KernelPolicy::Auto,
            },
        )?
    } else {
        PreparedExecution::new(&graph, &limits, config)?
    };
    let report = prepared.execute(&inputs, &CancellationToken::new())?;
    if a[0].starts_with("verify-") {
        let mut check = compare_outputs(
            &report.outputs,
            &reference_outputs(&graph, &inputs, &limits)?,
            None,
        )?;
        check.candidate = report.device.into();
        println!("{}", serde_json::to_string_pretty(&check)?);
        Ok(check.passed)
    } else {
        println!("{}", serde_json::to_string_pretty(&report)?);
        Ok(true)
    }
}
