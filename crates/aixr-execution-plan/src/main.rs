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
