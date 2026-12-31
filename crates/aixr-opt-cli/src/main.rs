use aixr_graph::{
    io::{load_graph, load_inputs, write_new},
    schema::{Limits, TensorSet},
};
use aixr_opt::OptimizationOptions;
use aixr_opt_cli::optimize_and_verify;
use std::{path::PathBuf, process::ExitCode};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let graph = args.next().ok_or("missing input graph")?;
    if graph == "--help" {
        println!(
            "aixr-optimize GRAPH --output FILE [--inputs FILE] [--no-fold] [--no-cse] [--no-dce]"
        );
        return Ok(());
    }
    let mut out = None;
    let mut external = None;
    let mut options = OptimizationOptions::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--output" if out.is_none() => {
                out = Some(PathBuf::from(args.next().ok_or("missing output path")?))
            }
            "--inputs" if external.is_none() => {
                external = Some(PathBuf::from(args.next().ok_or("missing input path")?))
            }
            "--no-fold" => options.constant_folding = false,
            "--no-cse" => options.structural_cse = false,
            "--no-dce" => options.dead_node_pruning = false,
            _ => return Err(format!("unknown or duplicate option: {arg}").into()),
        }
    }
    let out = out.ok_or("missing --output")?;
    let limits = Limits::default();
    let graph = load_graph(&PathBuf::from(graph), &limits)?;
    let inputs = if let Some(file) = external {
        load_inputs(&file, &limits)?
    } else {
        TensorSet::new()
    };
    let (optimized, report) = optimize_and_verify(&graph, &inputs, &limits, &options)?;
    let bytes = serde_json::to_vec_pretty(&optimized)?;
    // Only create a new file, never overwrite input or prior result.
    let report = serde_json::to_string_pretty(&report)?;
    write_new(&out, &bytes, limits.graph_file_bytes)?;
    println!("{report}");
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("aixr-optimize: {e}");
            ExitCode::from(2)
        }
    }
}
