use aixr_graph::{
    io::{load_inputs, read_bounded},
    oracle::{compare_outputs, reference_outputs},
    Limits,
};
use std::path::Path;
fn main() -> std::process::ExitCode {
    match run() {
        Ok(true) => std::process::ExitCode::SUCCESS,
        Ok(false) => std::process::ExitCode::from(3),
        Err(e) => {
            eprintln!("aixr-dynamic: {e}");
            std::process::ExitCode::from(2)
        }
    }
}
fn run() -> Result<bool, Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    let guarded = a.first().and_then(|s| s.to_str()) == Some("guarded-run");
    if (guarded && !(3..=1026).contains(&a.len())) || (!guarded && a.len() != 3) {
        return Err("usage: aixr-dynamic specialize|run|verify GRAPH INPUTS; guarded-run GRAPH INPUTS [INPUTS ...]".into());
    }
    let l = Limits::default();
    let g = aixr_dynamic::parse(&read_bounded(Path::new(&a[1]), l.graph_file_bytes)?, &l)?;
    if guarded {
        let artifact = aixr_dynamic::GuardedArtifact::compile(&g, &l)?;
        for path in &a[2..] {
            let input = load_inputs(Path::new(path), &l)?;
            println!(
                "{}",
                serde_json::to_string(&serde_json::json!({
                    "symbol_count": artifact.symbol_count(),
                    "guard_instructions": artifact.instruction_count(),
                    "report": artifact.run(&input)?
                }))?
            );
        }
        return Ok(true);
    }
    let inputs = load_inputs(Path::new(&a[2]), &l)?;
    let s = aixr_dynamic::specialize(&g, &inputs, &l)?;
    match a[0].to_str() {
        Some("specialize") => {
            println!("{}", serde_json::to_string_pretty(&s)?);
            Ok(true)
        }
        Some("run") => {
            println!(
                "{}",
                serde_json::to_string_pretty(&aixr_graph::execute(&s.graph, &inputs, &l)?)?
            );
            Ok(true)
        }
        Some("verify") => {
            let r = aixr_graph::execute(&s.graph, &inputs, &l)?;
            let check =
                compare_outputs(&r.outputs, &reference_outputs(&s.graph, &inputs, &l)?, None)?;
            println!("{}", serde_json::to_string_pretty(&check)?);
            Ok(check.passed)
        }
        _ => Err("unsupported command".into()),
    }
}
