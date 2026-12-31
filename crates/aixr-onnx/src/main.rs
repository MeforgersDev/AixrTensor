use aixr_graph::Limits;
use std::{error::Error, path::Path};

fn usage() -> &'static str {
    "Usage: aixr-onnx import MODEL.onnx OUTPUT.axt.json\n       aixr-onnx run MODEL.onnx [INPUTS.json|INPUTS.safetensors]\n"
}
fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("aixr-onnx: {e}");
            std::process::ExitCode::from(2)
        }
    }
}
fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        print!("{}", usage());
        return Ok(());
    }
    if !(2..=3).contains(&args.len()) {
        return Err(usage().into());
    }
    let limits = Limits::default();
    let graph = aixr_onnx::load(Path::new(&args[1]), &limits)?;
    match args[0].to_str() {
        Some("import") if args.len() == 3 => {
            let bytes = serde_json::to_vec_pretty(&graph)?;
            aixr_graph::io::write_new(Path::new(&args[2]), &bytes, limits.graph_file_bytes)?;
        }
        Some("run") => {
            let inputs = if args.len() == 3 {
                aixr_graph::io::load_inputs(Path::new(&args[2]), &limits)?
            } else {
                Default::default()
            };
            let report = aixr_graph::execute(&graph, &inputs, &limits)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        _ => return Err(usage().into()),
    }
    Ok(())
}
