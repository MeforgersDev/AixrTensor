use aixr_graph::{
    capability::{catalog, inspect_backend, Admission, Backend},
    io::load_graph,
    Limits,
};
use std::{path::Path, process::ExitCode};
fn run() -> aixr_graph::Result<bool> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [a] if a == "catalog" => {
            println!("{}", serde_json::to_string_pretty(&catalog())?);
            Ok(true)
        }
        [a, file, backend] if a == "inspect" => {
            let backend = match backend.as_str() {
                "cpu" => Backend::Cpu,
                "vulkan" => Backend::Vulkan,
                _ => {
                    return Err(aixr_graph::GraphError::Validation(
                        "backend must be cpu or vulkan".into(),
                    ))
                }
            };
            let limits = Limits::default();
            let graph = load_graph(Path::new(file), &limits)?;
            let result = inspect_backend(&graph, &limits, backend)?;
            println!("{}", serde_json::to_string_pretty(&result)?);
            Ok(result.admission == Admission::Validated)
        }
        _ => Err(aixr_graph::GraphError::Validation(
            "usage: aixr-capabilities catalog | inspect GRAPH cpu|vulkan".into(),
        )),
    }
}
fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(3),
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(2)
        }
    }
}
