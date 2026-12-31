use aixr_graph::{
    io::read_bounded,
    oracle::compare_outputs,
    quant_graph::{parse, reference, run_cpu},
    Limits,
};
fn main() -> std::process::ExitCode {
    match run() {
        Ok(true) => std::process::ExitCode::SUCCESS,
        Ok(false) => std::process::ExitCode::from(3),
        Err(e) => {
            eprintln!("aixr-quant-graph: {e}");
            std::process::ExitCode::from(2)
        }
    }
}
fn run() -> Result<bool, Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 2 || a.len() > 4 || !matches!(a[0].as_str(), "run" | "verify") {
        return Err(
            "usage: aixr-quant-graph run|verify GRAPH [cpu|vulkan:INDEX] [--allow-software-vulkan]"
                .into(),
        );
    }
    let l = Limits::default();
    let g = parse(
        &read_bounded(std::path::Path::new(&a[1]), l.graph_file_bytes)?,
        &l,
    )?;
    let dev = a.get(2).map(String::as_str).unwrap_or("cpu");
    let soft = a.get(3).is_some_and(|v| v == "--allow-software-vulkan");
    if a.len() == 4 && (!soft || dev == "cpu") {
        return Err("invalid option".into());
    }
    let report = if dev == "cpu" {
        run_cpu(&g, &l)?
    } else if let Some(index) = dev.strip_prefix("vulkan:") {
        let index: usize = index.parse()?;
        #[cfg(feature = "vulkan")]
        {
            aixr_graph::quant_graph::run_vulkan(&g, &l, index, soft)?
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = index;
            return Err("Vulkan feature not built".into());
        }
    } else {
        return Err("unsupported device".into());
    };
    if a[0] == "verify" {
        let mut check = compare_outputs(&report.outputs, &reference(&g, &l)?, None)?;
        check.candidate = report.device.clone();
        println!("{}", serde_json::to_string_pretty(&check)?);
        Ok(check.passed)
    } else {
        println!("{}", serde_json::to_string_pretty(&report)?);
        Ok(true)
    }
}
