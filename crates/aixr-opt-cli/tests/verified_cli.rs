use aixr_graph::{
    execute,
    io::parse_graph,
    schema::{Limits, TensorSet},
};
use aixr_opt::OptimizationOptions;
use aixr_opt_cli::optimize_and_verify;
#[test]
fn actual_graph_optimization_verified_before_publication() {
    let bytes = include_bytes!("../fixtures/matmul_bias_relu.axt.json");
    let limits = Limits::default();
    let graph = parse_graph(bytes, &limits).unwrap();
    let (new, report) = optimize_and_verify(
        &graph,
        &TensorSet::new(),
        &limits,
        &OptimizationOptions::default(),
    )
    .unwrap();
    assert!(report.exact_original_vs_optimized.passed);
    assert!(report.original_vs_oracle.passed && report.optimized_vs_oracle.passed);
    assert!(new.nodes.len() <= graph.nodes.len());
    assert_eq!(
        execute(&new, &TensorSet::new(), &limits)
            .unwrap()
            .outputs
            .values()
            .next()
            .unwrap()
            .data
            .iter()
            .map(|s| s.value())
            .collect::<Vec<_>>(),
        vec![1., 4., 0., 0.]
    );
}
#[test]
fn native_cli_rejects_existing_output() {
    use std::{
        fs,
        process::Command,
        time::{SystemTime, UNIX_EPOCH},
    };
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("aixr-opt-cli-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let input = dir.join("input.json");
    fs::write(
        &input,
        include_bytes!("../fixtures/matmul_bias_relu.axt.json"),
    )
    .unwrap();
    let output = dir.join("optimized.json");
    let bin = env!("CARGO_BIN_EXE_aixr-optimize");
    let run = || {
        Command::new(bin)
            .arg(&input)
            .arg("--output")
            .arg(&output)
            .output()
            .unwrap()
    };
    assert!(run().status.success());
    let before = fs::read(&output).unwrap();
    assert!(!run().status.success());
    assert_eq!(fs::read(&output).unwrap(), before);
    fs::remove_dir_all(&dir).unwrap();
}
