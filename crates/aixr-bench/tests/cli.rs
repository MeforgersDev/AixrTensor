use std::process::Command;

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_aixr-bench"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn cli_verify_prints_structured_result() {
    let output = run(&[
        "matmul",
        "--m",
        "2",
        "--n",
        "4",
        "--k",
        "3",
        "--dtype",
        "f64",
        "--verify-only",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["workload"]["kind"], "matmul");
    assert_eq!(json["output_shape"], serde_json::json!([2, 4]));
    assert_eq!(json["candidate_dtype"], "f64");
    assert_eq!(json["comparison"]["passed"], true);
    assert!(json.get("samples_per_engine").is_none());
}

#[test]
fn cli_timing_csv_contains_two_native_engines() {
    let output = run(&[
        "elementwise",
        "--elements",
        "64",
        "--warmup",
        "0",
        "--samples",
        "2",
        "--format",
        "csv",
    ]);
    assert!(output.status.success());
    let result = String::from_utf8(output.stdout).unwrap();
    assert_eq!(result.lines().count(), 3);
    assert!(result.contains("independent-scalar-cpu,f64"));
    assert!(result.contains("aixr-core-native-cpu,f32"));
}

#[test]
fn cli_rejects_invalid_options_without_measuring() {
    for args in [
        vec!["matmul", "--rows", "3"],
        vec!["reduce", "--samples", "0"],
        vec!["elementwise", "--dtype", "fake"],
        vec!["matmul", "--n"],
        vec!["matmul", "--m", "2", "--m", "3"],
        vec!["matmul", "--unknown", "1"],
    ] {
        let output = run(&args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(output.stdout.is_empty());
        assert!(!output.stderr.is_empty());
    }
    assert!(run(&["--help"]).status.success());
}
