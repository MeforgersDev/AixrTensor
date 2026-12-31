#![cfg(feature = "vulkan")]
use serde_json::{json, Value};
use std::{env, path::PathBuf, process::Command};

fn executable() -> Command {
    Command::new(env!("CARGO_BIN_EXE_aixr"))
}
fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/matmul_bias_relu.axt.json")
}

/// Deliberately ignored by default: a passing generic CI lane must not imply
/// physical GPU qualification. Run explicitly with a driver and adapter index.
#[test]
#[ignore = "requires explicitly qualified Vulkan adapter (software or physical)"]
fn actual_vulkan_cli_matmul_bias_relu_and_oracle() {
    let adapter: usize = env::var("AIXR_VULKAN_TEST_DEVICE")
        .expect("set AIXR_VULKAN_TEST_DEVICE")
        .parse()
        .expect("numeric adapter index");
    let software = env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let device = format!("vulkan:{adapter}");
    let mut command = executable();
    command
        .arg("run")
        .arg(fixture())
        .arg("--strict-device")
        .arg("--device")
        .arg(&device);
    if software {
        command.arg("--allow-software-vulkan");
    }
    let output = command.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        actual["outputs"]["result"]["data"],
        json!([1.0, 4.0, 0.0, 0.0])
    );
    assert_eq!(actual["device"], device);
    assert_eq!(actual["fallback_used"], false);
    assert_eq!(actual["vulkan"]["dispatches"], 3);
    assert_eq!(actual["vulkan"]["tensor_upload_bytes"], 56);
    assert_eq!(actual["vulkan"]["download_bytes"], 16);
    assert!(actual["vulkan"]["parameter_upload_bytes"].as_u64().unwrap() > 0);
    for row in actual["trace"].as_array().unwrap() {
        assert_eq!(row["device"], device);
        assert_eq!(row["backend"], "aixr-vulkan native Vulkan");
    }
    let physical = actual["vulkan"]["adapter"]["physical_gpu"]
        .as_bool()
        .unwrap();
    if !software {
        assert!(physical);
    }
    if !physical {
        let rejected = executable()
            .arg("run")
            .arg(fixture())
            .arg("--strict-device")
            .arg("--device")
            .arg(&device)
            .output()
            .unwrap();
        assert!(
            !rejected.status.success(),
            "software adapter was accepted without explicit software opt-in"
        );
    }
    let mut command = executable();
    command
        .arg("verify")
        .arg(fixture())
        .arg("--candidate")
        .arg(&device)
        .arg("--reference")
        .arg("cpu-f64");
    if software {
        command.arg("--allow-software-vulkan");
    }
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&result.stdout).unwrap()["passed"],
        true
    );
    eprintln!("adapter={} physical_gpu={} actual_device_resident_dispatches=3 tensor_upload_bytes=56 download_bytes=16",
        actual["vulkan"]["adapter"]["name"],physical);
}

#[test]
#[ignore = "requires explicit Vulkan adapter"]
fn actual_vulkan_row_graph_matches_independent_oracle() {
    let adapter: usize = env::var("AIXR_VULKAN_TEST_DEVICE")
        .expect("set AIXR_VULKAN_TEST_DEVICE")
        .parse()
        .unwrap();
    let software = env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let device = format!("vulkan:{adapter}");
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/row_ops.axt.json");
    let mut command = executable();
    command
        .arg("run")
        .arg(&path)
        .args(["--device", &device, "--strict-device"]);
    if software {
        command.arg("--allow-software-vulkan");
    }
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["vulkan"]["dispatches"], 8);
    assert_eq!(report["vulkan"]["tensor_upload_bytes"], 48);
    assert_eq!(report["vulkan"]["download_bytes"], 256);
    assert_eq!(report["fallback_used"], false);
    assert_eq!(report["outputs"]["sum"]["data"], json!([6., 15., -6., 1.]));
    assert_eq!(report["outputs"]["mean"]["shape"], json!([2, 2, 1]));
    let mut command = executable();
    command
        .arg("verify")
        .arg(path)
        .args(["--candidate", &device, "--reference", "cpu-f64"]);
    if software {
        command.arg("--allow-software-vulkan");
    }
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{} {}",
        String::from_utf8_lossy(&result.stderr),
        String::from_utf8_lossy(&result.stdout)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&result.stdout).unwrap()["passed"],
        true
    );
    eprintln!(
        "row graph: 8 compute dispatches, 48 upload bytes, 256 readback bytes, oracle passed"
    );
}

#[test]
#[ignore = "requires explicit Vulkan adapter"]
fn actual_resident_matmul_benchmark_no_intermediate_transfers() {
    let adapter: usize = env::var("AIXR_VULKAN_TEST_DEVICE")
        .expect("set AIXR_VULKAN_TEST_DEVICE")
        .parse()
        .unwrap();
    let software = env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let device = format!("vulkan:{adapter}");
    let mut command = executable();
    command.args([
        "bench",
        "matmul",
        "--device",
        &device,
        "--m",
        "3",
        "--n",
        "5",
        "--k",
        "7",
        "--warmup",
        "1",
        "--iterations",
        "3",
    ]);
    if software {
        command.arg("--allow-software-vulkan");
    }
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["verified_before_timing"], true);
    assert_eq!(report["verified_after_timing"], true);
    assert_eq!(report["measured_dispatches"], 3);
    assert_eq!(report["measured_tensor_upload_bytes"], 0);
    assert_eq!(report["measured_download_bytes"], 0);
    assert_eq!(report["vulkan"]["dispatches"], 5);
    assert_eq!(report["vulkan"]["tensor_upload_bytes"], 224);
    assert_eq!(report["vulkan"]["download_bytes"], 120);
    if report["vulkan"]["adapter"]["physical_gpu"] == false {
        assert_eq!(
            report["evidence_class"],
            "software_or_nonphysical_vulkan_correctness_only"
        );
        assert!(report["physical_adapter_host_wall_gflops"].is_null());
    }
    eprintln!("resident benchmark: 3 measured native dispatches, 0 measured tensor upload/readback bytes, both verifications passed");
}

#[test]
#[ignore = "requires explicit Vulkan adapter"]
fn actual_batched_matmul_and_streaming_attention_with_resident_queries() {
    let adapter: usize = env::var("AIXR_VULKAN_TEST_DEVICE")
        .expect("set AIXR_VULKAN_TEST_DEVICE")
        .parse()
        .unwrap();
    let software = env::var("AIXR_VULKAN_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1");
    let device = format!("vulkan:{adapter}");
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/batched_attention.axt.json");
    let mut run = executable();
    run.arg("run")
        .arg(&path)
        .args(["--device", &device, "--strict-device"]);
    if software {
        run.arg("--allow-software-vulkan");
    }
    let result = run.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["fallback_used"], false);
    assert_eq!(report["vulkan"]["dispatches"], 6);
    assert_eq!(report["vulkan"]["tensor_upload_bytes"], 440);
    assert_eq!(report["vulkan"]["mask_upload_bytes"], 120);
    assert_eq!(report["vulkan"]["download_bytes"], 256);
    assert_eq!(report["vulkan"]["parameter_upload_bytes"], 144);
    assert_eq!(report["outputs"]["shared"]["shape"], json!([2, 2, 2, 2]));
    // With zero score scale, every allowed key carries equal weight. The
    // second row of the shared mask permits no keys and must be exactly zero.
    assert_eq!(
        report["outputs"]["shared"]["data"],
        json!([6., 8., 0., 0., 2., 6., 0., 0., 5., 7., 0., 0., 4., -6., 0., 0.])
    );
    let trace = report["trace"].as_array().unwrap();
    assert_eq!(
        trace
            .iter()
            .map(|r| r["operation"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec![
            "matmul",
            "attention",
            "attention",
            "attention",
            "add",
            "relu"
        ]
    );
    for row in trace {
        assert_eq!(row["device"], device);
        assert_eq!(row["backend"], "aixr-vulkan native Vulkan");
    }
    // Q is produced by native batched matmul and consumed three times on
    // device; no host readback or intermediate upload is reflected in stats.
    let mut verify = executable();
    verify
        .arg("verify")
        .arg(&path)
        .args(["--candidate", &device, "--reference", "cpu-f64"]);
    if software {
        verify.arg("--allow-software-vulkan");
    }
    let result = verify.output().unwrap();
    assert!(
        result.status.success(),
        "{} {}",
        String::from_utf8_lossy(&result.stderr),
        String::from_utf8_lossy(&result.stdout)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&result.stdout).unwrap()["passed"],
        true
    );
    eprintln!("batch/head attention graph: 6 native dispatches, 320 input bytes + 120 mask bytes, 256 requested output bytes; independent F64 oracle passes");
}
