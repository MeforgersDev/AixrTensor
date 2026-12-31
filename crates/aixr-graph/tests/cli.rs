use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "aixr-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn tool() -> Command {
    Command::new(env!("CARGO_BIN_EXE_aixr"))
}
fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("fixtures/matmul_bias_relu.axt.json")
}

#[test]
fn actual_cli_run_verify_trace_and_safe_output() {
    let tmp = Temp::new();
    let out = tmp.0.join("result.safetensors");
    let trace = tmp.0.join("trace.json");
    let run = tool()
        .arg("run")
        .arg(fixture())
        .arg("--strict-device")
        .arg("--device")
        .arg("cpu")
        .arg("--output")
        .arg(&out)
        .arg("--trace")
        .arg(&trace)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let report: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(
        report["outputs"]["result"]["data"],
        serde_json::json!([1.0, 4.0, 0.0, 0.0])
    );
    assert_eq!(report["trace"].as_array().unwrap().len(), 3);
    assert!(trace.is_file());
    let loaded = aixr_graph::io::load_inputs(&out, &aixr_graph::Limits::default()).unwrap();
    assert_eq!(
        loaded["result"]
            .data
            .iter()
            .map(|n| n.value())
            .collect::<Vec<_>>(),
        [1., 4., 0., 0.]
    );
    let check = tool().arg("verify").arg(fixture()).output().unwrap();
    assert!(check.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&check.stdout).unwrap()["passed"],
        true
    );
    let overwrite = tool()
        .arg("run")
        .arg(fixture())
        .arg("--output")
        .arg(&out)
        .output()
        .unwrap();
    assert!(!overwrite.status.success());
    assert!(out.is_file());
}
#[test]
fn actual_cli_benchmark_and_devices() {
    let cmd = tool()
        .args([
            "bench",
            "matmul",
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
        ])
        .output()
        .unwrap();
    assert!(
        cmd.status.success(),
        "{}",
        String::from_utf8_lossy(&cmd.stderr)
    );
    let data: Value = serde_json::from_slice(&cmd.stdout).unwrap();
    assert_eq!(data["oracle_verified"], true);
    assert_eq!(data["iterations"], 3);
    assert_eq!(data["shape"], serde_json::json!([3, 5, 7]));
    let devices = tool().args(["devices", "--json"]).output().unwrap();
    assert!(devices.status.success());
    let d: Value = serde_json::from_slice(&devices.stdout).unwrap();
    assert_eq!(d[0]["id"], "cpu");
    assert_eq!(d[0]["physical_gpu"], false);
}
#[test]
fn cli_rejects_invalid_options_and_false_gpu() {
    let r = tool()
        .arg("run")
        .arg(fixture())
        .args(["--device", "unavailable-gpu"])
        .output()
        .unwrap();
    assert_eq!(r.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&r.stderr).contains("unsupported"));
    let r = tool()
        .arg("run")
        .arg(fixture())
        .args(["--device", "cpu", "--device", "cpu"])
        .output()
        .unwrap();
    assert_eq!(r.status.code(), Some(2));
}
#[test]
fn cli_verification_failure_is_distinct_exit_code() {
    let tmp = Temp::new();
    let path = tmp.0.join("failure.json");
    fs::write(&path,r#"{"version":1,"inputs":[{"id":"x","dtype":"f32","shape":[3],"data":[10000000000.0,1,-10000000000.0]}],"nodes":[{"id":"y","op":"sum","inputs":["x"],"attrs":{"axes":[0]}}],"outputs":["y"]}"#).unwrap();
    let result = tool().arg("verify").arg(path).output().unwrap();
    assert_eq!(result.status.code(), Some(3));
    assert_eq!(
        serde_json::from_slice::<Value>(&result.stdout).unwrap()["passed"],
        false
    );
}
