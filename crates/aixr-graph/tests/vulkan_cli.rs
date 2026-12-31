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
