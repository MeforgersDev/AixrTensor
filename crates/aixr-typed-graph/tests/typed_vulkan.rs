#![cfg(feature = "vulkan")]
use aixr_typed_graph::{execute, execute_vulkan, Graph, Limits, TensorSet};
use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
use serde_json::{json, Value};

fn backend() -> VulkanBackend {
    let index = std::env::var("AIXR_VULKAN_DEVICE")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let devices = enumerate_devices().unwrap();
    let policy = if std::env::var_os("AIXR_REQUIRE_PHYSICAL_GPU").is_some() {
        AdapterPolicy::PhysicalGpuOnly
    } else {
        AdapterPolicy::AnyVulkan
    };
    let gpu = VulkanBackend::new_expected_uuid(index, devices[index].uuid, policy).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(gpu.info().kind, AdapterKind::SoftwareCpu);
    }
    gpu
}
fn graph(v: Value) -> Graph {
    serde_json::from_value(v).unwrap()
}
fn inputs(v: Value) -> TensorSet {
    serde_json::from_value(v).unwrap()
}
fn fixture() -> (Graph, TensorSet) {
    // Out of order declaration exercises strict validated topological dispatch.
    // A duplicate edge and reshape alias retain exact resource ownership.
    let g = graph(json!({
        "version":1,
        "inputs":[
            {"id":"a","shape":[2,1,3],"dtype":"i32"},
            {"id":"b","shape":[1,4,1],"dtype":"i32","constant":{"dtype":"i32","values":[0,2,-3,7]}},
            {"id":"two","shape":[],"dtype":"i32","constant":{"dtype":"i32","values":[2]}},
            {"id":"byte","shape":[2,1],"dtype":"u8","constant":{"dtype":"u8","values":[0,255]}},
            {"id":"bias","shape":[1,3],"dtype":"u8","constant":{"dtype":"u8","values":[1,2,254]}},
            {"id":"unused","shape":[],"dtype":"i32","constant":{"dtype":"i32","values":[42]}}
        ],
        "nodes":[
            {"id":"out","inputs":["positive"],"op":{"kind":"not"}},
            {"id":"positive","inputs":["both","two"],"op":{"kind":"compare","op":"gt"}},
            {"id":"both","inputs":["sum","sum"],"op":{"kind":"integer_binary","op":"add","overflow":"checked"}},
            {"id":"sum","inputs":["a","b"],"op":{"kind":"integer_binary","op":"add","overflow":"wrapping"}},
            {"id":"byte_out","inputs":["byte","bias"],"op":{"kind":"integer_binary","op":"add","overflow":"saturating"}},
            {"id":"alias","inputs":["out"],"op":{"kind":"reshape","shape":[8,3]}},
            {"id":"repeat","inputs":["two"],"op":{"kind":"broadcast","shape":[2,2]}},
            {"id":"unused_node","inputs":["two"],"op":{"kind":"integer_unary","op":"neg","overflow":"checked"}}
        ],
        "outputs":["alias","byte_out","repeat","sum"]
    }));
    let external = inputs(
        json!({"a":{"shape":[2,1,3],"data":{"dtype":"i32","values":[-16777217,1,2,16777217,4,-5]}}}),
    );
    (g, external)
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn typed_graph_exact_cpu_and_independent_oracles_and_real_resident_counters() {
    let gpu = backend();
    let (g, external) = fixture();
    let limits = Limits::default();
    let cpu = execute(&g, &external, &limits).unwrap();
    let r = execute_vulkan(&g, &external, &limits, &gpu, 4096).unwrap();
    assert_eq!(
        serde_json::to_value(&r.outputs).unwrap(),
        serde_json::to_value(&cpu.outputs).unwrap()
    );
    let a = [-16_777_217i32, 1, 2, 16_777_217, 4, -5];
    let b = [0, 2, -3, 7];
    let mut sums = Vec::new();
    let mut mask = Vec::new();
    for row in 0..2 {
        for x in b {
            for col in 0..3 {
                let v = a[row * 3 + col] + x;
                sums.push(v);
                mask.push(v * 2 <= 2);
            }
        }
    }
    assert_eq!(
        serde_json::to_value(&r.outputs).unwrap(),
        json!({
            "alias":{"shape":[8,3],"data":{"dtype":"bool","values":mask}},
            "byte_out":{"shape":[2,3],"data":{"dtype":"u8","values":[1,2,254,255,255,255]}},
            "repeat":{"shape":[2,2],"data":{"dtype":"i32","values":[2,2,2,2]}},
            "sum":{"shape":[2,4,3],"data":{"dtype":"i32","values":sums}}
        })
    );
    assert_eq!(r.device, "vulkan:typed_native");
    assert!(!r.fallback_used);
    assert_eq!(r.adapter_uuid, gpu.info().uuid);
    assert_eq!(r.executed_nodes, 8);
    assert_eq!(r.stats.dispatches, 7); // reshape has no shader
    assert_eq!(r.stats.tensor_upload_bytes, 52); // unused input skipped
    assert_eq!(r.stats.validation_download_bytes, 8); // checked add + checked dead neg
    assert_eq!(r.stats.download_bytes, 24 + 8 + 16 + 96 + 8);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0); // disabled cache, no leaked aliases
    assert!(r.admitted_resident_word_bytes as usize > r.validated_logical_bytes);
    eprintln!("typed graph native adapter {} {:?}, {} dispatches, {} bytes resident bound, {} upload + {} validation bytes",r.adapter_name,r.adapter_kind,r.stats.dispatches,r.admitted_resident_word_bytes,r.stats.tensor_upload_bytes,r.stats.validation_download_bytes);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn reject_unsupported_dead_nodes_i64_capability_and_widening_budget_before_device_traffic() {
    let gpu = backend();
    let (mut g, external) = fixture();
    let l = Limits::default();
    let before = gpu.stats();
    assert!(execute_vulkan(&g, &external, &l, &gpu, 100)
        .unwrap_err()
        .to_string()
        .contains("resident word admission"));
    assert_eq!(gpu.stats(), before);
    let invalid = inputs(json!({"a":{"shape":[6],"data":{"dtype":"i32","values":[1,2,3,4,5,6]}}}));
    assert!(execute_vulkan(&g, &invalid, &l, &gpu, 4096).is_err());
    assert_eq!(gpu.stats(), before);

    // Concat is now a strict native operation. Observe the former dead
    // node's result and verify its actual layout and exact integer values.
    g.nodes.push(
        serde_json::from_value(
            json!({"id":"joined","inputs":["a","a"],"op":{"kind":"concat","axis":0}}),
        )
        .unwrap(),
    );
    g.outputs.push("joined".into());
    let joined = execute_vulkan(&g, &external, &l, &gpu, 4096).unwrap();
    assert!(!joined.fallback_used);
    assert_eq!(joined.stats.dispatches, 8);
    assert_eq!(
        serde_json::to_value(&joined.outputs["joined"]).unwrap(),
        json!({"shape":[4,1,3],"data":{"dtype":"i32","values":[-16777217,1,2,16777217,4,-5,-16777217,1,2,16777217,4,-5]}})
    );
    assert_eq!(
        serde_json::to_value(&joined.outputs).unwrap(),
        serde_json::to_value(execute(&g, &external, &l).unwrap().outputs).unwrap()
    );
    let before = gpu.stats();
    // A genuinely unsupported dead F32 Sin must still prevent all traffic.
    g.inputs.push(
        serde_json::from_value(
            json!({"id":"angle","shape":[1],"dtype":"f32","constant":{"dtype":"f32","values":[0.0]}}),
        )
        .unwrap(),
    );
    g.nodes.push(
        serde_json::from_value(
            json!({"id":"dead_sin","inputs":["angle"],"op":{"kind":"float_unary","op":"sin"}}),
        )
        .unwrap(),
    );
    assert!(execute_vulkan(&g, &external, &l, &gpu, 4096)
        .unwrap_err()
        .to_string()
        .contains("unsupported"));
    assert_eq!(gpu.stats(), before);

    let i64_g = graph(json!({
        "version":1,
        "inputs":[{"id":"x","dtype":"i64","shape":[1],"constant":{"dtype":"i64","values":[9007199254740993i64]}}],
        "nodes":[],"outputs":["x"]
    }));
    let cap = if gpu.info().shader_int64 { 7 } else { 4096 };
    let error = execute_vulkan(&i64_g, &TensorSet::new(), &l, &gpu, cap)
        .unwrap_err()
        .to_string();
    assert!(error.contains(if gpu.info().shader_int64 {
        "resident word admission"
    } else {
        "I64"
    }));
    assert_eq!(gpu.stats(), before);
    let f64_g = graph(json!({
        "version":1,
        "inputs":[{"id":"x","dtype":"f64","shape":[1],"constant":{"dtype":"f64","values":[1.0]}}],
        "nodes":[],"outputs":["x"]
    }));
    if gpu.info().shader_int64 {
        // F64 backing is now explicitly resident as raw IEEE words.
        let report = execute_vulkan(&f64_g, &TensorSet::new(), &l, &gpu, 4096).unwrap();
        assert!(
            matches!(&report.outputs["x"].data,aixr_typed_graph::Data::F64(v) if v.len()==1 && v[0].value()==1.0)
        );
    } else {
        assert!(execute_vulkan(&f64_g, &TensorSet::new(), &l, &gpu, 4096)
            .unwrap_err()
            .to_string()
            .contains("F64"));
        assert_eq!(gpu.stats(), before);
    }
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn empty_graph_and_failure_status_cleanup() {
    let gpu = backend();
    let l = Limits::default();
    let empty = graph(json!({
        "version":1,
        "inputs":[{"id":"a","dtype":"u8","shape":[0,3],"constant":{"dtype":"u8","values":[]}},
                  {"id":"b","dtype":"u8","shape":[],"constant":{"dtype":"u8","values":[0]}}],
        "nodes":[{"id":"empty","inputs":["a","b"],"op":{"kind":"integer_binary","op":"div","overflow":"checked"}}],
        "outputs":["empty"]
    }));
    let report = execute_vulkan(&empty, &TensorSet::new(), &l, &gpu, 4096).unwrap();
    assert_eq!(report.stats.dispatches, 0);
    assert_eq!(report.stats.validation_download_bytes, 0);
    assert_eq!(report.stats.download_bytes, 0);
    assert_eq!(
        serde_json::to_value(report.outputs).unwrap(),
        json!({"empty":{"shape":[0,3],"data":{"dtype":"u8","values":[]}}})
    );
    let zero = graph(json!({
        "version":1,
        "inputs":[{"id":"a","dtype":"i32","shape":[2],"constant":{"dtype":"i32","values":[-2147483648,1]}},
                  {"id":"b","dtype":"i32","shape":[2],"constant":{"dtype":"i32","values":[-1,0]}}],
        "nodes":[{"id":"bad","inputs":["a","b"],"op":{"kind":"integer_binary","op":"div","overflow":"checked"}}],
        "outputs":["bad"]
    }));
    let before = gpu.stats();
    let err = execute_vulkan(&zero, &TensorSet::new(), &l, &gpu, 4096).unwrap_err();
    assert!(err.to_string().contains("node bad"));
    assert!(err.to_string().contains("zero"));
    assert_eq!(gpu.stats().download_bytes - before.download_bytes, 4);
    assert_eq!(
        gpu.stats().validation_download_bytes - before.validation_download_bytes,
        4
    );
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    // A failed checked graph cannot poison later actual native execution.
    let (good, external) = fixture();
    assert!(execute_vulkan(&good, &external, &l, &gpu, 4096).is_ok());
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn actual_typed_vulkan_cli_json_and_explicit_software_selection() {
    use std::{fs, process::Command};
    let dir = std::env::temp_dir().join(format!("aixr-vk-typed-test-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let (g, external) = fixture();
    let graph_path = dir.join("graph.json");
    let inputs_path = dir.join("input.json");
    fs::write(&graph_path, serde_json::to_vec(&g).unwrap()).unwrap();
    fs::write(&inputs_path, serde_json::to_vec(&external).unwrap()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_aixr-typed-graph"))
        .args([
            "vulkan-run",
            graph_path.to_str().unwrap(),
            "0",
            "allow-software",
            inputs_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["device"], "vulkan:typed_native");
    assert_eq!(report["fallback_used"], false);
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(report["adapter_kind"], "SoftwareCpu");
        let denied = Command::new(env!("CARGO_BIN_EXE_aixr-typed-graph"))
            .args([
                "vulkan-run",
                graph_path.to_str().unwrap(),
                "0",
                "physical",
                inputs_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert_eq!(denied.status.code(), Some(2));
        assert!(denied.stdout.is_empty());
    }
    let cpu = execute(&g, &external, &Limits::default()).unwrap();
    assert_eq!(
        report["outputs"],
        serde_json::to_value(cpu.outputs).unwrap()
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore = "requires real Vulkan ICD"]
fn dynamic_scan_then_triangle_strict_vulkan_matches_native_cpu() {
    let gpu = backend();
    let g = graph(json!({
      "version":1,"inputs":[{"id":"x","shape":[2,2,3],"dtype":"i64"},
        {"id":"axis","shape":[],"dtype":"i32"},{"id":"k","shape":[],"dtype":"i64"}],
      "nodes":[{"id":"scan","inputs":["x","axis"],"op":{"kind":"cumulative_sum","leading_axes":1,"exclusive":true,"reverse":true,"overflow":"checked"}},
        {"id":"out","inputs":["scan","k"],"op":{"kind":"triangular","upper":true}}],
      "outputs":["out"]
    }));
    for axis in [-2, -1, 0, 1] {
        let external = inputs(json!({
           "x":{"shape":[2,2,3],"data":{"dtype":"i64","values":[1,2,3,4,5,6,7,8,9,10,11,12]}},
           "axis":{"shape":[],"data":{"dtype":"i32","values":[axis]}},
           "k":{"shape":[],"data":{"dtype":"i64","values":[-1]}}
        }));
        let cpu = execute(&g, &external, &Limits::default()).unwrap();
        let dev = execute_vulkan(&g, &external, &Limits::default(), &gpu, 65536).unwrap();
        assert_eq!(
            serde_json::to_value(cpu.outputs).unwrap(),
            serde_json::to_value(dev.outputs).unwrap()
        );
    }
}
