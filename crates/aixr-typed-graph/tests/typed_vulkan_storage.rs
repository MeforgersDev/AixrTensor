#![cfg(feature = "vulkan")]
use aixr_typed_graph::{execute, execute_vulkan, Graph, Limits, TensorSet};
use aixr_vulkan::{enumerate_devices, AdapterKind, AdapterPolicy, VulkanBackend};
use serde_json::{json, Value};
fn gpu() -> VulkanBackend {
    let d = enumerate_devices().unwrap();
    let i = std::env::var("AIXR_VULKAN_TEST_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let g = VulkanBackend::new_expected_uuid(i, d[i].uuid, AdapterPolicy::AnyVulkan).unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert_eq!(g.info().kind, AdapterKind::SoftwareCpu);
    }
    assert!(g.info().shader_int64);
    g
}
fn graph(v: Value) -> Graph {
    serde_json::from_value(v).unwrap()
}
#[test]
#[ignore = "actual shaderInt64 Vulkan ICD"]
fn native_scatter_cast_graph_preflight_and_exact_output() {
    let g = gpu();
    let f = graph(json!({
        "version":1,
        "inputs":[
            {"id":"b","shape":[2,3],"dtype":"i64","constant":{"dtype":"i64","values":[9007199254740993i64,0,-9007199254740993i64,8,7,6]}},
            {"id":"ids","shape":[2,3],"dtype":"i64","constant":{"dtype":"i64","values":[1,1,0,2,2,2]}},
            {"id":"u","shape":[2,3],"dtype":"i64","constant":{"dtype":"i64","values":[2,3,-1,4,5,6]}},
            {"id":"f","shape":[2,2],"dtype":"f64","constant":{"dtype":"f64","values":[-0.0,16777216.0,255.0,-2147483648.0]}},
            {"id":"bytes","shape":[2,3,2],"dtype":"u8","constant":{"dtype":"u8","values":[0,1,2,3,4,5,6,7,8,9,10,11]}},
            {"id":"nd","shape":[2,2,1],"dtype":"i64","constant":{"dtype":"i64","values":[2,2,0,1]}},
            {"id":"upd","shape":[2,2,2],"dtype":"u8","constant":{"dtype":"u8","values":[255,7,4,9,8,3,100,120]}}
        ],
        "nodes":[
            {"id":"final","inputs":["to32"],"op":{"kind":"cast","to":"i32","mode":"exact"}},
            {"id":"to32","inputs":["f"],"op":{"kind":"cast","to":"f32","mode":"round_float"}},
            {"id":"back","inputs":["final"],"op":{"kind":"cast","to":"f64","mode":"exact"}},
            {"id":"set","inputs":["b","ids","u"],"op":{"kind":"scatter_set","axis":1}},
            {"id":"add","inputs":["b","ids","u"],"op":{"kind":"integer_scatter_add","axis":1,"overflow":"checked"}},
            {"id":"packed","inputs":["bytes","nd","upd"],"op":{"kind":"integer_scatter_nd_add","batch_dims":1,"overflow":"saturating"}}
        ],
        "outputs":["final","to32","back","set","add","packed"]
    }));
    let limits = Limits::default();
    let inputs = TensorSet::new();
    let actual = execute_vulkan(&f, &inputs, &limits, &g, 16384).unwrap();
    let cpu = execute(&f, &inputs, &limits).unwrap();
    let native = serde_json::to_value(&actual.outputs).unwrap();
    let expected = serde_json::to_value(cpu.outputs).unwrap();
    assert_eq!(native, expected);
    assert_eq!(
        native["final"]["data"]["values"],
        json!([0, 16777216, 255, -2147483648i32])
    );
    assert_eq!(
        native["set"]["data"]["values"],
        json!([-1, 3, -9007199254740993i64, 8, 7, 6])
    );
    assert_eq!(
        native["add"]["data"]["values"],
        json!([9007199254740992i64, 5, -9007199254740993i64, 8, 7, 21])
    );
    assert_eq!(
        native["packed"]["data"]["values"],
        json!([0, 1, 2, 3, 255, 21, 14, 10, 108, 129, 10, 11])
    );
    assert!(!actual.fallback_used);
    assert_eq!(actual.stats.dispatches, 6);
    assert_eq!(actual.stats.validation_download_bytes, 5 * 4);
    // Exact unsupported graph prefix rejected before any upload, even if dead.
    let before = g.stats();
    let mut bad = f.clone();
    bad.nodes.push(
        serde_json::from_value(
            json!({"id":"dead","inputs":["f"],"op":{"kind":"float_unary","op":"sin"}}),
        )
        .unwrap(),
    );
    assert!(execute_vulkan(&bad, &inputs, &limits, &g, 16384).is_err());
    assert_eq!(g.stats(), before);
    // Fractional input admitted, then a genuine native flag rejects exact cast.
    let bad = graph(
        json!({"version":1,"inputs":[{"id":"x","dtype":"f64","shape":[2],"constant":{"dtype":"f64","values":[1.0,1.5]}}],"nodes":[{"id":"y","inputs":["x"],"op":{"kind":"cast","to":"i64","mode":"exact"}}],"outputs":["y"]}),
    );
    let before = g.stats();
    assert!(execute_vulkan(&bad, &inputs, &limits, &g, 16384).is_err());
    assert_eq!(
        g.stats().validation_download_bytes - before.validation_download_bytes,
        4
    );
    println!("six-node native scatter/cast graph CPU and independent scalar oracle, exact resident counters and strict preflight");
}
