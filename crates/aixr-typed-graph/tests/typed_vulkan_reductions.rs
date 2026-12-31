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

#[test]
#[ignore = "requires Vulkan ICD"]
fn resident_multi_axis_reduction_graph_exact_independent_values() {
    let gpu = backend();
    // Plan order mixes unsorted multi-axis arithmetic, both legacy single
    // axis schema forms, Boolean all/any and reduction identity aliases.
    let g = graph(json!({
        "version":1,
        "inputs":[
            {"id":"a","shape":[2,3,2],"dtype":"i32","constant":{"dtype":"i32","values":[-16777217,16777217,2,4,5,6,16777216,-16777216,1,3,7,8]}},
            {"id":"zero","shape":[],"dtype":"i32","constant":{"dtype":"i32","values":[0]}},
            {"id":"bytes","shape":[2,3],"dtype":"u8","constant":{"dtype":"u8","values":[255,2,0,1,3,4]}}
        ],
        "nodes":[
            {"id":"any","inputs":["mask"],"op":{"kind":"bool_reduce","op":"any","axis":2}},
            {"id":"all","inputs":["mask"],"op":{"kind":"bool_reduce_axes","op":"all","axes":[2,0],"keepdim":true}},
            {"id":"mask","inputs":["a","zero"],"op":{"kind":"compare","op":"gt"}},
            {"id":"sum","inputs":["a"],"op":{"kind":"integer_reduce_axes","op":"sum","axes":[2,0],"keepdim":true,"overflow":"checked"}},
            {"id":"max","inputs":["a"],"op":{"kind":"integer_reduce","op":"max","axis":1,"overflow":"checked"}},
            {"id":"identity","inputs":["sum"],"op":{"kind":"integer_reduce_axes","op":"product","axes":[],"keepdim":false,"overflow":"checked"}},
            {"id":"prod","inputs":["bytes"],"op":{"kind":"integer_reduce","op":"product","axis":1,"overflow":"saturating"}},
            {"id":"byte_min","inputs":["bytes"],"op":{"kind":"integer_reduce_axes","op":"min","axes":[0,1],"keepdim":false,"overflow":"checked"}}
        ],
        "outputs":["any","all","sum","max","identity","prod","byte_min"]
    }));
    let inputs = TensorSet::new();
    let limits = Limits::default();
    let r = execute_vulkan(&g, &inputs, &limits, &gpu, 4096).unwrap();
    let cpu = execute(&g, &inputs, &limits).unwrap();
    let expected = json!({
        "any":{"shape":[2,3],"data":{"dtype":"bool","values":[true,true,true,true,true,true]}},
        "all":{"shape":[1,3,1],"data":{"dtype":"bool","values":[false,true,true]}},
        "sum":{"shape":[1,3,1],"data":{"dtype":"i32","values":[0,10,26]}},
        "max":{"shape":[2,2],"data":{"dtype":"i32","values":[5,16777217,16777216,8]}},
        "identity":{"shape":[1,3,1],"data":{"dtype":"i32","values":[0,10,26]}},
        "prod":{"shape":[2],"data":{"dtype":"u8","values":[0,12]}},
        "byte_min":{"shape":[],"data":{"dtype":"u8","values":[0]}}
    });
    assert_eq!(serde_json::to_value(&r.outputs).unwrap(), expected);
    assert_eq!(serde_json::to_value(cpu.outputs).unwrap(), expected);
    assert!(!r.fallback_used);
    assert_eq!(r.executed_nodes, 8);
    assert_eq!(r.stats.dispatches, 7);
    assert_eq!(r.stats.tensor_upload_bytes, (12 + 1 + 6) * 4);
    assert_eq!(r.stats.validation_download_bytes, 4);
    assert_eq!(r.stats.download_bytes, (6 + 3 + 3 + 4 + 3 + 2 + 1) * 4 + 4);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires Vulkan ICD"]
fn reduction_work_limits_and_bad_axes_reject_before_upload() {
    let gpu = backend();
    let l = Limits::default();
    let g = graph(json!({
        "version":1,
        "inputs":[{"id":"a","shape":[65537],"dtype":"i32"}],
        "nodes":[{"id":"sum","inputs":["a"],"op":{"kind":"integer_reduce","op":"sum","axis":0,"overflow":"wrapping"}}],
        "outputs":["sum"]
    }));
    let mut inputs = TensorSet::new();
    inputs.insert(
        "a".into(),
        aixr_typed_graph::Literal {
            shape: vec![65537],
            data: aixr_typed_graph::Data::I32(vec![1; 65537]),
        },
    );
    let before = gpu.stats();
    let err = execute_vulkan(&g, &inputs, &l, &gpu, 1024 * 1024).unwrap_err();
    assert!(err.to_string().contains("terms per lane"), "{err}");
    assert_eq!(gpu.stats(), before);
    let mut bad = g;
    bad.nodes[0].op = aixr_typed_graph::Op::IntegerReduceAxes {
        op: aixr_typed_graph::IntegerReduce::Sum,
        axes: vec![0, 0],
        keepdim: false,
        overflow: aixr_typed_graph::Overflow::Checked,
    };
    assert!(execute_vulkan(&bad, &inputs, &l, &gpu, 1024 * 1024).is_err());
    assert_eq!(gpu.stats(), before);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}

#[test]
#[ignore = "requires Vulkan ICD"]
fn graph_checked_overflow_is_not_final_widened_sum_and_empty_identities() {
    let gpu = backend();
    let l = Limits::default();
    let g = graph(json!({
        "version":1,
        "inputs":[{"id":"a","shape":[3],"dtype":"i32","constant":{"dtype":"i32","values":[2147483647,1,-1]}}],
        "nodes":[{"id":"sum","inputs":["a"],"op":{"kind":"integer_reduce","op":"sum","overflow":"checked","axis":0}}],
        "outputs":["sum"]
    }));
    let before = gpu.stats();
    let err = execute_vulkan(&g, &TensorSet::new(), &l, &gpu, 4096).unwrap_err();
    assert!(err.to_string().contains("node sum"));
    assert!(err.to_string().contains("arithmetic overflow"));
    assert_eq!(gpu.stats().download_bytes - before.download_bytes, 4);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
    let empty = graph(json!({
        "version":1,
        "inputs":[{"id":"a","shape":[2,0,3],"dtype":"i32","constant":{"dtype":"i32","values":[]}},
                  {"id":"b","shape":[2,0,3],"dtype":"bool","constant":{"dtype":"bool","values":[]}}],
        "nodes":[{"id":"sum","inputs":["a"],"op":{"kind":"integer_reduce","op":"sum","axis":1,"overflow":"checked"}},
                 {"id":"prod","inputs":["a"],"op":{"kind":"integer_reduce_axes","op":"product","axes":[1],"keepdim":true,"overflow":"checked"}},
                 {"id":"all","inputs":["b"],"op":{"kind":"bool_reduce","op":"all","axis":1}},
                 {"id":"any","inputs":["b"],"op":{"kind":"bool_reduce_axes","op":"any","axes":[1],"keepdim":false}}],
        "outputs":["sum","prod","all","any"]
    }));
    let r = execute_vulkan(&empty, &TensorSet::new(), &l, &gpu, 4096).unwrap();
    assert_eq!(
        serde_json::to_value(&r.outputs).unwrap(),
        json!({
            "sum":{"shape":[2,3],"data":{"dtype":"i32","values":[0,0,0,0,0,0]}},
            "prod":{"shape":[2,1,3],"data":{"dtype":"i32","values":[1,1,1,1,1,1]}},
            "all":{"shape":[2,3],"data":{"dtype":"bool","values":[true,true,true,true,true,true]}},
            "any":{"shape":[2,3],"data":{"dtype":"bool","values":[false,false,false,false,false,false]}}
        })
    );
    assert_eq!(r.stats.tensor_upload_bytes, 0);
    assert_eq!(r.stats.validation_download_bytes, 0);
    assert_eq!(r.stats.dispatches, 4);
    assert_eq!(gpu.memory_usage().total.live_bytes, 0);
}
