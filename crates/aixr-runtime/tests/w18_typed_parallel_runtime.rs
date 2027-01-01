#![cfg(feature = "vulkan")]
//! Common Runtime typed path and native-fence DAG exercise the same actual
//! Vulkan policy-aware reducer and tiled I64 matmul. No CPU fallback.
use aixr_runtime::{
    typed_graph as tg, DeviceKind, NativeFenceLimits, Runtime, RuntimeConfig, TypedJobPhase,
    VulkanDeviceConfig, VulkanMemoryBudget,
};
use serde_json::json;
use std::time::Duration;

#[test]
#[ignore = "requires actual explicitly selected software Vulkan"]
fn runtime_native_tiled_integer_and_parallel_reduction_both_execution_routes() {
    let adapter = aixr_runtime::enumerate_vulkan_adapters()
        .unwrap()
        .into_iter()
        .find(|a| a.software_cpu && a.compute_queue)
        .expect("explicit software ICD required");
    let mut c = RuntimeConfig::bounded(32 << 20, 2);
    let mut d = VulkanDeviceConfig::new(adapter.adapter_index, true);
    d.expected_uuid = Some(adapter.uuid.clone());
    d.max_contexts = 1;
    d.max_inflight = 1;
    d.device_memory_budget_per_context = Some(VulkanMemoryBudget {
        max_device_bytes: 4 << 20,
        max_staging_bytes: 4 << 20,
        max_total_bytes: 8 << 20,
        max_allocations: 128,
    });
    c.vulkan_devices.push(d);
    let r = Runtime::new(c).unwrap();
    let device = r
        .find_device(&format!("vulkan:{}", adapter.adapter_index))
        .unwrap();
    let (m, k, n) = (9usize, 129usize, 11usize);
    let graph:tg::Graph=serde_json::from_value(json!({
        "version":1,
        "inputs":[{"id":"a","shape":[m,k],"dtype":"i64"},{"id":"b","shape":[k,n],"dtype":"i64"}],
        "nodes":[
            {"id":"mat","inputs":["a","b"],"op":{"kind":"integer_matmul","overflow":"checked"}},
            {"id":"sum","inputs":["a"],"op":{"kind":"integer_reduce_axes","op":"sum","axes":[1],"keepdim":false,"overflow":"wrapping"}},
            {"id":"max","inputs":["a"],"op":{"kind":"integer_reduce_axes","op":"max","axes":[1],"keepdim":true,"overflow":"checked"}},
            {"id":"weighted","inputs":["sum"],"op":{"kind":"integer_unary","op":"neg","overflow":"wrapping"}}
        ],
        "outputs":["mat","sum","max","weighted"]
    })).unwrap();
    let a = (0..m * k)
        .map(|i| (i as i64 % 47 - 23) * 1_000_003)
        .collect::<Vec<_>>();
    let b = (0..k * n).map(|i| i as i64 % 19 - 9).collect::<Vec<_>>();
    let input: tg::TensorSet = serde_json::from_value(json!({
        "a":{"shape":[m,k],"data":{"dtype":"i64","values":a}},
        "b":{"shape":[k,n],"data":{"dtype":"i64","values":b}}
    }))
    .unwrap();
    let mm = (0..m)
        .flat_map(|i| {
            (0..n)
                .map(|j| {
                    (0..k)
                        .map(|p| i128::from(a[i * k + p]) * i128::from(b[p * n + j]))
                        .sum::<i128>() as i64
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let sums = (0..m)
        .map(|row| {
            a[row * k..(row + 1) * k]
                .iter()
                .map(|&v| i128::from(v))
                .sum::<i128>() as i64
        })
        .collect::<Vec<_>>();
    let maxima = (0..m)
        .map(|row| *a[row * k..(row + 1) * k].iter().max().unwrap())
        .collect::<Vec<_>>();
    let weighted = sums.iter().map(|v| v.wrapping_neg()).collect::<Vec<_>>();
    let conf = tg::SessionConfig {
        workers: tg::WorkerConfig {
            workers: 1,
            queue_capacity: 2,
        },
        max_inflight_jobs: 1,
        max_inflight_logical_bytes: 1 << 20,
    };
    for fence in [false, true] {
        let owner = if fence {
            r.open_typed_session_native_fence(
                device,
                &graph,
                &Default::default(),
                conf,
                1 << 20,
                NativeFenceLimits::default(),
            )
            .unwrap()
        } else {
            r.open_typed_session_with_device_budget(
                device,
                &graph,
                &Default::default(),
                conf,
                1 << 20,
            )
            .unwrap()
        };
        let j = r.submit_typed_job(owner, input.clone()).unwrap();
        assert_eq!(
            r.wait_typed_job(owner, j, Duration::from_secs(60))
                .unwrap()
                .phase,
            TypedJobPhase::Succeeded
        );
        let result = r.take_typed_result(owner, j).unwrap();
        assert!(!result.report.execution.fallback_used);
        let tr = result.vulkan.as_ref().unwrap();
        assert_eq!(tr.adapter, adapter);
        assert_eq!(tr.dispatches, 4);
        assert_eq!(tr.validation_download_bytes, 4);
        assert_eq!(tr.tensor_upload_bytes, ((a.len() + b.len()) * 8) as u64);
        for (name, want) in [
            ("mat", &mm),
            ("sum", &sums),
            ("max", &maxima),
            ("weighted", &weighted),
        ] {
            let tg::Data::I64(actual) = &result.report.execution.outputs[name].data else {
                panic!("exact I64 required")
            };
            assert_eq!(actual, want);
        }
        if fence {
            let f = tr.native_fence.as_ref().unwrap();
            assert_eq!(f.submitted.dispatches_submitted, 4);
            assert_eq!(f.submitted.fence_waits, 0);
        } else {
            assert!(tr.native_fence.is_none());
        }
        assert_eq!(r.typed_stats().worker_threads, 0);
        assert_eq!(
            r.device_queue_stats()
                .iter()
                .find(|q| q.id == device)
                .unwrap()
                .inflight,
            0
        );
        r.release_typed_job(owner, j).unwrap();
        r.close_session(owner).unwrap();
        r.validate_accounting().unwrap();
        println!("common Runtime route fence={fence}, device={:?}, dispatches={}, exact values={}, validation={}B",DeviceKind::VulkanSoftware,tr.dispatches,mm.len()+sums.len()+maxima.len()+weighted.len(),tr.validation_download_bytes);
    }
}
