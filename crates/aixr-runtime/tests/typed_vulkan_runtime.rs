#![cfg(feature = "vulkan")]
use aixr_runtime::{
    typed_graph as tg, DeviceId, DeviceKind, Error, JobPhase, Runtime, RuntimeConfig,
    TypedCancelResult, TypedJobPhase, VulkanAdapterInfo, VulkanDeviceConfig, VulkanMemoryBudget,
};
use serde_json::json;
use std::time::Duration;

const WAIT: Duration = Duration::from_secs(90);
fn setup() -> (Runtime, DeviceId, VulkanAdapterInfo) {
    let a = aixr_runtime::enumerate_vulkan_adapters()
        .unwrap()
        .into_iter()
        .find(|a| a.software_cpu && a.compute_queue)
        .expect("explicit software ICD required");
    let mut cfg = RuntimeConfig::bounded(16 << 20, 2);
    let mut vk = VulkanDeviceConfig::new(a.adapter_index, true);
    vk.expected_uuid = Some(a.uuid.clone());
    vk.max_contexts = 1;
    vk.max_inflight = 2;
    vk.device_memory_budget_per_context = Some(VulkanMemoryBudget {
        max_device_bytes: 4 << 20,
        max_staging_bytes: 4 << 20,
        max_total_bytes: 8 << 20,
        max_allocations: 256,
    });
    cfg.vulkan_devices.push(vk);
    let r = Runtime::new(cfg).unwrap();
    let d = r
        .find_device(&format!("vulkan:{}", a.adapter_index))
        .unwrap();
    (r, d, a)
}
fn config() -> tg::SessionConfig {
    tg::SessionConfig {
        workers: tg::WorkerConfig {
            workers: 1,
            queue_capacity: 2,
        },
        max_inflight_jobs: 2,
        max_inflight_logical_bytes: 1 << 16,
    }
}
fn graph() -> tg::Graph {
    serde_json::from_value(json!({
        "version":1,
        "inputs":[
            {"id":"x","shape":[2,1,3],"dtype":"i32"},
            {"id":"y","shape":[1,2,1],"dtype":"i32","constant":{"dtype":"i32","values":[-1,2]}},
            {"id":"zero","shape":[],"dtype":"i32","constant":{"dtype":"i32","values":[0]}},
            {"id":"u","shape":[2,1],"dtype":"u8","constant":{"dtype":"u8","values":[0,255]}},
            {"id":"v","shape":[1,2],"dtype":"u8","constant":{"dtype":"u8","values":[1,254]}}
        ],
        "nodes":[
            {"id":"z","inputs":["x","y"],"op":{"kind":"integer_binary","op":"add","overflow":"checked"}},
            {"id":"p","inputs":["z","zero"],"op":{"kind":"compare","op":"gt"}},
            {"id":"r","inputs":["z"],"op":{"kind":"integer_reduce_axes","op":"sum","axes":[0,2],"keepdim":false,"overflow":"checked"}},
            {"id":"s","inputs":["u","v"],"op":{"kind":"integer_binary","op":"add","overflow":"saturating"}}
        ], "outputs":["z","p","r","s"]
    })).unwrap()
}
fn input(x: i32) -> tg::TensorSet {
    serde_json::from_value(json!({"x":{"shape":[2,1,3],"data":{"dtype":"i32","values":[x,-16777217,-1,16777217,7,-3]}}})).unwrap()
}
fn float_graph() -> aixr_runtime::Graph {
    serde_json::from_value(json!({
        "version":1,"inputs":[{"id":"x","shape":[2],"dtype":"f32","data":[2,3]}],
        "nodes":[{"id":"y","op":"mul","inputs":["x","x"]}],"outputs":["y"]
    }))
    .unwrap()
}
#[test]
#[ignore = "requires explicitly selected real software Vulkan"]
fn shared_float_and_typed_device_context_admission_and_exact_native_results() {
    let (r, d, a) = setup();
    let g = graph();
    let owner = r
        .open_typed_session_with_device_budget(d, &g, &Default::default(), config(), 4096)
        .unwrap();
    assert_eq!(
        r.typed_stats().worker_threads,
        0,
        "GPU sessions must not allocate CPU compute pools"
    );
    let f = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let t = r.reserve_typed_job(owner).unwrap();
    let status = r.typed_job_status(owner, t).unwrap();
    assert_eq!(status.device, d);
    assert_eq!(status.device_kind, DeviceKind::VulkanSoftware);
    assert!(
        status.admitted_resident_word_bytes.unwrap()
            > status.logical_reservation.native_graph_bytes as u64
    );
    // Count reserved typed work in registered device cap before publishing.
    let fe = r
        .submit_graph(f, d, float_graph(), Default::default())
        .unwrap();
    assert!(matches!(
        r.submit_graph(f, d, float_graph(), Default::default()),
        Err(Error::Busy {
            resource: "device inflight",
            ..
        })
    ));
    assert!(matches!(
        r.submit_typed_job(owner, input(1)),
        Err(Error::Busy {
            resource: "device inflight",
            ..
        })
    ));
    r.enqueue_typed_job(owner, t, input(16777218)).unwrap();
    assert_eq!(
        r.device_queue_stats()
            .iter()
            .find(|s| s.id == d)
            .unwrap()
            .queued,
        2
    );
    assert_eq!(
        r.wait_typed_job(owner, t, Duration::ZERO),
        Err(Error::Timeout)
    );
    r.validate_accounting().unwrap();
    r.resume_dispatch().unwrap();
    let float = r.wait(f, fe, WAIT).unwrap();
    assert!(matches!(&float.phase, JobPhase::Succeeded(_)));
    let typed = r.wait_typed_job(owner, t, WAIT).unwrap();
    assert_eq!(typed.phase, TypedJobPhase::Succeeded);
    let report = r.take_typed_result(owner, t).unwrap();
    let trace = report.vulkan.as_ref().unwrap();
    assert_eq!(trace.adapter, a);
    assert_eq!(trace.context_index, 0);
    assert_eq!(trace.dispatches, 4);
    assert_eq!(trace.tensor_upload_bytes, 44);
    assert_eq!(trace.validation_download_bytes, 8);
    assert_eq!(trace.download_bytes, 80);
    assert!(trace.parameter_upload_bytes > 0 && trace.submissions >= 4);
    assert_eq!(report.report.execution.device, "vulkan:typed_native");
    assert!(!report.report.execution.fallback_used);
    let x = [16777218, -16777217, -1, 16777217, 7, -3];
    let mut zs = vec![];
    let mut rs = [0i32; 2];
    for n in 0..2 {
        for (j, b) in [-1, 2].into_iter().enumerate() {
            for c in 0..3 {
                let z = x[n * 3 + c] + b;
                zs.push(z);
                rs[j] += z;
            }
        }
    }
    assert!(matches!(&report.report.execution.outputs["z"].data,tg::Data::I32(v) if v==&zs));
    assert!(
        matches!(&report.report.execution.outputs["p"].data,tg::Data::Bool(v) if v==&zs.iter().map(|x|*x>0).collect::<Vec<_>>())
    );
    assert!(matches!(&report.report.execution.outputs["r"].data,tg::Data::I32(v) if v==&rs));
    assert!(
        matches!(&report.report.execution.outputs["s"].data,tg::Data::U8(v) if v==&[1,254,255,255])
    );
    // Both native jobs share exactly the same context and counter stream,
    // never a second hidden device context or a CPU evaluator.
    let stat = &r.vulkan_context_stats(d).unwrap()[0];
    assert_eq!(stat.jobs_started, 2);
    assert_eq!(stat.jobs_completed, 2);
    assert_eq!(trace.context_job_id, 2);
    assert_eq!(r.typed_session_stats(owner).unwrap().successful_jobs, 1);
    assert_eq!(r.typed_stats().reserved_logical_bytes, 0);
    assert!(r.take_typed_result(owner, t).is_err());
    r.release_typed_job(owner, t).unwrap();
    r.close_session(owner).unwrap();
    r.close_session(f).unwrap();
    r.clear_vulkan_cache(d).unwrap();
    r.purge_vulkan_staging_pool(d).unwrap();
    r.purge_vulkan_device_pool(d).unwrap();
    assert_eq!(
        r.vulkan_context_stats(d).unwrap()[0]
            .memory
            .total_live_bytes,
        0
    );
    r.purge_idle_host_cache();
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
    r.validate_accounting().unwrap();
    println!("native typed Runtime {:?}: {} dispatches, {} upload bytes, {} download bytes, {} validation bytes", a.name,trace.dispatches,trace.tensor_upload_bytes,trace.download_bytes,trace.validation_download_bytes);
}
#[test]
#[ignore = "requires explicitly selected real software Vulkan"]
fn strict_preflight_failure_cancel_retry_and_synchronous_compatibility() {
    let (r, d, _) = setup();
    let g = graph();
    let before = r.vulkan_context_stats(d).unwrap();
    assert!(matches!(
        r.open_typed_session_with_device_budget(d, &g, &Default::default(), config(), 4),
        Err(Error::GraphUnsupported(_))
    ));
    assert_eq!(r.vulkan_context_stats(d).unwrap(), before);
    // The formerly unsupported Concat now runs through the actual runtime.
    let mut joined = g.clone();
    joined.nodes.push(
        serde_json::from_value(
            json!({"id":"joined","inputs":["x","x"],"op":{"kind":"concat","axis":0}}),
        )
        .unwrap(),
    );
    joined.outputs.push("joined".into());
    let session = r
        .open_typed_session_with_device_budget(d, &joined, &Default::default(), config(), 4096)
        .unwrap();
    let job = r.reserve_typed_job(session).unwrap();
    let report = r.execute_typed_job(session, job, input(7)).unwrap();
    assert!(!report.report.execution.fallback_used);
    assert_eq!(report.vulkan.as_ref().unwrap().dispatches, 5);
    let out = &report.report.execution.outputs["joined"];
    assert_eq!(out.shape, [4, 1, 3]);
    assert!(
        matches!(&out.data, tg::Data::I32(v) if v == &[7,-16777217,-1,16777217,7,-3,7,-16777217,-1,16777217,7,-3])
    );
    r.close_session(session).unwrap();
    let before = r.vulkan_context_stats(d).unwrap();
    let mut dead = g.clone();
    dead.inputs.push(
        serde_json::from_value(
            json!({"id":"angle","shape":[1],"dtype":"f32","constant":{"dtype":"f32","values":[0.0]}}),
        )
        .unwrap(),
    );
    dead.nodes.push(
        serde_json::from_value(
            json!({"id":"bad","inputs":["angle"],"op":{"kind":"float_unary","op":"sin"}}),
        )
        .unwrap(),
    );
    assert!(matches!(
        r.open_typed_session_with_device_budget(d, &dead, &Default::default(), config(), 4096),
        Err(Error::GraphUnsupported(_))
    ));
    assert_eq!(r.vulkan_context_stats(d).unwrap(), before);
    let s = r
        .open_typed_session_with_device_budget(d, &g, &Default::default(), config(), 4096)
        .unwrap();
    r.pause_dispatch().unwrap();
    let cancelled = r.submit_typed_job(s, input(7)).unwrap();
    assert_eq!(
        r.request_typed_cancel(s, cancelled).unwrap(),
        TypedCancelResult::CancelledQueued
    );
    assert_eq!(
        r.typed_job_status(s, cancelled)
            .unwrap()
            .retained_charge_bytes,
        0
    );
    assert_eq!(r.vulkan_context_stats(d).unwrap(), before);
    r.release_typed_job(s, cancelled).unwrap();
    let reserved = r.reserve_typed_job(s).unwrap();
    assert_eq!(
        r.request_typed_cancel(s, reserved).unwrap(),
        TypedCancelResult::MarkedReserved
    );
    r.enqueue_typed_job(s, reserved, Default::default())
        .unwrap();
    assert_eq!(
        r.wait_typed_job(s, reserved, WAIT).unwrap().phase,
        TypedJobPhase::Cancelled
    );
    r.release_typed_job(s, reserved).unwrap();
    r.resume_dispatch().unwrap();
    let bad = r.submit_typed_job(s, input(i32::MAX)).unwrap();
    let status = r.wait_typed_job(s, bad, WAIT).unwrap();
    assert_eq!(status.phase, TypedJobPhase::Failed);
    assert!(status.failure.is_some());
    assert!(!status.result_available);
    assert_eq!(status.retained_charge_bytes, 0);
    r.release_typed_job(s, bad).unwrap();
    assert_eq!(r.vulkan_context_stats(d).unwrap()[0].jobs_failed, 1);
    let good = r.reserve_typed_job(s).unwrap();
    let report = r.execute_typed_job(s, good, input(17)).unwrap();
    assert!(report.vulkan.is_some());
    assert_eq!(r.typed_session_stats(s).unwrap().failed_jobs, 1);
    assert_eq!(r.typed_session_stats(s).unwrap().successful_jobs, 1);
    assert_eq!(r.typed_stats().worker_threads, 0);
    r.close_session(s).unwrap();
    r.validate_accounting().unwrap();
    assert_eq!(
        r.vulkan_context_stats(d).unwrap()[0]
            .memory
            .total_live_bytes,
        0
    );
}
#[test]
#[ignore = "requires explicitly selected real software Vulkan with shaderInt64"]
fn feature_gated_i64_runtime_exact_native_payload_and_resident_cap() {
    let (r, d, a) = setup();
    assert!(a.shader_int64);
    let g:tg::Graph=serde_json::from_value(json!({
        "version":1,"inputs":[
            {"id":"x","shape":[2],"dtype":"i64"},
            {"id":"b","shape":[],"dtype":"i64","constant":{"dtype":"i64","values":[1]}}
        ],"nodes":[
            {"id":"y","inputs":["x","b"],"op":{"kind":"integer_binary","op":"add","overflow":"wrapping"}},
            {"id":"mask","inputs":["y","b"],"op":{"kind":"compare","op":"lt"}}
        ],"outputs":["y","mask"]
    })).unwrap();
    // 5 I64 values = 40 bytes; 2 logical Bool outputs = 4 packed resident bytes.
    let before = r.vulkan_context_stats(d).unwrap();
    assert!(r
        .open_typed_session_with_device_budget(d, &g, &Default::default(), config(), 43)
        .is_err());
    assert_eq!(r.vulkan_context_stats(d).unwrap(), before);
    let owner = r
        .open_typed_session_with_device_budget(d, &g, &Default::default(), config(), 44)
        .unwrap();
    let x: tg::TensorSet = serde_json::from_value(
        json!({"x":{"shape":[2],"data":{"dtype":"i64","values":[9007199254740993i64,i64::MAX]}}}),
    )
    .unwrap();
    let j = r.submit_typed_job(owner, x).unwrap();
    assert_eq!(
        r.wait_typed_job(owner, j, WAIT).unwrap().phase,
        TypedJobPhase::Succeeded
    );
    let report = r.take_typed_result(owner, j).unwrap();
    assert!(
        matches!(&report.report.execution.outputs["y"].data,tg::Data::I64(v) if v==&[9007199254740994,i64::MIN])
    );
    assert!(
        matches!(&report.report.execution.outputs["mask"].data,tg::Data::Bool(v) if v==&[false,true])
    );
    let vk = report.vulkan.unwrap();
    assert_eq!(vk.admitted_resident_word_bytes, 44);
    assert_eq!(vk.tensor_upload_bytes, 24);
    assert_eq!(vk.download_bytes, 20);
    assert_eq!(vk.dispatches, 2);
    assert_eq!(vk.validation_download_bytes, 0);
    r.release_typed_job(owner, j).unwrap();
    r.close_session(owner).unwrap();
    assert_eq!(
        r.vulkan_context_stats(d).unwrap()[0]
            .memory
            .total_live_bytes,
        0
    );
    r.validate_accounting().unwrap();
}
