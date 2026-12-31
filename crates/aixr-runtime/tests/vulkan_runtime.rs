use aixr_graph::schema::{Attributes, FloatType, Graph, Input, Node, Operation, Scalar, TensorSet};
use aixr_runtime::{DeviceKind, Error, JobPhase, Runtime, RuntimeConfig, VulkanDeviceConfig};
use std::time::Duration;

fn sample_graph(dtype: FloatType) -> Graph {
    let input = |id: &str, shape: Vec<usize>, values: &[f64]| Input {
        id: id.into(),
        shape,
        dtype,
        data: Some(values.iter().copied().map(Scalar::from_value).collect()),
    };
    let node = |id: &str, op: Operation, inputs: &[&str]| Node {
        id: id.into(),
        op,
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        attrs: Attributes::default(),
    };
    Graph {
        version: 1,
        inputs: vec![
            input("a", vec![2, 3], &[1., 2., 3., 4., 5., 6.]),
            input("b", vec![3, 2], &[1., 2., 3., 4., 5., 6.]),
            input("bias", vec![2], &[-30., 1.]),
        ],
        nodes: vec![
            node("mat", Operation::Matmul, &["a", "b"]),
            node("sum", Operation::Add, &["mat", "bias"]),
            node("relu", Operation::Relu, &["sum"]),
        ],
        outputs: vec!["relu".into()],
    }
}
#[test]
fn cpu_default_never_registers_vulkan_or_implicitly_falls_back() {
    let r = Runtime::new(RuntimeConfig::bounded(1 << 20, 1)).unwrap();
    assert_eq!(r.devices().len(), 1);
    assert_eq!(r.devices()[0].kind, DeviceKind::NativeCpu);
    assert!(matches!(
        r.find_device("vulkan:0"),
        Err(Error::UnsupportedDevice(_))
    ));
    let s = r.open_session().unwrap();
    let event = r
        .submit_graph(
            s,
            r.cpu_device(),
            sample_graph(FloatType::F64),
            TensorSet::new(),
        )
        .unwrap();
    let result = r.wait(s, event, Duration::from_secs(10)).unwrap();
    assert!(result.trace.vulkan.is_none());
    assert!(result.trace.requested_adapter.is_none());
    let JobPhase::Succeeded(out) = result.phase else {
        panic!("CPU dispatch failed")
    };
    assert_eq!(
        r.read_output(s, out[0].id)
            .unwrap()
            .data
            .iter()
            .map(|v| v.value())
            .collect::<Vec<_>>(),
        [0., 29., 19., 65.]
    );
}
#[cfg(not(feature = "vulkan"))]
#[test]
fn feature_disabled_explicit_vulkan_request_is_error() {
    let mut c = RuntimeConfig::bounded(1 << 20, 1);
    c.vulkan_devices.push(VulkanDeviceConfig::new(0, true));
    assert!(matches!(Runtime::new(c), Err(Error::UnsupportedDevice(_))));
    assert!(aixr_runtime::enumerate_vulkan_adapters().is_err());
}
#[test]
fn invalid_per_device_context_limit_rejected_before_dispatch() {
    let mut c = RuntimeConfig::bounded(1 << 20, 1);
    let mut v = VulkanDeviceConfig::new(0, true);
    v.max_contexts = 2;
    c.vulkan_devices.push(v);
    assert!(matches!(Runtime::new(c), Err(Error::InvalidConfig(_))));
}
#[cfg(feature = "vulkan")]
mod native {
    use super::*;
    use aixr_runtime::{CancelResult, OutputInfo, VulkanAdapterInfo};
    fn software() -> VulkanAdapterInfo {
        // Ignored fixtures must be run explicitly with a real software Vulkan ICD.
        // Missing adapter is a test failure (not a silent success or CPU substitution).
        aixr_runtime::enumerate_vulkan_adapters()
            .expect("Vulkan loader and ICD must be present")
            .into_iter()
            .find(|a| a.software_cpu && a.compute_queue)
            .expect("explicit software Vulkan test adapter required")
    }
    fn config(a: &VulkanAdapterInfo) -> RuntimeConfig {
        let mut c = RuntimeConfig::bounded(8 << 20, 2);
        let mut v = VulkanDeviceConfig::new(a.adapter_index, true);
        v.expected_uuid = Some(a.uuid.clone());
        v.max_inflight = 2;
        v.max_contexts = 1;
        c.vulkan_devices.push(v);
        c
    }
    fn outputs(phase: JobPhase) -> Vec<OutputInfo> {
        let JobPhase::Succeeded(o) = phase else {
            panic!("native backend did not succeed: {phase:?}")
        };
        o
    }
    #[test]
    #[ignore = "requires explicit real software Vulkan ICD"]
    fn software_vulkan_matmul_bias_relu_matches_native_cpu_f64() {
        let adapter = software();
        let r = Runtime::new(config(&adapter)).unwrap();
        let vk = r
            .find_device(&format!("vulkan:{}", adapter.adapter_index))
            .unwrap();
        let s = r.open_session().unwrap();
        assert_ne!(vk, r.cpu_device());
        let info = r.devices().into_iter().find(|d| d.id == vk).unwrap();
        assert_eq!(info.kind, DeviceKind::VulkanSoftware);
        assert_eq!(info.supported_dtypes, vec![FloatType::F32]);
        let cpu = r
            .submit_graph(
                s,
                r.cpu_device(),
                sample_graph(FloatType::F64),
                TensorSet::new(),
            )
            .unwrap();
        let gpu = r
            .submit_graph(s, vk, sample_graph(FloatType::F32), TensorSet::new())
            .unwrap();
        let c = r.wait(s, cpu, Duration::from_secs(60)).unwrap();
        let g = r.wait(s, gpu, Duration::from_secs(60)).unwrap();
        assert!(c.trace.vulkan.is_none());
        assert!(g.trace.graph_wall_ns.is_some());
        assert_eq!(g.trace.requested_adapter.as_ref().unwrap(), &adapter);
        let trace = g.trace.vulkan.as_ref().expect("real Vulkan dispatch stats");
        assert_eq!(trace.adapter.uuid, adapter.uuid);
        assert!(!trace.adapter.physical_gpu);
        assert!(trace.adapter.software_cpu);
        assert!(!trace.fallback_used);
        assert_eq!(trace.dispatches, 3);
        assert_eq!(trace.tensor_upload_bytes, 56);
        assert_eq!(trace.download_bytes, 16);
        assert!(trace.parameter_upload_bytes > 0);
        assert!(trace.submissions >= 3);
        assert!(g
            .trace
            .nodes
            .iter()
            .all(|n| n.backend == "aixr-vulkan native Vulkan"
                && n.device == format!("vulkan:{}", adapter.adapter_index)
                && n.timing_scope.contains("not_gpu_timestamp")));
        let co = outputs(c.phase);
        let go = outputs(g.phase);
        let cv = r.read_output(s, co[0].id).unwrap();
        let gv = r.read_output(s, go[0].id).unwrap();
        assert_eq!(cv.shape, vec![2, 2]);
        assert_eq!(gv.shape, cv.shape);
        let c: Vec<_> = cv.data.iter().map(|v| v.value()).collect();
        let g: Vec<_> = gv.data.iter().map(|v| v.value()).collect();
        assert_eq!(c, [0., 29., 19., 65.]);
        for (&x, &y) in c.iter().zip(&g) {
            assert!((x - y).abs() < 1e-5);
        }
        println!("software Vulkan '{}'; CPU F64={c:?}, Vulkan F32={g:?}, dispatches={}, tensor upload={}B, parameter upload={}B, readback={}B, submissions={}, sync host wait={}ns",
            adapter.name,trace.dispatches,trace.tensor_upload_bytes,trace.parameter_upload_bytes,trace.download_bytes,trace.submissions,trace.host_submit_wait_ns);
        r.release_output(s, co[0].id).unwrap();
        r.release_output(s, go[0].id).unwrap();
        r.close_session(s).unwrap();
        r.purge_idle_host_cache();
        assert_eq!(r.stats().host_pool.charged_bytes(), 0);
        r.validate_accounting().unwrap();
    }
    #[test]
    #[ignore = "requires explicit real software Vulkan ICD"]
    fn wrong_adapter_uuid_index_and_software_opt_in_fail_closed() {
        let adapter = software();
        let mut c = config(&adapter);
        c.vulkan_devices[0].allow_software = false;
        assert!(matches!(Runtime::new(c), Err(Error::UnsupportedDevice(_))));
        let mut c = config(&adapter);
        c.vulkan_devices[0].expected_uuid = Some("ffffffffffffffffffffffffffffffff".into());
        assert!(matches!(Runtime::new(c), Err(Error::AdapterChanged(_))));
        let mut c = config(&adapter);
        c.vulkan_devices[0].adapter_index = usize::MAX;
        assert!(matches!(Runtime::new(c), Err(Error::UnsupportedDevice(_))));
    }
    #[test]
    #[ignore = "requires explicit real software Vulkan ICD"]
    fn unsupported_graph_never_falls_back_and_releases_staging() {
        let adapter = software();
        let r = Runtime::new(config(&adapter)).unwrap();
        let s = r.open_session().unwrap();
        let vk = r
            .find_device(&format!("vulkan:{}", adapter.adapter_index))
            .unwrap();
        let e = r
            .submit_graph(s, vk, sample_graph(FloatType::F64), TensorSet::new())
            .unwrap();
        let status = r.wait(s, e, Duration::from_secs(60)).unwrap();
        assert!(matches!(
            status.phase,
            JobPhase::Failed(Error::GraphUnsupported(_))
        ));
        assert!(status.trace.vulkan.is_none());
        assert!(status.trace.nodes.is_empty());
        assert_eq!(r.stats().inflight, 0);
        assert_eq!(r.stats().outputs, 0);
        assert_eq!(r.stats().host_pool.reservations, 0);
        assert_eq!(r.stats().host_pool.live_capacity_bytes, 0);
        r.purge_idle_host_cache();
        assert_eq!(r.stats().host_pool.charged_bytes(), 0);
        r.validate_accounting().unwrap();
        let cpu = r
            .submit_graph(
                s,
                r.cpu_device(),
                sample_graph(FloatType::F64),
                TensorSet::new(),
            )
            .unwrap();
        assert!(matches!(
            r.wait(s, cpu, Duration::from_secs(60)).unwrap().phase,
            JobPhase::Succeeded(_)
        ));
    }
    #[test]
    #[ignore = "requires explicit real software Vulkan ICD"]
    fn per_adapter_queue_context_limit_and_queued_cancel() {
        let adapter = software();
        let r = Runtime::new(config(&adapter)).unwrap();
        let s = r.open_session().unwrap();
        let vk = r
            .find_device(&format!("vulkan:{}", adapter.adapter_index))
            .unwrap();
        r.pause_dispatch().unwrap();
        let first = r
            .submit_graph(s, vk, sample_graph(FloatType::F32), TensorSet::new())
            .unwrap();
        let cancelled = r
            .submit_graph(s, vk, sample_graph(FloatType::F32), TensorSet::new())
            .unwrap();
        assert!(matches!(
            r.submit_graph(s, vk, sample_graph(FloatType::F32), TensorSet::new()),
            Err(Error::Busy {
                resource: "device inflight",
                limit: 2
            })
        ));
        assert_eq!(
            r.cancel(s, cancelled).unwrap(),
            CancelResult::CancelledQueued
        );
        assert!(r.poll(s, cancelled).unwrap().trace.started_ns.is_none());
        let second = r
            .submit_graph(s, vk, sample_graph(FloatType::F32), TensorSet::new())
            .unwrap();
        let cpu = r
            .submit_graph(
                s,
                r.cpu_device(),
                sample_graph(FloatType::F64),
                TensorSet::new(),
            )
            .unwrap();
        assert_eq!(
            r.device_queue_stats()
                .into_iter()
                .find(|d| d.id == vk)
                .unwrap()
                .queued,
            2
        );
        r.resume_dispatch().unwrap();
        let a = r.wait(s, first, Duration::from_secs(60)).unwrap();
        let b = r.wait(s, second, Duration::from_secs(60)).unwrap();
        assert!(b.trace.started_ns.unwrap() >= a.trace.finished_ns.unwrap());
        assert!(a.trace.vulkan.is_some() && b.trace.vulkan.is_some());
        assert!(
            matches!(a.phase, JobPhase::Succeeded(_)) && matches!(b.phase, JobPhase::Succeeded(_))
        );
        assert!(matches!(
            r.wait(s, cpu, Duration::from_secs(60)).unwrap().phase,
            JobPhase::Succeeded(_)
        ));
        assert_eq!(
            r.device_queue_stats()
                .into_iter()
                .find(|d| d.id == vk)
                .unwrap()
                .inflight,
            0
        );
        r.close_session(s).unwrap();
        r.purge_idle_host_cache();
        assert_eq!(r.stats().host_pool.charged_bytes(), 0);
        r.validate_accounting().unwrap();
    }
}
