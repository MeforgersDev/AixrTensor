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
        let trace = status
            .trace
            .vulkan
            .as_ref()
            .expect("failed admitted Vulkan job has measured zero counters");
        assert_eq!(trace.dispatches, 0);
        assert_eq!(trace.tensor_upload_bytes, 0);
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

#[cfg(feature = "vulkan")]
mod persistent {
    use super::*;
    use aixr_runtime::{CancelResult, VulkanAdapterInfo};
    fn adapter() -> VulkanAdapterInfo {
        aixr_runtime::enumerate_vulkan_adapters()
            .unwrap()
            .into_iter()
            .find(|a| a.software_cpu && a.compute_queue)
            .expect("explicit software adapter")
    }
    fn config(a: &VulkanAdapterInfo) -> RuntimeConfig {
        let mut c = RuntimeConfig::bounded(32 << 20, 2);
        let mut v = VulkanDeviceConfig::new(a.adapter_index, true);
        v.expected_uuid = Some(a.uuid.clone());
        v.max_contexts = 1;
        v.max_inflight = 2;
        v.constant_cache_bytes_per_context = 1024;
        v.constant_cache_entries_per_context = 8;
        c.vulkan_devices.push(v);
        c
    }
    fn check_output(
        r: &Runtime,
        s: aixr_runtime::SessionId,
        status: &aixr_runtime::EventStatus,
        g: &Graph,
        external: &TensorSet,
    ) {
        let JobPhase::Succeeded(ref outputs) = status.phase else {
            panic!("unexpected status {:?}", status.phase)
        };
        let actual: TensorSet = outputs
            .iter()
            .map(|o| (o.name.clone(), r.read_output(s, o.id).unwrap()))
            .collect();
        let expected =
            aixr_graph::oracle::reference_outputs(g, external, &aixr_graph::Limits::default())
                .unwrap();
        assert!(
            aixr_graph::oracle::compare_outputs(&actual, &expected, None)
                .unwrap()
                .passed
        );
        for o in outputs {
            r.release_output(s, o.id).unwrap();
        }
    }
    #[test]
    #[ignore = "requires real software Vulkan ICD"]
    fn queued_runtime_reuses_native_context_and_resident_inline_bits() {
        let a = adapter();
        let r = Runtime::new(config(&a)).unwrap();
        let s = r.open_session().unwrap();
        let gpu = r
            .find_device(&format!("vulkan:{}", a.adapter_index))
            .unwrap();
        let g = sample_graph(FloatType::F32);
        let empty = TensorSet::new();
        let first = r.submit_graph(s, gpu, g.clone(), empty.clone()).unwrap();
        let second = r.submit_graph(s, gpu, g.clone(), empty.clone()).unwrap();
        let first = r.wait(s, first, Duration::from_secs(60)).unwrap();
        let second = r.wait(s, second, Duration::from_secs(60)).unwrap();
        check_output(&r, s, &first, &g, &empty);
        check_output(&r, s, &second, &g, &empty);
        let f = first.trace.vulkan.unwrap();
        let t = second.trace.vulkan.unwrap();
        assert_eq!(f.context_index, t.context_index);
        assert_eq!(f.context_job_id, 1);
        assert_eq!(t.context_job_id, 2);
        assert_eq!(f.tensor_upload_bytes, 56);
        assert_eq!(t.tensor_upload_bytes, 0);
        assert_eq!(t.cache.hits, 3);
        assert_eq!(f.after, t.before);
        assert_eq!(t.dispatches, 3);
        assert_eq!(t.download_bytes, 16);
        let mut changed = g.clone();
        changed.inputs[0].data.as_mut().unwrap()[0] = Scalar::Number(-1.);
        let third = r
            .submit_graph(s, gpu, changed.clone(), empty.clone())
            .unwrap();
        let third = r.wait(s, third, Duration::from_secs(60)).unwrap();
        check_output(&r, s, &third, &changed, &empty);
        let t = third.trace.vulkan.unwrap();
        assert_eq!(t.tensor_upload_bytes, 24);
        assert_eq!(t.cache.hits, 2);
        assert_eq!(t.cache.evictions, 1);
        // External provenance must remain external after staging.
        let mut external_graph = changed.clone();
        let data = external_graph.inputs[0].data.take().unwrap();
        let external: TensorSet = [(
            "a".into(),
            aixr_graph::TensorData {
                shape: vec![2, 3],
                dtype: FloatType::F32,
                data,
            },
        )]
        .into();
        for _ in 0..2 {
            let job = r
                .submit_graph(s, gpu, external_graph.clone(), external.clone())
                .unwrap();
            let status = r.wait(s, job, Duration::from_secs(60)).unwrap();
            check_output(&r, s, &status, &external_graph, &external);
            let trace = status.trace.vulkan.unwrap();
            assert_eq!(trace.tensor_upload_bytes, 24);
            assert_eq!(trace.cache.hits, 2);
        }
        let stats = r.vulkan_context_stats(gpu).unwrap();
        assert_eq!(stats.len(), 1);
        assert_eq!(stats[0].jobs_completed, 5);
        assert_eq!(stats[0].cumulative.dispatches, 15);
        assert_eq!(stats[0].cumulative.tensor_upload_bytes, 128);
        assert_eq!(stats[0].cache.retained_device_logical_bytes, 56);
        assert!(r.vulkan_context_stats(r.cpu_device()).is_err());
        r.clear_vulkan_cache(gpu).unwrap();
        assert_eq!(
            r.vulkan_context_stats(gpu).unwrap()[0]
                .cache
                .retained_entries,
            0
        );
        r.close_session(s).unwrap();
        r.purge_idle_host_cache();
        r.validate_accounting().unwrap();
        assert_eq!(r.stats().host_pool.charged_bytes(), 0);
        eprintln!("persistent runtime 5 jobs: upload 56 + 0 + 24 + 24 + 24; 15 dispatches and exact F64 oracle on every output");
    }
    #[test]
    #[ignore = "requires real software Vulkan ICD"]
    fn running_cancellation_releases_owned_staging_and_context_recovers() {
        let a = adapter();
        let r = Runtime::new(config(&a)).unwrap();
        let s = r.open_session().unwrap();
        let gpu = r
            .find_device(&format!("vulkan:{}", a.adapter_index))
            .unwrap();
        let mut g = Graph {
            version: 1,
            inputs: vec![Input {
                id: "x".into(),
                shape: vec![128, 128],
                dtype: FloatType::F32,
                data: Some(vec![Scalar::Number(0.01); 128 * 128]),
            }],
            nodes: vec![],
            outputs: vec![],
        };
        let mut prev = "x".to_owned();
        for i in 0..100 {
            let id = format!("p{i}");
            g.nodes.push(Node {
                id: id.clone(),
                op: Operation::Matmul,
                inputs: vec![prev, "x".into()],
                attrs: Attributes::default(),
            });
            prev = id;
        }
        g.outputs.push(prev);
        let e = r.submit_graph(s, gpu, g, TensorSet::new()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let status = r.poll(s, e).unwrap();
            if matches!(status.phase, JobPhase::Running) {
                break;
            }
            assert!(
                !status.phase.is_terminal(),
                "long graph finished before cancellation"
            );
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        // Allow worker to reach native synchronous operations if possible;
        // exact partial dispatch count is intentionally not timing-dependent.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(r.cancel(s, e).unwrap(), CancelResult::RequestedRunning);
        let status = r.wait(s, e, Duration::from_secs(60)).unwrap();
        assert!(matches!(status.phase, JobPhase::Cancelled));
        if let Some(t) = status.trace.vulkan {
            assert!(!t.fallback_used);
            assert!(t.dispatches <= 100);
            assert_eq!(t.download_bytes, 0);
        }
        assert_eq!(r.stats().inflight, 0);
        assert_eq!(r.stats().outputs, 0);
        r.validate_accounting().unwrap();
        let g = sample_graph(FloatType::F32);
        let next = r.submit_graph(s, gpu, g.clone(), TensorSet::new()).unwrap();
        let done = r.wait(s, next, Duration::from_secs(60)).unwrap();
        check_output(&r, s, &done, &g, &TensorSet::new());
        assert!(r.vulkan_context_stats(gpu).unwrap()[0]
            .terminal_reason
            .is_none());
    }
    #[test]
    #[ignore = "requires real software Vulkan ICD"]
    fn explicit_two_contexts_and_disabled_cache_are_bounded() {
        let a = adapter();
        let mut c = config(&a);
        c.vulkan_devices[0].max_contexts = 2;
        c.vulkan_devices[0].constant_cache_bytes_per_context = 0;
        let r = Runtime::new(c).unwrap();
        let s = r.open_session().unwrap();
        let gpu = r
            .find_device(&format!("vulkan:{}", a.adapter_index))
            .unwrap();
        assert_eq!(r.vulkan_context_stats(gpu).unwrap().len(), 2);
        let g = sample_graph(FloatType::F32);
        let jobs = (0..2)
            .map(|_| r.submit_graph(s, gpu, g.clone(), TensorSet::new()).unwrap())
            .collect::<Vec<_>>();
        for e in jobs {
            let done = r.wait(s, e, Duration::from_secs(60)).unwrap();
            check_output(&r, s, &done, &g, &TensorSet::new());
            assert_eq!(done.trace.vulkan.unwrap().tensor_upload_bytes, 56);
        }
        let stats = r.vulkan_context_stats(gpu).unwrap();
        assert_eq!(stats.iter().map(|x| x.jobs_completed).sum::<u64>(), 2);
        assert!(stats.iter().all(|x| x.cache.retained_entries == 0));
    }
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires explicitly selected actual software Vulkan adapter"]
fn real_runtime_native_device_allocation_budget_and_cache_release() {
    use aixr_runtime::VulkanMemoryBudget;
    let adapter = aixr_runtime::enumerate_vulkan_adapters()
        .unwrap()
        .into_iter()
        .find(|d| d.software_cpu && d.compute_queue)
        .expect("real software adapter");
    fn runtime(adapter: &aixr_runtime::VulkanAdapterInfo, budget: VulkanMemoryBudget) -> Runtime {
        let mut c = RuntimeConfig::bounded(1 << 20, 2);
        let mut v = VulkanDeviceConfig::new(adapter.adapter_index, true);
        v.expected_uuid = Some(adapter.uuid.clone());
        v.device_memory_budget_per_context = Some(budget);
        c.vulkan_devices.push(v);
        Runtime::new(c).unwrap()
    }
    let denied = runtime(
        &adapter,
        VulkanMemoryBudget {
            max_device_bytes: 0,
            max_staging_bytes: 0,
            max_total_bytes: 0,
            max_allocations: 0,
        },
    );
    let d = denied
        .find_device(&format!("vulkan:{}", adapter.adapter_index))
        .unwrap();
    let s = denied.open_session().unwrap();
    let e = denied
        .submit_graph(s, d, sample_graph(FloatType::F32), TensorSet::new())
        .unwrap();
    let r = denied.wait(s, e, Duration::from_secs(10)).unwrap();
    assert!(matches!(r.phase, JobPhase::Failed(_)));
    let stats = denied.vulkan_context_stats(d).unwrap();
    assert_eq!(stats[0].memory.total_live_bytes, 0);
    assert!(stats[0].memory.denied_reservations > 0);
    let accepted = runtime(
        &adapter,
        VulkanMemoryBudget {
            max_device_bytes: 65536,
            max_staging_bytes: 65536,
            max_total_bytes: 131072,
            max_allocations: 128,
        },
    );
    let d = accepted
        .find_device(&format!("vulkan:{}", adapter.adapter_index))
        .unwrap();
    let s = accepted.open_session().unwrap();
    let e = accepted
        .submit_graph(s, d, sample_graph(FloatType::F32), TensorSet::new())
        .unwrap();
    let r = accepted.wait(s, e, Duration::from_secs(10)).unwrap();
    let JobPhase::Succeeded(outputs) = r.phase else {
        panic!("{:?}", r.phase)
    };
    let v = accepted
        .read_output(s, outputs[0].id)
        .unwrap()
        .data
        .iter()
        .map(|s| s.value())
        .collect::<Vec<_>>();
    assert_eq!(v, [0., 29., 19., 65.]);
    let s = accepted.vulkan_context_stats(d).unwrap();
    assert_ne!(s[0].native_session_id, stats[0].native_session_id);
    assert!(s[0].memory.device_live_bytes >= 56);
    assert!(s[0].memory.total_peak_reserved_bytes <= 131072);
    accepted.clear_vulkan_cache(d).unwrap();
    let after = accepted.vulkan_context_stats(d).unwrap();
    assert_eq!(after[0].memory.total_live_bytes, 0);
}

#[test]
fn staging_purge_rejects_cpu_and_foreign_runtime() {
    let one = Runtime::new(RuntimeConfig::bounded(1 << 20, 1)).unwrap();
    let two = Runtime::new(RuntimeConfig::bounded(1 << 20, 1)).unwrap();
    assert!(matches!(
        one.purge_vulkan_staging_pool(one.cpu_device()),
        Err(Error::UnsupportedDevice(_))
    ));
    assert!(matches!(
        one.purge_vulkan_staging_pool(two.cpu_device()),
        Err(Error::ForeignHandle)
    ));
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires explicit real software Vulkan ICD"]
fn actual_runtime_staging_pool_is_context_scoped_and_refills_after_purge() {
    let adapter = aixr_runtime::enumerate_vulkan_adapters()
        .unwrap()
        .into_iter()
        .find(|a| a.software_cpu && a.compute_queue)
        .unwrap();
    let mut c = RuntimeConfig::bounded(8 << 20, 1);
    let mut d = VulkanDeviceConfig::new(adapter.adapter_index, true);
    d.expected_uuid = Some(adapter.uuid.clone());
    d.constant_cache_bytes_per_context = 0;
    d.constant_cache_entries_per_context = 0;
    d.staging_pool_per_context = aixr_runtime::StagingPoolConfig {
        max_cached_bytes: 64 * 1024,
        max_cached_allocations: 8,
    };
    d.device_pool_per_context = aixr_runtime::DevicePoolConfig {
        max_cached_bytes: 64 * 1024,
        max_cached_allocations: 32,
    };
    c.vulkan_devices.push(d);
    let r = Runtime::new(c).unwrap();
    let d = r
        .find_device(&format!("vulkan:{}", adapter.adapter_index))
        .unwrap();
    let sess = r.open_session().unwrap();
    let graph = sample_graph(FloatType::F32);
    let reference = aixr_graph::oracle::reference_outputs(
        &graph,
        &TensorSet::new(),
        &aixr_graph::Limits::default(),
    )
    .unwrap();
    let run = || {
        let ev = r
            .submit_graph(sess, d, graph.clone(), TensorSet::new())
            .unwrap();
        let job = r.wait(sess, ev, Duration::from_secs(30)).unwrap();
        let JobPhase::Succeeded(outputs) = job.phase else {
            panic!("{:?}", job.phase)
        };
        let actual = r.read_output(sess, outputs[0].id).unwrap();
        let mut set = TensorSet::new();
        set.insert(outputs[0].name.clone(), actual);
        assert!(
            aixr_graph::oracle::compare_outputs(&set, &reference, None)
                .unwrap()
                .passed
        );
        job.trace.vulkan.unwrap()
    };
    let a = run();
    let b = run();
    assert_ne!(a.staging.delta.unwrap().new_allocations, 0);
    assert_eq!(b.staging.delta.unwrap().new_allocations, 0);
    assert!(b.staging.delta.unwrap().hits > 0);
    assert!(a.device_pool.delta.unwrap().new_allocations > 0);
    assert_eq!(b.device_pool.delta.unwrap().new_allocations, 0);
    assert!(b.device_pool.delta.unwrap().hits > 0);
    let stats = r.vulkan_context_stats(d).unwrap();
    assert_eq!(stats.len(), 1);
    assert_eq!(stats[0].staging, b.staging.after);
    assert_eq!(
        stats[0].memory.staging_live_bytes,
        b.staging.after.cached_bytes
    );
    let p = r.purge_vulkan_staging_pool(d).unwrap();
    assert_eq!(p[0].native_session_id, stats[0].native_session_id);
    assert_eq!(p[0].removed.removed_bytes, stats[0].staging.cached_bytes);
    assert_eq!(
        r.vulkan_context_stats(d).unwrap()[0]
            .memory
            .staging_live_bytes,
        0
    );
    assert_eq!(stats[0].device_pool, b.device_pool.after);
    let device_purge = r.purge_vulkan_device_pool(d).unwrap();
    assert_eq!(
        device_purge[0].removed.removed_bytes,
        stats[0].device_pool.cached_bytes
    );
    assert_eq!(
        r.vulkan_context_stats(d).unwrap()[0]
            .memory
            .device_live_bytes,
        0
    );
    let c = run();
    assert_ne!(c.staging.delta.unwrap().new_allocations, 0);
    assert_ne!(c.device_pool.delta.unwrap().new_allocations, 0);
}

#[test]
#[ignore = "requires explicitly selected Vulkan adapter"]
fn real_registered_shared_suballocation_context_jobs_and_purge() {
    use aixr_runtime::{SuballocationConfig, VulkanMemoryBudget};
    let adapter = aixr_runtime::enumerate_vulkan_adapters()
        .unwrap()
        .into_iter()
        .find(|adapter| {
            adapter.adapter_index
                == std::env::var("AIXR_VULKAN_TEST_DEVICE")
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
        })
        .unwrap();
    if std::env::var_os("AIXR_TEST_REQUIRE_SOFTWARE").is_some() {
        assert!(adapter.software_cpu);
    }
    let mut cfg = RuntimeConfig::bounded(8 << 20, 1);
    let mut d = VulkanDeviceConfig::new(adapter.adapter_index, true);
    d.expected_uuid = Some(adapter.uuid.clone());
    d.constant_cache_bytes_per_context = 0;
    d.constant_cache_entries_per_context = 0;
    d.suballocation_per_context = Some(SuballocationConfig {
        block_bytes: 4096,
        max_blocks: 4,
        max_idle_blocks: 2,
        max_live_slices: 16,
    });
    d.device_memory_budget_per_context = Some(VulkanMemoryBudget {
        max_device_bytes: 4 * 4096,
        max_staging_bytes: 4096,
        max_total_bytes: 5 * 4096,
        max_allocations: 8,
    });
    cfg.vulkan_devices.push(d);
    let runtime = Runtime::new(cfg).unwrap();
    let device = runtime
        .find_device(&format!("vulkan:{}", adapter.adapter_index))
        .unwrap();
    let session = runtime.open_session().unwrap();
    let graph = sample_graph(FloatType::F32);
    let reference = aixr_graph::oracle::reference_outputs(
        &graph,
        &TensorSet::new(),
        &aixr_graph::Limits::default(),
    )
    .unwrap();
    let run = || {
        let event = runtime
            .submit_graph(session, device, graph.clone(), TensorSet::new())
            .unwrap();
        let job = runtime
            .wait(session, event, Duration::from_secs(30))
            .unwrap();
        let JobPhase::Succeeded(outputs) = job.phase else {
            panic!("{:?}", job.phase)
        };
        let mut actual = TensorSet::new();
        for output in outputs {
            actual.insert(
                output.name,
                runtime.read_output(session, output.id).unwrap(),
            );
        }
        assert!(
            aixr_graph::oracle::compare_outputs(&actual, &reference, None)
                .unwrap()
                .passed
        );
        let trace = job.trace.vulkan.unwrap();
        assert!(!trace.fallback_used);
        trace.suballocation.unwrap()
    };
    let a = run();
    assert_eq!(a.delta.unwrap().native_blocks_allocated, 2);
    let b = run();
    assert_eq!(b.delta.unwrap().native_blocks_allocated, 0);
    assert!(b.delta.unwrap().slices_from_existing_blocks > 0);
    let stats = runtime.vulkan_context_stats(device).unwrap();
    assert_eq!(stats[0].suballocation, Some(b.after));
    assert_eq!(stats[0].memory.device_live_bytes, b.after.backing_bytes);
    let purged = runtime.purge_vulkan_suballocation(device).unwrap();
    assert_eq!(purged[0].native_session_id, stats[0].native_session_id);
    assert_eq!(purged[0].removed.unwrap().removed_blocks, 2);
    assert_eq!(
        runtime.vulkan_context_stats(device).unwrap()[0]
            .memory
            .device_live_bytes,
        0
    );
    let c = run();
    assert_eq!(c.delta.unwrap().native_blocks_allocated, 2);
    runtime.purge_vulkan_suballocation(device).unwrap();
    assert_eq!(
        runtime.vulkan_context_stats(device).unwrap()[0]
            .memory
            .device_live_bytes,
        0
    );
    runtime.close_session(session).unwrap();
}
