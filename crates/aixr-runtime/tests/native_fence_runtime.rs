//! Common dispatcher native fence route and one-shot typed/float completion.
use aixr_graph::schema::{Attributes, FloatType, Graph, Input, Node, Operation, Scalar, TensorSet};
use aixr_runtime::{Error, JobPhase, NativeFenceLimits, Runtime, RuntimeConfig};
use std::{
    sync::{mpsc, Arc},
    time::Duration,
};

fn graph(dtype: FloatType) -> Graph {
    let input = |id: &str, shape: Vec<usize>, v: &[f64]| Input {
        id: id.into(),
        shape,
        dtype,
        data: Some(v.iter().copied().map(Scalar::from_value).collect()),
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
            node("m", Operation::Matmul, &["a", "b"]),
            node("z", Operation::Add, &["m", "bias"]),
            node("out", Operation::Relu, &["z"]),
        ],
        outputs: vec!["out".into()],
    }
}
#[test]
fn callback_completion_queued_cancel_terminal_late_and_reentrant_queries() {
    let r = Arc::new(Runtime::new(RuntimeConfig::bounded(1 << 20, 2)).unwrap());
    let s = r.open_session().unwrap();
    // Strict native fence submit explicitly rejects native CPU.
    assert!(matches!(
        r.submit_graph_native_fence(
            s,
            r.cpu_device(),
            graph(FloatType::F32),
            TensorSet::new(),
            NativeFenceLimits::default()
        ),
        Err(Error::UnsupportedDevice(_))
    ));
    r.pause_dispatch().unwrap();
    let e = r
        .submit_graph(s, r.cpu_device(), graph(FloatType::F32), TensorSet::new())
        .unwrap();
    let (tx, rx) = mpsc::channel();
    let weak = Arc::downgrade(&r);
    r.set_completion_callback(s, e, move |status| {
        let r = weak.upgrade().unwrap();
        // No registry locks held by callback worker.
        assert_eq!(r.poll(s, e).unwrap().phase, status.phase);
        tx.send(status.phase).unwrap();
    })
    .unwrap();
    assert!(r.set_completion_callback(s, e, |_| {}).is_err());
    r.cancel(s, e).unwrap();
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(5)).unwrap(),
        JobPhase::Cancelled
    );
    r.forget_event(s, e).unwrap();
    r.resume_dispatch().unwrap();
    let e = r
        .submit_graph(s, r.cpu_device(), graph(FloatType::F32), TensorSet::new())
        .unwrap();
    let terminal = r.wait(s, e, Duration::from_secs(5)).unwrap();
    assert!(matches!(terminal.phase, JobPhase::Succeeded(_)));
    let (tx, rx) = mpsc::channel();
    r.set_completion_callback(s, e, move |status| tx.send(status).unwrap())
        .unwrap();
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), terminal);
    r.close_session(s).unwrap();
    r.validate_accounting().unwrap();
}
#[test]
fn callback_shutdown_does_not_deadlock_and_accepted_close_callbacks_drain() {
    let r = Arc::new(Runtime::new(RuntimeConfig::bounded(1 << 20, 1)).unwrap());
    let s = r.open_session().unwrap();
    let (tx, rx) = mpsc::channel();
    r.pause_dispatch().unwrap();
    let e = r
        .submit_graph(s, r.cpu_device(), graph(FloatType::F32), TensorSet::new())
        .unwrap();
    let weak = Arc::downgrade(&r);
    r.set_completion_callback(s, e, move |status| {
        assert_eq!(status.phase, JobPhase::Cancelled);
        weak.upgrade().unwrap().shutdown(); // must not join callback's own thread
        tx.send(()).unwrap();
    })
    .unwrap();
    r.close_session(s).unwrap();
    rx.recv_timeout(Duration::from_secs(10)).unwrap();
    r.validate_accounting().unwrap();
}
#[cfg(feature = "vulkan")]
mod native {
    use super::*;
    use aixr_runtime::{DeviceKind, TypedJobPhase, VulkanDeviceConfig};
    use aixr_typed_graph::{
        Data, Graph as TG, Limits as TL, SessionConfig, TensorSet as TS, WorkerConfig,
    };
    fn setup() -> (Runtime, aixr_runtime::DeviceId) {
        let adapter = aixr_runtime::enumerate_vulkan_adapters()
            .unwrap()
            .into_iter()
            .find(|a| a.software_cpu && a.compute_queue)
            .expect("explicit actual software adapter");
        let mut c = RuntimeConfig::bounded(16 << 20, 2);
        let mut v = VulkanDeviceConfig::new(adapter.adapter_index, true);
        v.expected_uuid = Some(adapter.uuid.clone());
        v.max_inflight = 2;
        v.max_contexts = 1;
        c.vulkan_devices.push(v);
        let r = Runtime::new(c).unwrap();
        let device = r
            .find_device(&format!("vulkan:{}", adapter.adapter_index))
            .unwrap();
        (r, device)
    }
    fn config() -> SessionConfig {
        SessionConfig {
            workers: WorkerConfig {
                workers: 1,
                queue_capacity: 2,
            },
            max_inflight_jobs: 2,
            max_inflight_logical_bytes: 1 << 20,
        }
    }
    fn signed_graph() -> TG {
        serde_json::from_str(r#"{"version":1,"inputs":[{"id":"x","shape":[2,1],"dtype":"i64"},{"id":"y","shape":[1,3],"dtype":"i64","constant":{"dtype":"i64","values":[1,-2,3]}}],
            "nodes":[{"id":"sum","inputs":["x","y"],"op":{"kind":"integer_binary","op":"add","overflow":"checked"}},
            {"id":"neg","inputs":["sum"],"op":{"kind":"integer_unary","op":"neg","overflow":"wrapping"}},
            {"id":"diff","inputs":["sum","neg"],"op":{"kind":"integer_binary","op":"sub","overflow":"wrapping"}},
            {"id":"view","inputs":["diff"],"op":{"kind":"reshape","shape":[3,2]}},
            {"id":"rr","inputs":["view"],"op":{"kind":"integer_reduce_axes","op":"sum","axes":[1],"keepdim":false,"overflow":"wrapping"}}],
            "outputs":["rr","diff"]}"#).unwrap()
    }
    fn input(v: [i64; 2]) -> TS {
        TS::from([(
            "x".into(),
            aixr_typed_graph::Literal {
                shape: vec![2, 1],
                data: Data::I64(v.to_vec()),
            },
        )])
    }
    #[test]
    #[ignore = "requires actual software Vulkan"]
    fn common_runtime_float_and_signed_native_fences_callbacks_and_math() {
        let (r, d) = setup();
        let s = r.open_session().unwrap();
        let e = r
            .submit_graph_native_fence(
                s,
                d,
                graph(FloatType::F32),
                TensorSet::new(),
                NativeFenceLimits::default(),
            )
            .unwrap();
        let (tx, rx) = mpsc::channel();
        r.set_completion_callback(s, e, move |x| tx.send(x).unwrap())
            .unwrap();
        let status = rx.recv_timeout(Duration::from_secs(30)).unwrap();
        let trace = status.trace.vulkan.as_ref().unwrap();
        let f = trace.native_fence.as_ref().unwrap();
        assert_eq!(f.submitted.submissions, 7);
        assert_eq!(f.submitted.dispatches_submitted, 3);
        assert_eq!((f.submitted.fence_waits, f.submitted.fence_polls), (0, 0));
        assert_eq!(f.submitted.unobserved_submissions, 7);
        assert_eq!(f.completed.fences_completed, 7);
        assert_eq!(f.completed.released_events, 6);
        assert_eq!(f.completed.live_events, 1);
        assert_eq!(trace.submissions, 7);
        assert!(status.trace.nodes.is_empty()); // no invented per-node timing
        let JobPhase::Succeeded(outputs) = status.phase else {
            panic!("float fence graph failed")
        };
        assert_eq!(
            r.read_output(s, outputs[0].id)
                .unwrap()
                .data
                .iter()
                .map(|n| n.value())
                .collect::<Vec<_>>(),
            [0., 29., 19., 65.]
        );
        let typed = r
            .open_typed_session_native_fence(
                d,
                &signed_graph(),
                &TL::default(),
                config(),
                1 << 20,
                NativeFenceLimits::default(),
            )
            .unwrap();
        let bad = r.submit_typed_job(typed, input([i64::MAX, 0])).unwrap();
        let (tx, rx) = mpsc::channel();
        r.set_typed_completion_callback(typed, bad, move |x| tx.send(x).unwrap())
            .unwrap();
        let st = rx.recv_timeout(Duration::from_secs(30)).unwrap();
        assert_eq!(st.phase, TypedJobPhase::Failed);
        assert!(st.failure.unwrap().to_string().contains("overflow"));
        assert!(r.take_typed_result(typed, bad).is_err());
        r.release_typed_job(typed, bad).unwrap();
        let valid = [9007199254740993i64, -9007199254740993i64];
        let j = r.submit_typed_job(typed, input(valid)).unwrap();
        let (tx, rx) = mpsc::channel();
        r.set_typed_completion_callback(typed, j, move |x| tx.send(x).unwrap())
            .unwrap();
        let st = rx.recv_timeout(Duration::from_secs(30)).unwrap();
        assert_eq!(st.phase, TypedJobPhase::Succeeded);
        assert_eq!(st.device_kind, DeviceKind::VulkanSoftware);
        let result = r.take_typed_result(typed, j).unwrap();
        let tr = result.vulkan.as_ref().unwrap();
        let ft = tr.native_fence.as_ref().unwrap();
        assert_eq!(ft.submitted.submissions, 8); // two uploads, four dispatches, two outputs; reshape alias
        assert_eq!(ft.submitted.dispatches_submitted, 4);
        assert_eq!(ft.submitted.fence_waits, 0);
        assert_eq!(ft.submitted.fence_polls, 0);
        assert_eq!(ft.completed.fences_completed, 8);
        assert_eq!(ft.completed.released_events, 7);
        assert_eq!(ft.completed.live_events, 2);
        assert_eq!(tr.validation_download_bytes, 4);
        assert_eq!(tr.context_index, trace.context_index); // same registered persistent context
        let diff: Vec<_> = valid
            .iter()
            .flat_map(|&x| {
                [1, -2, 3].map(move |y| {
                    let sum = x + y;
                    sum.wrapping_mul(2)
                })
            })
            .collect();
        let rr: Vec<_> = diff
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0].wrapping_add(p[1]))
            .collect();
        let Data::I64(out) = &result.report.execution.outputs["diff"].data else {
            panic!("dtype")
        };
        assert_eq!(out, &diff);
        let Data::I64(out) = &result.report.execution.outputs["rr"].data else {
            panic!("dtype")
        };
        assert_eq!(out, &rr);
        r.release_typed_job(typed, j).unwrap();
        r.close_session(typed).unwrap();
        r.close_session(s).unwrap();
        r.validate_accounting().unwrap();
        let stats = r.vulkan_context_stats(d).unwrap();
        assert_eq!(stats[0].jobs_completed, 2);
        assert_eq!(stats[0].jobs_failed, 1);
        assert_eq!(stats[0].memory.total_pending_bytes, 0);
        eprintln!(
            "native common Runtime F32+I64 exact outputs=13; signed checked failure withheld all"
        );
    }
    #[test]
    #[ignore = "requires actual software Vulkan"]
    fn strict_signed_admission_and_float_native_limits_reject_before_upload() {
        let (r, d) = setup();
        let s = r.open_session().unwrap();
        let limits = NativeFenceLimits {
            max_events: 32,
            max_pending_submissions: 1,
            max_retained_readback_bytes: 128,
        };
        assert!(r
            .open_typed_session_native_fence(
                d,
                &signed_graph(),
                &TL::default(),
                config(),
                1 << 20,
                limits
            )
            .is_err());
        let e = r
            .submit_graph_native_fence(s, d, graph(FloatType::F32), TensorSet::new(), limits)
            .unwrap();
        let status = r.wait(s, e, Duration::from_secs(15)).unwrap();
        assert!(matches!(status.phase, JobPhase::Failed(_)));
        assert!(status.trace.vulkan.unwrap().native_fence.is_none());
        let stat = r.vulkan_context_stats(d).unwrap();
        assert_eq!(stat[0].cumulative.tensor_upload_bytes, 0);
        assert_eq!(stat[0].cumulative.submissions, 0);
        r.close_session(s).unwrap();
    }
}
