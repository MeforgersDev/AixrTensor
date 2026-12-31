use aixr_graph::schema::{
    Attributes, FloatType, Graph, Input, Node, Operation, Scalar, TensorData, TensorSet,
};
use aixr_runtime::{CancelResult, Error, JobPhase, OutputInfo, Runtime, RuntimeConfig};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

fn data(shape: &[usize], dtype: FloatType, values: &[f64]) -> TensorData {
    TensorData {
        shape: shape.to_vec(),
        dtype,
        data: values.iter().copied().map(Scalar::from_value).collect(),
    }
}
fn values(x: TensorData) -> Vec<f64> {
    x.data.iter().map(|n| n.value()).collect()
}
fn inline(id: &str, shape: &[usize], dtype: FloatType, values: &[f64]) -> Input {
    Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype,
        data: Some(values.iter().copied().map(Scalar::from_value).collect()),
    }
}
fn ext(id: &str, shape: &[usize], dtype: FloatType) -> Input {
    Input {
        id: id.into(),
        shape: shape.to_vec(),
        dtype,
        data: None,
    }
}
fn node(id: &str, op: Operation, inputs: &[&str]) -> Node {
    Node {
        id: id.into(),
        op,
        inputs: inputs.iter().map(|s| (*s).into()).collect(),
        attrs: Attributes::default(),
    }
}
fn graph(offset: f64) -> (Graph, TensorSet) {
    let g = Graph {
        version: 1,
        inputs: vec![
            inline("a", &[2, 3], FloatType::F32, &[1., 2., 3., 4., 5., 6.]),
            ext("b", &[3, 2], FloatType::F32),
            inline("bias", &[2], FloatType::F32, &[-30. + offset, 1. + offset]),
        ],
        nodes: vec![
            node("mat", Operation::Matmul, &["a", "b"]),
            node("sum", Operation::Add, &["mat", "bias"]),
            node("relu", Operation::Relu, &["sum"]),
        ],
        outputs: vec!["relu".into()],
    };
    (
        g,
        TensorSet::from([(
            "b".into(),
            data(&[3, 2], FloatType::F32, &[1., 2., 3., 4., 5., 6.]),
        )]),
    )
}
fn unary(len: usize) -> Graph {
    Graph {
        version: 1,
        inputs: vec![inline("x", &[len], FloatType::F32, &vec![2.; len])],
        nodes: vec![node("out", Operation::Neg, &["x"])],
        outputs: vec!["out".into()],
    }
}
fn success(phase: JobPhase) -> Vec<OutputInfo> {
    let JobPhase::Succeeded(outputs) = phase else {
        panic!("expected CPU output, got {phase:?}")
    };
    outputs
}
fn check(r: &Runtime) {
    r.validate_accounting().unwrap();
    let s = r.stats();
    assert!(s.host_pool.physical_capacity_bytes() <= s.host_pool.charged_bytes());
}
#[test]
fn real_graph_matmul_bias_relu_and_trace() {
    let r = Runtime::new(RuntimeConfig::bounded(1 << 20, 2)).unwrap();
    let s = r.open_session().unwrap();
    let (graph, external) = graph(0.);
    let e = r.submit_graph(s, r.cpu_device(), graph, external).unwrap();
    let status = r.wait(s, e, Duration::from_secs(10)).unwrap();
    assert_eq!(status.trace.nodes.len(), 3);
    assert_eq!(status.trace.nodes[0].operation, "matmul");
    assert!(status
        .trace
        .nodes
        .iter()
        .all(|n| n.timing_scope == "host_wall_cpu_operator"));
    assert!(status.trace.graph_wall_ns.is_some());
    assert!(status.trace.queue_wait_ns().is_some());
    assert!(status.trace.finished_ns.unwrap() >= status.trace.started_ns.unwrap());
    assert!(
        status.trace.input_capacity_bytes > 0
            && status.trace.admission_charge_bytes >= status.trace.logical_graph_bytes
    );
    let out = success(status.phase);
    assert_eq!(out[0].shape, [2, 2]);
    assert_eq!(
        values(r.read_output(s, out[0].id).unwrap()),
        [0., 29., 19., 65.]
    );
    let native = r
        .borrow_output(s, out[0].id)
        .unwrap()
        .to_core_tensor()
        .unwrap();
    assert_eq!(native.to_vec_f32().unwrap(), [0., 29., 19., 65.]);
    check(&r);
    r.release_output(s, out[0].id).unwrap();
    r.forget_event(s, e).unwrap();
    assert_eq!(r.stats().inflight, 0);
    r.purge_idle_host_cache();
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
}
#[test]
fn mixed_precision_actual_cpu_output() {
    let r = Runtime::new(RuntimeConfig::bounded(4096, 1)).unwrap();
    let s = r.open_session().unwrap();
    let g = Graph {
        version: 1,
        inputs: vec![
            inline("x", &[2], FloatType::F32, &[0.25, 1.5]),
            inline("y", &[2], FloatType::F64, &[1e-9, 2e-10]),
        ],
        nodes: vec![node("z", Operation::Add, &["x", "y"])],
        outputs: vec!["z".into()],
    };
    let e = r
        .submit_graph(s, r.cpu_device(), g, TensorSet::new())
        .unwrap();
    let out = success(r.wait(s, e, Duration::from_secs(10)).unwrap().phase);
    assert_eq!(out[0].dtype, FloatType::F64);
    let y = values(r.read_output(s, out[0].id).unwrap());
    assert!((y[0] - (0.25 + 1e-9)).abs() < 1e-15);
    assert!((y[1] - (1.5 + 2e-10)).abs() < 1e-15);
}
#[test]
fn concurrent_sessions_compute_independent_outputs() {
    let r = Arc::new(Runtime::new(RuntimeConfig::bounded(1 << 20, 4)).unwrap());
    let gate = Arc::new(Barrier::new(9));
    let mut workers = Vec::new();
    for i in 0..8 {
        let r = r.clone();
        let gate = gate.clone();
        workers.push(thread::spawn(move || {
            let s = r.open_session().unwrap();
            gate.wait();
            let (g, x) = graph(i as f64);
            let e = r.submit_graph(s, r.cpu_device(), g, x).unwrap();
            let out = success(r.wait(s, e, Duration::from_secs(10)).unwrap().phase);
            let expected = [0., 29. + i as f64, 19. + i as f64, 65. + i as f64];
            assert_eq!(values(r.read_output(s, out[0].id).unwrap()), expected);
            r.release_output(s, out[0].id).unwrap();
            r.forget_event(s, e).unwrap();
            r.close_session(s).unwrap();
        }));
    }
    gate.wait();
    for w in workers {
        w.join().unwrap();
    }
    assert_eq!(r.stats().completed_jobs, 8);
    assert_eq!(r.stats().inflight, 0);
    assert_eq!(r.stats().sessions, 0);
    r.purge_idle_host_cache();
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
    check(&r);
}
#[test]
fn pause_resume_queue_and_cancel_queued_deterministically() {
    let mut c = RuntimeConfig::bounded(4096, 1);
    c.max_inflight = 2;
    c.max_session_inflight = 2;
    let r = Runtime::new(c).unwrap();
    let s = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let a = r
        .submit_graph(s, r.cpu_device(), unary(4), TensorSet::new())
        .unwrap();
    let b = r
        .submit_graph(s, r.cpu_device(), unary(4), TensorSet::new())
        .unwrap();
    assert_eq!(r.stats().queued, 2);
    assert!(r.stats().dispatch_paused);
    assert_eq!(r.wait(s, a, Duration::from_millis(5)), Err(Error::Timeout));
    assert!(matches!(
        r.submit_graph(s, r.cpu_device(), unary(1), TensorSet::new()),
        Err(Error::Busy {
            resource: "global inflight",
            ..
        })
    ));
    assert_eq!(r.cancel(s, a).unwrap(), CancelResult::CancelledQueued);
    assert_eq!(r.poll(s, a).unwrap().phase, JobPhase::Cancelled);
    assert!(r.poll(s, a).unwrap().trace.started_ns.is_none());
    assert_eq!(r.stats().cancelled_jobs, 1);
    assert_eq!(r.stats().reserved_output_handles, 1);
    r.resume_dispatch().unwrap();
    let out = success(r.wait(s, b, Duration::from_secs(10)).unwrap().phase);
    assert_eq!(values(r.read_output(s, out[0].id).unwrap()), [-2.; 4]);
    check(&r);
}
#[test]
fn per_session_and_global_descriptor_quotas() {
    let mut c = RuntimeConfig::bounded(1 << 15, 1);
    c.max_sessions = 2;
    c.max_inflight = 3;
    c.max_session_inflight = 1;
    c.max_events = 3;
    c.max_output_handles = 2;
    let r = Runtime::new(c).unwrap();
    let a = r.open_session().unwrap();
    let b = r.open_session().unwrap();
    assert!(matches!(
        r.open_session(),
        Err(Error::Busy {
            resource: "session",
            ..
        })
    ));
    r.pause_dispatch().unwrap();
    let e = r
        .submit_graph(a, r.cpu_device(), unary(2), TensorSet::new())
        .unwrap();
    assert!(matches!(
        r.submit_graph(a, r.cpu_device(), unary(2), TensorSet::new()),
        Err(Error::Busy {
            resource: "session inflight",
            ..
        })
    ));
    let f = r
        .submit_graph(b, r.cpu_device(), unary(2), TensorSet::new())
        .unwrap();
    assert_eq!(r.stats().reserved_output_handles, 2);
    assert!(matches!(r.forget_event(a, e), Err(Error::EventNotTerminal)));
    r.cancel(a, e).unwrap();
    r.forget_event(a, e).unwrap();
    let h = r
        .submit_graph(a, r.cpu_device(), unary(3), TensorSet::new())
        .unwrap();
    r.resume_dispatch().unwrap();
    let o1 = success(r.wait(a, h, Duration::from_secs(10)).unwrap().phase);
    let o2 = success(r.wait(b, f, Duration::from_secs(10)).unwrap().phase);
    assert_eq!(r.stats().outputs, 2);
    assert!(matches!(
        r.submit_graph(a, r.cpu_device(), unary(1), TensorSet::new()),
        Err(Error::Busy {
            resource: "output handle",
            ..
        })
    ));
    r.release_output(a, o1[0].id).unwrap();
    r.release_output(b, o2[0].id).unwrap();
    check(&r);
}
#[test]
fn event_table_terminal_retention_and_forget_releases_slot() {
    let mut c = RuntimeConfig::bounded(4096, 1);
    c.max_inflight = 1;
    c.max_session_inflight = 1;
    c.max_events = 1;
    let r = Runtime::new(c).unwrap();
    let s = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let e = r
        .submit_graph(s, r.cpu_device(), unary(1), TensorSet::new())
        .unwrap();
    r.cancel(s, e).unwrap();
    assert_eq!(r.stats().inflight, 0);
    assert!(matches!(
        r.submit_graph(s, r.cpu_device(), unary(1), TensorSet::new()),
        Err(Error::Busy {
            resource: "event record",
            ..
        })
    ));
    r.forget_event(s, e).unwrap();
    assert_eq!(r.poll(s, e), Err(Error::StaleEvent));
    let e2 = r
        .submit_graph(s, r.cpu_device(), unary(1), TensorSet::new())
        .unwrap();
    assert_ne!(e, e2);
    r.cancel(s, e2).unwrap();
    check(&r);
}
#[test]
fn memory_admission_rolls_back_partial_allocations() {
    let r = Runtime::new(RuntimeConfig::bounded(220, 1)).unwrap();
    let s = r.open_session().unwrap();
    let err = r
        .submit_graph(s, r.cpu_device(), unary(16), TensorSet::new())
        .unwrap_err();
    assert!(matches!(
        err,
        Error::Memory(aixr_memory::Error::OutOfBudget { .. })
    ));
    let stats = r.stats();
    assert_eq!(stats.inflight, 0);
    assert_eq!(stats.event_records, 0);
    assert_eq!(stats.outputs, 0);
    assert_eq!(stats.reserved_output_handles, 0);
    assert_eq!(stats.host_pool.reservations, 0);
    assert_eq!(stats.host_pool.live_capacity_bytes, 0);
    assert_eq!(stats.host_pool.pending_capacity_bytes, 0);
    r.purge_idle_host_cache();
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
    let e = r
        .submit_graph(s, r.cpu_device(), unary(1), TensorSet::new())
        .unwrap();
    let out = success(r.wait(s, e, Duration::from_secs(10)).unwrap().phase);
    assert_eq!(values(r.read_output(s, out[0].id).unwrap()), [-2.]);
    check(&r);
}
#[test]
fn malformed_graph_and_missing_external_leave_no_resources() {
    let r = Runtime::new(RuntimeConfig::bounded(4096, 1)).unwrap();
    let s = r.open_session().unwrap();
    let (g, _) = graph(0.);
    assert!(matches!(
        r.submit_graph(s, r.cpu_device(), g, TensorSet::new()),
        Err(Error::GraphValidation(_))
    ));
    let mut bad = unary(1);
    bad.version = 99;
    assert!(matches!(
        r.submit_graph(s, r.cpu_device(), bad, TensorSet::new()),
        Err(Error::GraphValidation(_))
    ));
    assert_eq!(r.stats().inflight, 0);
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
    check(&r);
}
#[test]
fn unsupported_device_and_foreign_session_handles_fail_closed() {
    let a = Runtime::new(RuntimeConfig::bounded(4096, 1)).unwrap();
    let b = Runtime::new(RuntimeConfig::bounded(4096, 1)).unwrap();
    assert_eq!(a.devices().len(), 1);
    assert!(matches!(
        a.find_device("gpu"),
        Err(Error::UnsupportedDevice(_))
    ));
    let s = a.open_session().unwrap();
    let t = b.open_session().unwrap();
    assert_eq!(
        a.submit_graph(t, a.cpu_device(), unary(1), TensorSet::new()),
        Err(Error::ForeignHandle)
    );
    assert_eq!(
        a.submit_graph(s, b.cpu_device(), unary(1), TensorSet::new()),
        Err(Error::ForeignHandle)
    );
    let s2 = a.open_session().unwrap();
    let e = a
        .submit_graph(s, a.cpu_device(), unary(1), TensorSet::new())
        .unwrap();
    assert_eq!(a.poll(s2, e), Err(Error::ForeignHandle));
    let out = success(a.wait(s, e, Duration::from_secs(10)).unwrap().phase);
    assert!(matches!(
        a.read_output(s2, out[0].id),
        Err(Error::ForeignHandle)
    ));
    assert!(matches!(
        b.read_output(t, out[0].id),
        Err(Error::ForeignHandle)
    ));
}
#[test]
fn output_handles_are_stale_after_release_but_borrowed_bytes_remain_owned() {
    let r = Runtime::new(RuntimeConfig::bounded(4096, 1)).unwrap();
    let s = r.open_session().unwrap();
    let e = r
        .submit_graph(s, r.cpu_device(), unary(8), TensorSet::new())
        .unwrap();
    let out = success(r.wait(s, e, Duration::from_secs(10)).unwrap().phase);
    let id = out[0].id;
    let borrowed = r.borrow_output(s, id).unwrap();
    let allocation = borrowed.allocation_id();
    let copy = borrowed.clone();
    assert_eq!(copy.allocation_id(), allocation);
    r.release_output(s, id).unwrap();
    assert!(matches!(r.read_output(s, id), Err(Error::StaleOutput)));
    assert_eq!(values(borrowed.to_tensor_data().unwrap()), [-2.; 8]);
    assert_eq!(r.stats().outputs, 0);
    assert!(r.stats().host_pool.live_capacity_bytes > 0);
    drop(copy);
    drop(borrowed);
    r.purge_idle_host_cache();
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
    check(&r);
}
#[test]
fn close_session_cancels_queued_and_invalidates_all_handles() {
    let r = Runtime::new(RuntimeConfig::bounded(4096, 1)).unwrap();
    let s = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let e = r
        .submit_graph(s, r.cpu_device(), unary(8), TensorSet::new())
        .unwrap();
    r.close_session(s).unwrap();
    assert_eq!(r.poll(s, e), Err(Error::StaleSession));
    assert_eq!(r.stats().queued, 0);
    assert_eq!(r.stats().inflight, 0);
    assert_eq!(r.stats().event_records, 0);
    assert_eq!(r.stats().cancelled_jobs, 1);
    r.purge_idle_host_cache();
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
    let t = r.open_session().unwrap();
    assert_ne!(s, t);
    check(&r);
}
#[test]
fn output_scalar_and_zero_shape_are_real_legal_values() {
    let r = Runtime::new(RuntimeConfig::bounded(4096, 1)).unwrap();
    let s = r.open_session().unwrap();
    let g = Graph {
        version: 1,
        inputs: vec![
            inline("zero", &[0, 2], FloatType::F32, &[]),
            inline("scalar", &[], FloatType::F64, &[3.]),
        ],
        nodes: vec![
            node("z", Operation::Neg, &["zero"]),
            node("s", Operation::Neg, &["scalar"]),
        ],
        outputs: vec!["z".into(), "s".into()],
    };
    let e = r
        .submit_graph(s, r.cpu_device(), g, TensorSet::new())
        .unwrap();
    let outputs = success(r.wait(s, e, Duration::from_secs(10)).unwrap().phase);
    for out in outputs {
        let x = r.read_output(s, out.id).unwrap();
        if out.name == "z" {
            assert_eq!(x.shape, [0, 2]);
            assert!(x.data.is_empty());
        } else {
            assert!(x.shape.is_empty());
            assert_eq!(values(x), [-3.]);
        }
    }
    check(&r);
}
#[test]
fn running_cancellation_is_cooperative_and_terminal() {
    let mut c = RuntimeConfig::bounded(32 << 20, 1);
    c.max_inflight = 2;
    c.max_session_inflight = 2;
    let r = Runtime::new(c).unwrap();
    let s = r.open_session().unwrap();
    let n = 192;
    let x = vec![1.; n * n];
    let g = Graph {
        version: 1,
        inputs: vec![
            inline("a", &[n, n], FloatType::F32, &x),
            inline("b", &[n, n], FloatType::F32, &x),
        ],
        nodes: vec![node("o", Operation::Matmul, &["a", "b"])],
        outputs: vec!["o".into()],
    };
    let e = r
        .submit_graph(s, r.cpu_device(), g, TensorSet::new())
        .unwrap();
    let start = Instant::now();
    loop {
        let status = r.poll(s, e).unwrap();
        if status.phase == JobPhase::Running || status.phase.is_terminal() {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(10));
        thread::yield_now();
    }
    let result = r.cancel(s, e).unwrap();
    let status = r.wait(s, e, Duration::from_secs(60)).unwrap();
    match result {
        CancelResult::RequestedRunning => {
            assert_eq!(status.phase, JobPhase::Cancelled);
            assert!(status.cancel_requested);
        }
        CancelResult::AlreadyTerminal => {
            assert!(status.phase.is_terminal());
        }
        CancelResult::CancelledQueued => panic!("job was not queued"),
    }
    assert_eq!(r.stats().inflight, 0);
    assert_eq!(r.stats().reserved_output_handles, 0);
    check(&r);
}
#[test]
fn shutdown_cancels_paused_queue_and_rejects_new_requests() {
    let r = Runtime::new(RuntimeConfig::bounded(4096, 1)).unwrap();
    let s = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    r.submit_graph(s, r.cpu_device(), unary(4), TensorSet::new())
        .unwrap();
    r.shutdown();
    assert_eq!(r.stats().inflight, 0);
    assert_eq!(r.stats().sessions, 0);
    assert_eq!(r.stats().cancelled_jobs, 1);
    assert_eq!(r.open_session(), Err(Error::Shutdown));
    assert_eq!(r.resume_dispatch(), Err(Error::Shutdown));
    r.purge_idle_host_cache();
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
    r.shutdown();
    check(&r);
}
#[test]
fn close_completed_session_releases_unclaimed_outputs_and_invalidates_events() {
    let r = Runtime::new(RuntimeConfig::bounded(4096, 1)).unwrap();
    let s = r.open_session().unwrap();
    let e = r
        .submit_graph(s, r.cpu_device(), unary(16), TensorSet::new())
        .unwrap();
    let out = success(r.wait(s, e, Duration::from_secs(10)).unwrap().phase);
    assert_eq!(r.stats().outputs, 1);
    r.close_session(s).unwrap();
    assert_eq!(r.stats().outputs, 0);
    assert_eq!(r.poll(s, e), Err(Error::StaleSession));
    assert!(matches!(
        r.read_output(s, out[0].id),
        Err(Error::StaleSession)
    ));
    r.purge_idle_host_cache();
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
    check(&r);
}
#[test]
fn multiple_outputs_are_admitted_and_read_independently() {
    let r = Runtime::new(RuntimeConfig::bounded(4096, 1)).unwrap();
    let s = r.open_session().unwrap();
    let mut g = unary(4);
    g.nodes.push(node("positive", Operation::Neg, &["out"]));
    g.outputs = vec!["x".into(), "out".into(), "positive".into()];
    let event = r
        .submit_graph(s, r.cpu_device(), g, TensorSet::new())
        .unwrap();
    let out = success(r.wait(s, event, Duration::from_secs(10)).unwrap().phase);
    assert_eq!(out.len(), 3);
    assert_eq!(r.stats().outputs, 3);
    for o in out {
        let expected = if o.name == "out" { [-2.; 4] } else { [2.; 4] };
        assert_eq!(values(r.read_output(s, o.id).unwrap()), expected);
        r.release_output(s, o.id).unwrap();
    }
    r.purge_idle_host_cache();
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
    check(&r);
}
