use aixr_runtime::{
    typed_graph as tg, Error, Graph, JobPhase, Runtime, RuntimeConfig, SessionId,
    TypedCancelResult, TypedJobPhase, TypedRuntimeReport,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Barrier},
    thread,
    time::Duration,
};

const WAIT: Duration = Duration::from_secs(10);
fn typed_graph() -> tg::Graph {
    serde_json::from_str(
        r#"{"version":1,"inputs":[
          {"id":"x","shape":[2],"dtype":"i64"},
          {"id":"delta","shape":[2],"dtype":"i64","constant":{"dtype":"i64","values":[1,2]}},
          {"id":"zero","shape":[],"dtype":"i64","constant":{"dtype":"i64","values":[0]}}],
        "nodes":[
          {"id":"y","inputs":["x","delta"],"op":{"kind":"integer_binary","op":"add","overflow":"checked"}},
          {"id":"gt","inputs":["y","zero"],"op":{"kind":"compare","op":"gt"}},
          {"id":"nz","inputs":["y"],"op":{"kind":"cast","to":"bool","mode":"truthy"}}],
        "outputs":["y","gt","nz"]}"#,
    )
    .unwrap()
}
fn float_graph() -> Graph {
    serde_json::from_str(
        r#"{"version":1,"inputs":[{"id":"x","shape":[2],"dtype":"f64","data":[2,3]}],
          "nodes":[{"id":"y","op":"mul","inputs":["x","x"]}],"outputs":["y"]}"#,
    )
    .unwrap()
}
fn open(r: &Runtime, max_inflight: usize, max_bytes: usize) -> SessionId {
    r.open_typed_session(
        r.cpu_device(),
        &typed_graph(),
        &tg::Limits::default(),
        tg::SessionConfig {
            workers: tg::WorkerConfig {
                workers: 1,
                queue_capacity: max_inflight.max(1),
            },
            max_inflight_jobs: max_inflight,
            max_inflight_logical_bytes: max_bytes,
        },
    )
    .unwrap()
}
fn input(x: i64, y: i64) -> tg::TensorSet {
    BTreeMap::from([(
        "x".into(),
        tg::Literal {
            shape: vec![2],
            data: tg::Data::I64(vec![x, y]),
        },
    )])
}
fn verify(report: &TypedRuntimeReport, x: i64, y: i64) {
    let expected = [x.checked_add(1).unwrap(), y.checked_add(2).unwrap()];
    let outputs = &report.report.execution.outputs;
    assert!(matches!(&outputs["y"].data, tg::Data::I64(v) if v == &expected));
    assert!(matches!(&outputs["gt"].data, tg::Data::Bool(v) if v == &expected.map(|v| v > 0)));
    assert!(matches!(&outputs["nz"].data, tg::Data::Bool(v) if v == &expected.map(|v| v != 0)));
    assert_eq!(report.report.execution.device, "cpu:typed_native");
    assert!(!report.report.execution.fallback_used);
    assert_eq!(report.report.execution.executed_nodes, 3);
    assert!(!report.report.worker_thread.is_empty());
}

#[test]
fn shared_dispatcher_alternates_ready_typed_and_float_jobs() {
    let r = Runtime::new(RuntimeConfig::bounded(65536, 1)).unwrap();
    let typed = open(&r, 2, 4096);
    let float = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let t1 = r
        .submit_typed_job(typed, input(9_007_199_254_740_993, -2))
        .unwrap();
    let t2 = r.submit_typed_job(typed, input(i64::MAX - 1, -4)).unwrap();
    let f1 = r
        .submit_graph(float, r.cpu_device(), float_graph(), Default::default())
        .unwrap();
    let f2 = r
        .submit_graph(float, r.cpu_device(), float_graph(), Default::default())
        .unwrap();
    assert_eq!(r.stats().queued, 4);
    assert_eq!(r.device_queue_stats()[0].queued, 4);
    assert_eq!(r.typed_stats().queued, 2);
    assert_eq!(r.stats().reserved_output_handles, 8);
    assert_eq!(
        r.typed_job_status(typed, t1).unwrap().phase,
        TypedJobPhase::Queued
    );
    assert_eq!(
        r.wait_typed_job(typed, t1, Duration::ZERO),
        Err(Error::Timeout)
    );
    r.validate_accounting().unwrap();
    r.resume_dispatch().unwrap();
    let f1s = r.wait(float, f1, WAIT).unwrap();
    let t1s = r.wait_typed_job(typed, t1, WAIT).unwrap();
    let f2s = r.wait(float, f2, WAIT).unwrap();
    let t2s = r.wait_typed_job(typed, t2, WAIT).unwrap();
    // One shared dispatcher worker, no hidden typed dispatch thread.
    let order = [
        f1s.trace.started_ns.unwrap(),
        t1s.trace.started_ns.unwrap(),
        f2s.trace.started_ns.unwrap(),
        t2s.trace.started_ns.unwrap(),
    ];
    assert!(order.windows(2).all(|w| w[0] <= w[1]), "{order:?}");
    assert!(f1s.trace.finished_ns.unwrap() <= t1s.trace.started_ns.unwrap());
    assert!(t1s.trace.finished_ns.unwrap() <= f2s.trace.started_ns.unwrap());
    assert!(f2s.trace.finished_ns.unwrap() <= t2s.trace.started_ns.unwrap());
    assert_eq!(f1s.trace.worker, Some(0));
    assert_eq!(t1s.trace.dispatcher_worker, Some(0));
    assert_eq!(t2s.trace.dispatcher_worker, Some(0));
    for st in [&t1s, &t2s] {
        assert_eq!(st.phase, TypedJobPhase::Succeeded);
        assert!(st.result_available);
        assert!(st.retained_charge_bytes >= st.logical_reservation.total_bytes);
    }
    let a = r.take_typed_result(typed, t1).unwrap();
    let b = r.take_typed_result(typed, t2).unwrap();
    verify(&a, 9_007_199_254_740_993, -2);
    verify(&b, i64::MAX - 1, -4);
    assert_eq!(a.report.worker_thread, b.report.worker_thread);
    assert!(matches!(
        r.take_typed_result(typed, t1),
        Err(Error::StaleOutput)
    ));
    assert_eq!(
        r.typed_job_status(typed, t1).unwrap().retained_charge_bytes,
        0
    );
    assert!(!r.typed_job_status(typed, t1).unwrap().result_available);
    assert_eq!(r.stats().inflight, 0);
    assert_eq!(r.stats().completed_jobs, 4);
    assert_eq!(r.typed_session_stats(typed).unwrap().successful_jobs, 2);
    for (e, st) in [(f1, f1s), (f2, f2s)] {
        let JobPhase::Succeeded(outputs) = st.phase else {
            panic!("float error")
        };
        for o in outputs {
            let v = r.read_output(float, o.id).unwrap();
            assert_eq!(
                v.data.iter().map(|v| v.value()).collect::<Vec<_>>(),
                [4., 9.]
            );
            r.release_output(float, o.id).unwrap();
        }
        r.forget_event(float, e).unwrap();
    }
    r.release_typed_job(typed, t1).unwrap();
    r.release_typed_job(typed, t2).unwrap();
    r.validate_accounting().unwrap();
    r.close_session(typed).unwrap();
    r.close_session(float).unwrap();
    r.shutdown();
    // Returned native reports survive session and runtime lifetime.
    verify(&a, 9_007_199_254_740_993, -2);
    verify(&b, i64::MAX - 1, -4);
}

#[test]
fn shared_slots_and_record_limits_release_only_on_take_or_discard() {
    let mut c = RuntimeConfig::bounded(65536, 1);
    c.max_output_handles = 3;
    c.max_events = 4;
    let r = Runtime::new(c).unwrap();
    let typed = open(&r, 2, 4096);
    let float = r.open_session().unwrap();
    r.pause_dispatch().unwrap();
    let a = r.submit_typed_job(typed, input(7, -2)).unwrap();
    assert_eq!(r.stats().reserved_output_handles, 3);
    assert!(matches!(
        r.submit_graph(float, r.cpu_device(), float_graph(), Default::default()),
        Err(Error::Busy {
            resource: "output handle",
            ..
        })
    ));
    assert!(matches!(
        r.submit_typed_job(typed, input(2, 3)),
        Err(Error::Busy {
            resource: "output handle",
            ..
        })
    ));
    assert_eq!(r.stats().event_records, 1);
    assert!(r.typed_stats().reserved_logical_bytes > 0);
    r.resume_dispatch().unwrap();
    assert_eq!(
        r.wait_typed_job(typed, a, WAIT).unwrap().phase,
        TypedJobPhase::Succeeded
    );
    assert_eq!(r.stats().inflight, 0);
    assert_eq!(r.stats().outputs, 3);
    assert_eq!(r.typed_stats().results_retained, 1);
    assert!(matches!(
        r.submit_typed_job(typed, input(5, 6)),
        Err(Error::Busy {
            resource: "output handle",
            ..
        })
    ));
    r.take_typed_result(typed, a).unwrap();
    assert_eq!(r.stats().outputs, 0);
    assert_eq!(r.typed_stats().reserved_logical_bytes, 0);
    let b = r.submit_typed_job(typed, input(5, 6)).unwrap();
    assert_eq!(
        r.wait_typed_job(typed, b, WAIT).unwrap().phase,
        TypedJobPhase::Succeeded
    );
    r.release_typed_job(typed, b).unwrap(); // discard untaken result
    assert_eq!(r.stats().outputs, 0);
    r.release_typed_job(typed, a).unwrap();
    r.validate_accounting().unwrap();

    let mut c = RuntimeConfig::bounded(65536, 1);
    c.max_inflight = 1;
    c.max_session_inflight = 1;
    c.max_events = 1;
    let r = Runtime::new(c).unwrap();
    let owner = open(&r, 1, 4096);
    let j = r.submit_typed_job(owner, input(1, 2)).unwrap();
    r.wait_typed_job(owner, j, WAIT).unwrap();
    r.take_typed_result(owner, j).unwrap();
    assert!(matches!(
        r.submit_typed_job(owner, input(1, 2)),
        Err(Error::Busy {
            resource: "event record",
            ..
        })
    ));
    r.release_typed_job(owner, j).unwrap();
    assert!(r.submit_typed_job(owner, input(3, 4)).is_ok());
}

#[test]
fn malformed_payload_rejected_before_queue_and_duplicate_publication_linearizes() {
    let r = Arc::new(Runtime::new(RuntimeConfig::bounded(65536, 1)).unwrap());
    let owner = open(&r, 2, 4096);
    let wrong_shape = BTreeMap::from([(
        "x".into(),
        tg::Literal {
            shape: vec![2],
            data: tg::Data::I64(vec![7; 10000]),
        },
    )]);
    assert!(matches!(
        r.submit_typed_job(owner, wrong_shape.clone()),
        Err(Error::GraphValidation(_))
    ));
    assert_eq!(r.typed_stats().reserved_logical_bytes, 0);
    r.pause_dispatch().unwrap();
    let j = r.reserve_typed_job(owner).unwrap();
    assert!(matches!(
        r.enqueue_typed_job(owner, j, wrong_shape),
        Err(Error::GraphValidation(_))
    ));
    assert_eq!(
        r.typed_job_status(owner, j).unwrap().phase,
        TypedJobPhase::Reserved
    );
    let b = Arc::new(Barrier::new(3));
    let mut threads = Vec::new();
    for x in [10, 20] {
        let r = r.clone();
        let b = b.clone();
        threads.push(thread::spawn(move || {
            b.wait();
            (x, r.enqueue_typed_job(owner, j, input(x, -2)))
        }));
    }
    b.wait();
    let outcomes: Vec<_> = threads.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(outcomes.iter().filter(|(_, x)| x.is_ok()).count(), 1);
    assert_eq!(
        outcomes
            .iter()
            .filter(|(_, x)| matches!(x, Err(Error::Busy { .. })))
            .count(),
        1
    );
    let winner = outcomes.into_iter().find(|(_, x)| x.is_ok()).unwrap().0;
    assert!(matches!(
        r.execute_typed_job(owner, j, input(0, 0)),
        Err(Error::Busy { .. })
    ));
    assert!(matches!(
        r.release_typed_job(owner, j),
        Err(Error::Busy { .. })
    ));
    assert!(matches!(
        r.take_typed_result(owner, j),
        Err(Error::EventNotTerminal)
    ));
    assert_eq!(r.typed_stats().queued, 1);
    r.resume_dispatch().unwrap();
    r.wait_typed_job(owner, j, WAIT).unwrap();
    let got = r.take_typed_result(owner, j).unwrap();
    verify(&got, winner, -2);
    assert_eq!(r.typed_session_stats(owner).unwrap().admitted_jobs, 1);
    r.release_typed_job(owner, j).unwrap();
    r.validate_accounting().unwrap();
}
#[test]
fn queued_cancel_wakes_waiter_and_failed_job_does_not_publish_partial_values() {
    let r = Arc::new(Runtime::new(RuntimeConfig::bounded(65536, 2)).unwrap());
    let a = open(&r, 2, 4096);
    let b = open(&r, 2, 4096);
    let foreign = Runtime::new(RuntimeConfig::bounded(65536, 1)).unwrap();
    r.pause_dispatch().unwrap();
    let j = r.submit_typed_job(a, input(1, 2)).unwrap();
    assert_eq!(
        r.wait_typed_job(b, j, Duration::ZERO),
        Err(Error::ForeignHandle)
    );
    assert_eq!(foreign.typed_job_status(a, j), Err(Error::ForeignHandle));
    let barrier = Arc::new(Barrier::new(2));
    let h = {
        let r = r.clone();
        let barrier = barrier.clone();
        thread::spawn(move || {
            barrier.wait();
            r.wait_typed_job(a, j, WAIT)
        })
    };
    barrier.wait();
    assert_eq!(
        r.request_typed_cancel(a, j).unwrap(),
        TypedCancelResult::CancelledQueued
    );
    let status = h.join().unwrap().unwrap();
    assert_eq!(status.phase, TypedJobPhase::Cancelled);
    assert!(status.cancel_requested);
    assert!(status.trace.started_ns.is_none());
    assert_eq!(status.retained_charge_bytes, 0);
    assert_eq!(
        r.request_typed_cancel(a, j).unwrap(),
        TypedCancelResult::AlreadyTerminal
    );
    assert_eq!(r.typed_session_stats(a).unwrap().admitted_jobs, 0);
    r.release_typed_job(a, j).unwrap();
    r.resume_dispatch().unwrap();

    let failed = r.submit_typed_job(b, input(i64::MAX, 0)).unwrap();
    let status = r.wait_typed_job(b, failed, WAIT).unwrap();
    assert_eq!(status.phase, TypedJobPhase::Failed);
    assert!(matches!(status.failure, Some(Error::GraphExecution(_))));
    assert_eq!(status.retained_charge_bytes, 0);
    assert_eq!(status.output_count, 0);
    assert!(!status.result_available);
    assert!(r.take_typed_result(b, failed).is_err());
    r.release_typed_job(b, failed).unwrap();
    let ok = r.submit_typed_job(b, input(4, 5)).unwrap();
    r.wait_typed_job(b, ok, WAIT).unwrap();
    verify(&r.take_typed_result(b, ok).unwrap(), 4, 5);
    assert_eq!(r.typed_stats().failed, 1);
    assert_eq!(r.typed_stats().cancelled, 1);
    assert_eq!(r.typed_stats().completed, 1);
    r.release_typed_job(b, ok).unwrap();
    r.validate_accounting().unwrap();
}
#[test]
fn session_close_wakes_waiters_and_drops_all_queued_and_untaken_resources() {
    let r = Arc::new(Runtime::new(RuntimeConfig::bounded(65536, 1)).unwrap());
    let a = open(&r, 2, 4096);
    let done = r.submit_typed_job(a, input(1, 2)).unwrap();
    r.wait_typed_job(a, done, WAIT).unwrap();
    r.pause_dispatch().unwrap();
    let j = r.submit_typed_job(a, input(3, 4)).unwrap();
    let h = {
        let r = r.clone();
        thread::spawn(move || r.wait_typed_job(a, j, WAIT))
    };
    r.close_session(a).unwrap();
    assert!(matches!(h.join().unwrap(), Err(Error::StaleSession)));
    assert_eq!(r.typed_stats().results_retained, 0);
    assert_eq!(r.typed_stats().queued, 0);
    assert_eq!(r.typed_stats().worker_threads, 0);
    assert_eq!(r.typed_stats().reserved_logical_bytes, 0);
    assert_eq!(r.stats().event_records, 0);
    assert_eq!(r.stats().outputs, 0);
    r.validate_accounting().unwrap();
    let b = open(&r, 2, 4096);
    assert_ne!(a, b);
    r.resume_dispatch().unwrap();
    let j = r.submit_typed_job(b, input(-1, -2)).unwrap();
    r.wait_typed_job(b, j, WAIT).unwrap();
    verify(&r.take_typed_result(b, j).unwrap(), -1, -2);
}

#[test]
fn prior_reserved_cancellation_dominates_validation_and_full_output_quota() {
    let mut c = RuntimeConfig::bounded(65536, 1);
    c.max_output_handles = 3;
    let r = Runtime::new(c).unwrap();
    let owner = open(&r, 2, 4096);
    // Hold all three output slots in a prior completed result.
    let held = r.submit_typed_job(owner, input(1, 2)).unwrap();
    r.wait_typed_job(owner, held, WAIT).unwrap();
    assert_eq!(r.stats().outputs, 3);

    let j = r.reserve_typed_job(owner).unwrap();
    assert_eq!(
        r.request_typed_cancel(owner, j).unwrap(),
        TypedCancelResult::MarkedReserved
    );
    // No output slot or valid input is needed to observe cancellation that
    // already happened before this reserved job was published.
    r.enqueue_typed_job(owner, j, Default::default()).unwrap();
    let status = r.wait_typed_job(owner, j, WAIT).unwrap();
    assert_eq!(status.phase, TypedJobPhase::Cancelled);
    assert!(status.trace.queued_ns.is_none() && status.trace.started_ns.is_none());
    assert_eq!(status.retained_charge_bytes, 0);
    r.release_typed_job(owner, j).unwrap();

    let sync = r.reserve_typed_job(owner).unwrap();
    r.cancel_typed_job(owner, sync).unwrap();
    assert!(matches!(
        r.execute_typed_job(owner, sync, Default::default()),
        Err(Error::GraphExecution(e)) if e.contains("cancelled")
    ));
    assert_eq!(r.typed_job_status(owner, sync), Err(Error::StaleEvent));
    assert_eq!(r.typed_stats().cancelled, 2);
    assert_eq!(r.typed_stats().failed, 0);
    assert_eq!(r.typed_session_stats(owner).unwrap().admitted_jobs, 1);
    r.release_typed_job(owner, held).unwrap();
    r.validate_accounting().unwrap();
}
