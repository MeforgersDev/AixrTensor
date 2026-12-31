use aixr_runtime::{typed_graph as tg, Error, Runtime, RuntimeConfig, TypedJobPhase};
use std::{
    collections::BTreeMap,
    sync::{Arc, Barrier},
};
fn graph() -> tg::Graph {
    serde_json::from_str(r#"{"version":1,"inputs":[{"id":"x","shape":[2],"dtype":"i64"},{"id":"d","shape":[2],"dtype":"i64","constant":{"dtype":"i64","values":[1,2]}},{"id":"zero","shape":[],"dtype":"i64","constant":{"dtype":"i64","values":[0]}}],"nodes":[{"id":"y","inputs":["x","d"],"op":{"kind":"integer_binary","op":"add","overflow":"checked"}},{"id":"pos","inputs":["y","zero"],"op":{"kind":"compare","op":"gt"}},{"id":"nz","inputs":["y"],"op":{"kind":"cast","to":"bool","mode":"truthy"}}],"outputs":["y","pos","nz"]}"#).unwrap()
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
fn config() -> tg::SessionConfig {
    tg::SessionConfig {
        workers: tg::WorkerConfig {
            workers: 1,
            queue_capacity: 2,
        },
        max_inflight_jobs: 2,
        max_inflight_logical_bytes: 4096,
    }
}
fn open(r: &Runtime) -> aixr_runtime::SessionId {
    r.open_typed_session(r.cpu_device(), &graph(), &tg::Limits::default(), config())
        .unwrap()
}
#[test]
fn exact_i64_bool_concurrent_native_worker_reuse() {
    let r = Arc::new(Runtime::new(RuntimeConfig::bounded(65536, 2)).unwrap());
    let owner = open(&r);
    let j1 = r.reserve_typed_job(owner).unwrap();
    let j2 = r.reserve_typed_job(owner).unwrap();
    assert_eq!(
        r.typed_job_status(owner, j1).unwrap().phase,
        TypedJobPhase::Reserved
    );
    assert!(r.reserve_typed_job(owner).is_err());
    let barrier = Arc::new(Barrier::new(3));
    let mut handles = Vec::new();
    for (j, n) in [(j1, 9_007_199_254_740_993i64), (j2, i64::MAX - 1)] {
        let r = r.clone();
        let b = barrier.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            r.execute_typed_job(owner, j, input(n, -2)).unwrap()
        }));
    }
    barrier.wait();
    let reports: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    for (report, n) in reports.iter().zip([9_007_199_254_740_994i64, i64::MAX]) {
        assert_eq!(report.device, r.cpu_device());
        assert!(!report.report.execution.fallback_used);
        let outputs = &report.report.execution.outputs;
        assert!(matches!(&outputs["y"].data,tg::Data::I64(v) if v==&vec![n,0]));
        assert!(matches!(&outputs["pos"].data,tg::Data::Bool(v) if v==&vec![true,false]));
        assert!(matches!(&outputs["nz"].data,tg::Data::Bool(v) if v==&vec![true,false]));
    }
    // Both executions use the same persistent worker in this session.
    assert_eq!(
        reports[0].report.worker_thread,
        reports[1].report.worker_thread
    );
    assert_eq!(r.typed_session_stats(owner).unwrap().successful_jobs, 2);
    assert_eq!(r.typed_stats().completed, 2);
    assert!(matches!(
        r.typed_job_status(owner, j1),
        Err(Error::StaleEvent)
    ));
    let j3 = r.reserve_typed_job(owner).unwrap();
    assert!(j3.sequence() > j2.sequence());
    r.release_typed_job(owner, j3).unwrap();
    r.validate_accounting().unwrap();
    r.close_session(owner).unwrap();
    assert_eq!(r.typed_stats().worker_threads, 0);
}
#[test]
fn foreign_owner_cancel_close_and_shutdown() {
    let r = Runtime::new(RuntimeConfig::bounded(65536, 2)).unwrap();
    let other = Runtime::new(RuntimeConfig::bounded(65536, 1)).unwrap();
    assert!(matches!(
        r.open_typed_session(other.cpu_device(), &graph(), &Default::default(), config()),
        Err(Error::ForeignHandle)
    ));
    let a = open(&r);
    let b = open(&r);
    let j = r.reserve_typed_job(a).unwrap();
    assert!(matches!(
        r.cancel_typed_job(b, j),
        Err(Error::ForeignHandle)
    ));
    assert!(matches!(
        other.cancel_typed_job(a, j),
        Err(Error::ForeignHandle)
    ));
    r.cancel_typed_job(a, j).unwrap();
    assert!(r.typed_job_status(a, j).unwrap().cancel_requested);
    assert!(matches!(
        r.execute_typed_job(a, j, input(1, 2)),
        Err(Error::GraphExecution(_))
    ));
    assert_eq!(r.typed_stats().cancelled, 1);
    let p = r.reserve_typed_job(b).unwrap();
    r.close_session(b).unwrap();
    assert!(matches!(r.typed_job_status(b, p), Err(Error::StaleSession)));
    assert_eq!(r.typed_stats().reserved, 0);
    r.reserve_typed_job(a).unwrap();
    r.shutdown();
    assert_eq!(r.typed_stats().worker_threads, 0);
    assert_eq!(r.typed_stats().reserved, 0);
    assert!(matches!(r.reserve_typed_job(a), Err(Error::Shutdown)));
    r.validate_accounting().unwrap();
}
#[test]
fn shared_admission_and_failed_execution_releases() {
    let mut c = RuntimeConfig::bounded(65536, 1);
    c.max_inflight = 2;
    c.max_session_inflight = 2;
    c.max_events = 2;
    c.max_sessions = 2;
    let r = Runtime::new(c).unwrap();
    let typed = open(&r);
    let ordinary = r.open_session().unwrap();
    let j1 = r.reserve_typed_job(typed).unwrap();
    let j2 = r.reserve_typed_job(typed).unwrap();
    let graph:aixr_runtime::Graph=serde_json::from_str(r#"{"version":1,"inputs":[{"id":"x","shape":[1],"dtype":"f32","data":[1]}],"nodes":[],"outputs":["x"]}"#).unwrap();
    assert!(matches!(
        r.submit_graph(ordinary, r.cpu_device(), graph.clone(), Default::default()),
        Err(Error::Busy {
            resource: "global inflight",
            ..
        })
    ));
    assert!(matches!(
        r.submit_graph(typed, r.cpu_device(), graph, Default::default()),
        Err(Error::GraphUnsupported(_))
    ));
    assert!(r.execute_typed_job(typed, j1, input(i64::MAX, 1)).is_err());
    r.release_typed_job(typed, j2).unwrap();
    assert_eq!(r.typed_stats().failed, 1);
    assert_eq!(r.typed_stats().reserved_logical_bytes, 0);
    let j = r.reserve_typed_job(typed).unwrap();
    r.pause_dispatch().unwrap();
    assert!(r.execute_typed_job(typed, j, input(1, 2)).is_err());
    r.resume_dispatch().unwrap();
    assert!(r.execute_typed_job(typed, j, input(1, 2)).is_ok());
    r.validate_accounting().unwrap();
}

#[test]
fn running_job_close_cancels_and_drains() {
    let r = Arc::new(Runtime::new(RuntimeConfig::bounded(64 * 1024 * 1024, 1)).unwrap());
    let g:tg::Graph=serde_json::from_str(r#"{"version":1,"inputs":[{"id":"x","shape":[1000000],"dtype":"i64"},{"id":"d","shape":[],"dtype":"i64","constant":{"dtype":"i64","values":[1]}}],"nodes":[{"id":"y","inputs":["x","d"],"op":{"kind":"integer_binary","op":"add","overflow":"checked"}}],"outputs":["y"]}"#).unwrap();
    let owner = r
        .open_typed_session(
            r.cpu_device(),
            &g,
            &Default::default(),
            tg::SessionConfig {
                workers: tg::WorkerConfig {
                    workers: 1,
                    queue_capacity: 1,
                },
                max_inflight_jobs: 1,
                max_inflight_logical_bytes: 64 * 1024 * 1024,
            },
        )
        .unwrap();
    let job = r.reserve_typed_job(owner).unwrap();
    let worker = r.clone();
    let input = BTreeMap::from([(
        "x".to_string(),
        tg::Literal {
            shape: vec![1000000],
            data: tg::Data::I64(vec![7; 1000000]),
        },
    )]);
    let h = std::thread::spawn(move || worker.execute_typed_job(owner, job, input));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let state = r.typed_job_status(owner, job).unwrap();
        if state.phase == TypedJobPhase::Running {
            break;
        }
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    r.close_session(owner).unwrap();
    assert!(matches!(h.join().unwrap(), Err(Error::GraphExecution(_))));
    assert_eq!(r.typed_stats().running, 0);
    assert_eq!(r.typed_stats().closed_draining_sessions, 0);
    assert_eq!(r.typed_stats().worker_threads, 0);
    assert_eq!(r.typed_stats().cancelled, 1);
    r.validate_accounting().unwrap();
}

#[test]
fn typed_worker_and_graph_limits_are_fail_closed() {
    let mut c = RuntimeConfig::bounded(65536, 1);
    c.graph_limits.max_dim = 1;
    let r = Runtime::new(c).unwrap();
    assert!(matches!(
        r.open_typed_session(r.cpu_device(), &graph(), &Default::default(), config()),
        Err(Error::GraphValidation(_))
    ));
    let r = Runtime::new(RuntimeConfig::bounded(65536, 1)).unwrap();
    let a = open(&r);
    assert!(matches!(
        r.open_typed_session(r.cpu_device(), &graph(), &Default::default(), config()),
        Err(Error::Busy {
            resource: "typed worker",
            ..
        })
    ));
    r.close_session(a).unwrap();
    let b = open(&r);
    assert_ne!(a, b);
    r.close_session(b).unwrap();
}
