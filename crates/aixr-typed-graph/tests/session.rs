use aixr_typed_graph::*;
use std::{
    collections::HashSet,
    sync::{Arc, Barrier},
    thread,
    time::{Duration, Instant},
};
fn graph() -> Graph {
    serde_json::from_str(include_str!("../fixtures/session.json")).unwrap()
}
fn cfg(workers: usize, queue: usize, jobs: usize, bytes: usize) -> SessionConfig {
    SessionConfig {
        workers: WorkerConfig {
            workers,
            queue_capacity: queue,
        },
        max_inflight_jobs: jobs,
        max_inflight_logical_bytes: bytes,
    }
}
fn request(x: i64, y: i64) -> TensorSet {
    let mut s = TensorSet::new();
    s.insert(
        "x".into(),
        Literal {
            shape: vec![2],
            data: Data::I64(vec![x, y]),
        },
    );
    s
}
fn i64s(x: &Literal) -> &[i64] {
    match &x.data {
        Data::I64(v) => v,
        _ => panic!("not i64"),
    }
}
fn bools(x: &Literal) -> &[bool] {
    match &x.data {
        Data::Bool(v) => v,
        _ => panic!("not bool"),
    }
}
fn check(job: &JobReport, x: i64, y: i64) {
    let expected = [x + 1, y + 2];
    assert_eq!(i64s(&job.execution.outputs["y"]), expected);
    assert_eq!(
        bools(&job.execution.outputs["positive"]),
        expected.map(|x| x > 0)
    );
    assert_eq!(
        bools(&job.execution.outputs["nonzero"]),
        expected.map(|x| x != 0)
    );
    assert_eq!(job.execution.executed_nodes, 3);
    assert!(!job.execution.fallback_used);
}
#[test]
fn prepared_multiple_owned_exact_results() {
    let g = graph();
    let s = TypedSession::new(&g, &Limits::default(), cfg(2, 2, 4, 1024)).unwrap();
    let t = CancellationToken::new();
    let a = s.run(request(9_007_199_254_740_993, -2), &t).unwrap();
    let b = s.run(request(i64::MAX - 1, -3), &t).unwrap();
    check(&a, 9_007_199_254_740_993, -2);
    check(&b, i64::MAX - 1, -3);
    assert_eq!((a.job_id, b.job_id), (1, 2));
    let direct = execute(&g, &request(i64::MAX - 1, -3), &Limits::default()).unwrap();
    assert_eq!(i64s(&direct.outputs["y"]), i64s(&b.execution.outputs["y"]));
    assert_eq!(a.logical_reservation, s.reservation());
    assert_eq!(
        s.reservation(),
        LogicalReservation {
            native_graph_bytes: 60,
            external_input_bytes: 16,
            output_bytes: 20,
            total_bytes: 96
        }
    );
    let stats = s.stats();
    assert_eq!(stats.admitted_jobs, 2);
    assert_eq!(stats.successful_jobs, 2);
    assert_eq!(stats.inflight_jobs, 0);
    assert_eq!(stats.inflight_logical_bytes, 0);
    assert_eq!(stats.peak_inflight_logical_bytes, 96);
    assert_eq!(stats.worker_submitted, 2);
    s.shutdown().unwrap();
    // Result remains independently owned after shutting down its worker pool.
    check(&a, 9_007_199_254_740_993, -2);
    check(&b, i64::MAX - 1, -3);
}
#[test]
fn invalid_input_failure_precancel_no_result_and_recovery() {
    let s = TypedSession::new(&graph(), &Limits::default(), cfg(1, 1, 2, 192)).unwrap();
    let t = CancellationToken::new();
    assert!(matches!(
        s.run(TensorSet::new(), &t),
        Err(SessionError::InvalidInput(_))
    ));
    let mut bad = request(1, 2);
    bad.get_mut("x").unwrap().data =
        Data::F64(vec![FloatScalar::Number(1.), FloatScalar::Number(2.)]);
    assert!(matches!(s.run(bad, &t), Err(SessionError::InvalidInput(_))));
    let canceled = CancellationToken::new();
    canceled.cancel();
    assert!(matches!(
        s.run(request(1, 2), &canceled),
        Err(SessionError::Cancelled)
    ));
    assert!(matches!(
        s.run(request(i64::MAX, 0), &t),
        Err(SessionError::Execution(_))
    ));
    let r = s.run(request(3, -5), &t).unwrap();
    check(&r, 3, -5);
    assert_eq!(r.job_id, 2);
    let st = s.stats();
    assert_eq!(
        (
            st.rejected_input,
            st.cancelled_before_admission,
            st.failed_jobs,
            st.successful_jobs
        ),
        (2, 1, 1, 1)
    );
    assert_eq!(st.admitted_jobs, 2);
    assert_eq!(st.worker_submitted, 2);
    assert_eq!(st.inflight_jobs, 0);
}
#[test]
fn snapshot_and_config_limits() {
    let mut g = graph();
    for c in [
        cfg(1, 1, 0, 200),
        cfg(1, 1, 3, 200),
        cfg(1, 1, 1, 95),
        cfg(0, 1, 1, 200),
    ] {
        assert!(TypedSession::new(&g, &Limits::default(), c).is_err());
    }
    let s = TypedSession::new(&g, &Limits::default(), cfg(1, 1, 1, 96)).unwrap();
    // Mutation of original graph cannot alter immutable session snapshot.
    g.nodes.clear();
    assert!(validate(&g, &Limits::default()).is_err());
    check(
        &s.run(request(10, -2), &CancellationToken::new()).unwrap(),
        10,
        -2,
    );
    assert_eq!(s.graph().order().len(), 3);
}
#[test]
fn concurrent_owned_jobs_and_worker_bound() {
    let s =
        Arc::new(TypedSession::new(&graph(), &Limits::default(), cfg(2, 6, 8, 8 * 96)).unwrap());
    let start = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for i in 0..8 {
        let s = s.clone();
        let start = start.clone();
        handles.push(thread::spawn(move || {
            start.wait();
            let x = 9_007_199_254_740_993 + i;
            let y = -i;
            let r = s.run(request(x, y), &CancellationToken::new()).unwrap();
            check(&r, x, y);
            (r.job_id, r.worker_thread)
        }));
    }
    let ids: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(ids.iter().map(|x| x.0).collect::<HashSet<_>>().len(), 8);
    assert!(ids.iter().map(|x| &x.1).collect::<HashSet<_>>().len() <= 2);
    let stats = s.stats();
    assert_eq!(stats.successful_jobs, 8);
    assert_eq!(stats.inflight_jobs, 0);
    assert!(stats.peak_inflight_jobs <= 8);
    assert!(stats.peak_inflight_logical_bytes <= 8 * 96);
    assert!(stats.worker_peak_queued <= 6);
}
fn long_graph() -> Graph {
    let n = 256usize;
    // Multiple native matmuls keep an admitted job busy long enough to
    // exercise cancellation and concurrent capacity rejection.
    let mut nodes = Vec::new();
    for i in 0..5 {
        nodes.push(Node {
            id: format!("p{i}"),
            inputs: vec![
                if i == 0 {
                    "x".into()
                } else {
                    format!("p{}", i - 1)
                },
                "w".into(),
            ],
            op: Op::FloatMatmul,
        });
    }
    Graph {
        version: 1,
        inputs: vec![
            Input {
                id: "x".into(),
                shape: vec![n, n],
                dtype: DType::F32,
                constant: None,
            },
            Input {
                id: "w".into(),
                shape: vec![n, n],
                dtype: DType::F32,
                constant: Some(Data::F32(
                    (0..n * n)
                        .map(|i| FloatScalar::Number(if i / n == i % n { 1. } else { 0. }))
                        .collect(),
                )),
            },
        ],
        nodes,
        outputs: vec!["p4".into()],
    }
}
fn long_request() -> TensorSet {
    let mut s = TensorSet::new();
    s.insert(
        "x".into(),
        Literal {
            shape: vec![256, 256],
            data: Data::F32(vec![FloatScalar::Number(1.); 256 * 256]),
        },
    );
    s
}
#[test]
fn actual_admitted_cancellation_and_capacity_recovery() {
    let g = long_graph();
    let s = Arc::new(
        TypedSession::new(&g, &Limits::default(), cfg(1, 1, 1, 64 * 1024 * 1024)).unwrap(),
    );
    let t = CancellationToken::new();
    let worker_token = t.clone();
    let copy = s.clone();
    let h = thread::spawn(move || copy.run(long_request(), &worker_token));
    let now = Instant::now();
    while s.stats().inflight_jobs == 0 && now.elapsed() < Duration::from_secs(5) {
        thread::yield_now();
    }
    assert_eq!(s.stats().inflight_jobs, 1);
    // Valid owned input, but no admission capacity for another job.
    assert!(matches!(
        s.run(long_request(), &CancellationToken::new()),
        Err(SessionError::Capacity { .. })
    ));
    t.cancel();
    assert!(matches!(h.join().unwrap(), Err(SessionError::Cancelled)));
    let st = s.stats();
    assert_eq!(st.cancelled_jobs, 1);
    assert_eq!(st.rejected_capacity, 1);
    assert_eq!(st.inflight_jobs, 0);
    assert_eq!(st.inflight_logical_bytes, 0);
    let result = s.run(long_request(), &CancellationToken::new()).unwrap();
    let Data::F32(v) = &result.execution.outputs["p4"].data else {
        panic!()
    };
    assert!(v.iter().all(|x| x.value() == 1.));
    assert_eq!(result.job_id, 2);
}
#[test]
fn actual_session_cli_preserves_exact_values() {
    let exe = env!("CARGO_BIN_EXE_aixr-typed-graph");
    let graph = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/session.json");
    let requests = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/session-requests.json"
    );
    let r = std::process::Command::new(exe)
        .args(["session-run", graph, requests, "2", "2", "4", "1024"])
        .output()
        .unwrap();
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let text = String::from_utf8(r.stdout).unwrap();
    let lines: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(
        lines[0]["execution"]["outputs"]["y"]["data"]["values"][0].as_i64(),
        Some(9_007_199_254_740_994)
    );
    assert_eq!(
        lines[1]["execution"]["outputs"]["y"]["data"]["values"][0].as_i64(),
        Some(i64::MAX)
    );
    assert_eq!(
        lines[1]["execution"]["outputs"]["positive"]["data"]["values"][1],
        false
    );
    assert_eq!(lines[2]["session_stats"]["successful_jobs"], 2);
}

#[test]
fn cli_does_not_publish_failed_job() {
    let exe = env!("CARGO_BIN_EXE_aixr-typed-graph");
    let graph = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/session.json");
    let requests = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/fixtures/session-failure-requests.json"
    );
    let r = std::process::Command::new(exe)
        .args(["session-run", graph, requests, "1", "1", "2", "192"])
        .output()
        .unwrap();
    assert_eq!(r.status.code(), Some(2));
    let stdout = String::from_utf8(r.stdout).unwrap();
    let lines: Vec<_> = stdout.lines().collect();
    assert_eq!(lines.len(), 1);
    let job: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(job["job_id"], 1);
    assert_eq!(job["execution"]["outputs"]["y"]["data"]["values"][0], 2);
    assert!(String::from_utf8_lossy(&r.stderr).contains("node y"));
}
