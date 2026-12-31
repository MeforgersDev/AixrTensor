use aixr_runtime::{typed_graph as tg, Error, Runtime, RuntimeConfig};

fn graph() -> tg::Graph {
    serde_json::from_str(r#"{"version":1,"inputs":[{"id":"a","shape":[2,2],"dtype":"i64","constant":{"dtype":"i64","values":[9007199254740993,2,3,4]}},{"id":"b","shape":[2,2],"dtype":"i64","constant":{"dtype":"i64","values":[1,0,0,1]}}],"nodes":[{"id":"y","inputs":["a","b"],"op":{"kind":"integer_matmul","overflow":"checked"}}],"outputs":["y"]}"#).unwrap()
}
fn session() -> tg::SessionConfig {
    tg::SessionConfig {
        workers: tg::WorkerConfig {
            workers: 1,
            queue_capacity: 1,
        },
        max_inflight_jobs: 1,
        max_inflight_logical_bytes: 1024,
    }
}
#[test]
fn typed_runtime_enforces_global_and_local_work_cap_before_admission() {
    let g = graph();
    let expected = 8 + (1 + 4 + 4 + 4 + 2 * 4 * 2) + 4;
    let mut cfg = RuntimeConfig::bounded(65536, 1);
    cfg.graph_limits.max_scalar_work = expected - 1;
    let r = Runtime::new(cfg).unwrap();
    let e = r
        .open_typed_session(r.cpu_device(), &g, &tg::Limits::default(), session())
        .unwrap_err();
    assert!(matches!(e,Error::GraphValidation(s) if s.contains("runtime scalar work limit")));
    assert_eq!(r.typed_stats().sessions, 0);
    assert_eq!(r.typed_stats().worker_threads, 0);
    assert_eq!(r.typed_stats().reserved_logical_bytes, 0);
    r.validate_accounting().unwrap();

    let mut cfg = RuntimeConfig::bounded(65536, 1);
    cfg.graph_limits.max_scalar_work = expected;
    let r = Runtime::new(cfg).unwrap();
    let low = tg::Limits {
        max_scalar_work: expected - 1,
        ..Default::default()
    };
    assert!(r
        .open_typed_session(r.cpu_device(), &g, &low, session())
        .is_err());
    assert_eq!(r.typed_stats().sessions, 0);
    let owner = r
        .open_typed_session(r.cpu_device(), &g, &tg::Limits::default(), session())
        .unwrap();
    let job = r.reserve_typed_job(owner).unwrap();
    let result = r
        .execute_typed_job(owner, job, tg::TensorSet::new())
        .unwrap();
    assert_eq!(result.report.execution.validated_scalar_work, expected);
    assert!(
        matches!(&result.report.execution.outputs["y"].data,tg::Data::I64(v) if v==&[9007199254740993,2,3,4])
    );
    r.close_session(owner).unwrap();
    r.validate_accounting().unwrap();
}
