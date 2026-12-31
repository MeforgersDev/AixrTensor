use aixr_graph::{
    oracle::{compare_outputs, reference_outputs},
    schema::{Graph, Scalar, TensorSet},
    Limits,
};
use aixr_runtime::{CancelResult, Error, JobPhase, PreparedCpuConfig, Runtime, RuntimeConfig};
use std::time::{Duration, Instant};
fn config() -> RuntimeConfig {
    let mut c = RuntimeConfig::bounded(32 << 20, 2);
    c.prepared_cpu = Some(PreparedCpuConfig {
        contexts: 1,
        arena_budget_per_context: 16 << 20,
        scratch_budget_per_context: 1 << 20,
        tile_elements: 2,
        workers_per_context: 2,
        worker_queue_capacity: 4,
    });
    c
}
fn graph() -> Graph {
    serde_json::from_str(r#"{"version":1,"inputs":[{"id":"A","shape":[2,3],"dtype":"f32","data":[1,2,3,-1,0,2]},{"id":"B","shape":[3,2],"dtype":"f32","data":[2,-1,0,3,-2,1]},{"id":"bias","shape":[2],"dtype":"f32","data":[5,-4]}],"nodes":[{"id":"P","op":"matmul","inputs":["A","B"]},{"id":"S","op":"add","inputs":["P","bias"]},{"id":"R","op":"relu","inputs":["S"]},{"id":"V","op":"reshape","inputs":["R"],"attrs":{"shape":[4]}}],"outputs":["V"]}"#).unwrap()
}
fn submit(
    r: &Runtime,
    s: aixr_runtime::SessionId,
    g: &Graph,
    x: &TensorSet,
) -> aixr_runtime::EventStatus {
    let id = r
        .submit_graph(s, r.cpu_device(), g.clone(), x.clone())
        .unwrap();
    r.wait(s, id, Duration::from_secs(30)).unwrap()
}
fn check(
    r: &Runtime,
    s: aixr_runtime::SessionId,
    g: &Graph,
    x: &TensorSet,
    done: &aixr_runtime::EventStatus,
) {
    let JobPhase::Succeeded(ref o) = done.phase else {
        panic!("{:?}", done.phase)
    };
    let values: TensorSet = o
        .iter()
        .map(|v| (v.name.clone(), r.read_output(s, v.id).unwrap()))
        .collect();
    assert!(
        compare_outputs(
            &values,
            &reference_outputs(g, x, &Limits::default()).unwrap(),
            None
        )
        .unwrap()
        .passed
    );
    for out in o {
        r.release_output(s, out.id).unwrap();
    }
    assert!(done.trace.vulkan.is_none());
    assert!(done.trace.cpu_arena.is_some());
    assert_eq!(
        done.trace.requested_backend,
        "aixr-execution-plan native CPU arena"
    );
}
#[test]
fn prepared_context_reuses_graph_structure_not_values_or_other_session_results() {
    let r = Runtime::new(config()).unwrap();
    let s = r.open_session().unwrap();
    let empty = TensorSet::new();
    let g = graph();
    let first = submit(&r, s, &g, &empty);
    check(&r, s, &g, &empty, &first);
    let a = first.trace.cpu_arena.unwrap();
    assert!(!a.prepared_hit);
    assert_eq!(a.run_index, 1);
    assert!(a.arena_physical_capacity_bytes > 0);
    assert!(a.arena_lifetime_new_allocations > 0);
    assert!(a.tiles_executed > 0);
    assert_eq!(a.configured_workers, 2);
    let mut changed = g.clone();
    changed.inputs[0].data.as_mut().unwrap()[0] = Scalar::Number(7.);
    let second = submit(&r, s, &changed, &empty);
    check(&r, s, &changed, &empty, &second);
    let b = second.trace.cpu_arena.unwrap();
    assert!(b.prepared_hit);
    assert_eq!(b.run_index, 2);
    assert_eq!(
        b.arena_lifetime_new_allocations,
        a.arena_lifetime_new_allocations
    );
    assert_eq!(b.arena_new_allocations_this_run, 0);
    let mut other = changed.clone();
    other.nodes[2].op = aixr_graph::schema::Operation::Abs;
    let third = submit(&r, s, &other, &empty);
    check(&r, s, &other, &empty, &third);
    assert!(!third.trace.cpu_arena.unwrap().prepared_hit);
    let s2 = r.open_session().unwrap();
    let fourth = submit(&r, s2, &other, &empty);
    check(&r, s2, &other, &empty, &fourth);
    assert!(!fourth.trace.cpu_arena.unwrap().prepared_hit);
    r.close_session(s).unwrap();
    r.close_session(s2).unwrap();
    r.purge_idle_host_cache();
    r.validate_accounting().unwrap();
    assert_eq!(r.stats().host_pool.charged_bytes(), 0);
}
#[test]
fn invalid_and_unsupported_no_cpu_fallback() {
    let r = Runtime::new(config()).unwrap();
    let s = r.open_session().unwrap();
    let mut g = graph();
    g.nodes[2].op = aixr_graph::schema::Operation::Exp;
    let done = submit(&r, s, &g, &TensorSet::new());
    assert!(matches!(
        done.phase,
        JobPhase::Failed(Error::GraphUnsupported(_)) | JobPhase::Failed(Error::GraphExecution(_))
    ));
    assert!(done.trace.cpu_arena.is_none());
    assert_eq!(r.stats().outputs, 0);
    assert_eq!(r.stats().inflight, 0);
    let g = graph();
    let good = submit(&r, s, &g, &TensorSet::new());
    check(&r, s, &g, &TensorSet::new(), &good);
    let mut c = config();
    c.prepared_cpu.as_mut().unwrap().arena_budget_per_context = 1;
    let r = Runtime::new(c).unwrap();
    let s = r.open_session().unwrap();
    let bad = submit(&r, s, &g, &TensorSet::new());
    assert!(matches!(bad.phase, JobPhase::Failed(_)));
    r.validate_accounting().unwrap();
}
#[test]
fn cooperative_native_cpu_cancel_and_recovery() {
    let r = Runtime::new(config()).unwrap();
    let s = r.open_session().unwrap();
    let mut g = graph();
    // 64 rank-two matmul nodes produce many native worker tiles. Input stages
    // are owned by runtime; cancellation drains already admitted tiles.
    g.inputs.truncate(1);
    g.inputs[0].shape = vec![64, 64];
    g.inputs[0].data = Some(vec![Scalar::Number(0.015625); 64 * 64]);
    g.nodes.clear();
    let mut p = "A".to_owned();
    for i in 0..64 {
        let id = format!("m{i}");
        g.nodes.push(aixr_graph::schema::Node {
            id: id.clone(),
            op: aixr_graph::schema::Operation::Matmul,
            inputs: vec![p, "A".into()],
            attrs: Default::default(),
        });
        p = id;
    }
    g.outputs = vec![p];
    let e = r
        .submit_graph(s, r.cpu_device(), g, TensorSet::new())
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let x = r.poll(s, e).unwrap();
        if matches!(x.phase, JobPhase::Running) {
            break;
        }
        assert!(!x.phase.is_terminal());
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(5));
    assert_eq!(r.cancel(s, e).unwrap(), CancelResult::RequestedRunning);
    let done = r.wait(s, e, Duration::from_secs(30)).unwrap();
    assert!(matches!(done.phase, JobPhase::Cancelled));
    assert_eq!(r.stats().outputs, 0);
    assert_eq!(r.stats().inflight, 0);
    let g = graph();
    let next = submit(&r, s, &g, &TensorSet::new());
    check(&r, s, &g, &TensorSet::new(), &next);
    r.validate_accounting().unwrap();
}
