use aixr_runtime_capi::*;
use std::{
    ptr,
    sync::{Arc, Barrier},
    thread,
};
const G:&[u8]=br#"{"version":1,"inputs":[{"id":"A","shape":[2,2],"dtype":"f32"},{"id":"B","shape":[2,2],"dtype":"f32"}],"nodes":[{"id":"M","op":"matmul","inputs":["A","B"]},{"id":"S","op":"add","inputs":["A","B"]}],"outputs":["S","M"]}"#;
const X:&[u8]=br#"{"A":{"shape":[2,2],"dtype":"f32","data":[1,2,3,4]},"B":{"shape":[2,2],"dtype":"f32","data":[5,6,7,8]}}"#;
fn runtime(config: Option<&Config>) -> RuntimeId {
    let mut id = RuntimeId::default();
    assert_eq!(
        unsafe {
            aixr_async_runtime_create(config.map_or(ptr::null(), |c| c as *const Config), &mut id)
        },
        OK
    );
    id
}
fn session(r: RuntimeId) -> SessionId {
    let mut s = SessionId::default();
    assert_eq!(unsafe { aixr_async_session_open(r, &mut s) }, OK);
    s
}
fn submit(r: RuntimeId, s: SessionId, g: &[u8], format: u32, x: &[u8]) -> JobId {
    let mut j = JobId::default();
    assert_eq!(
        unsafe {
            aixr_async_submit(
                r,
                s,
                CPU,
                g.as_ptr(),
                g.len(),
                format,
                x.as_ptr(),
                x.len(),
                &mut j,
            )
        },
        OK
    );
    j
}
fn poll(r: RuntimeId, s: SessionId, j: JobId) -> JobInfo {
    let mut out = JobInfo::default();
    assert_eq!(unsafe { aixr_async_job_poll(r, s, j, &mut out) }, OK);
    out
}
fn wait(r: RuntimeId, s: SessionId, j: JobId) -> JobInfo {
    let mut out = JobInfo::default();
    assert_eq!(unsafe { aixr_async_job_wait(r, s, j, 10000, &mut out) }, OK);
    out
}
fn take(r: RuntimeId, s: SessionId, j: JobId) -> ResultId {
    let mut o = ResultId::default();
    assert_eq!(unsafe { aixr_async_job_take_result(r, s, j, &mut o) }, OK);
    o
}
fn read32(r: ResultId, i: usize) -> Vec<f32> {
    let mut n = 0;
    assert_eq!(
        unsafe { aixr_async_result_read_f32(r, i, ptr::null_mut(), 0, &mut n) },
        OK
    );
    let mut data = vec![0.; n];
    assert_eq!(
        unsafe { aixr_async_result_read_f32(r, i, data.as_mut_ptr(), n, &mut n) },
        OK
    );
    data
}
fn info(r: RuntimeId) -> RuntimeInfo {
    let mut i = RuntimeInfo::default();
    assert_eq!(unsafe { aixr_async_runtime_info(r, &mut i) }, OK);
    i
}
#[test]
fn native_async_actual_output_order_trace_and_lifetime() {
    let r = runtime(None);
    let s = session(r);
    let mut graph = G.to_vec();
    let mut x = X.to_vec();
    let j = submit(r, s, &graph, FORMAT_JSON, &x);
    graph.fill(0);
    x.fill(0); // owned native submission; no borrowed caller storage survives
    let phase = wait(r, s, j);
    assert_eq!(phase.phase, SUCCEEDED);
    assert_eq!(phase.backend, CPU);
    assert_eq!(phase.has_graph_wall, 1);
    assert_eq!(phase.node_count, 2);
    assert_eq!(phase.output_count, 2);
    assert!(phase.output_capacity_bytes >= 32);
    let o = take(r, s, j);
    let mut name = [0i8; 8];
    let mut n = 0;
    assert_eq!(
        unsafe { aixr_async_result_output_name(o, 0, name.as_mut_ptr().cast(), 8, &mut n) },
        OK
    );
    assert_eq!(name[0], b'S' as i8);
    assert_eq!(read32(o, 0), [6., 8., 10., 12.]);
    assert_eq!(read32(o, 1), [19., 22., 43., 50.]);
    let mut op = [0i8; 80];
    assert_eq!(
        unsafe { aixr_async_result_node_string(o, 0, 5, op.as_mut_ptr().cast(), 80, &mut n) },
        OK
    );
    assert!(
        String::from_utf8(op[..n - 1].iter().map(|&x| x as u8).collect())
            .unwrap()
            .contains("host_wall_cpu_operator")
    );
    let mut other = ResultId { token: 17 };
    assert_eq!(
        unsafe { aixr_async_job_take_result(r, s, j, &mut other) },
        ALREADY_TAKEN
    );
    assert_eq!(other.token, 17);
    assert_eq!(aixr_async_job_release(r, s, j), OK);
    assert_eq!(aixr_async_session_close(r, s), OK);
    assert_eq!(aixr_async_runtime_destroy(r), OK);
    assert_eq!(read32(o, 0), [6., 8., 10., 12.]);
    assert_eq!(read32(o, 1), [19., 22., 43., 50.]);
    assert_eq!(aixr_async_result_release(o), OK);
    assert_eq!(aixr_async_result_release(o), HANDLE);
}
#[test]
fn queued_cancel_timeout_and_foreign_handles() {
    let r = runtime(None);
    let a = session(r);
    let b = session(r);
    assert_eq!(aixr_async_runtime_pause(r), OK);
    let j = submit(r, a, G, FORMAT_JSON, X);
    assert_eq!(poll(r, a, j).phase, QUEUED);
    let mut status = JobInfo::default();
    assert_eq!(
        unsafe { aixr_async_job_poll(r, b, j, &mut status) },
        FOREIGN
    );
    assert_eq!(
        unsafe { aixr_async_job_wait(r, a, j, 5, &mut status) },
        TIMEOUT
    );
    assert_eq!(aixr_async_job_release(r, a, j), NOT_TERMINAL);
    let mut out = ResultId::default();
    assert_eq!(
        unsafe { aixr_async_job_take_result(r, a, j, &mut out) },
        NOT_TERMINAL
    );
    // A separate actual waiter must not hold the bridge gate against cancellation.
    let gate = Arc::new(Barrier::new(2));
    let g = gate.clone();
    let waiter = thread::spawn(move || {
        g.wait();
        wait(r, a, j)
    });
    gate.wait();
    let mut c = 0;
    assert_eq!(unsafe { aixr_async_job_cancel(r, a, j, &mut c) }, OK);
    assert_eq!(c, CANCELLED_QUEUED);
    let state = waiter.join().unwrap();
    assert_eq!(state.phase, CANCELLED);
    assert_eq!(state.cancel_requested, 1);
    assert_eq!(state.has_started, 0);
    assert_eq!(
        unsafe { aixr_async_job_take_result(r, a, j, &mut out) },
        NO_RESULT
    );
    assert_eq!(aixr_async_job_release(r, a, j), OK);
    assert_eq!(unsafe { aixr_async_job_poll(r, a, j, &mut status) }, HANDLE);
    assert_eq!(aixr_async_runtime_resume(r), OK);
    assert_eq!(aixr_async_session_close(r, a), OK);
    assert_eq!(aixr_async_session_close(r, b), OK);
    assert_eq!(aixr_async_runtime_validate_accounting(r), OK);
    assert_eq!(aixr_async_runtime_destroy(r), OK);
}
#[test]
fn real_safetensors_submission_native_worker() {
    let r = runtime(None);
    let s = session(r);
    let limits = aixr_graph::Limits::default();
    let map = aixr_graph::io::parse_json_inputs(X, &limits).unwrap();
    let encoded = aixr_graph::io::encode_safetensors(&map, &limits).unwrap();
    let j = submit(r, s, G, FORMAT_SAFETENSORS, &encoded);
    drop(encoded);
    assert_eq!(wait(r, s, j).phase, SUCCEEDED);
    let result = take(r, s, j);
    assert_eq!(read32(result, 1), [19., 22., 43., 50.]);
    // Closing an owning session invalidates native event/result handles but not the taken copy-owner.
    assert_eq!(aixr_async_session_close(r, s), OK);
    assert_eq!(aixr_async_runtime_destroy(r), OK);
    assert_eq!(read32(result, 0), [6., 8., 10., 12.]);
    assert_eq!(aixr_async_result_release(result), OK);
}
#[test]
fn bounded_queue_and_submission_rollback() {
    let cfg = Config {
        workers: 1,
        max_inflight: 2,
        max_session_inflight: 1,
        ..Config::default()
    };
    let r = runtime(Some(&cfg));
    let a = session(r);
    let b = session(r);
    assert_eq!(aixr_async_runtime_pause(r), OK);
    let j = submit(r, a, G, FORMAT_JSON, X);
    let mut out = JobId { token: 123 };
    assert_eq!(
        unsafe {
            aixr_async_submit(
                r,
                a,
                CPU,
                G.as_ptr(),
                G.len(),
                FORMAT_JSON,
                X.as_ptr(),
                X.len(),
                &mut out,
            )
        },
        BUSY
    );
    assert_eq!(out.token, 123);
    let k = submit(r, b, G, FORMAT_JSON, X);
    assert_eq!(info(r).inflight, 2);
    assert_eq!(
        unsafe {
            aixr_async_submit(
                r,
                b,
                CPU,
                G.as_ptr(),
                G.len(),
                FORMAT_JSON,
                X.as_ptr(),
                X.len(),
                &mut out,
            )
        },
        BUSY
    );
    assert_eq!(aixr_async_runtime_resume(r), OK);
    assert_eq!(wait(r, a, j).phase, SUCCEEDED);
    assert_eq!(wait(r, b, k).phase, SUCCEEDED);
    assert_eq!(aixr_async_job_release(r, a, j), OK);
    assert_eq!(aixr_async_job_release(r, b, k), OK);
    assert_eq!(info(r).outputs, 0);
    assert_eq!(info(r).inflight, 0);
    let mut purged = 0;
    assert_eq!(unsafe { aixr_async_runtime_purge(r, &mut purged) }, OK);
    assert_eq!(info(r).host_charged_bytes, 0);
    assert_eq!(aixr_async_runtime_validate_accounting(r), OK);
    assert_eq!(aixr_async_runtime_destroy(r), OK);
}
#[test]
fn low_host_memory_fails_native_admission_without_job_token() {
    let cfg = Config {
        host_pool_budget_bytes: 220,
        max_graph_logical_bytes: 220,
        workers: 1,
        ..Config::default()
    };
    let r = runtime(Some(&cfg));
    let s = session(r);
    let graph=br#"{"version":1,"inputs":[{"id":"x","shape":[16],"dtype":"f32","data":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]}],"nodes":[{"id":"y","op":"neg","inputs":["x"]}],"outputs":["y"]}"#;
    let mut j = JobId { token: 55 };
    assert_eq!(
        unsafe {
            aixr_async_submit(
                r,
                s,
                CPU,
                graph.as_ptr(),
                graph.len(),
                FORMAT_NONE,
                ptr::null(),
                0,
                &mut j,
            )
        },
        MEMORY
    );
    assert_eq!(j.token, 55);
    assert_eq!(info(r).inflight, 0);
    assert_eq!(info(r).event_records, 0);
    assert_eq!(info(r).reserved_output_handles, 0);
    assert_eq!(info(r).host_live_capacity_bytes, 0);
    assert_eq!(info(r).host_reserved_charge_bytes, 0);
    let mut purged = 0;
    assert_eq!(unsafe { aixr_async_runtime_purge(r, &mut purged) }, OK);
    assert_eq!(info(r).host_charged_bytes, 0);
    assert_eq!(aixr_async_runtime_destroy(r), OK);
}
#[test]
fn malformed_lengths_backend_shape_and_config_fail_closed() {
    let r = runtime(None);
    let s = session(r);
    let mut j = JobId { token: 44 };
    assert_eq!(
        unsafe {
            aixr_async_submit(
                r,
                s,
                CPU,
                ptr::null(),
                1,
                FORMAT_NONE,
                ptr::null(),
                0,
                &mut j,
            )
        },
        NULL
    );
    assert_eq!(
        unsafe {
            aixr_async_submit(
                r,
                s,
                CPU,
                ptr::without_provenance(1),
                usize::MAX,
                FORMAT_NONE,
                ptr::null(),
                0,
                &mut j,
            )
        },
        LIMIT
    );
    assert_eq!(
        unsafe {
            aixr_async_submit(
                r,
                s,
                CPU,
                b"{".as_ptr(),
                1,
                FORMAT_NONE,
                ptr::null(),
                0,
                &mut j,
            )
        },
        PARSE
    );
    assert_eq!(
        unsafe {
            aixr_async_submit(
                r,
                s,
                9,
                G.as_ptr(),
                G.len(),
                FORMAT_JSON,
                X.as_ptr(),
                X.len(),
                &mut j,
            )
        },
        UNSUPPORTED
    );
    assert_eq!(
        unsafe {
            aixr_async_submit(
                r,
                s,
                CPU,
                G.as_ptr(),
                G.len(),
                FORMAT_NONE,
                ptr::null(),
                0,
                &mut j,
            )
        },
        VALIDATION
    );
    assert_eq!(j.token, 44);
    assert_eq!(info(r).event_records, 0);
    let mut config = Config::default();
    config.struct_size -= 1;
    let mut bad = RuntimeId { token: 33 };
    assert_eq!(
        unsafe { aixr_async_runtime_create(&config, &mut bad) },
        ABI_MISMATCH
    );
    assert_eq!(bad.token, 33);
    assert_eq!(aixr_async_runtime_destroy(r), OK);
}
#[test]
fn concurrent_native_jobs_with_distinct_sessions() {
    let r = runtime(None);
    let barrier = Arc::new(Barrier::new(5));
    let workers:Vec<_>=(0..4).map(|i|{let barrier=barrier.clone();thread::spawn(move||{
        let s=session(r);let input=format!(r#"{{"A":{{"shape":[2,2],"dtype":"f32","data":[{},{},{},{}]}},"B":{{"shape":[2,2],"dtype":"f32","data":[5,6,7,8]}}}}"#,i+1,i+2,i+3,i+4);
        barrier.wait();
        for _ in 0..20{
            let j=submit(r,s,G,FORMAT_JSON,input.as_bytes());assert_eq!(wait(r,s,j).phase,SUCCEEDED);
            let result=take(r,s,j);
            assert_eq!(read32(result,1),[19.+12.*i as f32,22.+14.*i as f32,43.+12.*i as f32,50.+14.*i as f32]);
            assert_eq!(aixr_async_job_release(r,s,j),OK);assert_eq!(aixr_async_result_release(result),OK);
        }
        assert_eq!(aixr_async_session_close(r,s),OK);
    })}).collect();
    barrier.wait();
    for w in workers {
        w.join().unwrap();
    }
    assert_eq!(info(r).completed_jobs, 80);
    assert_eq!(info(r).inflight, 0);
    assert_eq!(aixr_async_runtime_validate_accounting(r), OK);
    assert_eq!(aixr_async_runtime_destroy(r), OK);
}
#[test]
fn tiny_output_buffers_typed_reads_and_stale_tokens() {
    let r = runtime(None);
    let s = session(r);
    let j = submit(r, s, G, FORMAT_JSON, X);
    assert_eq!(wait(r, s, j).phase, SUCCEEDED);
    let o = take(r, s, j);
    let mut x = [-9.; 2];
    let mut n = 0;
    assert_eq!(
        unsafe { aixr_async_result_read_f32(o, 0, x.as_mut_ptr(), 2, &mut n) },
        TOO_SMALL
    );
    assert_eq!(x, [-9., -9.]);
    assert_eq!(n, 4);
    assert_eq!(
        unsafe { aixr_async_result_read_f64(o, 0, ptr::null_mut(), 0, &mut n) },
        DTYPE
    );
    assert_eq!(
        unsafe { aixr_async_result_read_f32(o, 100, ptr::null_mut(), 0, &mut n) },
        BOUNDS
    );
    assert_eq!(
        aixr_async_result_release(ResultId { token: j.token }),
        HANDLE
    );
    assert_eq!(
        aixr_async_job_release(r, s, JobId { token: o.token }),
        HANDLE
    );
    assert_eq!(aixr_async_result_release(o), OK);
    assert_eq!(aixr_async_job_release(r, s, j), OK);
    assert_eq!(aixr_async_runtime_destroy(r), OK);
}
