use aixr_graph::schema::{FloatType, Scalar, TensorData, TensorSet};
use aixr_graph_capi::*;
use std::{
    ptr,
    sync::{Arc, Barrier, Mutex},
    thread,
};
static SERIAL: Mutex<()> = Mutex::new(());
const G:&[u8]=br#"{"version":1,"inputs":[{"id":"A","shape":[2,2],"dtype":"f32"},{"id":"B","shape":[2,2],"dtype":"f32"}],"nodes":[{"id":"S","op":"add","inputs":["A","B"]},{"id":"M","op":"matmul","inputs":["A","B"]}],"outputs":["M","S"]}"#;
const W: &[u8] = br#"{"B":{"shape":[2,2],"dtype":"f32","data":[5,6,7,8]}}"#;
const X: &[u8] = br#"{"A":{"shape":[2,2],"dtype":"f32","data":[1,2,3,4]}}"#;
fn open(g: &[u8], fmt: u32, w: &[u8], cfg: Option<&Config>) -> SessionId {
    let mut s = SessionId::default();
    let c = cfg.map_or(ptr::null(), |v| v as *const Config);
    assert_eq!(
        unsafe {
            aixr_graph_session_create(g.as_ptr(), g.len(), fmt, w.as_ptr(), w.len(), c, &mut s)
        },
        OK
    );
    s
}
fn run(s: SessionId, fmt: u32, x: &[u8]) -> ResultId {
    let mut r = ResultId::default();
    assert_eq!(
        unsafe { aixr_graph_session_run(s, BACKEND_CPU, fmt, x.as_ptr(), x.len(), &mut r) },
        OK
    );
    r
}
fn read(r: ResultId, i: usize) -> Vec<f32> {
    let mut n = 0;
    assert_eq!(
        unsafe { aixr_graph_result_read_f32(r, i, ptr::null_mut(), 0, &mut n) },
        OK
    );
    let mut v = vec![0.; n];
    assert_eq!(
        unsafe { aixr_graph_result_read_f32(r, i, v.as_mut_ptr(), n, &mut n) },
        OK
    );
    v
}
fn registry() -> RegistryInfo {
    let mut r = RegistryInfo::default();
    assert_eq!(unsafe { aixr_graph_registry_info(&mut r) }, OK);
    r
}
fn serialized(r: ResultId, format: u32) -> Vec<u8> {
    let mut n = 0;
    assert_eq!(
        unsafe { aixr_graph_result_data(r, format, ptr::null_mut(), 0, &mut n) },
        OK
    );
    let mut b = vec![0; n];
    assert_eq!(
        unsafe { aixr_graph_result_data(r, format, b.as_mut_ptr(), n, &mut n) },
        OK
    );
    b
}
fn tensor_set(name: &str, data: &[f64]) -> TensorSet {
    TensorSet::from([(
        name.into(),
        TensorData {
            shape: vec![2, 2],
            dtype: FloatType::F32,
            data: data.iter().copied().map(Scalar::from_value).collect(),
        },
    )])
}
#[test]
fn actual_native_graph_json_weights_and_output_order() {
    let _serial = SERIAL.lock().unwrap();
    let s = open(G, FORMAT_JSON, W, None);
    let mut info = SessionInfo {
        input_count: 0,
        required_input_count: 0,
        output_count: 0,
        node_count: 0,
        estimated_scalar_work: 0,
        registered_logical_charge: 0,
    };
    assert_eq!(unsafe { aixr_graph_session_info(s, &mut info) }, OK);
    assert_eq!(info.required_input_count, 1);
    assert_eq!(info.input_count, 2);
    assert_eq!(info.node_count, 2);
    let mut name = [0i8; 8];
    let mut n = 0;
    assert_eq!(
        unsafe { aixr_graph_session_input_name(s, 0, name.as_mut_ptr().cast(), 8, &mut n) },
        OK
    );
    assert_eq!(n, 2);
    assert_eq!(name[0], b'A' as i8);
    let mut dims = [0; 2];
    assert_eq!(
        unsafe { aixr_graph_session_input_shape(s, 0, dims.as_mut_ptr(), 2, &mut n) },
        OK
    );
    assert_eq!(dims, [2, 2]);
    let r = run(s, FORMAT_JSON, X);
    assert_eq!(read(r, 0), [19., 22., 43., 50.]);
    assert_eq!(read(r, 1), [6., 8., 10., 12.]);
    assert_eq!(aixr_graph_session_release(s), OK);
    assert_eq!(read(r, 0), [19., 22., 43., 50.]);
    assert_eq!(aixr_graph_result_release(r), OK);
    assert_eq!(registry().logical_charge_bytes, 0);
}
#[test]
fn actual_safetensors_weights_inputs_and_outputs_roundtrip() {
    let _serial = SERIAL.lock().unwrap();
    let limits = aixr_graph::Limits::default();
    let w =
        aixr_graph::io::encode_safetensors(&tensor_set("B", &[5., 6., 7., 8.]), &limits).unwrap();
    let x =
        aixr_graph::io::encode_safetensors(&tensor_set("A", &[1., 2., 3., 4.]), &limits).unwrap();
    let s = open(G, FORMAT_SAFETENSORS, &w, None);
    drop(w);
    let r = run(s, FORMAT_SAFETENSORS, &x);
    drop(x);
    let data = serialized(r, FORMAT_SAFETENSORS);
    let decoded = aixr_graph::io::parse_safetensors(&data, &limits).unwrap();
    let values = |name: &str| {
        decoded[name]
            .data
            .iter()
            .map(|x| x.value())
            .collect::<Vec<_>>()
    };
    assert_eq!(values("M"), [19., 22., 43., 50.]);
    assert_eq!(values("S"), [6., 8., 10., 12.]);
    let json = serialized(r, FORMAT_JSON);
    let decoded = aixr_graph::io::parse_json_inputs(&json, &limits).unwrap();
    assert_eq!(decoded["M"].data[0].value(), 19.);
    assert_eq!(aixr_graph_session_release(s), OK);
    assert_eq!(aixr_graph_result_release(r), OK);
}
#[test]
fn immutable_weights_repeated_runs_and_conflicts() {
    let _serial = SERIAL.lock().unwrap();
    let mut w = W.to_vec();
    let s = open(G, FORMAT_JSON, &w, None);
    w.fill(0);
    let r1 = run(s, FORMAT_JSON, X);
    let r2 = run(
        s,
        FORMAT_JSON,
        br#"{"A":{"shape":[2,2],"dtype":"f32","data":[2,4,6,8]}}"#,
    );
    assert_eq!(read(r1, 0), [19., 22., 43., 50.]);
    assert_eq!(read(r2, 0), [38., 44., 86., 100.]);
    let mut out = ResultId { token: 99 };
    assert_eq!(
        unsafe {
            aixr_graph_session_run(s, BACKEND_CPU, FORMAT_JSON, W.as_ptr(), W.len(), &mut out)
        },
        VALIDATION
    );
    assert_eq!(out.token, 99);
    assert_eq!(
        unsafe { aixr_graph_session_run(s, BACKEND_CPU, FORMAT_NONE, ptr::null(), 0, &mut out) },
        VALIDATION
    );
    assert_eq!(
        unsafe { aixr_graph_session_run(s, 9, FORMAT_JSON, X.as_ptr(), X.len(), &mut out) },
        UNSUPPORTED
    );
    assert_eq!(registry().inflight, 0);
    assert_eq!(aixr_graph_result_release(r1), OK);
    assert_eq!(aixr_graph_result_release(r2), OK);
    assert_eq!(aixr_graph_session_release(s), OK);
}
#[test]
fn malformed_graph_and_weights_fail_before_publication() {
    let _serial = SERIAL.lock().unwrap();
    let mut s = SessionId { token: 88 };
    assert_eq!(
        unsafe {
            aixr_graph_session_create(
                ptr::null(),
                1,
                FORMAT_NONE,
                ptr::null(),
                0,
                ptr::null(),
                &mut s,
            )
        },
        NULL
    );
    assert_eq!(
        unsafe {
            aixr_graph_session_create(
                b"{".as_ptr(),
                1,
                FORMAT_NONE,
                ptr::null(),
                0,
                ptr::null(),
                &mut s,
            )
        },
        PARSE
    );
    assert_eq!(
        unsafe {
            aixr_graph_session_create(
                G.as_ptr(),
                G.len(),
                FORMAT_SAFETENSORS,
                [0u8; 3].as_ptr(),
                3,
                ptr::null(),
                &mut s,
            )
        },
        VALIDATION
    );
    let bad = br#"{"B":{"shape":[1],"dtype":"f32","data":[1]}}"#;
    assert_eq!(
        unsafe {
            aixr_graph_session_create(
                G.as_ptr(),
                G.len(),
                FORMAT_JSON,
                bad.as_ptr(),
                bad.len(),
                ptr::null(),
                &mut s,
            )
        },
        VALIDATION
    );
    let dup=br#"{"B":{"shape":[2,2],"dtype":"f32","data":[5,6,7,8]},"B":{"shape":[2,2],"dtype":"f32","data":[1,2,3,4]}}"#;
    assert_eq!(
        unsafe {
            aixr_graph_session_create(
                G.as_ptr(),
                G.len(),
                FORMAT_JSON,
                dup.as_ptr(),
                dup.len(),
                ptr::null(),
                &mut s,
            )
        },
        PARSE
    );
    assert_eq!(s.token, 88);
    assert_eq!(registry().sessions, 0);
    assert_eq!(registry().reserved_sessions, 0);
}
#[test]
fn bounded_limits_and_trace_rollback() {
    let _serial = SERIAL.lock().unwrap();
    let cfg = Config {
        max_graph_bytes: 10,
        ..Config::default()
    };
    let mut s = SessionId { token: 91 };
    // Invalid byte count rejected before dereferencing a non-null foreign pointer.
    assert_eq!(
        unsafe {
            aixr_graph_session_create(
                ptr::without_provenance(1),
                G.len(),
                FORMAT_NONE,
                ptr::null(),
                0,
                &cfg,
                &mut s,
            )
        },
        LIMIT
    );
    let cfg = Config {
        max_result_bytes: 16,
        ..Config::default()
    };
    assert_eq!(
        unsafe {
            aixr_graph_session_create(
                G.as_ptr(),
                G.len(),
                FORMAT_JSON,
                W.as_ptr(),
                W.len(),
                &cfg,
                &mut s,
            )
        },
        LIMIT
    );
    let cfg = Config {
        max_trace_bytes: 1,
        ..Config::default()
    };
    let s = open(G, FORMAT_JSON, W, Some(&cfg));
    let mut r = ResultId { token: 93 };
    assert_eq!(
        unsafe { aixr_graph_session_run(s, BACKEND_CPU, FORMAT_JSON, X.as_ptr(), X.len(), &mut r) },
        LIMIT
    );
    assert_eq!(r.token, 93);
    assert_eq!(registry().results, 0);
    assert_eq!(registry().inflight, 0);
    assert_eq!(registry().reserved_results, 0);
    assert_eq!(aixr_graph_session_release(s), OK);
}
#[test]
fn typed_reads_trace_and_stale_handle_checks() {
    let _serial = SERIAL.lock().unwrap();
    let s = open(G, FORMAT_JSON, W, None);
    let r = run(s, FORMAT_JSON, X);
    let mut small = [-99.; 2];
    let mut n = 0;
    assert_eq!(
        unsafe { aixr_graph_result_read_f32(r, 0, small.as_mut_ptr(), 2, &mut n) },
        TOO_SMALL
    );
    assert_eq!(n, 4);
    assert_eq!(small, [-99.; 2]);
    assert_eq!(
        unsafe { aixr_graph_result_read_f64(r, 0, ptr::null_mut(), 0, &mut n) },
        DTYPE
    );
    let mut info = ResultInfo {
        backend: 0,
        fallback_used: 1,
        output_count: 0,
        node_count: 0,
        elapsed_host_ns: 0,
        logical_output_bytes: 0,
        trace_bytes: 0,
    };
    assert_eq!(unsafe { aixr_graph_result_info(r, &mut info) }, OK);
    assert_eq!(info.backend, BACKEND_CPU);
    assert_eq!(info.fallback_used, 0);
    assert_eq!(info.logical_output_bytes, 32);
    assert_eq!(info.node_count, 2);
    let mut trace = vec![0; info.trace_bytes];
    assert_eq!(
        unsafe { aixr_graph_result_trace(r, trace.as_mut_ptr(), trace.len(), &mut n) },
        OK
    );
    let v: serde_json::Value = serde_json::from_slice(&trace).unwrap();
    assert_eq!(v[0]["backend"], "aixr-core native CPU");
    assert_eq!(v[0]["timing_scope"], "host_wall_cpu_operator");
    assert_eq!(
        aixr_graph_session_release(SessionId { token: r.token }),
        HANDLE
    );
    assert_eq!(
        aixr_graph_result_release(ResultId { token: s.token }),
        HANDLE
    );
    assert_eq!(aixr_graph_result_release(r), OK);
    assert_eq!(aixr_graph_result_release(r), HANDLE);
    assert_eq!(aixr_graph_session_release(s), OK);
}
#[test]
fn concurrent_same_session_actual_cpu_outputs() {
    let _serial = SERIAL.lock().unwrap();
    let s = open(G, FORMAT_JSON, W, None);
    let gate = Arc::new(Barrier::new(5));
    let workers: Vec<_> = (0..4)
        .map(|i| {
            let gate = gate.clone();
            thread::spawn(move || {
                let x: Vec<u8> = format!(
                    r#"{{"A":{{"shape":[2,2],"dtype":"f32","data":[{},{},{},{}]}}}}"#,
                    i + 1,
                    i + 2,
                    i + 3,
                    i + 4
                )
                .into_bytes();
                gate.wait();
                for _ in 0..25 {
                    let r = run(s, FORMAT_JSON, &x);
                    assert_eq!(
                        read(r, 0),
                        [
                            19. + 12. * i as f32,
                            22. + 14. * i as f32,
                            43. + 12. * i as f32,
                            50. + 14. * i as f32
                        ]
                    );
                    assert_eq!(aixr_graph_result_release(r), OK);
                }
            })
        })
        .collect();
    gate.wait();
    for w in workers {
        w.join().unwrap();
    }
    assert_eq!(aixr_graph_session_release(s), OK);
    assert_eq!(registry().logical_charge_bytes, 0);
}
#[test]
fn f64_scalar_and_empty_output_preserved() {
    let _serial = SERIAL.lock().unwrap();
    let g=br#"{"version":1,"inputs":[{"id":"scalar","shape":[],"dtype":"f64","data":[3]},{"id":"empty","shape":[0,2],"dtype":"f32","data":[]}],"nodes":[{"id":"S","op":"neg","inputs":["scalar"]},{"id":"E","op":"neg","inputs":["empty"]}],"outputs":["S","E"]}"#;
    let s = open(g, FORMAT_NONE, &[], None);
    let r = run(s, FORMAT_NONE, &[]);
    let mut n = 0;
    let mut value = 0.;
    assert_eq!(
        unsafe { aixr_graph_result_read_f64(r, 0, &mut value, 1, &mut n) },
        OK
    );
    assert_eq!(value, -3.);
    assert_eq!(read(r, 1), Vec::<f32>::new());
    assert_eq!(aixr_graph_session_release(s), OK);
    assert_eq!(aixr_graph_result_release(r), OK);
}
