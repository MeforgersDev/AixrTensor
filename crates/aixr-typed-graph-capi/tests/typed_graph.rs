use aixr_typed_graph_capi::*;
use std::ptr;
const GRAPH:&[u8]=br#"{"version":1,"inputs":[{"id":"A","shape":[2],"dtype":"i64"},{"id":"B","shape":[],"dtype":"i64","constant":{"dtype":"i64","values":[1]}}],"nodes":[{"id":"S","inputs":["A","B"],"op":{"kind":"integer_binary","op":"add","overflow":"checked"}},{"id":"G","inputs":["S","B"],"op":{"kind":"compare","op":"gt"}}],"outputs":["S","G"]}"#;
const INPUT: &[u8] =
    br#"{"A":{"shape":[2],"data":{"dtype":"i64","values":[9007199254740993,-4]}}}"#;
struct C(Context);
impl C {
    fn new(budget: usize) -> Self {
        let mut c = Context::default();
        assert_eq!(unsafe { aixr_tgraph_context_create(budget, &mut c) }, OK);
        Self(c)
    }
    fn session(&self, graph: &[u8]) -> SessionHandle {
        let mut s = SessionHandle::default();
        assert_eq!(
            unsafe { aixr_tgraph_session_create(self.0, 1, graph.as_ptr(), graph.len(), &mut s) },
            OK
        );
        s
    }
    fn run(&self, s: SessionHandle, input: &[u8]) -> ResultHandle {
        let mut r = ResultHandle::default();
        assert_eq!(
            unsafe { aixr_tgraph_run(self.0, s, input.as_ptr(), input.len(), &mut r) },
            OK
        );
        r
    }
    fn stats(&self) -> Stats {
        let mut t = Stats::default();
        assert_eq!(unsafe { aixr_tgraph_context_stats(self.0, &mut t) }, OK);
        t
    }
    fn read<T: Default + Copy>(&self, r: ResultHandle, i: usize, k: u32, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        let mut req = 0;
        assert_eq!(
            unsafe {
                aixr_tgraph_output_read(
                    self.0,
                    r,
                    i,
                    k,
                    v.as_mut_ptr().cast(),
                    std::mem::size_of_val(&v[..]),
                    &mut req,
                )
            },
            OK
        );
        assert_eq!(req, std::mem::size_of_val(&v[..]));
        v
    }
}
impl Drop for C {
    fn drop(&mut self) {
        assert_eq!(aixr_tgraph_context_release(self.0), OK);
    }
}
#[test]
fn exact_order_and_lifetime() {
    let c = C::new(8192);
    let s = c.session(GRAPH);
    let r = c.run(s, INPUT);
    assert_eq!(aixr_tgraph_session_release(c.0, s), OK);
    assert_eq!(c.read::<i64>(r, 0, 2, 2), [9007199254740994, -3]);
    assert_eq!(c.read::<u8>(r, 1, 4, 2), [1, 0]);
    assert_eq!(c.stats().charged_bytes, 18);
    assert_eq!(aixr_tgraph_result_release(c.0, r), OK);
    assert_eq!(c.stats().charged_bytes, 0);
}
#[test]
fn wrong_input_duplicate_overflow_and_no_publish() {
    let c = C::new(8192);
    let s = c.session(GRAPH);
    let before = c.stats().charged_bytes;
    let mut out = ResultHandle { token: 99 };
    for (input,code) in [
        (br#"{"A":{"shape":[2],"data":{"dtype":"i64","values":[9223372036854775807,0]}}}"#.as_slice(),EXECUTION),
        (br#"{"A":{"shape":[2],"data":{"dtype":"f64","values":[9007199254740993,0]}}}"#.as_slice(),EXECUTION),
        (br#"{"A":{"shape":[2],"data":{"dtype":"i64","values":[1.0,0]}}}"#.as_slice(),PARSE),
        (br#"{"A":{"shape":[2],"data":{"dtype":"i64","values":[1,0]}},"A":{"shape":[2],"data":{"dtype":"i64","values":[2,0]}}}"#.as_slice(),PARSE),
        (br#"{"B":{"shape":[],"data":{"dtype":"i64","values":[0]}}}"#.as_slice(),EXECUTION),
    ]{
        assert_eq!(unsafe{aixr_tgraph_run(c.0,s,input.as_ptr(),input.len(),&mut out)},code);
        assert_eq!(out.token,99);assert_eq!(c.stats().charged_bytes,before);
    }
}
#[test]
fn explicit_cast_and_boolean_policy() {
    let c = C::new(16384);
    let base=br#"{"version":1,"inputs":[{"id":"a","shape":[2],"dtype":"i64","constant":{"dtype":"i64","values":[-1,256]}}],"nodes":[{"id":"b","inputs":["a"],"op":{"kind":"cast","to":"u8","mode":"wrapping"}},{"id":"c","inputs":["b"],"op":{"kind":"cast","to":"bool","mode":"truthy"}}],"outputs":["c","b"]}"#;
    let s = c.session(base);
    let r = c.run(s, b"{}");
    assert_eq!(c.read::<u8>(r, 0, 4, 2), [1, 0]);
    assert_eq!(c.read::<u8>(r, 1, 3, 2), [255, 0]);
    let bad = String::from_utf8(base.to_vec())
        .unwrap()
        .replace("truthy", "round_float");
    let mut h = SessionHandle::default();
    assert_eq!(
        unsafe { aixr_tgraph_session_create(c.0, 1, bad.as_ptr(), bad.len(), &mut h) },
        VALIDATION
    );
    let exact=br#"{"version":1,"inputs":[{"id":"a","shape":[],"dtype":"i64","constant":{"dtype":"i64","values":[9007199254740993]}}],"nodes":[{"id":"b","inputs":["a"],"op":{"kind":"cast","to":"f64","mode":"exact"}}],"outputs":["b"]}"#;
    let s = c.session(exact);
    let mut r = ResultHandle::default();
    assert_eq!(
        unsafe { aixr_tgraph_run(c.0, s, b"{}".as_ptr(), 2, &mut r) },
        EXECUTION
    );
    assert_eq!(r.token, 0);
}
#[test]
fn output_budget_is_preflighted_and_rolls_back() {
    let c = C::new(GRAPH.len() + 42 + 17);
    let s = c.session(GRAPH);
    let before = c.stats().charged_bytes;
    let mut r = ResultHandle::default();
    assert_eq!(
        unsafe { aixr_tgraph_run(c.0, s, INPUT.as_ptr(), INPUT.len(), &mut r) },
        LIMIT
    );
    assert_eq!(c.stats().charged_bytes, before);
    assert_eq!(r.token, 0);
}
#[test]
fn malformed_stale_cross_context_and_nul() {
    let c = C::new(8192);
    let d = C::new(8192);
    let s = c.session(GRAPH);
    let r = c.run(s, INPUT);
    let mut out = ResultInfo::default();
    assert_eq!(
        unsafe { aixr_tgraph_result_info(d.0, r, &mut out) },
        INVALID_HANDLE
    );
    assert_eq!(
        unsafe { aixr_tgraph_result_info(c.0, ResultHandle { token: s.token }, &mut out) },
        INVALID_HANDLE
    );
    let mut h = SessionHandle::default();
    assert_eq!(
        unsafe { aixr_tgraph_session_create(c.0, 1, ptr::null(), 1, &mut h) },
        NULL_POINTER
    );
    assert_eq!(
        unsafe { aixr_tgraph_session_create(c.0, 1, ptr::null(), usize::MAX, &mut h) },
        LIMIT
    );
    let bad = String::from_utf8(GRAPH.to_vec())
        .unwrap()
        .replace("\"S\"", "\"S\\u0000\"");
    assert_eq!(
        unsafe { aixr_tgraph_session_create(c.0, 1, bad.as_ptr(), bad.len(), &mut h) },
        VALIDATION
    );
    assert_eq!(aixr_tgraph_result_release(c.0, r), OK);
    assert_eq!(aixr_tgraph_result_release(c.0, r), INVALID_HANDLE);
}
#[test]
fn concurrent_session_reuse_exact_native_results() {
    let c = C::new(16384);
    let s = c.session(GRAPH);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let c = &c;
            scope.spawn(move || {
                for _ in 0..16 {
                    let r = c.run(s, INPUT);
                    assert_eq!(c.read::<i64>(r, 0, 2, 2), [9007199254740994, -3]);
                    assert_eq!(aixr_tgraph_result_release(c.0, r), OK);
                }
            });
        }
    });
    assert_eq!(c.stats().results, 0);
}
