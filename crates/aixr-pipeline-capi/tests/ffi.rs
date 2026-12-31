use aixr_graph::{
    schema::{Graph, TensorSet},
    Limits,
};
use aixr_pipeline_capi::*;
use std::ptr;
#[test]
fn c_abi_result_matches_original_unsplit_independent_math() {
    unsafe {
        let mut r = 0;
        let mut s = 0;
        let mut j = 0;
        let mut h = 0;
        assert_eq!(aixr_pipeline_runtime_create(ptr::null(), 0, &mut r), OK);
        assert_eq!(aixr_pipeline_session_open(r, &mut s), OK);
        let p = include_bytes!("../fixtures/cpu.pipeline.json");
        let x = include_bytes!("../fixtures/inputs.json");
        assert_eq!(
            aixr_pipeline_submit(r, s, p.as_ptr(), p.len(), x.as_ptr(), x.len(), &mut j),
            OK
        );
        let mut len = 0;
        assert_eq!(
            aixr_pipeline_wait(r, s, j, 30000, ptr::null_mut(), 0, &mut len),
            OK
        );
        assert_eq!(aixr_pipeline_take(r, s, j, &mut h), OK);
        assert_eq!(
            aixr_pipeline_result_copy(r, s, h, ptr::null_mut(), 0, &mut len),
            OK
        );
        let mut bytes = vec![0; len];
        assert_eq!(
            aixr_pipeline_result_copy(r, s, h, bytes.as_mut_ptr(), bytes.len(), &mut len),
            OK
        );
        let output: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let original: Graph =
            serde_json::from_slice(include_bytes!("../fixtures/original.axt.json")).unwrap();
        let input: TensorSet =
            serde_json::from_slice(include_bytes!("../fixtures/original.inputs.json")).unwrap();
        let expected =
            aixr_graph::oracle::reference_outputs(&original, &input, &Limits::default()).unwrap();
        let actual: TensorSet =
            serde_json::from_value(output["report"]["outputs"].clone()).unwrap();
        for (a, b) in [("final", "F"), ("activation", "R")] {
            assert_eq!(actual[a].shape, expected[b].shape);
            assert_eq!(
                actual[a].data.iter().map(|v| v.value()).collect::<Vec<_>>(),
                expected[b]
                    .data
                    .iter()
                    .map(|v| v.value())
                    .collect::<Vec<_>>()
            );
        }
        assert_eq!(aixr_pipeline_result_release(r, s, h), OK);
        assert_eq!(aixr_pipeline_session_close(r, s), OK);
        assert_eq!(aixr_pipeline_runtime_destroy(r), OK);
    }
}
#[test]
fn bounded_result_charge_does_not_consume_job() {
    unsafe {
        let cfg = br#"{"max_result_logical_bytes":1}"#;
        let (mut r, mut s, mut j, mut h, mut len) = (0, 0, 0, 0, 0);
        assert_eq!(
            aixr_pipeline_runtime_create(cfg.as_ptr(), cfg.len(), &mut r),
            OK
        );
        assert_eq!(aixr_pipeline_session_open(r, &mut s), OK);
        let p = include_bytes!("../fixtures/cpu.pipeline.json");
        let x = include_bytes!("../fixtures/inputs.json");
        assert_eq!(
            aixr_pipeline_submit(r, s, p.as_ptr(), p.len(), x.as_ptr(), x.len(), &mut j),
            OK
        );
        assert_eq!(
            aixr_pipeline_wait(r, s, j, 30000, ptr::null_mut(), 0, &mut len),
            OK
        );
        assert_eq!(aixr_pipeline_take(r, s, j, &mut h), BUSY);
        assert_eq!(h, 0);
        assert_eq!(
            aixr_pipeline_poll(r, s, j, ptr::null_mut(), 0, &mut len),
            OK
        );
        assert_eq!(aixr_pipeline_job_release(r, s, j), OK);
        assert_eq!(aixr_pipeline_runtime_destroy(r), OK);
    }
}
#[test]
fn stale_runtime_cross_handle_and_bounded_lengths() {
    unsafe {
        let (mut a, mut b, mut s, mut j) = (0, 0, 0, 0);
        assert_eq!(aixr_pipeline_runtime_create(ptr::null(), 0, &mut a), OK);
        assert_eq!(aixr_pipeline_runtime_create(ptr::null(), 0, &mut b), OK);
        assert_ne!(a, b);
        assert_eq!(aixr_pipeline_session_open(a, &mut s), OK);
        assert_eq!(
            aixr_pipeline_submit(b, s, ptr::null(), 0, ptr::null(), 0, &mut j),
            STALE
        );
        assert_eq!(
            aixr_pipeline_submit(a, s, ptr::null(), usize::MAX, ptr::null(), 0, &mut j),
            INVALID
        );
        let mut n = 0;
        assert_eq!(aixr_pipeline_last_error(ptr::null_mut(), 0, &mut n), OK);
        assert!(n > 0);
        assert_eq!(aixr_pipeline_runtime_destroy(a), OK);
        assert_eq!(aixr_pipeline_runtime_destroy(b), OK);
    }
}
