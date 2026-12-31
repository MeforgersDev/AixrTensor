use aixr_typed_graph_capi::*;
#[test]
fn additive_nd_dialect_through_existing_c_abi() {
    let graph=br#"{"version":1,"inputs":[{"id":"a","shape":[2,2],"dtype":"i64","constant":{"dtype":"i64","values":[9007199254740993,2,3,4]}},{"id":"b","shape":[2,2],"dtype":"i64","constant":{"dtype":"i64","values":[1,0,0,1]}}],"nodes":[{"id":"m","inputs":["a","b"],"op":{"kind":"integer_matmul","overflow":"checked"}},{"id":"s","inputs":["m","m"],"op":{"kind":"stack","axis":0}},{"id":"r","inputs":["s"],"op":{"kind":"integer_reduce_axes","op":"sum","axes":[0],"keepdim":false,"overflow":"checked"}},{"id":"bool","inputs":["r"],"op":{"kind":"cast","to":"bool","mode":"truthy"}}],"outputs":["r","bool"]}"#;
    let mut ctx = Context::default();
    assert_eq!(unsafe { aixr_tgraph_context_create(16384, &mut ctx) }, OK);
    let mut session = SessionHandle::default();
    assert_eq!(
        unsafe { aixr_tgraph_session_create(ctx, 1, graph.as_ptr(), graph.len(), &mut session) },
        OK
    );
    let mut result = ResultHandle::default();
    let input = b"{}";
    assert_eq!(
        unsafe { aixr_tgraph_run(ctx, session, input.as_ptr(), input.len(), &mut result) },
        OK
    );
    let mut values = [0_i64; 4];
    let mut required = 0;
    assert_eq!(
        unsafe {
            aixr_tgraph_output_read(
                ctx,
                result,
                0,
                2,
                values.as_mut_ptr().cast(),
                std::mem::size_of_val(&values),
                &mut required,
            )
        },
        OK
    );
    assert_eq!(values, [18014398509481986, 4, 6, 8]);
    assert_eq!(required, 32);
    let mut mask = [0_u8; 4];
    assert_eq!(
        unsafe {
            aixr_tgraph_output_read(
                ctx,
                result,
                1,
                4,
                mask.as_mut_ptr().cast(),
                mask.len(),
                &mut required,
            )
        },
        OK
    );
    assert_eq!(mask, [1; 4]);
    assert_eq!(required, 4);
    assert_eq!(aixr_tgraph_session_release(ctx, session), OK);
    assert_eq!(aixr_tgraph_result_release(ctx, result), OK);
    assert_eq!(aixr_tgraph_context_release(ctx), OK);
}
