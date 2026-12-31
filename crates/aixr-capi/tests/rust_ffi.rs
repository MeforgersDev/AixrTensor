use aixr_capi::*;
use std::{
    ptr,
    sync::{Arc, Barrier},
    thread,
};

fn context() -> Handle {
    let mut c = 0;
    assert_eq!(unsafe { aixr_context_create(ptr::null(), &mut c) }, OK);
    c
}
fn tensor(ctx: Handle, shape: &[usize], data: &[f32]) -> Handle {
    let mut a = 0;
    assert_eq!(
        unsafe {
            aixr_tensor_create_f32(
                ctx,
                data.as_ptr(),
                data.len(),
                shape.as_ptr(),
                shape.len(),
                &mut a,
            )
        },
        OK
    );
    a
}
fn stats(c: Handle) -> ContextStats {
    let mut v = ContextStats {
        live_handles: 0,
        charged_logical_bytes: 0,
        max_live_handles: 0,
        max_tensor_elements: 0,
        max_total_logical_bytes: 0,
        max_matmul_scalar_work: 0,
    };
    assert_eq!(unsafe { aixr_context_stats(c, &mut v) }, OK);
    v
}
fn read_f32(c: Handle, a: Handle) -> Vec<f32> {
    let mut n = 0;
    assert_eq!(
        unsafe { aixr_tensor_read_f32(c, a, ptr::null_mut(), 0, &mut n) },
        OK
    );
    let mut values = vec![0.; n];
    assert_eq!(
        unsafe { aixr_tensor_read_f32(c, a, values.as_mut_ptr(), n, &mut n) },
        OK
    );
    values
}
#[test]
fn null_out_does_not_publish_handle() {
    let c = context();
    assert_eq!(
        unsafe { aixr_tensor_full(c, ptr::null(), 0, F32, 1., ptr::null_mut()) },
        NULL_POINTER
    );
    assert_eq!(stats(c).live_handles, 0);
    assert_eq!(aixr_context_destroy(c), OK);
}
#[test]
fn mixed_dtype_matmul_and_cast_explicit_read() {
    let c = context();
    let a = tensor(c, &[2, 2], &[1., 2., 3., 4.]);
    let mut b = 0;
    let shape = [2, 2];
    assert_eq!(
        unsafe {
            aixr_tensor_create_f64(c, [5., 6., 7., 8.].as_ptr(), 4, shape.as_ptr(), 2, &mut b)
        },
        OK
    );
    let mut out = 0;
    assert_eq!(unsafe { aixr_tensor_matmul(c, a, b, &mut out) }, OK);
    assert_eq!(
        unsafe { aixr_tensor_read_f32(c, out, ptr::null_mut(), 0, &mut 0) },
        DTYPE_ERROR
    );
    let mut values = [0.; 4];
    let mut n = 0;
    assert_eq!(
        unsafe { aixr_tensor_read_f64(c, out, values.as_mut_ptr(), 4, &mut n) },
        OK
    );
    assert_eq!(values, [19., 22., 43., 50.]);
    assert_eq!(n, 4);
    assert_eq!(aixr_context_destroy(c), OK);
}
#[test]
fn vector_and_batch_matmul_native_outputs() {
    let c = context();
    let a = tensor(c, &[3], &[1., 2., 3.]);
    let b = tensor(c, &[3], &[4., 5., 6.]);
    let mut result = 0;
    assert_eq!(unsafe { aixr_tensor_matmul(c, a, b, &mut result) }, OK);
    assert_eq!(read_f32(c, result), [32.]);
    let mut n = 123;
    assert_eq!(
        unsafe { aixr_tensor_shape(c, result, ptr::null_mut(), 0, &mut n) },
        OK
    );
    assert_eq!(n, 0);
    let a = tensor(c, &[2, 1, 2], &[1., 2., 3., 4.]);
    let b = tensor(c, &[2, 1], &[5., 6.]);
    assert_eq!(unsafe { aixr_tensor_matmul(c, a, b, &mut result) }, OK);
    assert_eq!(read_f32(c, result), [17., 39.]);
    assert_eq!(aixr_context_destroy(c), OK);
}
#[test]
fn broadcast_admission_rejects_output_before_allocation_and_no_leak() {
    let cfg = ContextConfig {
        max_tensor_elements: 16,
        ..ContextConfig::default()
    };
    let mut c = 0;
    assert_eq!(unsafe { aixr_context_create(&cfg, &mut c) }, OK);
    let a = tensor(c, &[8, 1], &[1.; 8]);
    let b = tensor(c, &[1, 8], &[2.; 8]);
    let before = stats(c);
    let mut out = 1234;
    assert_eq!(unsafe { aixr_tensor_add(c, a, b, &mut out) }, LIMIT);
    assert_eq!(out, 1234);
    assert_eq!(stats(c), before);
    assert_eq!(aixr_context_destroy(c), OK);
}
#[test]
fn aliases_lifetime_and_zero_stride_broadcast() {
    let c = context();
    let a = tensor(c, &[1, 2], &[4., 5.]);
    let shape = [3, 2];
    let mut b = 0;
    assert_eq!(
        unsafe { aixr_tensor_broadcast_to(c, a, shape.as_ptr(), 2, &mut b) },
        OK
    );
    let mut alias = 0;
    assert_eq!(unsafe { aixr_tensor_retain(c, b, &mut alias) }, OK);
    assert_ne!(alias, b);
    assert_eq!(aixr_tensor_release(c, a), OK);
    assert_eq!(aixr_tensor_release(c, b), OK);
    assert_eq!(read_f32(c, alias), [4., 5., 4., 5., 4., 5.]);
    let mut strides = [99; 2];
    assert_eq!(
        unsafe { aixr_tensor_strides(c, alias, strides.as_mut_ptr(), 2, &mut 0) },
        OK
    );
    assert_eq!(strides, [0, 1]);
    assert_eq!(stats(c).charged_logical_bytes, 24);
    assert_eq!(aixr_tensor_release(c, alias), OK);
    assert_eq!(stats(c).live_handles, 0);
    assert_eq!(aixr_context_destroy(c), OK);
}
#[test]
fn malformed_axes_context_and_data_sizes() {
    let c = context();
    let a = tensor(c, &[2, 2], &[1., 2., 3., 4.]);
    let mut out = 44;
    assert_eq!(
        unsafe { aixr_tensor_permute(c, a, [1usize, 1].as_ptr(), 2, &mut out) },
        INVALID_ARGUMENT
    );
    assert_eq!(
        unsafe { aixr_tensor_sum(c, a, [0usize, 0].as_ptr(), 2, 0, &mut out) },
        INVALID_ARGUMENT
    );
    assert_eq!(
        unsafe { aixr_tensor_sum(c, a, [2usize].as_ptr(), 1, 0, &mut out) },
        BOUNDS_ERROR
    );
    assert_eq!(
        unsafe { aixr_tensor_sum(c, a, ptr::null(), 0, 2, &mut out) },
        INVALID_ARGUMENT
    );
    assert_eq!(
        unsafe { aixr_tensor_create_f32(c, ptr::null(), 0, [usize::MAX, 2].as_ptr(), 2, &mut out) },
        OVERFLOW
    );
    assert_eq!(
        unsafe { aixr_tensor_create_f32(c, ptr::null(), 0, ptr::null(), 1, &mut out) },
        NULL_POINTER
    );
    assert_eq!(out, 44);
    assert_eq!(stats(c).live_handles, 1);
    assert_eq!(aixr_context_destroy(c), OK);
}
#[test]
fn same_context_concurrent_math_and_release_are_serialized_and_safe() {
    let c = context();
    let a = tensor(c, &[2, 2], &[1., 2., 3., 4.]);
    let b = tensor(c, &[2, 2], &[5., 6., 7., 8.]);
    let gate = Arc::new(Barrier::new(9));
    let workers: Vec<_> = (0..8)
        .map(|_| {
            let gate = gate.clone();
            thread::spawn(move || {
                gate.wait();
                for _ in 0..100 {
                    let mut o = 0;
                    assert_eq!(unsafe { aixr_tensor_add(c, a, b, &mut o) }, OK);
                    assert_eq!(read_f32(c, o), [6., 8., 10., 12.]);
                    assert_eq!(aixr_tensor_release(c, o), OK);
                }
            })
        })
        .collect();
    gate.wait();
    for w in workers {
        w.join().unwrap();
    }
    assert_eq!(stats(c).live_handles, 2);
    assert_eq!(stats(c).charged_logical_bytes, 32);
    assert_eq!(aixr_context_destroy(c), OK);
}
#[test]
fn context_destroy_race_never_dereferences_stale_tokens() {
    let c = context();
    let a = tensor(c, &[2], &[1., 2.]);
    let gate = Arc::new(Barrier::new(2));
    let g = gate.clone();
    let w = thread::spawn(move || {
        g.wait();
        for _ in 0..100 {
            let mut out = 0;
            let result = unsafe { aixr_tensor_retain(c, a, &mut out) };
            if result == OK {
                let status = aixr_tensor_release(c, out);
                assert!(status == OK || status == INVALID_HANDLE);
            } else {
                assert_eq!(result, INVALID_HANDLE);
            }
        }
    });
    gate.wait();
    assert_eq!(aixr_context_destroy(c), OK);
    w.join().unwrap();
    assert_eq!(aixr_tensor_release(c, a), INVALID_HANDLE);
}
#[test]
fn last_error_is_thread_local_and_query_never_overwrites() {
    let mut out = 99;
    assert_eq!(
        unsafe { aixr_tensor_full(0, ptr::null(), 0, F32, 1., &mut out) },
        INVALID_HANDLE
    );
    thread::spawn(|| {
        assert_eq!(aixr_last_error_code(), OK);
        assert_eq!(
            unsafe { aixr_context_create(ptr::null(), ptr::null_mut()) },
            NULL_POINTER
        );
        let mut needed = 0;
        assert_eq!(
            unsafe { aixr_last_error_message(ptr::null_mut(), 0, &mut needed) },
            OK
        );
        assert!(needed > 1);
        assert_eq!(aixr_last_error_code(), NULL_POINTER);
    })
    .join()
    .unwrap();
    assert_eq!(aixr_last_error_code(), INVALID_HANDLE);
    assert_eq!(out, 99);
}
#[test]
fn handle_kind_namespace_is_disjoint() {
    let c = context();
    let a = tensor(c, &[1], &[7.]);
    assert_ne!(c, a);
    assert_eq!(aixr_context_destroy(a), INVALID_HANDLE);
    assert_eq!(aixr_tensor_release(c, c), INVALID_HANDLE);
    assert_eq!(read_f32(c, a), [7.]);
    assert_eq!(stats(c).live_handles, 1);
    assert_eq!(aixr_context_destroy(c), OK);
}
