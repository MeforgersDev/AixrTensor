use aixr_typed_capi::*;
use std::{ffi::c_void, ptr};
struct Scope(Context);
impl Scope {
    fn new(budget: usize) -> Self {
        let mut c = Context::default();
        assert_eq!(unsafe { aixr_typed_context_create(budget, &mut c) }, OK);
        Self(c)
    }
    fn create<T>(&self, k: Kind, shape: &[usize], v: &[T]) -> Handle {
        let mut h = Handle::default();
        assert_eq!(
            unsafe {
                aixr_typed_create(
                    self.0,
                    k as u32,
                    shape.as_ptr(),
                    shape.len(),
                    v.as_ptr().cast(),
                    std::mem::size_of_val(v),
                    &mut h,
                )
            },
            OK
        );
        h
    }
    fn read<T: Copy + Default>(&self, k: Kind, h: Handle, n: usize) -> Vec<T> {
        let mut v = vec![T::default(); n];
        let mut req = 0;
        assert_eq!(
            unsafe {
                aixr_typed_read(
                    self.0,
                    h,
                    k as u32,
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
    fn stats(&self) -> Stats {
        let mut s = Stats::default();
        assert_eq!(unsafe { aixr_typed_context_stats(self.0, &mut s) }, OK);
        s
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        assert_eq!(aixr_typed_context_release(self.0), OK);
    }
}
#[test]
fn exact_i64_boundaries_and_transactional_overflow() {
    let c = Scope::new(4096);
    let a = c.create(Kind::I64, &[3], &[i64::MAX, i64::MIN, 9007199254740993]);
    let b = c.create(Kind::I64, &[], &[-1i64]);
    let mut out = Handle { token: 7 };
    assert_eq!(
        unsafe { aixr_typed_arithmetic(c.0, a, b, 3, 0, &mut out) },
        OVERFLOW
    );
    assert_eq!(out.token, 7);
    assert_eq!(c.stats().handles, 2);
    assert_eq!(
        unsafe { aixr_typed_arithmetic(c.0, a, b, 3, 1, &mut out) },
        OK
    );
    assert_eq!(
        c.read::<i64>(Kind::I64, out, 3),
        [-i64::MAX, i64::MAX, -9007199254740993]
    );
    let z = c.create(Kind::I64, &[], &[0i64]);
    assert_eq!(
        unsafe { aixr_typed_arithmetic(c.0, a, z, 3, 2, &mut out) },
        INVALID_ARGUMENT
    );
    assert_eq!(c.stats().handles, 4);
}
#[test]
fn cast_semantics_and_exact_float_precision() {
    let c = Scope::new(4096);
    let a = c.create(Kind::I64, &[3], &[-1i64, 256, 9007199254740993]);
    let mut h = Handle::default();
    assert_eq!(
        unsafe { aixr_typed_cast(c.0, a, Kind::U8 as u32, 0, &mut h) },
        OVERFLOW
    );
    assert_eq!(
        unsafe { aixr_typed_cast(c.0, a, Kind::U8 as u32, 1, &mut h) },
        OK
    );
    assert_eq!(c.read::<u8>(Kind::U8, h, 3), [0, 255, 255]);
    assert_eq!(
        unsafe { aixr_typed_cast(c.0, a, Kind::U8 as u32, 2, &mut h) },
        OK
    );
    assert_eq!(c.read::<u8>(Kind::U8, h, 3), [255, 0, 1]);
    assert_eq!(
        unsafe { aixr_typed_cast(c.0, a, Kind::F64 as u32, 0, &mut h) },
        INVALID_ARGUMENT
    );
    for f in [f64::NAN, f64::INFINITY, 0.5, 9223372036854775808.0] {
        let x = c.create(Kind::F64, &[], &[f]);
        assert_eq!(
            unsafe { aixr_typed_cast(c.0, x, Kind::I64 as u32, 0, &mut h) },
            INVALID_ARGUMENT
        );
    }
    let f = c.create(Kind::F64, &[], &[-9223372036854775808.0]);
    assert_eq!(
        unsafe { aixr_typed_cast(c.0, f, Kind::I64 as u32, 0, &mut h) },
        OK
    );
    assert_eq!(c.read::<i64>(Kind::I64, h, 1), [i64::MIN]);
}
#[test]
fn broadcast_and_boolean_and_reduction() {
    let c = Scope::new(4096);
    let a = c.create(Kind::I32, &[2, 1], &[10i32, 20]);
    let b = c.create(Kind::I32, &[1, 3], &[5i32, 15, 25]);
    let mut h = Handle::default();
    assert_eq!(unsafe { aixr_typed_compare(c.0, a, b, 4, &mut h) }, OK);
    assert_eq!(c.read::<u8>(Kind::Bool, h, 6), [1, 0, 0, 1, 1, 0]);
    let mut n = Handle::default();
    assert_eq!(unsafe { aixr_typed_not(c.0, h, &mut n) }, OK);
    assert_eq!(unsafe { aixr_typed_logical(c.0, h, n, 2, &mut h) }, OK);
    assert_eq!(c.read::<u8>(Kind::Bool, h, 6), [1; 6]);
    assert_eq!(
        unsafe { aixr_typed_arithmetic(c.0, a, b, 0, 0, &mut h) },
        OK
    );
    assert_eq!(unsafe { aixr_typed_reduce(c.0, h, 0, 1, 0, &mut n) }, OK);
    assert_eq!(c.read::<i32>(Kind::I32, n, 2), [75, 105]);
    assert_eq!(unsafe { aixr_typed_reduce(c.0, h, 0, -1, 0, &mut n) }, OK);
    assert_eq!(c.read::<i32>(Kind::I32, n, 1), [180]);
}
#[test]
fn zero_extent_and_quota_rollback() {
    let c = Scope::new(1024);
    let a = c.create(Kind::I32, &[100, 1], &[1i32; 100]);
    let b = c.create(Kind::I32, &[1, 100], &[2i32; 100]);
    let mut h = Handle::default();
    assert_eq!(
        unsafe { aixr_typed_arithmetic(c.0, a, b, 0, 0, &mut h) },
        LIMIT
    );
    assert_eq!(h.token, 0);
    assert_eq!(c.stats().logical_bytes, 800);
    let empty = c.create(Kind::I32, &[0, 1], &[] as &[i32]);
    assert_eq!(
        unsafe { aixr_typed_arithmetic(c.0, empty, b, 0, 0, &mut h) },
        OK
    );
    let mut info = Info::default();
    assert_eq!(unsafe { aixr_typed_info(c.0, h, &mut info) }, OK);
    assert_eq!(info.elements, 0);
    let dims = [usize::MAX, 0];
    assert_eq!(
        unsafe {
            aixr_typed_create(
                c.0,
                Kind::I64 as u32,
                dims.as_ptr(),
                2,
                ptr::null(),
                0,
                &mut h,
            )
        },
        LIMIT
    );
}
#[test]
fn malformed_lengths_stale_and_wrong_context() {
    let c = Scope::new(128);
    let d = Scope::new(128);
    let h = c.create(Kind::I64, &[], &[1i64]);
    let mut out = Handle::default();
    assert_eq!(
        unsafe { aixr_typed_retain(d.0, h, &mut out) },
        INVALID_HANDLE
    );
    assert_eq!(
        unsafe {
            aixr_typed_create(
                c.0,
                Kind::I64 as u32,
                ptr::null(),
                1,
                ptr::null(),
                8,
                &mut out,
            )
        },
        NULL_POINTER
    );
    assert_eq!(
        unsafe {
            aixr_typed_create(
                c.0,
                Kind::I64 as u32,
                ptr::null(),
                0,
                ptr::null(),
                8,
                &mut out,
            )
        },
        NULL_POINTER
    );
    assert_eq!(
        unsafe {
            aixr_typed_create(
                c.0,
                Kind::I64 as u32,
                ptr::null(),
                0,
                ptr::null(),
                7,
                &mut out,
            )
        },
        SHAPE_ERROR
    );
    let aligned = [0i64; 2];
    let misaligned = unsafe { aligned.as_ptr().cast::<u8>().add(1) }.cast::<c_void>();
    assert_eq!(
        unsafe {
            aixr_typed_create(
                c.0,
                Kind::I64 as u32,
                ptr::null(),
                0,
                misaligned,
                8,
                &mut out,
            )
        },
        INVALID_ARGUMENT
    );
    assert_eq!(aixr_typed_release(c.0, h), OK);
    assert_eq!(
        unsafe { aixr_typed_retain(c.0, h, &mut out) },
        INVALID_HANDLE
    );
    assert_eq!(c.stats().handles, 0);
    assert_eq!(
        unsafe { aixr_typed_retain(c.0, h, &mut out) },
        INVALID_HANDLE
    );
    let mut len = 0;
    assert_eq!(
        unsafe { aixr_typed_last_error(ptr::null_mut(), 0, &mut len) },
        OK
    );
    assert!(len > 1);
}
#[test]
fn concurrent_scopes_never_alias_tokens() {
    let c = Scope::new(8192);
    std::thread::scope(|s| {
        for i in 0..8i64 {
            let cx = c.0;
            s.spawn(move || {
                for j in 0..32i64 {
                    let v = [9007199254740993 + i * 100 + j];
                    let mut h = Handle::default();
                    let mut got = [0i64];
                    let mut required = 0;
                    assert_eq!(
                        unsafe {
                            aixr_typed_create(
                                cx,
                                Kind::I64 as u32,
                                ptr::null(),
                                0,
                                v.as_ptr().cast(),
                                8,
                                &mut h,
                            )
                        },
                        OK
                    );
                    assert_eq!(
                        unsafe {
                            aixr_typed_read(
                                cx,
                                h,
                                Kind::I64 as u32,
                                got.as_mut_ptr().cast(),
                                8,
                                &mut required,
                            )
                        },
                        OK
                    );
                    assert_eq!(got, v);
                    assert_eq!(aixr_typed_release(cx, h), OK);
                }
            });
        }
    });
    assert_eq!(c.stats().logical_bytes, 0);
}
