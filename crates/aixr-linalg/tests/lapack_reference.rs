//! Optional independent LAPACK qualification; no dependency on LAPACK in
//! the native Aixr library. Linux test loads the actual system LAPACK
//! only on explicitly requested execution.
#![cfg(target_os = "linux")]
use aixr_linalg::{PivotedQr, Svd, SvdOptions, Tensor, Tolerance};
use std::ffi::{c_char, c_int, c_void, CStr};

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}
struct Library(*mut c_void);
impl Library {
    fn open() -> Self {
        let h = unsafe { dlopen(c"liblapack.so.3".as_ptr(), 2) };
        assert!(!h.is_null(), "install a system LP64 LAPACK library");
        Self(h)
    }
    fn symbol(&self, name: &CStr) -> *mut c_void {
        let p = unsafe { dlsym(self.0, name.as_ptr()) };
        assert!(!p.is_null(), "{name:?}");
        p
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.0);
        }
    }
}
type Gesvd = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    *const i32,
    *const i32,
    *mut f64,
    *const i32,
    *mut f64,
    *mut f64,
    *const i32,
    *mut f64,
    *const i32,
    *mut f64,
    *const i32,
    *mut i32,
);
type Geqp3 = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *mut f64,
    *const i32,
    *mut i32,
    *mut f64,
    *mut f64,
    *const i32,
    *mut i32,
);
type Gelsd = unsafe extern "C" fn(
    *const i32,
    *const i32,
    *const i32,
    *mut f64,
    *const i32,
    *mut f64,
    *const i32,
    *mut f64,
    *const f64,
    *mut i32,
    *mut f64,
    *const i32,
    *mut i32,
    *mut i32,
);
fn column_major(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    (0..n)
        .flat_map(|j| (0..m).map(move |i| a[i * n + j]))
        .collect()
}
fn lapack_svd(l: &Library, a: &[f64], m: i32, n: i32) -> Vec<f64> {
    let f: Gesvd = unsafe { std::mem::transmute(l.symbol(c"dgesvd_")) };
    let p = m.min(n);
    let mut a = column_major(a, m as usize, n as usize);
    let mut s = vec![0.; p as usize];
    let mut dummy_u = 0.;
    let mut dummy_v = 0.;
    let mut query = 0.;
    let mut info = 0;
    unsafe {
        f(
            c"N".as_ptr(),
            c"N".as_ptr(),
            &m,
            &n,
            a.as_mut_ptr(),
            &m,
            s.as_mut_ptr(),
            &mut dummy_u,
            &1,
            &mut dummy_v,
            &1,
            &mut query,
            &-1,
            &mut info,
        )
    };
    assert_eq!(info, 0);
    let len = query as i32;
    let mut work = vec![0.; len as usize];
    unsafe {
        f(
            c"N".as_ptr(),
            c"N".as_ptr(),
            &m,
            &n,
            a.as_mut_ptr(),
            &m,
            s.as_mut_ptr(),
            &mut dummy_u,
            &1,
            &mut dummy_v,
            &1,
            work.as_mut_ptr(),
            &len,
            &mut info,
        )
    };
    assert_eq!(info, 0);
    s
}
fn lapack_qr(l: &Library, a: &[f64], m: i32, n: i32) -> Vec<f64> {
    let f: Geqp3 = unsafe { std::mem::transmute(l.symbol(c"dgeqp3_")) };
    let p = m.min(n);
    let mut a = column_major(a, m as usize, n as usize);
    let mut jpvt = vec![0; n as usize];
    let mut tau = vec![0.; p as usize];
    let mut query = 0.;
    let mut info = 0;
    unsafe {
        f(
            &m,
            &n,
            a.as_mut_ptr(),
            &m,
            jpvt.as_mut_ptr(),
            tau.as_mut_ptr(),
            &mut query,
            &-1,
            &mut info,
        )
    };
    assert_eq!(info, 0);
    let len = query as i32;
    let mut work = vec![0.; len as usize];
    unsafe {
        f(
            &m,
            &n,
            a.as_mut_ptr(),
            &m,
            jpvt.as_mut_ptr(),
            tau.as_mut_ptr(),
            work.as_mut_ptr(),
            &len,
            &mut info,
        )
    };
    assert_eq!(info, 0);
    (0..p as usize)
        .map(|i| a[i * m as usize + i].abs())
        .collect()
}
fn lapack_lstsq(l: &Library, a: &[f64], b: &[f64], m: i32, n: i32, rcond: f64) -> (Vec<f64>, i32) {
    let f: Gelsd = unsafe { std::mem::transmute(l.symbol(c"dgelsd_")) };
    let p = m.min(n);
    let mut a = column_major(a, m as usize, n as usize);
    let ldb = m.max(n);
    let mut b = b.to_vec();
    b.resize(ldb as usize, 0.);
    let mut s = vec![0.; p as usize];
    let mut iwork = vec![0; 100 * p as usize + 100];
    let mut query = 0.;
    let mut info = 0;
    let mut rank = 0;
    unsafe {
        f(
            &m,
            &n,
            &1,
            a.as_mut_ptr(),
            &m,
            b.as_mut_ptr(),
            &ldb,
            s.as_mut_ptr(),
            &rcond,
            &mut rank,
            &mut query,
            &-1,
            iwork.as_mut_ptr(),
            &mut info,
        )
    };
    assert_eq!(info, 0);
    let len = query as i32;
    let mut work = vec![0.; len as usize];
    unsafe {
        f(
            &m,
            &n,
            &1,
            a.as_mut_ptr(),
            &m,
            b.as_mut_ptr(),
            &ldb,
            s.as_mut_ptr(),
            &rcond,
            &mut rank,
            work.as_mut_ptr(),
            &len,
            iwork.as_mut_ptr(),
            &mut info,
        )
    };
    assert_eq!(info, 0);
    b.truncate(n as usize);
    (b, rank)
}
#[test]
#[ignore = "requires actual system liblapack.so.3 (LP64)"]
fn actual_lapack_svd_qr_min_norm_comparison() {
    let l = Library::open();
    let mut state = 1933_u64;
    let mut max_svd = 0.0_f64;
    let mut max_qr = 0.0_f64;
    let mut max_lstsq = 0.0_f64;
    let mut samples = 0;
    let rcond = 1e-12;
    for m in 1..=9 {
        for n in 1..=8 {
            for rank_deficient in [false, true] {
                for factor in [1., 1e-200, 1e200] {
                    let mut a: Vec<_> = (0..m * n)
                        .map(|_| {
                            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                            f64::from((state >> 32) as i32) / f64::from(i32::MAX) * factor
                        })
                        .collect();
                    if rank_deficient && n > 1 {
                        for i in 0..m {
                            a[i * n + n - 1] = 2. * a[i * n];
                        }
                    }
                    let t = Tensor::from_f64(a.clone(), &[m, n]).unwrap();
                    let options = SvdOptions {
                        rank_tolerance: Tolerance {
                            absolute: 0.,
                            relative: rcond,
                        },
                        ..Default::default()
                    };
                    let svd = Svd::factor(&t, options).unwrap();
                    let s = lapack_svd(&l, &a, m as i32, n as i32);
                    for (&x, &y) in svd.singular_values().iter().zip(&s) {
                        max_svd = max_svd.max((x / factor - y / factor).abs());
                    }
                    let qr = PivotedQr::factor(&t, options.rank_tolerance).unwrap();
                    let r = qr.r().unwrap().to_vec_f64().unwrap();
                    let reference = lapack_qr(&l, &a, m as i32, n as i32);
                    for (i, &y) in reference.iter().enumerate() {
                        max_qr = max_qr.max((r[i * n + i].abs() / factor - y / factor).abs());
                    }
                    let b: Vec<_> = (0..m)
                        .map(|i| ((i + 1) as f64 / m as f64) * factor)
                        .collect();
                    let x = svd
                        .least_squares_min_norm(&Tensor::from_f64(b.clone(), &[m]).unwrap())
                        .unwrap()
                        .to_vec_f64()
                        .unwrap();
                    let (reference, rank) = lapack_lstsq(&l, &a, &b, m as i32, n as i32, rcond);
                    assert_eq!(svd.rank(), rank as usize);
                    for (&x, &y) in x.iter().zip(&reference) {
                        max_lstsq = max_lstsq.max((x - y).abs() / (1. + y.abs()));
                    }
                    samples += 1;
                }
            }
        }
    }
    eprintln!("{samples} actual LAPACK dgesvd/dgeqp3/dgelsd matched matrix cases; scaled max sigma={max_svd:e}, R diag={max_qr:e}, minimum norm relative={max_lstsq:e}");
    assert!(max_svd < 1e-12);
    assert!(max_qr < 1e-12);
    assert!(max_lstsq < 1e-9);
}
