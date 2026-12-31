use aixr_core::{DType, Tensor};
use aixr_dlpack::{abi::*, *};
use std::{
    ffi::c_void,
    ptr,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};
fn f32type() -> DLDataType {
    DLDataType {
        code: K_DL_FLOAT,
        bits: 32,
        lanes: 1,
    }
}
fn f64type() -> DLDataType {
    DLDataType {
        code: K_DL_FLOAT,
        bits: 64,
        lanes: 1,
    }
}
fn bytes32(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
fn bytes64(data: &[f64]) -> Vec<u8> {
    data.iter().flat_map(|x| x.to_ne_bytes()).collect()
}
struct Foreign {
    data: Vec<u8>,
    shape: Vec<i64>,
    strides: Option<Vec<i64>>,
    calls: Arc<AtomicUsize>,
}
impl Foreign {
    fn desc(&mut self, dtype: DLDataType, offset: u64) -> DLTensor {
        DLTensor {
            data: if self.data.is_empty() {
                ptr::null_mut()
            } else {
                self.data.as_mut_ptr().cast()
            },
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim: self.shape.len() as i32,
            dtype,
            shape: if self.shape.is_empty() {
                ptr::null_mut()
            } else {
                self.shape.as_mut_ptr()
            },
            strides: self
                .strides
                .as_mut()
                .map_or(ptr::null_mut(), |x| x.as_mut_ptr()),
            byte_offset: offset,
        }
    }
}
unsafe extern "C" fn delete_legacy(this: *mut DLManagedTensor) {
    let object = unsafe { Box::from_raw(this) };
    let state = unsafe { Box::from_raw(object.manager_ctx.cast::<Foreign>()) };
    state.calls.fetch_add(1, Ordering::SeqCst);
}
unsafe extern "C" fn delete_versioned(this: *mut DLManagedTensorVersioned) {
    let object = unsafe { Box::from_raw(this) };
    let state = unsafe { Box::from_raw(object.manager_ctx.cast::<Foreign>()) };
    state.calls.fetch_add(1, Ordering::SeqCst);
}
fn legacy(
    data: Vec<u8>,
    shape: Vec<i64>,
    strides: Option<Vec<i64>>,
    dtype: DLDataType,
    offset: u64,
) -> (*mut DLManagedTensor, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut state = Box::new(Foreign {
        data,
        shape,
        strides,
        calls: calls.clone(),
    });
    let dl_tensor = state.desc(dtype, offset);
    (
        Box::into_raw(Box::new(DLManagedTensor {
            dl_tensor,
            manager_ctx: Box::into_raw(state).cast(),
            deleter: Some(delete_legacy),
        })),
        calls,
    )
}
fn versioned(
    data: Vec<u8>,
    shape: Vec<i64>,
    strides: Option<Vec<i64>>,
    dtype: DLDataType,
    offset: u64,
    minor: u32,
    flags: u64,
) -> (*mut DLManagedTensorVersioned, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut state = Box::new(Foreign {
        data,
        shape,
        strides,
        calls: calls.clone(),
    });
    let dl_tensor = state.desc(dtype, offset);
    (
        Box::into_raw(Box::new(DLManagedTensorVersioned {
            version: DLPackVersion { major: 1, minor },
            dl_tensor,
            manager_ctx: Box::into_raw(state).cast(),
            flags,
            deleter: Some(delete_versioned),
        })),
        calls,
    )
}
fn once(c: &AtomicUsize) {
    assert_eq!(c.load(Ordering::SeqCst), 1);
}
#[test]
fn legacy_null_stride_import_producer_freed_once_and_native_values_independent() {
    let (p, c) = legacy(bytes32(&[1., 2., 3., 4.]), vec![2, 2], None, f32type(), 0);
    let t = unsafe { import_legacy_copy(p, 16, ImportLimits::default()) }.unwrap();
    once(&c);
    assert_eq!(t.shape(), [2, 2]);
    assert_eq!(t.to_vec_f32().unwrap(), [1., 2., 3., 4.]);
    let sum = aixr_core::ops::add(&t, &t).unwrap();
    assert_eq!(sum.to_vec_f32().unwrap(), [2., 4., 6., 8.]);
}
#[test]
fn negative_stride_valid_offset_native_math() {
    let (p, c) = versioned(
        bytes32(&[1., 2., 3., 4., 5., 6.]),
        vec![2, 3],
        Some(vec![3, -1]),
        f32type(),
        8,
        4,
        FLAG_READ_ONLY,
    );
    let t = unsafe { import_versioned_copy(p, 24, ImportLimits::default()) }.unwrap();
    once(&c);
    assert_eq!(t.to_vec_f32().unwrap(), [3., 2., 1., 6., 5., 4.]);
}
#[test]
fn strided_transpose_and_zero_stride_broadcast_copy() {
    let (p, c) = versioned(
        bytes32(&[1., 2., 3., 4., 5., 6.]),
        vec![3, 2],
        Some(vec![1, 3]),
        f32type(),
        0,
        4,
        0,
    );
    let t = unsafe { import_versioned_copy(p, 24, ImportLimits::default()) }.unwrap();
    once(&c);
    assert_eq!(t.to_vec_f32().unwrap(), [1., 4., 2., 5., 3., 6.]);
    let (p, c) = versioned(
        bytes32(&[8., 9., 10.]),
        vec![2, 3],
        Some(vec![0, 1]),
        f32type(),
        0,
        4,
        0,
    );
    let t = unsafe { import_versioned_copy(p, 12, ImportLimits::default()) }.unwrap();
    once(&c);
    assert_eq!(t.to_vec_f32().unwrap(), [8., 9., 10., 8., 9., 10.]);
}
#[test]
fn f64_unaligned_byte_offset_preserves_native_bits() {
    let mut data = vec![0xA5];
    data.extend(bytes64(&[
        -0.0,
        1.25,
        f64::from_bits(0x7ff8_0000_0000_1234),
    ]));
    let (p, c) = versioned(
        data,
        vec![3],
        Some(vec![1]),
        f64type(),
        1,
        4,
        FLAG_IS_COPIED,
    );
    let t = unsafe { import_versioned_copy(p, 25, ImportLimits::default()) }.unwrap();
    once(&c);
    let v = t.to_vec_f64().unwrap();
    assert_eq!(v[0].to_bits(), (-0.0f64).to_bits());
    assert_eq!(v[1], 1.25);
    assert_eq!(v[2].to_bits(), 0x7ff8_0000_0000_1234);
}
#[test]
fn negative_out_of_range_and_gapped_span_fail_before_data_read() {
    let (p, c) = versioned(
        bytes32(&[1., 2., 3.]),
        vec![3],
        Some(vec![-1]),
        f32type(),
        0,
        4,
        0,
    );
    assert_eq!(
        unsafe { import_versioned_copy(p, 12, ImportLimits::default()) }
            .unwrap_err()
            .kind,
        ErrorKind::Bounds
    );
    once(&c);
    let (p, c) = legacy(bytes32(&[1., 2., 3.]), vec![2], Some(vec![3]), f32type(), 0);
    assert_eq!(
        unsafe { import_legacy_copy(p, 12, ImportLimits::default()) }
            .unwrap_err()
            .kind,
        ErrorKind::Bounds
    );
    once(&c);
    let (p, c) = legacy(bytes32(&[1., 2., 3.]), vec![2], Some(vec![1]), f32type(), 8);
    assert_eq!(
        unsafe { import_legacy_copy(p, 12, ImportLimits::default()) }
            .unwrap_err()
            .kind,
        ErrorKind::Bounds
    );
    once(&c);
}
#[test]
fn versioned_stride_revision_and_flag_semantics() {
    let (p, c) = versioned(bytes32(&[1., 2.]), vec![2], None, f32type(), 0, 1, 0);
    assert_eq!(
        unsafe { import_versioned_copy(p, 8, ImportLimits::default()) }
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        [1., 2.]
    );
    once(&c);
    let (p, c) = versioned(bytes32(&[1., 2.]), vec![2], None, f32type(), 0, 2, 0);
    assert_eq!(
        unsafe { import_versioned_copy(p, 8, ImportLimits::default()) }
            .unwrap_err()
            .kind,
        ErrorKind::InvalidStride
    );
    once(&c);
    for flag in [FLAG_SUBBYTE_PADDED, 1u64 << 63] {
        let (p, c) = versioned(
            bytes32(&[1.]),
            vec![1],
            Some(vec![1]),
            f32type(),
            0,
            4,
            flag,
        );
        assert_eq!(
            unsafe { import_versioned_copy(p, 4, ImportLimits::default()) }
                .unwrap_err()
                .kind,
            ErrorKind::UnsupportedFlags
        );
        once(&c);
    }
}
#[repr(C)]
struct PrefixOnly {
    version: DLPackVersion,
    manager_ctx: *mut c_void,
    deleter: Option<VersionedDeleter>,
}
unsafe extern "C" fn delete_prefix(p: *mut DLManagedTensorVersioned) {
    let prefix = unsafe { Box::from_raw(p.cast::<PrefixOnly>()) };
    let c = unsafe { Box::from_raw(prefix.manager_ctx.cast::<Arc<AtomicUsize>>()) };
    c.fetch_add(1, Ordering::SeqCst);
}
#[test]
fn unknown_major_only_stable_prefix_is_read_and_deleter_once() {
    let c = Arc::new(AtomicUsize::new(0));
    let p = Box::into_raw(Box::new(PrefixOnly {
        version: DLPackVersion {
            major: 99,
            minor: 0,
        },
        manager_ctx: Box::into_raw(Box::new(c.clone())).cast(),
        deleter: Some(delete_prefix),
    }));
    assert_eq!(
        unsafe { import_versioned_copy(p.cast(), 0, ImportLimits::default()) }
            .unwrap_err()
            .kind,
        ErrorKind::UnsupportedVersion
    );
    once(&c);
    let (p, c) = versioned(bytes32(&[1.]), vec![1], Some(vec![1]), f32type(), 0, 5, 0);
    assert_eq!(
        unsafe { import_versioned_copy(p, 4, ImportLimits::default()) }
            .unwrap_err()
            .kind,
        ErrorKind::UnsupportedVersion
    );
    once(&c);
}
#[test]
fn invalid_shape_dtype_gpu_and_rank_call_deleter_without_copy() {
    let (p, c) = legacy(bytes32(&[1.]), vec![-1], None, f32type(), 0);
    assert_eq!(
        unsafe { import_legacy_copy(p, 4, ImportLimits::default()) }
            .unwrap_err()
            .kind,
        ErrorKind::InvalidShape
    );
    once(&c);
    let (p, c) = legacy(
        bytes32(&[1.]),
        vec![1],
        None,
        DLDataType {
            code: 2,
            bits: 16,
            lanes: 1,
        },
        0,
    );
    assert_eq!(
        unsafe { import_legacy_copy(p, 4, ImportLimits::default()) }
            .unwrap_err()
            .kind,
        ErrorKind::UnsupportedDType
    );
    once(&c);
    let (p, c) = legacy(bytes32(&[1.]), vec![1], None, f32type(), 0);
    unsafe {
        (*p).dl_tensor.device.device_type = 7;
        (*p).dl_tensor.data = ptr::without_provenance_mut::<c_void>(1);
        (*p).dl_tensor.shape = ptr::null_mut();
    }
    assert_eq!(
        unsafe { import_legacy_copy(p, 4, ImportLimits::default()) }
            .unwrap_err()
            .kind,
        ErrorKind::UnsupportedDevice
    );
    once(&c);
    let (p, c) = legacy(bytes32(&[1.]), vec![1], None, f32type(), 0);
    unsafe {
        (*p).dl_tensor.ndim = -1;
    }
    assert_eq!(
        unsafe { import_legacy_copy(p, 4, ImportLimits::default()) }
            .unwrap_err()
            .kind,
        ErrorKind::InvalidRank
    );
    once(&c);
}
#[test]
fn empty_scalar_and_null_deleter() {
    let (p, c) = versioned(vec![], vec![0, 3], Some(vec![3, 1]), f32type(), 0, 4, 0);
    let t = unsafe { import_versioned_copy(p, 0, ImportLimits::default()) }.unwrap();
    once(&c);
    assert_eq!(t.numel(), 0);
    assert_eq!(t.shape(), [0, 3]);
    let mut scalar = 42f64;
    let mut obj = DLManagedTensor {
        dl_tensor: DLTensor {
            data: (&mut scalar as *mut f64).cast(),
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim: 0,
            dtype: f64type(),
            shape: ptr::null_mut(),
            strides: ptr::null_mut(),
            byte_offset: 0,
        },
        manager_ctx: ptr::null_mut(),
        deleter: None,
    };
    let t = unsafe { import_legacy_copy(&mut obj, 8, ImportLimits::default()) }.unwrap();
    assert_eq!(t.to_vec_f64().unwrap(), [42.]);
    assert!(t.shape().is_empty());
}
#[test]
fn pure_layout_bounds_limits_overflow_and_offsets() {
    let l = ImportLimits::default();
    let p = ViewPlan::new(vec![2, 3], vec![3, -1], DType::F32, 8, 24, l).unwrap();
    assert_eq!(p.min_byte, 0);
    assert_eq!(p.max_end, 24);
    assert_eq!(
        (0..6).map(|i| p.offset_of(i).unwrap()).collect::<Vec<_>>(),
        [8, 4, 0, 20, 16, 12]
    );
    assert!(p.offset_of(6).is_err());
    assert_eq!(
        ViewPlan::new(
            vec![2],
            vec![1024],
            DType::F32,
            0,
            4100,
            ImportLimits {
                max_touched_span_bytes: 100,
                ..l
            }
        )
        .unwrap_err()
        .kind,
        ErrorKind::Limit
    );
    assert!(ViewPlan::new(
        vec![i64::MAX as usize, 3],
        vec![1, 1],
        DType::F64,
        0,
        usize::MAX,
        l
    )
    .is_err());
    assert_eq!(
        ViewPlan::new(vec![3], vec![i64::MIN], DType::F32, 0, usize::MAX, l)
            .unwrap_err()
            .kind,
        ErrorKind::Bounds
    );
}
#[test]
fn native_export_aligned_copy_mutable_without_affecting_original_and_roundtrip() {
    let t = Tensor::from_f32(vec![1., 2., 3., 4.], &[2, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let export = export_versioned_copy(&t, ImportLimits::default()).unwrap();
    let p = export.as_ptr();
    unsafe {
        assert_eq!((*p).version, DLPackVersion { major: 1, minor: 4 });
        assert_eq!((*p).flags, FLAG_IS_COPIED);
        let d = (*p).dl_tensor;
        assert_eq!(d.data as usize % 256, 0);
        assert_eq!(std::slice::from_raw_parts(d.shape, 2), [2, 2]);
        assert_eq!(std::slice::from_raw_parts(d.strides, 2), [2, 1]);
        d.data.cast::<f32>().write(99.);
    }
    assert_eq!(t.to_vec_f32().unwrap(), [1., 3., 2., 4.]);
    drop(t);
    let result =
        unsafe { import_versioned_copy(export.into_raw(), 16, ImportLimits::default()) }.unwrap();
    assert_eq!(result.to_vec_f32().unwrap(), [99., 3., 2., 4.]);
}
#[test]
fn legacy_export_and_empty_export_return_real_owned_descriptors() {
    let t = Tensor::from_f64(vec![6.5, 7.25], &[2]).unwrap();
    let export = export_legacy_copy(&t, ImportLimits::default()).unwrap();
    drop(t);
    let r = unsafe { import_legacy_copy(export.into_raw(), 16, ImportLimits::default()) }.unwrap();
    assert_eq!(r.to_vec_f64().unwrap(), [6.5, 7.25]);
    let t = Tensor::zeros(&[0, 2], DType::F64).unwrap();
    let ex = export_versioned_copy(&t, ImportLimits::default()).unwrap();
    unsafe {
        assert!((*ex.as_ptr()).dl_tensor.data.is_null());
        assert!(!(*ex.as_ptr()).dl_tensor.strides.is_null());
    }
    drop(ex);
}
#[test]
fn c_slots_consumed_once_on_success_error_and_not_on_preflight_failure() {
    let (mut p, c) = legacy(bytes32(&[1., 2.]), vec![2], None, f32type(), 0);
    assert_eq!(
        unsafe { aixr_dlpack_import_legacy_copy(&mut p, 8, ptr::null_mut()) },
        ErrorKind::Null as i32
    );
    assert!(!p.is_null());
    assert_eq!(c.load(Ordering::SeqCst), 0);
    let mut handle = DlHandle::default();
    assert_eq!(
        unsafe { aixr_dlpack_import_legacy_copy(&mut p, 8, &mut handle) },
        0
    );
    once(&c);
    assert!(p.is_null());
    assert_eq!(unsafe { aixr_dlpack_release_legacy(&mut p) }, 0);
    once(&c);
    let mut ex = ptr::null_mut();
    assert_eq!(
        unsafe { aixr_dlpack_export_versioned_copy(handle, &mut ex) },
        0
    );
    assert_eq!(aixr_dlpack_tensor_release(handle), 0);
    assert_eq!(
        aixr_dlpack_tensor_release(handle),
        ErrorKind::InvalidHandle as i32
    );
    assert_eq!(unsafe { aixr_dlpack_release_versioned(&mut ex) }, 0);
    assert!(ex.is_null());
    assert_eq!(unsafe { aixr_dlpack_release_versioned(&mut ex) }, 0);
    let (mut p, c) = legacy(bytes32(&[1.]), vec![5], None, f32type(), 0);
    let mut out = DlHandle { token: 123 };
    assert_eq!(
        unsafe { aixr_dlpack_import_legacy_copy(&mut p, 4, &mut out) },
        ErrorKind::Bounds as i32
    );
    assert!(p.is_null());
    once(&c);
    assert_eq!(out.token, 123);
}
