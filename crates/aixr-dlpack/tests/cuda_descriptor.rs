// SPDX-License-Identifier: AGPL-3.0-only
use aixr_dlpack::{
    abi::*, plan_cuda_f32_descriptor, DLPackDType, ErrorKind, ImportLimits, StrideConvention,
};
fn descriptor(shape: &mut [i64], strides: &mut [i64]) -> DLTensor {
    DLTensor {
        // Numeric address for metadata-only validation, never dereferenced.
        data: 0x1000usize as *mut std::ffi::c_void,
        dtype: DLPackDType::F32.abi(),
        device: DLDevice {
            device_type: K_DL_CUDA,
            device_id: 2,
        },
        ndim: shape.len() as i32,
        shape: shape.as_mut_ptr(),
        strides: strides.as_mut_ptr(),
        byte_offset: 0,
    }
}
fn plan(d: &DLTensor, bytes: usize) -> aixr_dlpack::Result<aixr_dlpack::CudaF32DescriptorPlan> {
    // SAFETY: shape and strides arrays in test fixtures remain live.
    unsafe {
        plan_cuda_f32_descriptor(
            d,
            2,
            bytes,
            StrideConvention::Explicit,
            ImportLimits::default(),
        )
    }
}
#[test]
fn cuda_descriptor_bounds_and_layout_contract() {
    let (mut shape, mut strides) = ([2, 3], [3, 1]);
    let mut d = descriptor(&mut shape, &mut strides);
    d.byte_offset = 8;
    let result = plan(&d, 32).unwrap();
    assert_eq!(result.device_address, 0x1008);
    assert_eq!(result.view.logical_bytes, 24);
    assert_eq!(plan(&d, 31).unwrap_err().kind, ErrorKind::Bounds);
    d.byte_offset = 1;
    assert_eq!(plan(&d, 64).unwrap_err().kind, ErrorKind::Alignment);
    d.byte_offset = 0;
    strides[0] = 4;
    assert_eq!(plan(&d, 64).unwrap_err().kind, ErrorKind::InvalidStride);
    strides[0] = -3;
    assert_eq!(plan(&d, 64).unwrap_err().kind, ErrorKind::InvalidStride);
    strides[0] = 3;
    d.dtype = DLPackDType::F64.abi();
    assert_eq!(plan(&d, 64).unwrap_err().kind, ErrorKind::UnsupportedDType);
    d.dtype = DLPackDType::F32.abi();
    d.device.device_type = K_DL_CPU;
    assert_eq!(plan(&d, 32).unwrap_err().kind, ErrorKind::UnsupportedDevice);
    d.device.device_type = K_DL_CUDA;
    d.device.device_id = 1;
    assert_eq!(plan(&d, 32).unwrap_err().kind, ErrorKind::UnsupportedDevice);
    d.device.device_id = 2;
    d.strides = std::ptr::null_mut();
    assert_eq!(plan(&d, 32).unwrap_err().kind, ErrorKind::InvalidStride);
    assert_eq!(
        unsafe {
            plan_cuda_f32_descriptor(
                &d,
                2,
                32,
                StrideConvention::AllowNullCompact,
                ImportLimits::default(),
            )
        }
        .unwrap()
        .view
        .logical_bytes,
        24
    );
    d.strides = strides.as_mut_ptr();
    d.data = (usize::MAX - 3) as *mut std::ffi::c_void;
    assert_eq!(plan(&d, 32).unwrap_err().kind, ErrorKind::Overflow);
}
#[test]
fn cuda_descriptor_scalar_singleton_empty_and_limits() {
    let (mut shape, mut strides) = ([2, 1, 3], [3, -999, 1]);
    let mut d = descriptor(&mut shape, &mut strides);
    assert_eq!(plan(&d, 24).unwrap().view.elements, 6);
    let limits = ImportLimits {
        max_elements: 5,
        ..Default::default()
    };
    assert_eq!(
        unsafe { plan_cuda_f32_descriptor(&d, 2, 24, StrideConvention::Explicit, limits) }
            .unwrap_err()
            .kind,
        ErrorKind::Limit
    );
    shape[0] = 0;
    d.shape = shape.as_mut_ptr();
    d.data = std::ptr::null_mut();
    assert_eq!(plan(&d, 0).unwrap().device_address, 0);
    d.byte_offset = 4;
    assert_eq!(plan(&d, 4).unwrap_err().kind, ErrorKind::Bounds);
    d.ndim = -1;
    assert_eq!(plan(&d, 0).unwrap_err().kind, ErrorKind::InvalidRank);
    d.ndim = 0;
    d.byte_offset = 0;
    d.shape = std::ptr::null_mut();
    d.strides = std::ptr::null_mut();
    d.data = 0x1000usize as *mut std::ffi::c_void;
    assert_eq!(plan(&d, 4).unwrap().view.elements, 1);
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires actual NVIDIA CUDA driver and hardware"]
fn cuda_scoped_loan_and_same_context_d2d_copy() {
    use aixr_cuda::{Buffer, Limits, Session};
    use aixr_dlpack::{import_versioned_cuda_copy, with_cuda_f32_descriptor};
    use std::sync::atomic::{AtomicUsize, Ordering};
    static RELEASES: AtomicUsize = AtomicUsize::new(0);
    struct Producer {
        buffer: Buffer,
        shape: Vec<i64>,
        strides: Vec<i64>,
    }
    unsafe extern "C" fn release(ptr: *mut DLManagedTensorVersioned) {
        // SAFETY: fixture constructs one Box per object on this thread.
        let object = unsafe { Box::from_raw(ptr) };
        let owner = unsafe { Box::from_raw(object.manager_ctx.cast::<Producer>()) };
        drop(owner.buffer);
        drop(owner.shape);
        drop(owner.strides);
        RELEASES.fetch_add(1, Ordering::SeqCst);
    }
    let s = Session::new(0, Limits::default()).expect("actual CUDA device 0");
    let buffer = s.upload(&[1., 2., 3., 7.]).unwrap();
    let before = s.live_device_bytes();
    unsafe {
        with_cuda_f32_descriptor(&s, &buffer, &[2, 2], ImportLimits::default(), |loan| {
            assert_eq!(loan.flags(), FLAG_READ_ONLY);
            assert_eq!(loan.tensor().device.device_type, K_DL_CUDA);
            assert_eq!(loan.tensor().device.device_id, s.info().ordinal);
            let plan = plan_cuda_f32_descriptor(
                loan.tensor(),
                s.info().ordinal,
                buffer.bytes(),
                StrideConvention::Explicit,
                ImportLimits::default(),
            )?;
            assert_eq!(plan.device_address, buffer.device_address());
            Ok(())
        })
    }
    .unwrap();
    assert_eq!(s.live_device_bytes(), before);
    let address = unsafe { s.synchronized_device_address(&buffer) }.unwrap();
    let mut producer = Box::new(Producer {
        buffer,
        shape: vec![2, 2],
        strides: vec![2, 1],
    });
    let descriptor = DLTensor {
        data: usize::try_from(address).unwrap() as *mut std::ffi::c_void,
        device: DLDevice {
            device_type: K_DL_CUDA,
            device_id: s.info().ordinal,
        },
        ndim: 2,
        dtype: DLPackDType::F32.abi(),
        shape: producer.shape.as_mut_ptr(),
        strides: producer.strides.as_mut_ptr(),
        byte_offset: 0,
    };
    let token = Box::into_raw(Box::new(DLManagedTensorVersioned {
        version: DLPackVersion { major: 1, minor: 4 },
        flags: FLAG_READ_ONLY,
        dl_tensor: descriptor,
        manager_ctx: Box::into_raw(producer).cast(),
        deleter: Some(release),
    }));
    let releases = RELEASES.load(Ordering::SeqCst);
    let (copied, shape) =
        unsafe { import_versioned_cuda_copy(&s, token, 16, ImportLimits::default()) }.unwrap();
    assert_eq!(shape, [2, 2]);
    assert_eq!(RELEASES.load(Ordering::SeqCst), releases + 1);
    assert_eq!(s.live_device_bytes(), copied.bytes());
    assert_eq!(s.download(&copied).unwrap(), [1., 2., 3., 7.]);
}
