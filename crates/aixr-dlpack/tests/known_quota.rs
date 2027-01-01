//! Isolated producer registry lifetime and aggregate quota test. Other
//! integration test binaries have a separate registry/process.
use aixr_dlpack::*;
#[test]
fn actual_managed_allocation_quota_released() {
    let mut allocations = Vec::new();
    let limits = ImportLimits::default();
    for _ in 0..4096 {
        allocations.push(allocate_versioned_cpu(&[2, 2], DLPackDType::U8, limits).unwrap());
    }
    let failure = allocate_versioned_cpu(&[2, 2], DLPackDType::U8, limits);
    assert!(matches!(failure,Err(e) if e.kind==ErrorKind::Limit));
    let old = allocations.pop().unwrap();
    drop(old);
    allocations.push(allocate_versioned_cpu(&[2, 2], DLPackDType::U8, limits).unwrap());
    drop(allocations);
    let mut next = allocate_versioned_cpu(&[2, 2], DLPackDType::U8, limits)
        .unwrap()
        .into_raw();
    let mut h = DlHandle::default();
    unsafe {
        assert_eq!(aixr_dlpack_import_self_allocated(&mut next, 0, &mut h), 0);
        assert!(next.is_null());
    }
    assert_eq!(aixr_dlpack_tensor_release(h), 0);
}
