//! Foreign managed ownership is consumed into a scoped guard; actual data is copied.
use crate::{
    abi::*,
    error::{err, ErrorKind as K, Result},
    layout::{plan_descriptor, ImportLimits, StrideConvention},
    pointers,
};
use aixr_core::{DType, Tensor};
use std::ptr;

pub struct LegacyOwner {
    ptr: *mut DLManagedTensor,
    deleter: Option<LegacyDeleter>,
}
pub struct VersionedOwner {
    ptr: *mut DLManagedTensorVersioned,
    version: DLPackVersion,
    deleter: Option<VersionedDeleter>,
}
impl LegacyOwner {
    /// Take exactly one ownership token from a producer. If this fails pointer
    /// validation, ownership was not acquired and no callback is attempted.
    ///
    /// # Safety
    /// ptr must be a live producer-owned managed descriptor and its deleter must
    /// be NULL or a valid, non-unwinding callback. Ownership is unique on success.
    pub unsafe fn take(ptr: *mut DLManagedTensor) -> Result<Self> {
        pointers::check(ptr.cast_const(), 1)?;
        // SAFETY: producer guarantees valid legacy descriptor layout.
        let deleter = unsafe { ptr::addr_of!((*ptr).deleter).read() };
        Ok(Self { ptr, deleter })
    }
    /// Copy a tensor while the producer allocation is retained by this owner.
    ///
    /// # Safety
    /// Caller guarantees actual initialized readable metadata/data throughout the
    /// copy; backing_bytes is the real available extent from dl_tensor.data.
    pub unsafe fn copy_tensor(&self, backing_bytes: usize, limits: ImportLimits) -> Result<Tensor> {
        let desc = unsafe { ptr::addr_of!((*self.ptr).dl_tensor).read() };
        unsafe {
            copy_borrowed(
                &desc,
                backing_bytes,
                StrideConvention::AllowNullCompact,
                limits,
            )
        }
    }
}
impl Drop for LegacyOwner {
    fn drop(&mut self) {
        if let Some(f) = self.deleter.take() {
            // SAFETY: ownership token was acquired exactly once and callback valid.
            unsafe { f(self.ptr) };
        }
    }
}
impl VersionedOwner {
    /// Acquire the stable prefix only. Unknown major ABI must still have its
    /// original deleter called, without inspecting flags or tensor fields.
    ///
    /// # Safety
    /// ptr points to a live uniquely owned versioned managed descriptor with the
    /// stable prefix and a valid non-unwinding callback (or NULL).
    pub unsafe fn take(ptr: *mut DLManagedTensorVersioned) -> Result<Self> {
        let prefix = ptr.cast::<VersionedPrefix>();
        pointers::check(prefix.cast_const(), 1)?;
        // Read only version/deleter, not manager_ctx, flags or DLTensor.
        let version = unsafe { ptr::addr_of!((*prefix).version).read() };
        let deleter = unsafe { ptr::addr_of!((*prefix).deleter).read() };
        Ok(Self {
            ptr,
            version,
            deleter,
        })
    }
    pub fn version(&self) -> DLPackVersion {
        self.version
    }
    /// # Safety
    /// Caller guarantees true available backing extent, initialized metadata and
    /// readable data for every addressed element while the owner holds it.
    pub unsafe fn copy_tensor(&self, backing_bytes: usize, limits: ImportLimits) -> Result<Tensor> {
        let v = self.version;
        if v.major != DLPACK_MAJOR || v.minor > DLPACK_MINOR {
            return Err(err(K::UnsupportedVersion, "unsupported DLPack version"));
        }
        pointers::check(self.ptr.cast_const(), 1)?;
        // Only now is the full versioned data layout known.
        let flags = unsafe { ptr::addr_of!((*self.ptr).flags).read() };
        if flags & !(FLAG_READ_ONLY | FLAG_IS_COPIED) != 0 {
            return Err(err(
                K::UnsupportedFlags,
                "unknown or unsupported subbyte/padding flags",
            ));
        }
        let desc = unsafe { ptr::addr_of!((*self.ptr).dl_tensor).read() };
        let convention = if v.minor < 2 {
            StrideConvention::AllowNullCompact
        } else {
            StrideConvention::Explicit
        };
        unsafe { copy_borrowed(&desc, backing_bytes, convention, limits) }
    }
}
impl Drop for VersionedOwner {
    fn drop(&mut self) {
        if let Some(f) = self.deleter.take() {
            unsafe { f(self.ptr) }
        }
    }
}
/// Copy a plain borrowed CPU descriptor. Does not call a producer deleter.
///
/// # Safety
/// Caller guarantees descriptor arrays, true byte extent and initialization, and
/// no concurrent mutation/free while reading. The checked extent cannot prove
/// actual allocation ownership or pointer provenance.
pub unsafe fn copy_borrowed(
    desc: &DLTensor,
    backing_bytes: usize,
    convention: StrideConvention,
    limits: ImportLimits,
) -> Result<Tensor> {
    let plan = unsafe { plan_descriptor(desc, backing_bytes, convention, limits) }?;
    match plan.dtype {
        DType::F32 => {
            let mut data = Vec::<f32>::new();
            data.try_reserve_exact(plan.elements)
                .map_err(|_| err(K::Allocation, "F32 copy allocation failed"))?;
            for i in 0..plan.elements {
                let offset = plan.offset_of(i)?;
                // SAFETY: independently checked signed-stride address lies within
                // caller-guaranteed readable allocation. Unaligned reads supported.
                data.push(unsafe {
                    desc.data
                        .cast::<u8>()
                        .add(offset)
                        .cast::<f32>()
                        .read_unaligned()
                });
            }
            Tensor::from_f32(data, &plan.shape).map_err(Into::into)
        }
        DType::F64 => {
            let mut data = Vec::<f64>::new();
            data.try_reserve_exact(plan.elements)
                .map_err(|_| err(K::Allocation, "F64 copy allocation failed"))?;
            for i in 0..plan.elements {
                let offset = plan.offset_of(i)?;
                data.push(unsafe {
                    desc.data
                        .cast::<u8>()
                        .add(offset)
                        .cast::<f64>()
                        .read_unaligned()
                });
            }
            Tensor::from_f64(data, &plan.shape).map_err(Into::into)
        }
    }
}
/// Acquire and consume the legacy token, invoking its deleter exactly once
/// after a successful copy or any later rejection.
///
/// # Safety
/// Same obligations as LegacyOwner::take and copy_tensor.
pub unsafe fn import_legacy_copy(
    ptr: *mut DLManagedTensor,
    backing_bytes: usize,
    limits: ImportLimits,
) -> Result<Tensor> {
    let owner = unsafe { LegacyOwner::take(ptr) }?;
    unsafe { owner.copy_tensor(backing_bytes, limits) }
}
/// Acquire and consume a versioned token including on unsupported ABI major.
///
/// # Safety
/// Same obligations as VersionedOwner::take and copy_tensor.
pub unsafe fn import_versioned_copy(
    ptr: *mut DLManagedTensorVersioned,
    backing_bytes: usize,
    limits: ImportLimits,
) -> Result<Tensor> {
    let owner = unsafe { VersionedOwner::take(ptr) }?;
    unsafe { owner.copy_tensor(backing_bytes, limits) }
}
