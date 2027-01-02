// SPDX-License-Identifier: AGPL-3.0-only
//! Thread-affine CUDA exchange. Scoped read-only descriptor loans retain the
//! actual native buffer on its creating thread. There is no transferable
//! managed CUDA export/deleter because its CUDA context is !Send/!Sync.
use crate::{
    abi::*,
    cuda_descriptor::cuda_metadata,
    error::{err, ErrorKind as K, Result},
    plan_cuda_f32_descriptor, DLPackDType, ImportLimits, VersionedOwner,
};
use aixr_cuda::{Buffer, Session};
use std::{
    marker::PhantomData,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
};

fn native(e: aixr_cuda::Error) -> crate::Error {
    crate::Error::new(K::Native, e.to_string())
}

/// Versioned read-only metadata for a *borrowed* CUDA DLTensor, not a managed
/// token. Metadata arrays and buffer are valid only during the callback.
/// No foreign deleter is supplied; ownership remains with AixrTensor.
pub struct CudaReadOnlyDescriptor<'a> {
    tensor: DLTensor,
    _borrow: PhantomData<&'a Buffer>,
}
impl CudaReadOnlyDescriptor<'_> {
    pub fn tensor(&self) -> &DLTensor {
        &self.tensor
    }
    pub const fn version(&self) -> DLPackVersion {
        DLPackVersion {
            major: DLPACK_MAJOR,
            minor: DLPACK_MINOR,
        }
    }
    pub const fn flags(&self) -> u64 {
        FLAG_READ_ONLY
    }
}

/// Borrow the actual native contiguous F32 CUDA allocation for synchronous
/// read-only use on the creating thread. Producer context is synchronized
/// before descriptor publication and again after callback (including panic).
/// A full-buffer copy, host staging and a transferred ownership token are
/// deliberately not implemented in this interface.
///
/// # Safety
/// Callback must obey read-only and CUDA context rules, must neither mutate
/// nor free the device address or metadata arrays, and must not retain
/// descriptor or pointer beyond the invocation (including through T).
/// All external accesses must be complete before returning or unwinding.
/// Synchronization of this session cannot prove ordering on foreign contexts.
/// Never pass this borrowed descriptor to an API requiring a managed token.
pub unsafe fn with_cuda_f32_descriptor<T>(
    session: &Session,
    buffer: &Buffer,
    shape: &[usize],
    limits: ImportLimits,
    callback: impl FnOnce(&CudaReadOnlyDescriptor<'_>) -> Result<T>,
) -> Result<T> {
    session.check_buffer(buffer).map_err(native)?;
    let plan = cuda_metadata(shape, buffer.bytes(), limits)?;
    if plan.elements != buffer.len() || plan.logical_bytes != buffer.bytes() {
        return Err(err(
            K::InvalidShape,
            "CUDA export shape must cover exact logical allocation",
        ));
    }
    session.synchronize().map_err(native)?;
    // SAFETY: buffer remains borrowed through the callback, which must
    // honor ownership/lifetime and completion obligations.
    let address = unsafe { buffer.device_address() };
    let address_usize = usize::try_from(address)
        .map_err(|_| err(K::Overflow, "CUDA pointer exceeds host size_t"))?;
    let mut shape = shape
        .iter()
        .map(|&n| i64::try_from(n).map_err(|_| err(K::Overflow, "CUDA shape overflow")))
        .collect::<Result<Vec<_>>>()?;
    let mut strides = plan.strides;
    let loan = CudaReadOnlyDescriptor {
        tensor: DLTensor {
            data: address_usize as *mut std::ffi::c_void,
            device: DLDevice {
                device_type: K_DL_CUDA,
                device_id: buffer.device_ordinal(),
            },
            ndim: i32::try_from(shape.len())
                .map_err(|_| err(K::InvalidRank, "CUDA ndim overflow"))?,
            dtype: DLPackDType::F32.abi(),
            shape: shape.as_mut_ptr(),
            strides: strides.as_mut_ptr(),
            byte_offset: 0,
        },
        _borrow: PhantomData,
    };
    // Validate numeric metadata independently before lending the descriptor.
    unsafe {
        plan_cuda_f32_descriptor(
            loan.tensor(),
            buffer.device_ordinal(),
            buffer.bytes(),
            crate::StrideConvention::Explicit,
            limits,
        )
    }?;
    let result = catch_unwind(AssertUnwindSafe(|| callback(&loan)));
    let completed = session.synchronize().map_err(native);
    match result {
        Ok(value) => {
            completed?;
            value
        }
        Err(panic) => {
            // Attempted completion above. Callback's unsafe contract still
            // requires all its own work to complete on unwind.
            let _ = completed;
            resume_unwind(panic)
        }
    }
}

/// Consume a foreign versioned managed CUDA F32 token and synchronously
/// copy device to device in a matching context. Driver verifies actual
/// pointer context and allocation extent before any nonempty copy.
/// No host staging or zero-copy import claim. Original producer deleter
/// runs before return on every acquired-token outcome, on current thread.
///
/// # Safety
/// Unique live descriptor and valid producer callback on current thread;
/// valid host metadata and truthful allocation extent, actual live CUDA
/// pointer, immutable source through this call, prior stream completion.
/// Context identity cannot prove foreign stream ordering or lifetime.
pub unsafe fn import_versioned_cuda_copy(
    session: &Session,
    ptr: *mut DLManagedTensorVersioned,
    backing_bytes: usize,
    limits: ImportLimits,
) -> Result<(Buffer, Vec<usize>)> {
    let owner = unsafe { VersionedOwner::take(ptr) }?;
    let (desc, convention) = unsafe { owner.checked_descriptor() }?;
    let backing_bytes = owner.bound_backing_bytes(backing_bytes)?;
    let plan = unsafe {
        plan_cuda_f32_descriptor(
            &desc,
            session.info().ordinal,
            backing_bytes,
            convention,
            limits,
        )
    }?;
    let buf =
        unsafe { session.copy_from_foreign_synchronized(plan.device_address, plan.view.elements) }
            .map_err(native)?;
    Ok((buf, plan.view.shape))
}
