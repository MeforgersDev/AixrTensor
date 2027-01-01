//! Scoped read-only DLTensor loan. No managed token/deleter is fabricated.
//! Metadata is private temporary storage; data is the exact native logical
//! contiguous range, with no allocation or materialization of payload.
use crate::{
    abi::*,
    c_api::{boundary, tensor, DlHandle, Status},
    error::{err, ErrorKind as K, Result},
    layout::compact_strides,
    InteropTensor, NativeTensor,
};
use std::{cell::RefCell, collections::BTreeSet, ffi::c_void};

fn ptr<T>(slice: &[T]) -> *mut c_void {
    slice.as_ptr().cast_mut().cast()
}
fn contiguous<T>(slice: Option<&[T]>) -> Result<*mut c_void> {
    slice
        .map(ptr)
        .ok_or_else(|| err(K::CopyRequired, "loan requires contiguous native layout"))
}

/// Read-only descriptor with data lifetime bound to the callback invocation.
/// # Safety
/// The callback must not write any data/metadata, retain pointers, transfer
/// descriptor ownership, or initiate asynchronous operations on the loan.
pub unsafe fn with_native_loan<T>(
    source: &NativeTensor,
    f: impl FnOnce(&DLTensor) -> T,
) -> Result<T> {
    let data = match source {
        NativeTensor::Float(t) => match t.dtype() {
            aixr_core::DType::F32 => contiguous(t.as_f32_slice()?)?,
            aixr_core::DType::F64 => contiguous(t.as_f64_slice()?)?,
        },
        NativeTensor::I8(t) => contiguous(t.as_slice())?,
        NativeTensor::I16(t) => contiguous(t.as_slice())?,
        NativeTensor::I32(t) => contiguous(t.as_slice())?,
        NativeTensor::I64(t) => contiguous(t.as_slice())?,
        NativeTensor::U8(t) => contiguous(t.as_slice())?,
        NativeTensor::U16(t) => contiguous(t.as_slice())?,
        NativeTensor::U32(t) => contiguous(t.as_slice())?,
        NativeTensor::U64(t) => contiguous(t.as_slice())?,
        NativeTensor::Bool(t) => contiguous(t.as_slice())?,
        NativeTensor::Compact(t) => ptr(t.bits()),
        NativeTensor::Complex32(t) => ptr(t.as_slice()),
        NativeTensor::BComplex32(t) => ptr(t.as_slice()),
        NativeTensor::Complex64(t) => ptr(t.as_slice()),
        NativeTensor::Complex128(t) => ptr(t.as_slice()),
    };
    let mut shape = source
        .shape()
        .iter()
        .map(|&d| i64::try_from(d).map_err(|_| err(K::Overflow, "loan dimension exceeds i64")))
        .collect::<Result<Vec<_>>>()?;
    let mut strides = compact_strides(source.shape())?;
    let desc = DLTensor {
        data: if source.numel() == 0 {
            std::ptr::null_mut()
        } else {
            data
        },
        device: DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        },
        ndim: shape.len() as i32,
        dtype: source.dtype().abi(),
        shape: if shape.is_empty() {
            std::ptr::null_mut()
        } else {
            shape.as_mut_ptr()
        },
        strides: if strides.is_empty() {
            std::ptr::null_mut()
        } else {
            strides.as_mut_ptr()
        },
        byte_offset: 0,
    };
    Ok(f(&desc))
}
thread_local! {static ACTIVE:RefCell<BTreeSet<DlHandle>>=const{RefCell::new(BTreeSet::new())};}
struct Guard(DlHandle);
impl Guard {
    fn enter(h: DlHandle) -> Result<Self> {
        if !ACTIVE.with(|s| s.borrow_mut().insert(h)) {
            return Err(err(K::InvalidHandle, "recursive loan of same handle"));
        }
        Ok(Self(h))
    }
}
impl Drop for Guard {
    fn drop(&mut self) {
        ACTIVE.with(|s| {
            s.borrow_mut().remove(&self.0);
        });
    }
}
pub type LoanCallback = unsafe extern "C" fn(*mut c_void, *const DLTensor) -> i32;
/// Loan exactly the compatible owned native payload; concurrent release of
/// the registry token is safe because this invocation retains the storage.
/// # Safety
/// Callback valid, synchronous, non-unwinding; no data/metadata writes or
/// pointer retention. Context remains valid for callback. Same-handle
/// recursion is rejected, distinct-handle nested loans are allowed.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_with_readonly_loan(
    h: DlHandle,
    ctx: *mut c_void,
    callback: Option<LoanCallback>,
) -> Status {
    boundary(|| {
        let callback = callback.ok_or_else(|| err(K::Null, "loan callback missing"))?;
        let _guard = Guard::enter(h)?;
        let InteropTensor::Owned(native) = tensor(h)? else {
            return Err(err(K::CopyRequired, "loan requires owned native storage"));
        };
        let code = unsafe { with_native_loan(&native, |desc| callback(ctx, desc)) }?;
        if code != 0 {
            return Err(err(K::Native, "loan callback failed"));
        }
        Ok(())
    })
}
