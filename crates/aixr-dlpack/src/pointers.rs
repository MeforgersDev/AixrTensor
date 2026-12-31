//! Foreign pointers require caller-provided allocation validity/lifetime.
//! Portable checks cover null, alignment, count/byte overflow and address bounds.
use crate::error::{err, ErrorKind as K, Result};
use std::mem::{align_of, size_of};

pub(crate) fn check<T>(ptr: *const T, n: usize) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    if ptr.is_null() {
        return Err(err(K::Null, "null nonempty foreign range"));
    }
    if !(ptr as usize).is_multiple_of(align_of::<T>()) {
        return Err(err(
            K::Alignment,
            "misaligned foreign descriptor/array pointer",
        ));
    }
    let bytes = n
        .checked_mul(size_of::<T>())
        .ok_or_else(|| err(K::Overflow, "foreign byte range overflow"))?;
    if bytes > isize::MAX as usize || (ptr as usize).checked_add(bytes).is_none() {
        return Err(err(K::Overflow, "foreign address range overflow"));
    }
    Ok(())
}
pub(crate) unsafe fn read<T: Copy>(ptr: *const T) -> Result<T> {
    check(ptr, 1)?;
    // SAFETY: caller supplies a live initialized T; check enforces shape of access.
    Ok(unsafe { ptr.read() })
}
pub(crate) unsafe fn write<T>(ptr: *mut T, value: T) -> Result<()> {
    check(ptr.cast_const(), 1)?;
    // SAFETY: caller supplies a writable T object, checked for range/alignment.
    unsafe { ptr.write(value) };
    Ok(())
}
pub(crate) unsafe fn copy<T: Copy>(ptr: *const T, n: usize) -> Result<Vec<T>> {
    check(ptr, n)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| err(K::Allocation, "foreign array copy allocation failed"))?;
    // SAFETY: actual readable initialized backing and lifetime are caller contract.
    out.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr, n) });
    Ok(out)
}
pub(crate) unsafe fn copy_out<T: Copy>(
    data: &[T],
    ptr: *mut T,
    capacity: usize,
    n: *mut usize,
) -> Result<()> {
    check(n.cast_const(), 1)?;
    if ptr.is_null() && capacity != 0 {
        return Err(err(K::Null, "null nonempty output"));
    }
    if !ptr.is_null() && capacity >= data.len() {
        check(ptr.cast_const(), data.len())?;
    }
    // SAFETY: foreign writable non-overlapping output count follows ABI contract.
    unsafe {
        write(n, data.len())?;
    }
    if ptr.is_null() && capacity == 0 {
        return Ok(());
    }
    if capacity < data.len() {
        return Err(err(K::BufferTooSmall, "destination capacity too small"));
    }
    if !data.is_empty() {
        // SAFETY: disjoint valid writable destination is caller contract.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len()) };
    }
    Ok(())
}
