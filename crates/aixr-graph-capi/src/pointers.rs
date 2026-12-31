//! Foreign memory validity/lifetime and output non-overlap are caller obligations.
use crate::error::*;
use std::mem::{align_of, size_of};
pub(crate) fn validate<T>(p: *const T, n: usize) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    if p.is_null() {
        return Err(err(NULL, "null nonempty foreign range"));
    }
    if !(p as usize).is_multiple_of(align_of::<T>()) {
        return Err(err(INVALID, "misaligned foreign pointer"));
    }
    let bytes = n
        .checked_mul(size_of::<T>())
        .ok_or_else(|| err(OVERFLOW, "foreign byte range overflow"))?;
    if bytes > isize::MAX as usize || (p as usize).checked_add(bytes).is_none() {
        return Err(err(OVERFLOW, "foreign address overflow"));
    }
    Ok(())
}
pub(crate) unsafe fn read<T: Copy>(p: *const T) -> Result<T> {
    validate(p, 1)?;
    // SAFETY: initialized readable object guaranteed by caller.
    Ok(unsafe { p.read() })
}
pub(crate) unsafe fn write<T>(p: *mut T, value: T) -> Result<()> {
    validate(p.cast_const(), 1)?;
    // SAFETY: valid writable object guaranteed by caller.
    unsafe { p.write(value) };
    Ok(())
}
/// Scope a borrowed byte slice only to synchronous parse; nothing borrowed is retained.
pub(crate) unsafe fn with_bytes<T>(
    p: *const u8,
    n: usize,
    cap: usize,
    f: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    if n > cap {
        return Err(err(LIMIT, "foreign input byte limit exceeded"));
    }
    validate(p, n)?;
    if n == 0 {
        return f(&[]);
    }
    // SAFETY: caller guarantees actual initialized immutable range during this call.
    f(unsafe { std::slice::from_raw_parts(p, n) })
}
pub(crate) unsafe fn prepare_out<T>(
    data_len: usize,
    out: *mut T,
    capacity: usize,
    needed: *mut usize,
) -> Result<bool> {
    validate(needed.cast_const(), 1)?;
    if out.is_null() && capacity != 0 {
        return Err(err(NULL, "null destination with nonzero capacity"));
    }
    if !out.is_null() && capacity >= data_len {
        validate(out.cast_const(), data_len)?;
    }
    unsafe {
        write(needed, data_len)?;
    }
    if out.is_null() && capacity == 0 {
        return Ok(false);
    }
    if capacity < data_len {
        return Err(err(TOO_SMALL, "destination capacity too small"));
    }
    Ok(true)
}
pub(crate) unsafe fn copy_out<T: Copy>(
    data: &[T],
    out: *mut T,
    capacity: usize,
    needed: *mut usize,
) -> Result<()> {
    if !unsafe { prepare_out(data.len(), out, capacity, needed) }? {
        return Ok(());
    }
    if !data.is_empty() {
        // SAFETY: foreign writable disjoint destination is caller contract.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), out, data.len()) };
    }
    Ok(())
}
