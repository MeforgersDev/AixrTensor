//! The only raw pointer operations in the ABI. Foreign allocation validity and
//! lifetime cannot be proven by Rust. C must satisfy the header's pointer contract.
use crate::error::{
    Failure, Result, ALLOCATION, BUFFER_TOO_SMALL, INVALID_ARGUMENT, NULL_POINTER, OVERFLOW,
};
use std::{
    mem::{align_of, size_of},
    ptr,
};

pub fn validate<T>(p: *const T, count: usize) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    if p.is_null() {
        return Err(Failure::new(
            NULL_POINTER,
            "null pointer for nonempty range",
        ));
    }
    let address = p as usize;
    if !address.is_multiple_of(align_of::<T>()) {
        return Err(Failure::new(INVALID_ARGUMENT, "misaligned foreign pointer"));
    }
    let bytes = count
        .checked_mul(size_of::<T>())
        .ok_or_else(|| Failure::new(OVERFLOW, "foreign range byte overflow"))?;
    if bytes > isize::MAX as usize || address.checked_add(bytes).is_none() {
        return Err(Failure::new(
            OVERFLOW,
            "foreign pointer range overflows address space",
        ));
    }
    Ok(())
}
/// Caller must guarantee that the foreign range is readable and remains valid
/// for the duration of this copy. Zero length accepts a null pointer.
pub unsafe fn copy_input<T: Copy>(p: *const T, count: usize) -> Result<Vec<T>> {
    validate(p, count)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| Failure::new(ALLOCATION, "foreign input copy allocation failed"))?;
    // SAFETY: validated non-null/alignment/arithmetic above, allocation validity
    // and initialized readable memory are caller obligations.
    values.extend_from_slice(unsafe { std::slice::from_raw_parts(p, count) });
    Ok(values)
}
/// Caller must supply an initialized readable object.
pub unsafe fn read_one<T: Copy>(p: *const T) -> Result<T> {
    validate(p, 1)?;
    // SAFETY: caller owns an initialized/readable T, checked pointer alignment.
    Ok(unsafe { ptr::read(p) })
}
/// Caller must supply a valid writable object; never borrow it as &mut.
pub unsafe fn write_one<T>(p: *mut T, value: T) -> Result<()> {
    validate(p.cast_const(), 1)?;
    // SAFETY: caller guarantees writable object, pointer validated above.
    unsafe { ptr::write(p, value) };
    Ok(())
}
/// Copy logical values to a caller-owned array. A null destination and zero
/// capacity is a length query. On insufficient capacity, required length is
/// returned and destination bytes are untouched.
pub unsafe fn copy_output<T: Copy>(
    src: &[T],
    dst: *mut T,
    capacity: usize,
    required: *mut usize,
) -> Result<()> {
    validate(required.cast_const(), 1)?;
    if dst.is_null() && capacity != 0 {
        return Err(Failure::new(
            NULL_POINTER,
            "null output array with nonzero capacity",
        ));
    }
    if !dst.is_null() && capacity >= src.len() {
        validate(dst.cast_const(), src.len())?;
    }
    // SAFETY: required is a caller-owned writable usize, checked above. It may
    // not overlap destination memory (documented C ABI contract).
    unsafe {
        write_one(required, src.len())?;
    }
    if dst.is_null() && capacity == 0 {
        return Ok(());
    }
    if capacity < src.len() {
        return Err(Failure::new(
            BUFFER_TOO_SMALL,
            "output array capacity is too small",
        ));
    }
    if !src.is_empty() {
        // SAFETY: src is a Rust-owned slice, dst writable for src.len() elements,
        // non-overlap is guaranteed by the foreign buffer contract.
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
    }
    Ok(())
}
