#![deny(unsafe_op_in_unsafe_fn)]
//! Checked CPU C ABI. Context/tensor handles are nonzero opaque numeric tokens,
//! not pointers to Rust allocations. Foreign data pointers require the documented
//! caller validity/lifetime/non-overlap contract; null/alignment/length/range
//! arithmetic are checked before any foreign memory is dereferenced.
mod error;
mod infer;
mod pointers;
mod registry;
pub use error::{
    Status, ABI_MISMATCH, ALLOCATION, BOUNDS_ERROR, BUFFER_TOO_SMALL, DTYPE_ERROR, INTERNAL,
    INVALID_ARGUMENT, INVALID_HANDLE, LIMIT, NULL_POINTER, OK, OVERFLOW, PANIC, SHAPE_ERROR,
    UNSUPPORTED,
};
pub use registry::{ContextConfig, ContextStats, Handle, ABI_VERSION};

use aixr_core::{ops, DType, Tensor, MAX_RANK};
use error::{boundary, query, Failure, Result};
use pointers::{copy_input, copy_output, read_one, validate, write_one};
use std::ffi::c_char;

pub const F32: u32 = 1;
pub const F64: u32 = 2;
fn dtype(code: u32) -> Result<DType> {
    match code {
        F32 => Ok(DType::F32),
        F64 => Ok(DType::F64),
        _ => Err(Failure::new(DTYPE_ERROR, "unrecognized tensor dtype")),
    }
}
fn dtype_code(dtype: DType) -> u32 {
    match dtype {
        DType::F32 => F32,
        DType::F64 => F64,
    }
}
fn rank_check(rank: usize) -> Result<()> {
    if rank > MAX_RANK {
        Err(Failure::new(
            SHAPE_ERROR,
            "shape rank exceeds native tensor limit",
        ))
    } else {
        Ok(())
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: u32,
    pub rank: usize,
    pub elements: usize,
    pub logical_bytes: usize,
    pub storage_bytes: usize,
    pub contiguous: u8,
}
#[no_mangle]
pub extern "C" fn aixr_abi_version() -> u32 {
    ABI_VERSION
}
#[no_mangle]
pub extern "C" fn aixr_last_error_code() -> Status {
    // TLS access does not invoke a user callback; return a stable fallback if
    // an unusual destructor/reentrant panic prevents it.
    std::panic::catch_unwind(|| error::last().code).unwrap_or(PANIC)
}
#[no_mangle]
pub extern "C" fn aixr_status_name(status: Status) -> *const c_char {
    match status {
        OK => c"OK",
        NULL_POINTER => c"NULL_POINTER",
        INVALID_ARGUMENT => c"INVALID_ARGUMENT",
        INVALID_HANDLE => c"INVALID_HANDLE",
        SHAPE_ERROR => c"SHAPE_ERROR",
        DTYPE_ERROR => c"DTYPE_ERROR",
        BOUNDS_ERROR => c"BOUNDS_ERROR",
        OVERFLOW => c"OVERFLOW",
        LIMIT => c"LIMIT",
        ALLOCATION => c"ALLOCATION",
        UNSUPPORTED => c"UNSUPPORTED",
        BUFFER_TOO_SMALL => c"BUFFER_TOO_SMALL",
        ABI_MISMATCH => c"ABI_MISMATCH",
        PANIC => c"PANIC",
        INTERNAL => c"INTERNAL",
        _ => c"UNKNOWN_STATUS",
    }
    .as_ptr()
}
/// Copy the current thread's last error as a NUL-terminated UTF-8 string.
/// A NULL destination with capacity zero queries bytes required incl. NUL.
/// This function never changes the last error.
///
/// # Safety
/// Caller guarantees valid writable, nonoverlapping destination/required ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_last_error_message(
    dst: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> Status {
    query(|| {
        let mut bytes = error::last().message.into_bytes();
        bytes
            .iter_mut()
            .filter(|b| **b == 0)
            .for_each(|b| *b = b'?');
        bytes.push(0);
        // SAFETY: C ABI caller owns writable ranges, checked for null/alignment/size.
        unsafe { copy_output(&bytes, dst.cast::<u8>(), capacity, required) }
    })
}
/// Populate the current version's default configuration.
///
/// # Safety
/// out must reference a valid writable ContextConfig.
#[no_mangle]
pub unsafe extern "C" fn aixr_context_config_default(out: *mut ContextConfig) -> Status {
    boundary(|| unsafe { write_one(out, ContextConfig::default()) })
}
/// Create an owning context. NULL config selects defaults.
///
/// # Safety
/// A nonnull config points to readable current-version configuration; out is
/// valid writable storage and does not overlap config.
#[no_mangle]
pub unsafe extern "C" fn aixr_context_create(
    config: *const ContextConfig,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let cfg = if config.is_null() {
            ContextConfig::default()
        } else {
            // First inspect only size, to reject an older/smaller header without
            // reading fields beyond its stated version.
            let size = unsafe { read_one(config.cast::<usize>()) }?;
            if size != std::mem::size_of::<ContextConfig>() {
                return Err(Failure::new(
                    ABI_MISMATCH,
                    "context config struct size mismatch",
                ));
            }
            unsafe { read_one(config) }?
        };
        let id = registry::create(cfg)?;
        unsafe { write_one(out, id) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_context_destroy(ctx: Handle) -> Status {
    boundary(|| registry::destroy(ctx))
}
/// Query context resource accounting.
///
/// # Safety
/// out must be a valid writable ContextStats.
#[no_mangle]
pub unsafe extern "C" fn aixr_context_stats(ctx: Handle, out: *mut ContextStats) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let context = registry::context(ctx)?;
        let s = context.lock()?;
        unsafe { write_one(out, s.stats()) }
    })
}
macro_rules! create_typed {
    ($name:ident,$ty:ty,$dt:expr,$ctor:ident) => {
        /// Copy initialized caller data into a new owned native tensor.
        ///
        /// # Safety
        /// Input arrays must be valid/readable for their counts; out is writable,
        /// nonoverlapping storage. Shape NULL allowed only at rank zero; data NULL only at len zero.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            ctx: Handle,
            data: *const $ty,
            len: usize,
            shape: *const usize,
            rank: usize,
            out: *mut Handle,
        ) -> Status {
            boundary(|| {
                validate(out.cast_const(), 1)?;
                rank_check(rank)?;
                let context = registry::context(ctx)?;
                let mut s = context.lock()?;
                let shape = unsafe { copy_input(shape, rank) }?;
                let expected = s.admit(&shape, $dt)?;
                if expected != len {
                    return Err(Failure::new(
                        SHAPE_ERROR,
                        "data count does not match tensor shape",
                    ));
                }
                let values = unsafe { copy_input(data, len) }?;
                let id = s.insert(Tensor::$ctor(values, &shape)?)?;
                unsafe { write_one(out, id) }
            })
        }
    };
}
create_typed!(aixr_tensor_create_f32, f32, DType::F32, from_f32);
create_typed!(aixr_tensor_create_f64, f64, DType::F64, from_f64);

/// Allocate initialized tensor filled with the specified scalar.
///
/// # Safety
/// shape is readable for rank elements and out is writable nonoverlapping storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_full(
    ctx: Handle,
    shape: *const usize,
    rank: usize,
    dt: u32,
    value: f64,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        rank_check(rank)?;
        let dt = dtype(dt)?;
        let shape = unsafe { copy_input(shape, rank) }?;
        let context = registry::context(ctx)?;
        let mut s = context.lock()?;
        s.admit(&shape, dt)?;
        let id = s.insert(Tensor::full(&shape, dt, value)?)?;
        unsafe { write_one(out, id) }
    })
}
/// Create a distinct owning handle sharing immutable tensor storage.
///
/// # Safety
/// out must be valid writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_retain(
    ctx: Handle,
    tensor: Handle,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let context = registry::context(ctx)?;
        let mut s = context.lock()?;
        let t = s.tensor(tensor)?.clone();
        let id = s.insert(t)?;
        unsafe { write_one(out, id) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_tensor_release(ctx: Handle, tensor: Handle) -> Status {
    boundary(|| {
        let context = registry::context(ctx)?;
        let mut s = context.lock()?;
        s.release(tensor)
    })
}
/// Return tensor metadata, including logical and backing storage byte lengths.
///
/// # Safety
/// out must point to valid writable TensorInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_info(
    ctx: Handle,
    tensor: Handle,
    out: *mut TensorInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let context = registry::context(ctx)?;
        let s = context.lock()?;
        let t = s.tensor(tensor)?;
        let info = TensorInfo {
            dtype: dtype_code(t.dtype()),
            rank: t.rank(),
            elements: t.numel(),
            logical_bytes: t.logical_bytes()?,
            storage_bytes: t.storage_bytes(),
            contiguous: u8::from(t.is_contiguous()),
        };
        unsafe { write_one(out, info) }
    })
}
macro_rules! metadata_copy {
    ($name:ident,$access:ident) => {
        /// Copy metadata to a caller buffer or perform a NULL/zero capacity query.
        ///
        /// # Safety
        /// Caller supplies valid writable, nonoverlapping output/required arrays.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            ctx: Handle,
            tensor: Handle,
            out: *mut usize,
            capacity: usize,
            required: *mut usize,
        ) -> Status {
            boundary(|| {
                let context = registry::context(ctx)?;
                let s = context.lock()?;
                unsafe { copy_output(s.tensor(tensor)?.$access(), out, capacity, required) }
            })
        }
    };
}
metadata_copy!(aixr_tensor_shape, shape);
metadata_copy!(aixr_tensor_strides, strides);
macro_rules! read_data {
    ($name:ident,$ty:ty,$dt:expr,$access:ident,$slice:ident) => {
        /// Copy in native logical row-major order, requiring exact dtype. For
        /// conversion use aixr_tensor_cast first. NULL/zero capacity queries length.
        ///
        /// # Safety
        /// Caller supplies valid writable, nonoverlapping output/required ranges.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            ctx: Handle,
            tensor: Handle,
            out: *mut $ty,
            capacity: usize,
            required: *mut usize,
        ) -> Status {
            boundary(|| {
                let context = registry::context(ctx)?;
                let s = context.lock()?;
                let t = s.tensor(tensor)?;
                if t.dtype() != $dt {
                    return Err(Failure::new(
                        DTYPE_ERROR,
                        "read dtype differs; use explicit cast",
                    ));
                }
                validate(required.cast_const(), 1)?;
                if out.is_null() && capacity != 0 {
                    return Err(Failure::new(
                        NULL_POINTER,
                        "null output with nonzero capacity",
                    ));
                }
                let n = t.numel();
                if !out.is_null() && capacity >= n {
                    validate(out.cast_const(), n)?;
                }
                unsafe {
                    write_one(required, n)?;
                }
                if out.is_null() && capacity == 0 {
                    return Ok(());
                }
                if capacity < n {
                    return Err(Failure::new(BUFFER_TOO_SMALL, "output capacity too small"));
                }
                if let Some(values) = t.$slice()? {
                    return unsafe { copy_output(values, out, capacity, required) };
                }
                let values = t.$access()?;
                // SAFETY: foreign writable buffers validated, non-overlap is caller contract.
                unsafe { copy_output(&values, out, capacity, required) }
            })
        }
    };
}
read_data!(
    aixr_tensor_read_f32,
    f32,
    DType::F32,
    to_vec_f32,
    as_f32_slice
);
read_data!(
    aixr_tensor_read_f64,
    f64,
    DType::F64,
    to_vec_f64,
    as_f64_slice
);

/// Read a single scalar by checked logical coordinate and convert to f64.
///
/// # Safety
/// index is readable for rank elements and out is valid writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_get_f64(
    ctx: Handle,
    tensor: Handle,
    index: *const usize,
    rank: usize,
    out: *mut f64,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        rank_check(rank)?;
        let context = registry::context(ctx)?;
        let s = context.lock()?;
        let index = unsafe { copy_input(index, rank) }?;
        let x = s.tensor(tensor)?.get_f64(&index)?;
        unsafe { write_one(out, x) }
    })
}
/// Return 0/1 indicating common underlying storage.
///
/// # Safety
/// out must point to a valid writable u8.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_shares_storage(
    ctx: Handle,
    a: Handle,
    b: Handle,
    out: *mut u8,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let context = registry::context(ctx)?;
        let s = context.lock()?;
        unsafe { write_one(out, u8::from(s.tensor(a)?.shares_storage(s.tensor(b)?))) }
    })
}
macro_rules! shaped_view {
    ($name:ident,$op:ident) => {
        /// Create a checked immutable native view with specified shape.
        ///
        /// # Safety
        /// shape is valid/readable for rank elements and out writable, nonoverlapping.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            ctx: Handle,
            tensor: Handle,
            shape: *const usize,
            rank: usize,
            out: *mut Handle,
        ) -> Status {
            boundary(|| {
                validate(out.cast_const(), 1)?;
                rank_check(rank)?;
                let shape = unsafe { copy_input(shape, rank) }?;
                let context = registry::context(ctx)?;
                let mut s = context.lock()?;
                let t = s.tensor(tensor)?;
                s.admit(&shape, t.dtype())?;
                let result = t.$op(&shape)?;
                let id = s.insert(result)?;
                unsafe { write_one(out, id) }
            })
        }
    };
}
shaped_view!(aixr_tensor_reshape, reshape);
shaped_view!(aixr_tensor_broadcast_to, broadcast_to);

/// Permute axes of a checked immutable native view.
///
/// # Safety
/// axes is valid/readable for count elements and out writable, nonoverlapping.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_permute(
    ctx: Handle,
    tensor: Handle,
    axes: *const usize,
    count: usize,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        rank_check(count)?;
        let context = registry::context(ctx)?;
        let mut s = context.lock()?;
        let t = s.tensor(tensor)?;
        s.admit_elements(t.numel(), t.dtype())?;
        let axes = unsafe { copy_input(axes, count) }?;
        let result = t.permute(&axes)?;
        let id = s.insert(result)?;
        unsafe { write_one(out, id) }
    })
}
/// Transpose two axes of a native view.
///
/// # Safety
/// out points to valid writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_transpose(
    ctx: Handle,
    tensor: Handle,
    a: usize,
    b: usize,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let context = registry::context(ctx)?;
        let mut s = context.lock()?;
        let t = s.tensor(tensor)?;
        s.admit_elements(t.numel(), t.dtype())?;
        let result = t.transpose(a, b)?;
        let id = s.insert(result)?;
        unsafe { write_one(out, id) }
    })
}
/// Slice a native view using a nonzero positive stride and half-open interval.
///
/// # Safety
/// out points to valid writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_slice(
    ctx: Handle,
    tensor: Handle,
    axis: usize,
    start: usize,
    end: usize,
    step: usize,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let context = registry::context(ctx)?;
        let mut s = context.lock()?;
        // Creating a slice is metadata-only in the native core; admit the actual
        // derived shape when publishing rather than overcharging the parent view.
        let result = s.tensor(tensor)?.slice(axis, start, end, step)?;
        let id = s.insert(result)?;
        unsafe { write_one(out, id) }
    })
}
/// Explicitly materialize a contiguous tensor.
///
/// # Safety
/// out points to valid writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_contiguous(
    ctx: Handle,
    tensor: Handle,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let context = registry::context(ctx)?;
        let mut s = context.lock()?;
        let t = s.tensor(tensor)?;
        s.admit_elements(t.numel(), t.dtype())?;
        let result = t.contiguous()?;
        let id = s.insert(result)?;
        unsafe { write_one(out, id) }
    })
}
/// Explicit native dtype conversion.
///
/// # Safety
/// out points to valid writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_cast(
    ctx: Handle,
    tensor: Handle,
    dt: u32,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let dt = dtype(dt)?;
        let context = registry::context(ctx)?;
        let mut s = context.lock()?;
        let t = s.tensor(tensor)?;
        s.admit_elements(t.numel(), dt)?;
        let result = t.cast(dt)?;
        let id = s.insert(result)?;
        unsafe { write_one(out, id) }
    })
}
macro_rules! binary {
    ($name:ident,$op:ident) => {
        /// Execute native arithmetic with broadcast semantics and explicit dtype promotion.
        ///
        /// # Safety
        /// out points to valid writable storage.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            ctx: Handle,
            a: Handle,
            b: Handle,
            out: *mut Handle,
        ) -> Status {
            boundary(|| {
                validate(out.cast_const(), 1)?;
                let context = registry::context(ctx)?;
                let mut s = context.lock()?;
                let a = s.tensor(a)?;
                let b = s.tensor(b)?;
                let shape = infer::broadcast(a.shape(), b.shape())?;
                s.admit(&shape, a.dtype().promote(b.dtype()))?;
                let result = ops::$op(a, b)?;
                if result.shape() != shape {
                    return Err(Failure::new(
                        INTERNAL,
                        "native binary output shape mismatch",
                    ));
                }
                let id = s.insert(result)?;
                unsafe { write_one(out, id) }
            })
        }
    };
}
binary!(aixr_tensor_add, add);
binary!(aixr_tensor_sub, sub);
binary!(aixr_tensor_mul, mul);
binary!(aixr_tensor_div, div);

/// Execute native matrix multiplication, with batch/vector rules.
/// Output shape and scalar-work limit checked before arithmetic allocation.
///
/// # Safety
/// out points to valid writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_matmul(
    ctx: Handle,
    a: Handle,
    b: Handle,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let context = registry::context(ctx)?;
        let mut s = context.lock()?;
        let a = s.tensor(a)?;
        let b = s.tensor(b)?;
        let (shape, work) = infer::matmul(a.shape(), b.shape())?;
        if work > s.config.max_matmul_scalar_work {
            return Err(Failure::new(LIMIT, "matmul scalar work limit exceeded"));
        }
        s.admit(&shape, a.dtype().promote(b.dtype()))?;
        let result = ops::matmul(a, b)?;
        if result.shape() != shape {
            return Err(Failure::new(
                INTERNAL,
                "native matmul output shape mismatch",
            ));
        }
        let id = s.insert(result)?;
        unsafe { write_one(out, id) }
    })
}
macro_rules! unary {
    ($name:ident,$op:ident) => {
        /// Execute a native unary operation.
        ///
        /// # Safety
        /// out points to valid writable storage.
        #[no_mangle]
        pub unsafe extern "C" fn $name(ctx: Handle, tensor: Handle, out: *mut Handle) -> Status {
            boundary(|| {
                validate(out.cast_const(), 1)?;
                let context = registry::context(ctx)?;
                let mut s = context.lock()?;
                let t = s.tensor(tensor)?;
                s.admit_elements(t.numel(), t.dtype())?;
                let result = ops::$op(t)?;
                let id = s.insert(result)?;
                unsafe { write_one(out, id) }
            })
        }
    };
}
unary!(aixr_tensor_neg, neg);
unary!(aixr_tensor_abs, abs);
unary!(aixr_tensor_relu, relu);
unary!(aixr_tensor_exp, exp);
unary!(aixr_tensor_log, log);
unary!(aixr_tensor_sqrt, sqrt);
macro_rules! reduce {
    ($name:ident,$op:ident) => {
        /// Execute a native reduction over explicit axes.
        ///
        /// # Safety
        /// axes readable for count elements, out valid writable, nonoverlapping.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            ctx: Handle,
            tensor: Handle,
            axes: *const usize,
            count: usize,
            keepdim: u8,
            out: *mut Handle,
        ) -> Status {
            boundary(|| {
                validate(out.cast_const(), 1)?;
                rank_check(count)?;
                if keepdim > 1 {
                    return Err(Failure::new(
                        INVALID_ARGUMENT,
                        "keepdim must be zero or one",
                    ));
                }
                let axes = unsafe { copy_input(axes, count) }?;
                let context = registry::context(ctx)?;
                let mut s = context.lock()?;
                let t = s.tensor(tensor)?;
                let shape = infer::reduce(t.shape(), &axes, keepdim != 0)?;
                s.admit(&shape, t.dtype())?;
                let result = ops::$op(t, &axes, keepdim != 0)?;
                if result.shape() != shape {
                    return Err(Failure::new(INTERNAL, "native reduction shape mismatch"));
                }
                let id = s.insert(result)?;
                unsafe { write_one(out, id) }
            })
        }
    };
}
reduce!(aixr_tensor_sum, sum);
reduce!(aixr_tensor_mean, mean);

/// Execute native stable softmax along an explicit axis.
///
/// # Safety
/// out points to valid writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_tensor_softmax(
    ctx: Handle,
    tensor: Handle,
    axis: usize,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let context = registry::context(ctx)?;
        let mut s = context.lock()?;
        let t = s.tensor(tensor)?;
        s.admit_elements(t.numel(), t.dtype())?;
        let result = ops::softmax(t, axis)?;
        let id = s.insert(result)?;
        unsafe { write_one(out, id) }
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panic_is_contained_and_next_boundary_runs() {
        assert_eq!(boundary(|| panic!("explicit fault injection")), PANIC);
        assert_eq!(aixr_last_error_code(), PANIC);
        assert_eq!(boundary(|| Ok(())), OK);
        assert_eq!(aixr_last_error_code(), OK);
    }
}
