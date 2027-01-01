//! Native C exchange discovery, deliberately not a fabricated Python
//! DLPackExchangeAPI. The official allocator callback signature and managed
//! ownership format are reused. Python-specific callbacks are not supplied.
use crate::{
    abi::*,
    allocate_versioned_cpu,
    c_api::*,
    error::{err, ErrorKind as K, Result},
    pointers, DLPackDType, ImportLimits,
};
use std::{
    ffi::{c_char, c_void},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
};

pub const EXCHANGE_MAJOR: u32 = 1;
pub const EXCHANGE_MINOR: u32 = 0;
pub const CAP_CPU_ALLOCATOR: u64 = 1 << 0;
pub const CAP_VERSIONED_COPY: u64 = 1 << 1;
pub const CAP_FOREIGN_READ_ONLY: u64 = 1 << 2;
pub const CAP_NATIVE_INTEGER: u64 = 1 << 3;
pub const CAP_NATIVE_COMPACT_FLOAT: u64 = 1 << 4;
pub const CAP_NATIVE_COMPLEX: u64 = 1 << 5;
pub const CAP_C_LAYOUT: u64 = 1 << 6;
pub const CAP_LEGACY_COPY: u64 = 1 << 7;
pub const CAP_GPU: u64 = 1 << 8;
pub const CAP_PYTHON_EXCHANGE: u64 = 1 << 9;
pub const CAP_KNOWN_EXTENT: u64 = 1 << 10;
pub const NATIVE_CAPABILITIES: u64 = CAP_CPU_ALLOCATOR
    | CAP_VERSIONED_COPY
    | CAP_FOREIGN_READ_ONLY
    | CAP_NATIVE_INTEGER
    | CAP_NATIVE_COMPACT_FLOAT
    | CAP_NATIVE_COMPLEX
    | CAP_C_LAYOUT
    | CAP_LEGACY_COPY
    | CAP_KNOWN_EXTENT;

pub type SetError = unsafe extern "C" fn(*mut c_void, *const c_char, *const c_char);
pub type Allocator = unsafe extern "C" fn(
    *mut DLTensor,
    *mut *mut DLManagedTensorVersioned,
    *mut c_void,
    Option<SetError>,
) -> i32;

unsafe fn allocate_prototype(
    prototype: *mut DLTensor,
    out: *mut *mut DLManagedTensorVersioned,
) -> Result<()> {
    pointers::check(prototype.cast_const(), 1)?;
    pointers::check(out.cast_const(), 1)?;
    // Only these four fields are required to be initialized by the official
    // allocator prototype contract. Never inspect data, strides, byte_offset.
    let device = unsafe { ptr::addr_of!((*prototype).device).read() };
    if device
        != (DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        })
    {
        return Err(err(K::UnsupportedDevice, "CPU device 0 allocator only"));
    }
    let dtype = DLPackDType::from_abi(unsafe { ptr::addr_of!((*prototype).dtype).read() })?;
    let rank = usize::try_from(unsafe { ptr::addr_of!((*prototype).ndim).read() })
        .map_err(|_| err(K::InvalidRank, "negative rank"))?;
    let limits = ImportLimits::default();
    if rank > limits.max_rank || rank > aixr_core::MAX_RANK {
        return Err(err(K::InvalidRank, "allocator rank exceeds limit"));
    }
    let shape_ptr = unsafe { ptr::addr_of!((*prototype).shape).read() };
    let shape = unsafe { pointers::copy(shape_ptr.cast_const(), rank) }?
        .into_iter()
        .map(|n| {
            usize::try_from(n)
                .map_err(|_| err(K::InvalidShape, "negative or unrepresentable shape"))
        })
        .collect::<Result<Vec<_>>>()?;
    let owned = allocate_versioned_cpu(&shape, dtype, limits)?;
    unsafe { pointers::write(out, owned.into_raw()) }
}

/// Official DLPackManagedTensorAllocator signature. Fresh writable zeroed
/// CPU tensor (flags=0, not an independent copy of an input). Returns 0 on
/// success, -1 on failure; failure invokes the supplied callback once.
/// # Safety
/// prototype is live correctly aligned storage; only device,dtype,ndim,
/// shape need initialized. shape references initialized readable dimensions.
/// out is valid writable disjoint pointer slot (does not hold an existing
/// token). Callback must be non-unwinding and its context valid for this call.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_allocate_managed(
    prototype: *mut DLTensor,
    out: *mut *mut DLManagedTensorVersioned,
    ctx: *mut c_void,
    set_error: Option<SetError>,
) -> i32 {
    // Initialize a valid output to NULL on failure as required by the callback
    // convention. Reject malformed slots without dereferencing them.
    let result = catch_unwind(AssertUnwindSafe(|| {
        unsafe { pointers::write(out, ptr::null_mut()) }?;
        unsafe { allocate_prototype(prototype, out) }
    }));
    let error = match result {
        Ok(Ok(())) => return 0,
        Ok(Err(e)) => e,
        Err(_) => err(K::Panic, "allocator panic trapped"),
    };
    if let Some(report) = set_error {
        // Avoid allocating a CString from arbitrary error details. Fixed
        // strings have explicit lifetime; callback may copy, never retain.
        let kind = match error.kind {
            K::Allocation | K::Limit => c"MemoryError",
            K::UnsupportedDevice | K::UnsupportedDType => c"BufferError",
            K::Null
            | K::Alignment
            | K::InvalidRank
            | K::InvalidShape
            | K::Bounds
            | K::InvalidData
            | K::Overflow => c"ValueError",
            _ => c"RuntimeError",
        };
        let detail = match error.kind {
            K::Allocation => c"CPU allocation failed",
            K::Limit => c"allocation exceeds limits",
            K::UnsupportedDevice => c"unsupported device",
            K::UnsupportedDType => c"unsupported dtype",
            K::InvalidRank => c"invalid rank",
            K::InvalidShape => c"invalid shape",
            K::Overflow => c"allocation size overflow",
            K::Null | K::Alignment => c"invalid prototype or output slot",
            _ => c"managed allocation failed",
        };
        unsafe { report(ctx, kind.as_ptr(), detail.as_ptr()) };
    }
    -1
}

/// CPU current work stream as defined by DLPack's CPU contract: NULL, no
/// synchronization. This API has no Python error state.
/// # Safety
/// out points to a valid writable pointer-sized object.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_cpu_current_work_stream(
    device_type: i32,
    device_id: i32,
    out: *mut *mut c_void,
) -> i32 {
    if device_type != K_DL_CPU || device_id != 0 {
        return -1;
    }
    if unsafe { pointers::write(out, ptr::null_mut()) }.is_err() {
        -1
    } else {
        0
    }
}

/// Native-only stable discovery header followed by callable v1.0 table.
/// Consumers check version, structure size, DLPack managed version and
/// capability bits before invoking the function pointers; no PyObject API.
#[repr(C)]
pub struct NativeExchangeApi {
    pub version: DLPackVersion,
    pub struct_size: usize,
    pub managed_version: DLPackVersion,
    pub capabilities: u64,
    pub allocate: Allocator,
    pub current_work_stream: unsafe extern "C" fn(i32, i32, *mut *mut c_void) -> i32,
    pub import_versioned: unsafe extern "C" fn(
        *mut *mut DLManagedTensorVersioned,
        usize,
        i32,
        *mut DlHandle,
    ) -> Status,
    pub export_versioned:
        unsafe extern "C" fn(DlHandle, i32, *mut *mut DLManagedTensorVersioned) -> Status,
    pub release_managed: unsafe extern "C" fn(*mut *mut DLManagedTensorVersioned) -> Status,
    pub release_tensor: extern "C" fn(DlHandle) -> Status,
    pub dtype_supported: extern "C" fn(DLDevice, DLDataType) -> u8,
    pub import_self_allocated:
        unsafe extern "C" fn(*mut *mut DLManagedTensorVersioned, i32, *mut DlHandle) -> Status,
    pub abi_layout: unsafe extern "C" fn(*mut AbiLayout) -> Status,
}

#[no_mangle]
pub extern "C" fn aixr_dlpack_dtype_supported(device: DLDevice, dtype: DLDataType) -> u8 {
    u8::from(
        device
            == (DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            })
            && DLPackDType::from_abi(dtype).is_ok(),
    )
}

static V1: NativeExchangeApi = NativeExchangeApi {
    version: DLPackVersion {
        major: EXCHANGE_MAJOR,
        minor: EXCHANGE_MINOR,
    },
    struct_size: std::mem::size_of::<NativeExchangeApi>(),
    managed_version: DLPackVersion {
        major: DLPACK_MAJOR,
        minor: DLPACK_MINOR,
    },
    capabilities: NATIVE_CAPABILITIES,
    allocate: aixr_dlpack_allocate_managed,
    current_work_stream: aixr_dlpack_cpu_current_work_stream,
    import_versioned: aixr_dlpack_import_versioned,
    export_versioned: aixr_dlpack_export_versioned,
    release_managed: aixr_dlpack_release_versioned,
    release_tensor: aixr_dlpack_tensor_release,
    dtype_supported: aixr_dlpack_dtype_supported,
    import_self_allocated: aixr_dlpack_import_self_allocated,
    abi_layout: aixr_dlpack_abi_layout,
};

/// Consumers request exact major, minimum minor, minimum structure size and
/// required capability bits. NULL indicates no safe matching table. Returned
/// pointer has static process/library lifetime and is immutable.
#[no_mangle]
pub extern "C" fn aixr_dlpack_native_exchange(
    major: u32,
    min_minor: u32,
    min_size: usize,
    required_caps: u64,
) -> *const NativeExchangeApi {
    if major != V1.version.major
        || min_minor > V1.version.minor
        || min_size > V1.struct_size
        || required_caps & !V1.capabilities != 0
    {
        ptr::null()
    } else {
        &V1
    }
}
