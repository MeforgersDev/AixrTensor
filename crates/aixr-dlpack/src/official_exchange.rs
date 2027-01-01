//! Direct native consumer of the official DLPack 1.4 fast-exchange ABI.
//! A foreign producer supplies its real process-lifetime table. Only the
//! official C allocator and CPU stream callbacks are invoked; Python object
//! callbacks remain the producer's responsibility, and are never fabricated.
use crate::{
    abi::*,
    c_api::{boundary, insert, DlHandle, Status},
    error::{err, ErrorKind as K, Result},
    exchange::Allocator,
    layout::{compact_strides, DLPackDType, ImportLimits},
    plan_typed_descriptor, pointers, VersionedOwner,
};
use std::{
    ffi::{c_char, c_void},
    mem::{offset_of, size_of},
    ptr,
};

pub const OFFICIAL_CHAIN_LIMIT: usize = 16;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct OfficialExchangeHeader {
    pub version: DLPackVersion,
    pub prev_api: *mut OfficialExchangeHeader,
}
pub type FromObject = unsafe extern "C" fn(*mut c_void, *mut *mut DLManagedTensorVersioned) -> i32;
pub type ToObject = unsafe extern "C" fn(*mut DLManagedTensorVersioned, *mut *mut c_void) -> i32;
pub type BorrowObject = unsafe extern "C" fn(*mut c_void, *mut DLTensor) -> i32;
pub type WorkStream = unsafe extern "C" fn(i32, i32, *mut *mut c_void) -> i32;

/// Exact field ordering of the official v1.4 header. This is a borrowed
/// foreign table layout, not an Aixr-originated Python exchange producer.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OfficialExchangeTable {
    pub header: OfficialExchangeHeader,
    pub managed_tensor_allocator: Option<Allocator>,
    pub managed_tensor_from_py_object_no_sync: Option<FromObject>,
    pub managed_tensor_to_py_object_no_sync: Option<ToObject>,
    pub dltensor_from_py_object_no_sync: Option<BorrowObject>,
    pub current_work_stream: Option<WorkStream>,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OfficialExchangeInfo {
    pub version: DLPackVersion,
    pub links_examined: u32,
    pub has_borrow_object: u32,
    pub header_size: usize,
    pub table_size: usize,
    pub prev_api_offset: usize,
    pub allocator_offset: usize,
    pub from_object_offset: usize,
    pub to_object_offset: usize,
    pub borrow_object_offset: usize,
    pub stream_offset: usize,
}

struct Selected {
    table: OfficialExchangeTable,
    info: OfficialExchangeInfo,
}

/// Walk only the stable header through unsupported major/minor versions.
/// Current native implementation knows the exact official 1.4 table;
/// unsupported or too old tables must supply a compatible predecessor.
/// # Safety
/// Every followed header must be live, aligned, immutable/readable and the
/// selected v1.4 table must be fully readable with valid callable pointers.
unsafe fn select(mut p: *const OfficialExchangeHeader, min_minor: u32) -> Result<Selected> {
    if min_minor > DLPACK_MINOR {
        return Err(err(
            K::UnsupportedVersion,
            "requested official exchange minor unsupported",
        ));
    }
    let mut visited = [ptr::null::<OfficialExchangeHeader>(); OFFICIAL_CHAIN_LIMIT];
    for i in 0..OFFICIAL_CHAIN_LIMIT {
        if p.is_null() {
            return Err(err(
                K::UnsupportedVersion,
                "no compatible official exchange table",
            ));
        }
        if visited[..i].contains(&p) {
            return Err(err(K::InvalidData, "cyclic official exchange chain"));
        }
        visited[i] = p;
        let header = unsafe { pointers::read(p) }?;
        if header.version.major == DLPACK_MAJOR && header.version.minor == DLPACK_MINOR {
            let table = unsafe { pointers::read(p.cast::<OfficialExchangeTable>()) }?;
            if table.managed_tensor_allocator.is_none()
                || table.managed_tensor_from_py_object_no_sync.is_none()
                || table.managed_tensor_to_py_object_no_sync.is_none()
                || table.current_work_stream.is_none()
            {
                return Err(err(
                    K::InvalidData,
                    "required official exchange callback missing",
                ));
            }
            return Ok(Selected {
                table,
                info: OfficialExchangeInfo {
                    version: header.version,
                    links_examined: (i + 1) as u32,
                    has_borrow_object: u32::from(table.dltensor_from_py_object_no_sync.is_some()),
                    header_size: size_of::<OfficialExchangeHeader>(),
                    table_size: size_of::<OfficialExchangeTable>(),
                    prev_api_offset: offset_of!(OfficialExchangeHeader, prev_api),
                    allocator_offset: offset_of!(OfficialExchangeTable, managed_tensor_allocator),
                    from_object_offset: offset_of!(
                        OfficialExchangeTable,
                        managed_tensor_from_py_object_no_sync
                    ),
                    to_object_offset: offset_of!(
                        OfficialExchangeTable,
                        managed_tensor_to_py_object_no_sync
                    ),
                    borrow_object_offset: offset_of!(
                        OfficialExchangeTable,
                        dltensor_from_py_object_no_sync
                    ),
                    stream_offset: offset_of!(OfficialExchangeTable, current_work_stream),
                },
            });
        }
        p = header.prev_api.cast_const();
    }
    Err(err(K::Limit, "official exchange chain limit exceeded"))
}

/// Query an actual foreign official exchange table without invoking callbacks.
///
/// # Safety
/// Every traversed header/table obeys the documented lifetime and readable
/// extent contract. out is disjoint and writable. Never pass an Aixr native
/// table to this function; it is a different ABI.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_official_exchange_info(
    header: *const OfficialExchangeHeader,
    min_minor: u32,
    out: *mut OfficialExchangeInfo,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let selected = unsafe { select(header, min_minor) }?;
        unsafe { pointers::write(out, selected.info) }
    })
}

unsafe extern "C" fn record_error(ctx: *mut c_void, _kind: *const c_char, _message: *const c_char) {
    // Callback is synchronous; we only need the exact cardinality, never read
    // producer error strings or require Python runtime/GIL.
    let count = unsafe { &mut *ctx.cast::<u32>() };
    *count = count.saturating_add(1);
}

struct Prototype {
    device: DLDevice,
    dtype: DLPackDType,
    shape: Vec<usize>,
    signed_shape: Vec<i64>,
    logical: usize,
}
impl Prototype {
    unsafe fn read(p: *const DLTensor) -> Result<Self> {
        pointers::check(p, 1)?;
        let device = unsafe { ptr::addr_of!((*p).device).read() };
        let dtype = DLPackDType::from_abi(unsafe { ptr::addr_of!((*p).dtype).read() })?;
        let rank = usize::try_from(unsafe { ptr::addr_of!((*p).ndim).read() })
            .map_err(|_| err(K::InvalidRank, "negative allocator prototype rank"))?;
        let limits = ImportLimits::default();
        if device
            != (DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            })
        {
            return Err(err(
                K::UnsupportedDevice,
                "official native allocator CPU0 only",
            ));
        }
        if rank > limits.max_rank {
            return Err(err(
                K::InvalidRank,
                "allocator prototype rank exceeds limit",
            ));
        }
        let shape_ptr = unsafe { ptr::addr_of!((*p).shape).read() };
        let signed_shape = unsafe { pointers::copy(shape_ptr.cast_const(), rank) }?;
        let shape = signed_shape
            .iter()
            .map(|&x| {
                usize::try_from(x)
                    .map_err(|_| err(K::InvalidShape, "invalid allocator prototype shape"))
            })
            .collect::<Result<Vec<_>>>()?;
        let count = aixr_core::Layout::checked_numel(&shape)?;
        let logical = count
            .checked_mul(dtype.size_bytes())
            .ok_or_else(|| err(K::Overflow, "allocator prototype bytes overflow"))?;
        if count > limits.max_elements || logical > limits.max_logical_bytes {
            return Err(err(K::Limit, "allocator prototype resource limit exceeded"));
        }
        Ok(Self {
            device,
            dtype,
            shape,
            signed_shape,
            logical,
        })
    }

    fn descriptor(&mut self) -> DLTensor {
        DLTensor {
            data: ptr::null_mut(),
            device: self.device,
            ndim: self.shape.len() as i32,
            dtype: self.dtype.abi(),
            shape: if self.signed_shape.is_empty() {
                ptr::null_mut()
            } else {
                self.signed_shape.as_mut_ptr()
            },
            strides: ptr::null_mut(),
            byte_offset: 0,
        }
    }
}

/// Discover the official foreign table, verify CPU stream semantics, invoke
/// its actual managed allocator, populate the returned dense CPU tensor with
/// exact caller-supplied scalar bytes and import an independent native copy.
/// Foreign storage is always released once its ownership prefix is acquired,
/// including protocol, descriptor, data and registry rejection.
///
/// # Safety
/// Header/table chain and callbacks must be genuine and live. Callbacks must
/// return normally (never unwind), run synchronously and not retain prototype
/// pointers; every non-NULL allocation result (even on erroneous status) must
/// be a live unique managed token with stable prefix/deleter. A compatible
/// allocator must supply actual distinct writable storage of at least the
/// requested bytes, valid metadata, and an immutable descriptor for this call.
/// source points to readable initialized, nonoverlapping bytes. out points to
/// a distinct writable handle slot. No Python callback is invoked.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_official_copy_cpu(
    header: *const OfficialExchangeHeader,
    min_minor: u32,
    prototype: *const DLTensor,
    source: *const u8,
    source_bytes: usize,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let mut request = unsafe { Prototype::read(prototype) }?;
        if source_bytes != request.logical {
            return Err(err(
                K::Bounds,
                "source byte count must equal prototype size",
            ));
        }
        pointers::check(source, source_bytes)?;
        let selected = unsafe { select(header, min_minor) }?;
        let stream = selected
            .table
            .current_work_stream
            .expect("validated callback");
        let allocator = selected
            .table
            .managed_tensor_allocator
            .expect("validated callback");

        // CPU contract: successful query MUST return NULL. A sentinel ensures
        // a callback that never writes the output is rejected.
        let mut stream_ptr = ptr::dangling_mut::<c_void>();
        if unsafe { stream(K_DL_CPU, 0, &mut stream_ptr) } != 0 || !stream_ptr.is_null() {
            return Err(err(K::InvalidData, "official CPU stream contract violated"));
        }
        let mut desc = request.descriptor();
        let mut result = ptr::null_mut();
        let mut errors = 0u32;
        let status = unsafe {
            allocator(
                &mut desc,
                &mut result,
                (&mut errors as *mut u32).cast(),
                Some(record_error),
            )
        };
        // Acquire a genuine returned token independent of status. A provider
        // returning a nonnull token with failure is malformed but its original
        // deleter is retained by this guard.
        if result.is_null() {
            return if status != 0 && errors == 1 {
                Err(err(K::Allocation, "foreign official allocator failed"))
            } else {
                Err(err(
                    K::InvalidData,
                    "foreign allocator status/error callback mismatch",
                ))
            };
        }
        let owner = unsafe { VersionedOwner::take(result) }?;
        if status != 0 || errors != 0 {
            return Err(err(
                K::InvalidData,
                "foreign allocator returned contradictory ownership",
            ));
        }
        let (foreign, convention) = unsafe { owner.checked_descriptor() }?;
        let flags = unsafe { owner.checked_flags() }?;
        if foreign.device != request.device
            || foreign.dtype != request.dtype.abi()
            || foreign.ndim != request.shape.len() as i32
            || flags != 0
            || foreign.byte_offset != 0
        {
            return Err(err(
                K::InvalidData,
                "foreign allocator violated requested descriptor",
            ));
        }
        let bytes = owner.bound_backing_bytes(request.logical)?;
        let plan =
            unsafe { plan_typed_descriptor(&foreign, bytes, convention, ImportLimits::default()) }?;
        if plan.shape != request.shape
            || plan.strides != compact_strides(&request.shape)?
            || plan.logical_bytes != request.logical
        {
            return Err(err(
                K::InvalidData,
                "foreign allocator did not return compact requested shape",
            ));
        }
        if bytes != 0 {
            // It is a fresh compact allocation, with the expected byte extent
            // independently requested and checked above. Raw bytes permit exact
            // scalar payload transfer (including NaN and signed zero).
            unsafe { ptr::copy_nonoverlapping(source, foreign.data.cast::<u8>(), bytes) };
        }
        let native = unsafe { owner.copy_native_tensor(bytes, ImportLimits::default()) }?;
        drop(owner);
        let id = insert(native.into())?;
        unsafe { pointers::write(out, id) }
    })
}
