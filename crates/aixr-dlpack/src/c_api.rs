//! Small standalone C adapter to native typed CPU tensors. Numeric handles are never
//! dereferenced as host pointers. Not interchangeable with aixr-capi handles.
use crate::{
    abi::*,
    error::{err, Error, ErrorKind as K, Result},
    export_legacy_native_copy, export_versioned_native_copy, pointers, CopyMode, DLPackDType,
    ImportLimits, InteropTensor, LegacyOwner, NativeTensor, VersionedOwner,
};
use crate::{Complex32, Complex64, ComplexBFloat, ComplexHalf};
use aixr_core::DType;
use std::{
    cell::RefCell,
    collections::BTreeMap,
    ffi::c_char,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{atomic::AtomicU64, Mutex, OnceLock},
};

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DlHandle {
    pub token: u64,
}
pub type Status = i32;
const MAX_HANDLES: usize = 4096;
const MAX_BYTES: usize = 512 * 1024 * 1024;
#[derive(Default)]
struct Handles {
    items: BTreeMap<DlHandle, InteropTensor>,
    logical_bytes: usize,
}
// Reserve namespace bits, separating DLPack handles from ordinary low
// sequence tokens in current other Aixr registries. This is not a global
// namespace guarantee for unrelated libraries. The monotonically
// increasing generation is never reused, even after release.
const HANDLE_NAMESPACE: u64 = 0xD1A0_0000_0000_0000;
static NEXT: AtomicU64 = AtomicU64::new(1);
fn registry() -> &'static Mutex<Handles> {
    static REG: OnceLock<Mutex<Handles>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(Handles::default()))
}
pub(crate) fn insert(t: InteropTensor) -> Result<DlHandle> {
    let bytes = t.charge_bytes()?;
    let mut r = registry().lock().unwrap_or_else(|e| e.into_inner());
    if r.items.len() >= MAX_HANDLES || bytes > MAX_BYTES - r.logical_bytes {
        drop(r); // Producer callback may re-enter the registry on rejection.
        return Err(err(K::Limit, "interop tensor registry quota exceeded"));
    }
    let id = crate::epoch::allocate(HANDLE_NAMESPACE, &NEXT)?;
    r.items.insert(id, t);
    r.logical_bytes += bytes;
    Ok(id)
}
/// Publish all native handles under a single registry lock.
pub(crate) fn insert_batch(tensors: Vec<InteropTensor>) -> Result<Vec<DlHandle>> {
    let mut bytes = 0usize;
    for t in &tensors {
        let charge = t.charge_bytes()?;
        bytes = bytes
            .checked_add(charge)
            .ok_or_else(|| err(K::Overflow, "batch registry charge"))?;
    }
    let mut ids = Vec::new();
    ids.try_reserve_exact(tensors.len())
        .map_err(|_| err(K::Allocation, "batch handle table"))?;
    let mut r = registry().lock().unwrap_or_else(|e| e.into_inner());
    if tensors.len() > MAX_HANDLES - r.items.len() || bytes > MAX_BYTES - r.logical_bytes {
        drop(r);
        return Err(err(K::Limit, "batch registry quota exceeded"));
    }
    // Preallocate all generations; a failed generation cannot publish a
    // proper subset. Generations are never recycled.
    for _ in &tensors {
        ids.push(crate::epoch::allocate(HANDLE_NAMESPACE, &NEXT)?);
    }
    for (id, t) in ids.iter().copied().zip(tensors) {
        r.items.insert(id, t);
    }
    r.logical_bytes += bytes;
    Ok(ids)
}
/// Remove an entire verified batch before any producer callback can run.
pub(crate) fn release_batch(ids: &[DlHandle]) -> Result<()> {
    let mut seen = std::collections::BTreeSet::new();
    let mut removed = Vec::new();
    removed
        .try_reserve_exact(ids.len())
        .map_err(|_| err(K::Allocation, "batch release table"))?;
    let mut r = registry().lock().unwrap_or_else(|e| e.into_inner());
    let mut bytes = 0usize;
    for id in ids {
        if !seen.insert(*id) {
            return Err(err(K::InvalidHandle, "duplicate batch release handle"));
        }
        let t = r
            .items
            .get(id)
            .ok_or_else(|| err(K::InvalidHandle, "stale batch release handle"))?;
        bytes = bytes
            .checked_add(t.charge_bytes()?)
            .ok_or_else(|| err(K::Overflow, "batch release charge"))?;
    }
    let new_bytes = r
        .logical_bytes
        .checked_sub(bytes)
        .ok_or_else(|| err(K::Native, "batch release charge underflow"))?;
    for id in ids {
        removed.push(r.items.remove(id).expect("validated batch token"));
    }
    r.logical_bytes = new_bytes;
    drop(r);
    drop(removed);
    Ok(())
}
pub(crate) fn tensor(id: DlHandle) -> Result<InteropTensor> {
    registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .items
        .get(&id)
        .cloned()
        .ok_or_else(|| err(K::InvalidHandle, "invalid or stale interop handle"))
}
thread_local! {static LAST:RefCell<Option<Error>>=const{RefCell::new(None)};}
fn set(e: Option<Error>) {
    let _ = LAST.try_with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut() {
            *slot = e;
        }
    });
}
pub(crate) fn boundary(f: impl FnOnce() -> Result<()>) -> Status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            set(None);
            0
        }
        Ok(Err(e)) => {
            let status = e.kind as i32;
            set(Some(e));
            status
        }
        Err(_) => {
            set(Some(err(
                K::Panic,
                "Rust panic caught at DLPack C boundary",
            )));
            K::Panic as i32
        }
    }
}
#[no_mangle]
pub extern "C" fn aixr_dlpack_abi_version() -> u32 {
    0x0001_0000
}
#[no_mangle]
pub extern "C" fn aixr_dlpack_last_error_code() -> Status {
    LAST.try_with(|slot| {
        slot.try_borrow()
            .ok()
            .and_then(|v| v.as_ref().map(|e| e.kind as i32))
            .unwrap_or(0)
    })
    .unwrap_or(K::Native as i32)
}
/// Copy thread-local error text including terminating NUL. Does not reset it.
///
/// # Safety
/// dst and required are valid writable nonoverlapping regions.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_last_error_message(
    dst: *mut c_char,
    capacity: usize,
    required: *mut usize,
) -> Status {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let mut bytes = LAST
            .try_with(|slot| {
                slot.try_borrow()
                    .ok()
                    .and_then(|v| v.as_ref().map(|e| e.to_string()))
                    .unwrap_or_default()
            })
            .unwrap_or_default()
            .into_bytes();
        bytes
            .iter_mut()
            .filter(|v| **v == 0)
            .for_each(|v| *v = b'?');
        bytes.push(0);
        unsafe { pointers::copy_out(&bytes, dst.cast(), capacity, required) }
    }));
    match res {
        Ok(Ok(())) => 0,
        Ok(Err(e)) => e.kind as i32,
        Err(_) => K::Panic as i32,
    }
}
/// Consume a legacy source slot after acquiring its producer deleter. Slot is
/// cleared before descriptor validation/copy; subsequent success/error invokes
/// original deleter once. Result handle remains unchanged on error.
///
/// # Safety
/// src/out are writable non-overlapping objects. *src is a live producer-owned
/// managed object; actual readable metadata and backing extent are guaranteed.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_import_legacy_copy(
    src: *mut *mut DLManagedTensor,
    backing_bytes: usize,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let p = unsafe { pointers::read(src.cast_const()) }?;
        let owner = unsafe { LegacyOwner::take(p) }?;
        unsafe {
            pointers::write(src, std::ptr::null_mut())?;
        }
        let t = unsafe { owner.copy_native_tensor(backing_bytes, ImportLimits::default()) }?;
        drop(owner);
        let id = insert(t.into())?;
        unsafe { pointers::write(out, id) }
    })
}
/// Consume versioned managed source with the same contract as legacy import.
/// Unknown major calls original deleter via stable prefix only.
///
/// # Safety
/// src/out valid writable disjoint slots, *src is uniquely owned producer token,
/// readable metadata and truthful backing extent are caller obligations.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_import_versioned_copy(
    src: *mut *mut DLManagedTensorVersioned,
    backing_bytes: usize,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let p = unsafe { pointers::read(src.cast_const()) }?;
        let owner = unsafe { VersionedOwner::take(p) }?;
        unsafe {
            pointers::write(src, std::ptr::null_mut())?;
        }
        let t = unsafe { owner.copy_native_tensor(backing_bytes, ImportLimits::default()) }?;
        drop(owner);
        let id = insert(t.into())?;
        unsafe { pointers::write(out, id) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_dlpack_tensor_release(id: DlHandle) -> Status {
    boundary(|| {
        let mut r = registry().lock().unwrap_or_else(|e| e.into_inner());
        let charge = r
            .items
            .get(&id)
            .ok_or_else(|| err(K::InvalidHandle, "invalid or stale interop handle"))?
            .charge_bytes()?;
        let new_bytes = r
            .logical_bytes
            .checked_sub(charge)
            .ok_or_else(|| err(K::Native, "interop registry charge underflow"))?;
        let t = r.items.remove(&id).expect("verified live handle");
        r.logical_bytes = new_bytes;
        drop(r);
        drop(t);
        Ok(())
    })
}
/// Return an independent managed legacy copy; receiver owns the token.
///
/// # Safety
/// out points to valid writable storage; receiver calls deleter once.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_export_legacy_copy(
    id: DlHandle,
    out: *mut *mut DLManagedTensor,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let t = tensor(id)?.materialize()?;
        let export = export_legacy_native_copy(&t, ImportLimits::default())?;
        unsafe { pointers::write(out, export.into_raw()) }
    })
}
/// Return an independent versioned 1.4 copy with IS_COPIED flag.
///
/// # Safety
/// out points to valid writable storage; receiver calls deleter once.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_export_versioned_copy(
    id: DlHandle,
    out: *mut *mut DLManagedTensorVersioned,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let t = tensor(id)?.materialize()?;
        let export = export_versioned_native_copy(&t, ImportLimits::default())?;
        unsafe { pointers::write(out, export.into_raw()) }
    })
}
/// Release one producer-managed token and clear the caller slot. A NULL token
/// in a valid slot is an idempotent no-op; duplicate dangling pointer copies
/// remain invalid and must never be reused.
///
/// # Safety
/// slot is valid writable storage, *slot is NULL or a uniquely owned token.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_release_legacy(slot: *mut *mut DLManagedTensor) -> Status {
    boundary(|| {
        let p = unsafe { pointers::read(slot.cast_const()) }?;
        if p.is_null() {
            return Ok(());
        }
        let owner = unsafe { LegacyOwner::take(p) }?;
        unsafe {
            pointers::write(slot, std::ptr::null_mut())?;
        }
        drop(owner);
        Ok(())
    })
}
/// Release a versioned producer-managed token even with unknown ABI major.
///
/// # Safety
/// slot is valid writable storage, *slot is NULL or a uniquely owned token.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_release_versioned(
    slot: *mut *mut DLManagedTensorVersioned,
) -> Status {
    boundary(|| {
        let p = unsafe { pointers::read(slot.cast_const()) }?;
        if p.is_null() {
            return Ok(());
        }
        let owner = unsafe { VersionedOwner::take(p) }?;
        unsafe {
            pointers::write(slot, std::ptr::null_mut())?;
        }
        drop(owner);
        Ok(())
    })
}
fn read_admission(
    tensor: &InteropTensor,
    dtype: DLPackDType,
    out_null: bool,
    capacity: usize,
    n: *mut usize,
) -> Result<bool> {
    if tensor.dtype() != dtype {
        return Err(err(K::UnsupportedDType, "read dtype differs"));
    }
    pointers::check(n.cast_const(), 1)?;
    if out_null && capacity == 0 {
        unsafe { pointers::write(n, tensor.numel()) }?;
        return Ok(false);
    }
    if out_null {
        return Err(err(K::Null, "null output with nonzero capacity"));
    }
    if capacity < tensor.numel() {
        unsafe { pointers::write(n, tensor.numel()) }?;
        return Err(err(K::BufferTooSmall, "destination capacity too small"));
    }
    Ok(true)
}
/// Consume a versioned managed token using explicit copy negotiation.
/// # Safety
/// Source/output slots unique and disjoint. Mode 0 has existing copy contract;
/// modes 1/2 require immutable thread-safe producer backing and its deleter
/// callable on any thread until the last retained view/managed export is
/// dropped. Flags alone do not establish pointer validity or immutability.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_import_versioned(
    src: *mut *mut DLManagedTensorVersioned,
    backing_bytes: usize,
    mode: i32,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        let mode = CopyMode::try_from(mode)?;
        pointers::check(out.cast_const(), 1)?;
        let p = unsafe { pointers::read(src.cast_const()) }?;
        let owner = unsafe { VersionedOwner::take(p) }?;
        unsafe { pointers::write(src, std::ptr::null_mut()) }?;
        let tensor = unsafe {
            crate::borrowed::import_owner(owner, backing_bytes, ImportLimits::default(), mode)
        }?;
        let id = insert(tensor)?;
        unsafe { pointers::write(out, id) }
    })
}
/// Report 1 for a foreign-backed borrowed view, 0 for owned native storage.
/// # Safety
/// out valid writable byte; no pointer is exposed.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_tensor_is_borrowed(id: DlHandle, out: *mut u8) -> Status {
    boundary(|| {
        let t = tensor(id)?;
        unsafe { pointers::write(out, u8::from(t.is_borrowed())) }
    })
}
/// Negotiated versioned export. Mode 2 never exports owned Rust native
/// storage pointers. Read-only alias exports retain foreign producer owner.
/// # Safety
/// out valid writable slot and caller obeys READ_ONLY, releases token once.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_export_versioned(
    id: DlHandle,
    mode: i32,
    out: *mut *mut DLManagedTensorVersioned,
) -> Status {
    boundary(|| {
        let mode = CopyMode::try_from(mode)?;
        pointers::check(out.cast_const(), 1)?;
        let t = tensor(id)?;
        let export = crate::export_versioned_native(&t, ImportLimits::default(), mode)?;
        unsafe { pointers::write(out, export.into_raw()) }
    })
}
macro_rules! read_typed {
    ($name:ident,$ty:ty,$dtype:expr,$read:ident,$slice:ident,$borrowed:ident) => {
        /// Exact dtype native row-major copy, NULL/zero capacity queries count.
        ///
        /// # Safety
        /// output/count writable valid disjoint ranges.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            id: DlHandle,
            out: *mut $ty,
            capacity: usize,
            n: *mut usize,
        ) -> Status {
            boundary(|| {
                let owned = tensor(id)?;
                if !read_admission(
                    &owned,
                    DLPackDType::from($dtype),
                    out.is_null(),
                    capacity,
                    n,
                )? {
                    return Ok(());
                }
                pointers::check(out.cast_const(), owned.numel())?;
                let owned = match owned {
                    InteropTensor::Borrowed(v) => {
                        let values = v.$borrowed()?;
                        return unsafe { pointers::copy_out(&values, out, capacity, n) };
                    }
                    InteropTensor::Owned(t) => t,
                };
                let t = owned.as_float()?;
                if t.dtype() != $dtype {
                    return Err(err(K::UnsupportedDType, "read dtype differs"));
                }
                if out.is_null() && capacity == 0 {
                    return unsafe { pointers::write(n, t.numel()) };
                }
                pointers::check(n.cast_const(), 1)?;
                if out.is_null() {
                    return Err(err(K::Null, "null output with nonzero capacity"));
                }
                if capacity < t.numel() {
                    unsafe { pointers::write(n, t.numel())? };
                    return Err(err(K::BufferTooSmall, "destination capacity too small"));
                }
                if let Some(values) = t.$slice()? {
                    return unsafe { pointers::copy_out(values, out, capacity, n) };
                }
                let values = t.$read()?;
                unsafe { pointers::copy_out(&values, out, capacity, n) }
            })
        }
    };
}
read_typed!(
    aixr_dlpack_tensor_read_f32,
    f32,
    DType::F32,
    to_vec_f32,
    as_f32_slice,
    read_f32
);
read_typed!(
    aixr_dlpack_tensor_read_f64,
    f64,
    DType::F64,
    to_vec_f64,
    as_f64_slice,
    read_f64
);

macro_rules! read_native_int {
    ($name:ident, $variant:ident, $ty:ty, $values:expr, $borrowed:ident) => {
        /// Exact typed row-major CPU copy. BOOL uses canonical bytes 0/1,
        /// never a Rust bool pointer exposed to C.
        ///
        /// # Safety
        /// out and n are valid writable disjoint ranges. NULL/0 queries n.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            id: DlHandle,
            out: *mut $ty,
            capacity: usize,
            n: *mut usize,
        ) -> Status {
            boundary(|| {
                let native = tensor(id)?;
                if !read_admission(&native, DLPackDType::$variant, out.is_null(), capacity, n)? {
                    return Ok(());
                }
                pointers::check(out.cast_const(), native.numel())?;
                let native = match native {
                    InteropTensor::Borrowed(v) => {
                        let values = v.$borrowed()?;
                        return unsafe { pointers::copy_out(&values, out, capacity, n) };
                    }
                    InteropTensor::Owned(t) => t,
                };
                let NativeTensor::$variant(t) = native else {
                    return Err(err(K::UnsupportedDType, "read dtype differs"));
                };
                if out.is_null() && capacity == 0 {
                    return unsafe { pointers::write(n, t.numel()) };
                }
                pointers::check(n.cast_const(), 1)?;
                if out.is_null() {
                    return Err(err(K::Null, "null output with nonzero capacity"));
                }
                if capacity < t.numel() {
                    unsafe { pointers::write(n, t.numel())? };
                    return Err(err(K::BufferTooSmall, "destination capacity too small"));
                }
                let values: Vec<$ty> = ($values)(t.to_vec()?)?;
                unsafe { pointers::copy_out(&values, out, capacity, n) }
            })
        }
    };
}
read_native_int!(
    aixr_dlpack_tensor_read_i32,
    I32,
    i32,
    Ok::<_, Error>,
    read_i32
);
read_native_int!(
    aixr_dlpack_tensor_read_i64,
    I64,
    i64,
    Ok::<_, Error>,
    read_i64
);
read_native_int!(aixr_dlpack_tensor_read_u8, U8, u8, Ok::<_, Error>, read_u8);
read_native_int!(
    aixr_dlpack_tensor_read_bool,
    Bool,
    u8,
    |v: Vec<bool>| {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(v.len())
            .map_err(|_| err(K::Allocation, "BOOL8 reader allocation failed"))?;
        bytes.extend(v.into_iter().map(u8::from));
        Ok::<_, Error>(bytes)
    },
    read_bool8
);

read_native_int!(aixr_dlpack_tensor_read_i8, I8, i8, Ok::<_, Error>, read_i8);
read_native_int!(
    aixr_dlpack_tensor_read_i16,
    I16,
    i16,
    Ok::<_, Error>,
    read_i16
);
read_native_int!(
    aixr_dlpack_tensor_read_u16,
    U16,
    u16,
    Ok::<_, Error>,
    read_u16
);
read_native_int!(
    aixr_dlpack_tensor_read_u32,
    U32,
    u32,
    Ok::<_, Error>,
    read_u32
);
read_native_int!(
    aixr_dlpack_tensor_read_u64,
    U64,
    u64,
    Ok::<_, Error>,
    read_u64
);
read_native_int!(
    aixr_dlpack_tensor_read_complex32,
    Complex32,
    ComplexHalf,
    Ok::<_, Error>,
    read_complex32
);
read_native_int!(
    aixr_dlpack_tensor_read_bcomplex32,
    BComplex32,
    ComplexBFloat,
    Ok::<_, Error>,
    read_bcomplex32
);
read_native_int!(
    aixr_dlpack_tensor_read_complex64,
    Complex64,
    Complex32,
    Ok::<_, Error>,
    read_complex64
);
read_native_int!(
    aixr_dlpack_tensor_read_complex128,
    Complex128,
    Complex64,
    Ok::<_, Error>,
    read_complex128
);
macro_rules! read_compact_bits {
    ($name:ident, $dtype:ident, $borrowed:ident) => {
        /// Copy exact raw compact floating bits, including signed zero and NaN payload.
        /// # Safety
        /// out and n are valid writable disjoint ranges. NULL/0 queries n.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            id: DlHandle,
            out: *mut u16,
            capacity: usize,
            n: *mut usize,
        ) -> Status {
            boundary(|| {
                let native = tensor(id)?;
                if !read_admission(&native, DLPackDType::$dtype, out.is_null(), capacity, n)? {
                    return Ok(());
                }
                pointers::check(out.cast_const(), native.numel())?;
                match native {
                    InteropTensor::Borrowed(v) => unsafe {
                        pointers::copy_out(&v.$borrowed()?, out, capacity, n)
                    },
                    InteropTensor::Owned(NativeTensor::Compact(t)) => unsafe {
                        pointers::copy_out(t.bits(), out, capacity, n)
                    },
                    _ => Err(err(K::UnsupportedDType, "compact storage dtype mismatch")),
                }
            })
        }
    };
}
read_compact_bits!(aixr_dlpack_tensor_read_f16_bits, F16, read_f16_bits);
read_compact_bits!(aixr_dlpack_tensor_read_bf16_bits, BF16, read_bf16_bits);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbiLayout {
    pub tensor_size: usize,
    pub tensor_align: usize,
    pub legacy_size: usize,
    pub versioned_size: usize,
    pub data_offset: usize,
    pub device_offset: usize,
    pub ndim_offset: usize,
    pub dtype_offset: usize,
    pub shape_offset: usize,
    pub strides_offset: usize,
    pub byte_offset_offset: usize,
    pub legacy_deleter_offset: usize,
    pub versioned_deleter_offset: usize,
    pub versioned_flags_offset: usize,
    pub versioned_tensor_offset: usize,
}
/// Report the native Rust ABI layout for comparison with official C header.
///
/// # Safety
/// out references valid writable AbiLayout storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_abi_layout(out: *mut AbiLayout) -> Status {
    boundary(|| {
        use std::mem::{align_of, offset_of, size_of};
        unsafe {
            pointers::write(
                out,
                AbiLayout {
                    tensor_size: size_of::<DLTensor>(),
                    tensor_align: align_of::<DLTensor>(),
                    legacy_size: size_of::<DLManagedTensor>(),
                    versioned_size: size_of::<DLManagedTensorVersioned>(),
                    data_offset: offset_of!(DLTensor, data),
                    device_offset: offset_of!(DLTensor, device),
                    ndim_offset: offset_of!(DLTensor, ndim),
                    dtype_offset: offset_of!(DLTensor, dtype),
                    shape_offset: offset_of!(DLTensor, shape),
                    strides_offset: offset_of!(DLTensor, strides),
                    byte_offset_offset: offset_of!(DLTensor, byte_offset),
                    legacy_deleter_offset: offset_of!(DLManagedTensor, deleter),
                    versioned_deleter_offset: offset_of!(DLManagedTensorVersioned, deleter),
                    versioned_flags_offset: offset_of!(DLManagedTensorVersioned, flags),
                    versioned_tensor_offset: offset_of!(DLManagedTensorVersioned, dl_tensor),
                },
            )
        }
    })
}

fn policy_from_abi(policy: i32) -> Result<aixr_integer::OverflowPolicy> {
    use aixr_integer::OverflowPolicy::*;
    match policy {
        0 => Ok(Checked),
        1 => Ok(Saturating),
        2 => Ok(Wrapping),
        _ => Err(err(K::InvalidData, "unknown overflow policy")),
    }
}
fn arithmetic_from_abi(op: i32) -> Result<aixr_integer::Arithmetic> {
    use aixr_integer::Arithmetic::*;
    match op {
        0 => Ok(Add),
        1 => Ok(Sub),
        2 => Ok(Mul),
        3 => Ok(Div),
        4 => Ok(Rem),
        5 => Ok(Min),
        6 => Ok(Max),
        _ => Err(err(K::InvalidData, "unknown integer arithmetic operation")),
    }
}
const MAX_MAC: usize = 67_108_864;

/// Actual integer arithmetic on native typed copies or materialized views.
/// Output slot is unchanged on error. Imported handles remain owned by caller.
///
/// # Safety
/// out points to valid disjoint writable storage and must not overwrite
/// an owned handle. Inputs are live numeric tokens, not pointers.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_integer_binary(
    a: DlHandle,
    b: DlHandle,
    op: i32,
    policy: i32,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let op = arithmetic_from_abi(op)?;
        let policy = policy_from_abi(policy)?;
        let x = tensor(a)?.materialize()?;
        let y = tensor(b)?.materialize()?;
        let result = x.integer_binary(&y, op, policy, ImportLimits::default())?;
        let id = insert(result.into())?;
        unsafe { pointers::write(out, id) }
    })
}

/// Native row-major ordered integer reduction; axis -1 means all axes.
/// # Safety
/// out points to valid disjoint writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_integer_reduce(
    a: DlHandle,
    axis: i32,
    op: i32,
    policy: i32,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        use aixr_integer::Reduction::*;
        pointers::check(out.cast_const(), 1)?;
        let axis = match axis {
            -1 => None,
            a if a >= 0 => Some(a as usize),
            _ => return Err(err(K::InvalidShape, "axis must be -1 or nonnegative")),
        };
        let op = match op {
            0 => Sum,
            1 => Product,
            2 => Min,
            3 => Max,
            _ => return Err(err(K::InvalidData, "unknown reduction")),
        };
        let policy = policy_from_abi(policy)?;
        let x = tensor(a)?.materialize()?;
        let id = insert(
            x.integer_reduce(axis, op, policy, ImportLimits::default())?
                .into(),
        )?;
        unsafe { pointers::write(out, id) }
    })
}

/// Native integer matmul; bounded worst-case MAC count.
/// # Safety
/// out points to valid disjoint writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_integer_matmul(
    a: DlHandle,
    b: DlHandle,
    policy: i32,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let policy = policy_from_abi(policy)?;
        let x = tensor(a)?.materialize()?;
        let y = tensor(b)?.materialize()?;
        let id = insert(
            x.integer_matmul(&y, policy, ImportLimits::default(), MAX_MAC)?
                .into(),
        )?;
        unsafe { pointers::write(out, id) }
    })
}

/// Native compact F16/BF16 matrix multiply with F32 accumulation/output.
/// # Safety
/// out points to valid disjoint writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_compact_matmul(
    a: DlHandle,
    b: DlHandle,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let x = tensor(a)?.materialize()?;
        let y = tensor(b)?.materialize()?;
        let id = insert(
            x.compact_matmul(&y, ImportLimits::default(), MAX_MAC)?
                .into(),
        )?;
        unsafe { pointers::write(out, id) }
    })
}

/// Native complex arithmetic, equal-shape or scalar broadcast.
/// # Safety
/// out points to valid disjoint writable storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_complex_binary(
    a: DlHandle,
    b: DlHandle,
    op: i32,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        use crate::ComplexOp::*;
        pointers::check(out.cast_const(), 1)?;
        let op = match op {
            0 => Add,
            1 => Sub,
            2 => Mul,
            _ => return Err(err(K::InvalidData, "unknown complex op")),
        };
        let x = tensor(a)?.materialize()?;
        let y = tensor(b)?.materialize()?;
        let id = insert(x.complex_binary(&y, op, ImportLimits::default())?.into())?;
        unsafe { pointers::write(out, id) }
    })
}

/// Import a live allocation exported or allocated by this producer. Determine
/// actual accessible extent from its private registry rather than caller input.
/// Reject unregistered descriptors without dereferencing them or consuming
/// their source slot. For a known descriptor, subsequent failure consumes
/// the acquired unique ownership and calls the original producer deleter.
/// # Safety
/// src/out are live disjoint slots. The source is the unique owned token or
/// an unregistered token that the caller retains. Do not pass dangling copies.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_import_self_allocated(
    src: *mut *mut DLManagedTensorVersioned,
    mode: i32,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let mode = CopyMode::try_from(mode)?;
        let p = unsafe { pointers::read(src.cast_const()) }?;
        let known = crate::export::known_extent(p)
            .ok_or_else(|| err(K::Bounds, "no known producer allocation"))?;
        let owner = unsafe { VersionedOwner::take(p) }?;
        unsafe { pointers::write(src, std::ptr::null_mut()) }?;
        let t =
            unsafe { crate::borrowed::import_owner(owner, known, ImportLimits::default(), mode) }?;
        let id = insert(t)?;
        unsafe { pointers::write(out, id) }
    })
}
