//! Private aligned, independent copies exported with producer-owned metadata.
use crate::{
    abi::*,
    error::{err, ErrorKind as K, Result},
    layout::{compact_strides, DLPackDType, ImportLimits},
    NativeTensor,
};
use aixr_core::{DType, Tensor};
use std::{
    collections::BTreeMap,
    ffi::c_void,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr::NonNull,
    sync::{Mutex, OnceLock},
};

const ALIGN: usize = 256;
/// DLPack producer address alignment is guaranteed by the Rust allocator of this type.
#[repr(C, align(256))]
struct Block([u8; ALIGN]);
struct Manager {
    blocks: Vec<Block>,
    shape: Vec<i64>,
    strides: Vec<i64>,
}
/// Own-versioned producer allocations have stronger provenance than raw
/// foreign descriptors. Keep the original manager pointer and precise logical
/// backing extent independently of any mutable C descriptor fields.
#[derive(Clone, Copy)]
struct KnownAllocation {
    manager: NonNull<Manager>,
    data: usize,
    shape: usize,
    strides: usize,
    rank: usize,
    dtype: DLDataType,
    logical_bytes: usize,
    charged_bytes: usize,
}
// SAFETY: the manager is uniquely producer-owned until its managed token is
// consumed. The registry stores its original pointer only for reclamation,
// never creating overlapping references to its data. Metadata is copied by
// value. The caller retains the official unique managed token obligation.
unsafe impl Send for KnownAllocation {}

#[derive(Default)]
struct KnownRegistry {
    entries: BTreeMap<usize, KnownAllocation>,
    charged_bytes: usize,
}
const MAX_MANAGED_ALLOCATIONS: usize = 4096;
const MAX_MANAGED_BYTES: usize = 512 * 1024 * 1024;
fn known_registry() -> &'static Mutex<KnownRegistry> {
    static REGISTRY: OnceLock<Mutex<KnownRegistry>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(KnownRegistry::default()))
}

/// Lookup only a producer-owned address, without dereferencing an unknown
/// pointer. This checks live registry membership, not ownership of duplicate
/// or stale raw C pointer copies, which remain forbidden by DLPack.
pub(crate) fn known_extent(p: *mut DLManagedTensorVersioned) -> Option<usize> {
    known_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entries
        .get(&(p as usize))
        .map(|entry| entry.logical_bytes)
}

/// Validate that the descriptor still refers to actual producer-owned
/// storage and metadata. Consumers may reshape within original metadata
/// capacity and change strides/offset in place; changing pointers, dtype,
/// device or manager ownership is not admitted by the known-backed route.
/// # Safety
/// p is the unique live managed token while this function runs.
pub(crate) unsafe fn validate_known_extent(
    p: *mut DLManagedTensorVersioned,
) -> Result<Option<usize>> {
    let registry = known_registry().lock().unwrap_or_else(|e| e.into_inner());
    let Some(known) = registry.entries.get(&(p as usize)) else {
        return Ok(None);
    };
    // SAFETY: pointer was found in the producer's live registry, whose
    // deleter also takes this mutex before freeing. Unique-token ownership
    // forbids concurrent mutation of the descriptor by consumers.
    let managed = unsafe { &*p };
    let tensor = &managed.dl_tensor;
    if tensor.device
        != (DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        })
    {
        return Err(err(K::UnsupportedDevice, "owned allocation device changed"));
    }
    if tensor.dtype != known.dtype {
        return Err(err(K::UnsupportedDType, "owned allocation dtype changed"));
    }
    if managed.manager_ctx != known.manager.as_ptr().cast::<c_void>()
        || !managed
            .deleter
            .is_some_and(|f| std::ptr::fn_addr_eq(f, drop_versioned as VersionedDeleter))
    {
        return Err(err(K::InvalidData, "owned allocation manager changed"));
    }
    if tensor.data as usize != known.data
        || tensor.shape as usize != known.shape
        || tensor.strides as usize != known.strides
    {
        return Err(err(
            K::Bounds,
            "owned allocation backing or metadata pointer changed",
        ));
    }
    let rank = usize::try_from(tensor.ndim)
        .map_err(|_| err(K::InvalidRank, "negative owned descriptor rank"))?;
    if rank > known.rank {
        return Err(err(
            K::InvalidRank,
            "owned descriptor rank exceeds known metadata capacity",
        ));
    }
    Ok(Some(known.logical_bytes))
}

fn register_versioned(
    mut manager: Box<Manager>,
    dtype: DLDataType,
    logical_bytes: usize,
    flags: u64,
) -> Result<VersionedExport> {
    let dl_tensor = manager.descriptor(dtype)?;
    let rank = manager.shape.len();
    let mut managed = Box::new(DLManagedTensorVersioned {
        version: DLPackVersion {
            major: DLPACK_MAJOR,
            minor: DLPACK_MINOR,
        },
        manager_ctx: std::ptr::null_mut(),
        deleter: Some(drop_versioned),
        flags,
        dl_tensor,
    });
    let meta_entries = manager
        .shape
        .len()
        .checked_mul(2 * std::mem::size_of::<i64>())
        .ok_or_else(|| err(K::Overflow, "managed metadata charge overflow"))?;
    let charged_bytes = manager
        .blocks
        .len()
        .checked_mul(ALIGN)
        .and_then(|n| n.checked_add(meta_entries))
        .and_then(|n| {
            n.checked_add(
                std::mem::size_of::<Manager>() + std::mem::size_of::<DLManagedTensorVersioned>(),
            )
        })
        .ok_or_else(|| err(K::Overflow, "managed allocation charge overflow"))?;
    let mut registry = known_registry().lock().unwrap_or_else(|e| e.into_inner());
    if registry.entries.len() >= MAX_MANAGED_ALLOCATIONS
        || charged_bytes > MAX_MANAGED_BYTES - registry.charged_bytes
    {
        return Err(err(
            K::Limit,
            "live producer managed allocation quota exceeded",
        ));
    }
    let key = (&*managed) as *const DLManagedTensorVersioned as usize;
    if registry.entries.contains_key(&key) {
        return Err(err(
            K::Native,
            "managed descriptor address already registered",
        ));
    }
    let manager_ptr = NonNull::new(Box::into_raw(manager)).expect("Box pointer nonnull");
    managed.manager_ctx = manager_ptr.as_ptr().cast();
    registry.entries.insert(
        key,
        KnownAllocation {
            manager: manager_ptr,
            data: dl_tensor.data as usize,
            shape: dl_tensor.shape as usize,
            strides: dl_tensor.strides as usize,
            rank,
            dtype,
            logical_bytes,
            charged_bytes,
        },
    );
    registry.charged_bytes += charged_bytes;
    // Publication begins only after the original ownership and exact extent
    // are recorded. Neither Box is moved in memory or dropped afterwards.
    let ptr = NonNull::from(Box::leak(managed));
    Ok(VersionedExport { ptr: Some(ptr) })
}

impl Manager {
    fn new(t: &NativeTensor, limits: ImportLimits) -> Result<(Box<Self>, DLDataType)> {
        let mut manager = Self::allocate(t.shape(), t.dtype(), limits)?;
        let size = t.dtype().size_bytes();
        macro_rules! write_values {
            ($values:expr) => {{
                for (i, value) in ($values).into_iter().enumerate() {
                    let offset = i
                        .checked_mul(size)
                        .ok_or_else(|| err(K::Overflow, "export index overflow"))?;
                    manager.put(offset, &value.to_ne_bytes())?;
                }
            }};
        }
        match t {
            NativeTensor::Float(t) => match t.dtype() {
                DType::F32 => write_values!(t.to_vec_f32()?),
                DType::F64 => write_values!(t.to_vec_f64()?),
            },
            NativeTensor::I8(t) => write_values!(t.to_vec()?),
            NativeTensor::I16(t) => write_values!(t.to_vec()?),
            NativeTensor::U16(t) => write_values!(t.to_vec()?),
            NativeTensor::U32(t) => write_values!(t.to_vec()?),
            NativeTensor::U64(t) => write_values!(t.to_vec()?),
            NativeTensor::Compact(t) => write_values!(t.bits().iter().copied()),
            NativeTensor::Complex32(t) => {
                for (i, value) in t.as_slice().iter().enumerate() {
                    let offset = i * size;
                    manager.put(offset, &value.re_bits.to_ne_bytes())?;
                    manager.put(offset + 2, &value.im_bits.to_ne_bytes())?;
                }
            }
            NativeTensor::BComplex32(t) => {
                for (i, value) in t.as_slice().iter().enumerate() {
                    let offset = i * size;
                    manager.put(offset, &value.re_bits.to_ne_bytes())?;
                    manager.put(offset + 2, &value.im_bits.to_ne_bytes())?;
                }
            }
            NativeTensor::Complex64(t) => {
                for (i, value) in t.as_slice().iter().enumerate() {
                    let offset = i * size;
                    manager.put(offset, &value.re.to_ne_bytes())?;
                    manager.put(offset + 4, &value.im.to_ne_bytes())?;
                }
            }
            NativeTensor::Complex128(t) => {
                for (i, value) in t.as_slice().iter().enumerate() {
                    let offset = i * size;
                    manager.put(offset, &value.re.to_ne_bytes())?;
                    manager.put(offset + 8, &value.im.to_ne_bytes())?;
                }
            }
            NativeTensor::I32(t) => write_values!(t.to_vec()?),
            NativeTensor::I64(t) => write_values!(t.to_vec()?),
            NativeTensor::U8(t) => write_values!(t.to_vec()?),
            NativeTensor::Bool(t) => {
                for (i, value) in t.to_vec()?.into_iter().enumerate() {
                    manager.put(i, &[u8::from(value)])?;
                }
            }
        }
        Ok((manager, t.dtype().abi()))
    }
    fn allocate(shape: &[usize], dtype: DLPackDType, limits: ImportLimits) -> Result<Box<Self>> {
        let elements = aixr_core::Layout::checked_numel(shape)?;
        if shape.len() > limits.max_rank {
            return Err(err(K::InvalidRank, "export rank exceeds limit"));
        }
        if elements > limits.max_elements {
            return Err(err(K::Limit, "export element limit exceeded"));
        }
        let size = dtype.size_bytes();
        let bytes = elements
            .checked_mul(size)
            .ok_or_else(|| err(K::Overflow, "export byte count overflow"))?;
        if bytes > limits.max_logical_bytes || bytes > limits.max_touched_span_bytes {
            return Err(err(K::Limit, "export byte limit exceeded"));
        }
        let shape_i64 = shape
            .iter()
            .map(|&x| {
                i64::try_from(x)
                    .map_err(|_| err(K::InvalidShape, "dimension cannot fit DLPack i64"))
            })
            .collect::<Result<Vec<_>>>()?;
        let strides = compact_strides(shape)?;
        let count = bytes.div_ceil(ALIGN);
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count)
            .map_err(|_| err(K::Allocation, "aligned export allocation failed"))?;
        blocks.resize_with(count, || Block([0; ALIGN]));
        let manager = Box::new(Self {
            blocks,
            shape: shape_i64,
            strides,
        });
        Ok(manager)
    }
    fn put(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        let block = offset / ALIGN;
        let local = offset % ALIGN;
        let end = local
            .checked_add(data.len())
            .ok_or_else(|| err(K::Overflow, "export write overflow"))?;
        let dst = self
            .blocks
            .get_mut(block)
            .and_then(|b| b.0.get_mut(local..end))
            .ok_or_else(|| err(K::Bounds, "internal aligned export write out of range"))?;
        dst.copy_from_slice(data);
        Ok(())
    }
    fn descriptor(&mut self, dtype: DLDataType) -> Result<DLTensor> {
        let data = if self.blocks.is_empty() {
            std::ptr::null_mut()
        } else {
            self.blocks.as_mut_ptr().cast::<c_void>()
        };
        if !data.is_null() && !(data as usize).is_multiple_of(ALIGN) {
            return Err(err(
                K::Alignment,
                "internal 256-byte export alignment violated",
            ));
        }
        let ndim = i32::try_from(self.shape.len())
            .map_err(|_| err(K::InvalidRank, "rank exceeds DLPack i32"))?;
        Ok(DLTensor {
            data,
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim,
            dtype,
            shape: if ndim == 0 {
                std::ptr::null_mut()
            } else {
                self.shape.as_mut_ptr()
            },
            strides: if ndim == 0 {
                std::ptr::null_mut()
            } else {
                self.strides.as_mut_ptr()
            },
            byte_offset: 0,
        })
    }
}
/// RAII wrapper for a newly exported legacy managed tensor. C ownership is
/// transferred explicitly by into_raw. Consumer must then call its deleter once.
pub struct LegacyExport {
    ptr: Option<NonNull<DLManagedTensor>>,
}
/// RAII wrapper for a newly exported versioned managed tensor.
pub struct VersionedExport {
    ptr: Option<NonNull<DLManagedTensorVersioned>>,
}
impl LegacyExport {
    pub fn as_ptr(&self) -> *mut DLManagedTensor {
        self.ptr.expect("live exporter").as_ptr()
    }
    pub fn into_raw(mut self) -> *mut DLManagedTensor {
        self.ptr.take().expect("live exporter").as_ptr()
    }
}
impl VersionedExport {
    pub fn as_ptr(&self) -> *mut DLManagedTensorVersioned {
        self.ptr.expect("live exporter").as_ptr()
    }
    pub fn into_raw(mut self) -> *mut DLManagedTensorVersioned {
        self.ptr.take().expect("live exporter").as_ptr()
    }
}
impl Drop for LegacyExport {
    fn drop(&mut self) {
        if let Some(p) = self.ptr.take() {
            unsafe { drop_legacy(p.as_ptr()) }
        }
    }
}
impl Drop for VersionedExport {
    fn drop(&mut self) {
        if let Some(p) = self.ptr.take() {
            unsafe { drop_versioned(p.as_ptr()) }
        }
    }
}
unsafe extern "C" fn drop_legacy(ptr: *mut DLManagedTensor) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: ptr was produced by export_legacy_copy and is handed back
        // exactly once. The manager owns all backing data and metadata.
        let obj = unsafe { Box::from_raw(ptr) };
        if !obj.manager_ctx.is_null() {
            drop(unsafe { Box::from_raw(obj.manager_ctx.cast::<Manager>()) });
        }
        drop(obj);
    }));
}
pub(crate) unsafe extern "C" fn drop_versioned(ptr: *mut DLManagedTensorVersioned) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let known = {
            let mut registry = known_registry().lock().unwrap_or_else(|e| e.into_inner());
            let Some(known) = registry.entries.remove(&(ptr as usize)) else {
                return;
            };
            registry.charged_bytes -= known.charged_bytes;
            known
        };
        // SAFETY: the producer registry supplied the exact live allocation
        // once, independent of descriptor fields possibly modified by C.
        // A dangling duplicate raw address reused for a different allocation
        // remains forbidden by the official unique-token contract.
        drop(unsafe { Box::from_raw(known.manager.as_ptr()) });
        drop(unsafe { Box::from_raw(ptr) });
    }));
}
/// Explicitly copy a native tensor into independent writable aligned storage.
/// The original native tensor is never aliased. Legacy DLPack has no copy flag.
pub fn export_legacy_copy(t: &Tensor, limits: ImportLimits) -> Result<LegacyExport> {
    export_legacy_native_copy(&NativeTensor::Float(t.clone()), limits)
}
/// Export an independent aligned copy of any native supported CPU dtype.
pub fn export_legacy_native_copy(t: &NativeTensor, limits: ImportLimits) -> Result<LegacyExport> {
    let (mut manager, dtype) = Manager::new(t, limits)?;
    let dl_tensor = manager.descriptor(dtype)?;
    let managed = Box::new(DLManagedTensor {
        dl_tensor,
        manager_ctx: Box::into_raw(manager).cast(),
        deleter: Some(drop_legacy),
    });
    Ok(LegacyExport {
        ptr: Some(NonNull::from(Box::leak(managed))),
    })
}
/// Explicitly copy native data; emit DLPack 1.4, explicit strides, and IS_COPIED.
pub fn export_versioned_copy(t: &Tensor, limits: ImportLimits) -> Result<VersionedExport> {
    export_versioned_native_copy(&NativeTensor::Float(t.clone()), limits)
}
/// Export a native typed independent aligned CPU copy with IS_COPIED.
pub fn export_versioned_native_copy(
    t: &NativeTensor,
    limits: ImportLimits,
) -> Result<VersionedExport> {
    let (manager, dtype) = Manager::new(t, limits)?;
    register_versioned(manager, dtype, t.logical_bytes()?, FLAG_IS_COPIED)
}

/// Allocate a fresh writable CPU DLPack tensor, initialized to all-zero
/// scalar bytes. No payload is copied and IS_COPIED is not set.
pub fn allocate_versioned_cpu(
    shape: &[usize],
    dtype: DLPackDType,
    limits: ImportLimits,
) -> Result<VersionedExport> {
    let manager = Manager::allocate(shape, dtype, limits)?;
    let bytes = aixr_core::Layout::checked_numel(shape)?
        .checked_mul(dtype.size_bytes())
        .ok_or_else(|| err(K::Overflow, "managed logical extent overflow"))?;
    register_versioned(manager, dtype.abi(), bytes, 0)
}
