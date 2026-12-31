//! Private aligned, independent copies exported with producer-owned metadata.
use crate::{
    abi::*,
    error::{err, ErrorKind as K, Result},
    layout::{compact_strides, ImportLimits},
};
use aixr_core::{DType, Tensor};
use std::{
    ffi::c_void,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr::NonNull,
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
impl Manager {
    fn new(t: &Tensor, limits: ImportLimits) -> Result<(Box<Self>, DLDataType)> {
        if t.rank() > limits.max_rank {
            return Err(err(K::InvalidRank, "export rank exceeds limit"));
        }
        if t.numel() > limits.max_elements {
            return Err(err(K::Limit, "export element limit exceeded"));
        }
        let size = t.dtype().size_bytes();
        let bytes = t
            .numel()
            .checked_mul(size)
            .ok_or_else(|| err(K::Overflow, "export byte count overflow"))?;
        if bytes > limits.max_logical_bytes || bytes > limits.max_touched_span_bytes {
            return Err(err(K::Limit, "export byte limit exceeded"));
        }
        let shape = t
            .shape()
            .iter()
            .map(|&x| {
                i64::try_from(x)
                    .map_err(|_| err(K::InvalidShape, "dimension cannot fit DLPack i64"))
            })
            .collect::<Result<Vec<_>>>()?;
        let strides = compact_strides(t.shape())?;
        let count = bytes.div_ceil(ALIGN);
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count)
            .map_err(|_| err(K::Allocation, "aligned export allocation failed"))?;
        blocks.resize_with(count, || Block([0; ALIGN]));
        let mut manager = Box::new(Self {
            blocks,
            shape,
            strides,
        });
        match t.dtype() {
            DType::F32 => {
                let v = t.to_vec_f32()?;
                for (i, x) in v.iter().enumerate() {
                    manager.put(
                        i.checked_mul(4)
                            .ok_or_else(|| err(K::Overflow, "export index overflow"))?,
                        &x.to_ne_bytes(),
                    )?;
                }
            }
            DType::F64 => {
                let v = t.to_vec_f64()?;
                for (i, x) in v.iter().enumerate() {
                    manager.put(
                        i.checked_mul(8)
                            .ok_or_else(|| err(K::Overflow, "export index overflow"))?,
                        &x.to_ne_bytes(),
                    )?;
                }
            }
        }
        Ok((
            manager,
            DLDataType {
                code: K_DL_FLOAT,
                bits: (size * 8) as u8,
                lanes: 1,
            },
        ))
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
unsafe extern "C" fn drop_versioned(ptr: *mut DLManagedTensorVersioned) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: exactly-one-token producer deleter contract.
        let obj = unsafe { Box::from_raw(ptr) };
        if !obj.manager_ctx.is_null() {
            drop(unsafe { Box::from_raw(obj.manager_ctx.cast::<Manager>()) });
        }
        drop(obj);
    }));
}
/// Explicitly copy a native tensor into independent writable aligned storage.
/// The original native tensor is never aliased. Legacy DLPack has no copy flag.
pub fn export_legacy_copy(t: &Tensor, limits: ImportLimits) -> Result<LegacyExport> {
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
    let (mut manager, dtype) = Manager::new(t, limits)?;
    let dl_tensor = manager.descriptor(dtype)?;
    let managed = Box::new(DLManagedTensorVersioned {
        version: DLPackVersion {
            major: DLPACK_MAJOR,
            minor: DLPACK_MINOR,
        },
        manager_ctx: Box::into_raw(manager).cast(),
        deleter: Some(drop_versioned),
        flags: FLAG_IS_COPIED,
        dl_tensor,
    });
    Ok(VersionedExport {
        ptr: Some(NonNull::from(Box::leak(managed))),
    })
}
