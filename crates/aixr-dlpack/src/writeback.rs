//! Scoped writable foreign CPU output, with all validation before mutation.
//! This is explicit scatter-copy into caller storage, not a retained writable
//! native alias. The safe Rust slice path derives the backing extent from
//! the slice; FFI retains the caller's allocation-validity obligation.
use crate::{
    abi::*,
    c_api::{boundary, tensor, DlHandle, Status},
    error::{err, ErrorKind as K, Result},
    export_versioned_native_copy,
    layout::{plan_typed_descriptor, DLPackDType, ImportLimits, StrideConvention, TypedViewPlan},
    pointers, NativeTensor,
};
use std::{mem::size_of, ptr};

/// Bound transient exact-injectivity proof storage, independent of tensor
/// payload allocation. Sorted (byte_offset, logical_index) pairs use at
/// most this many bytes; no per-element proof allocation during commit.
const MAX_PROOF_BYTES: usize = 32 * 1024 * 1024;

pub(crate) struct WritePlan {
    pairs: Vec<(usize, usize)>,
    elements: usize,
    width: usize,
    bytes: usize,
}
impl WritePlan {
    pub(crate) fn new(view: &TypedViewPlan) -> Result<Self> {
        let proof_bytes = view
            .elements
            .checked_mul(size_of::<(usize, usize)>())
            .ok_or_else(|| err(K::Overflow, "writeback proof bytes overflow"))?;
        if proof_bytes > MAX_PROOF_BYTES {
            return Err(err(K::Limit, "writeback injectivity proof exceeds budget"));
        }
        let width = view.dtype.size_bytes();
        let mut pairs = Vec::new();
        pairs
            .try_reserve_exact(view.elements)
            .map_err(|_| err(K::Allocation, "writeback proof allocation failed"))?;
        for i in 0..view.elements {
            pairs.push((view.offset_of(i)?, i));
        }
        // Sorting eliminates alias and overlap ambiguity even for negative
        // and interleaved affine strides. Adjacent ranges cannot overlap.
        pairs.sort_unstable();
        for pair in pairs.windows(2) {
            let end = pair[0]
                .0
                .checked_add(width)
                .ok_or_else(|| err(K::Overflow, "writeback scalar end overflow"))?;
            if end > pair[1].0 {
                return Err(err(
                    K::InvalidStride,
                    "writable view aliases distinct logical scalars",
                ));
            }
        }
        Ok(Self {
            pairs,
            elements: view.elements,
            width,
            bytes: view.logical_bytes,
        })
    }
    pub(crate) fn validate_bytes(&self, source: &[u8], dtype: DLPackDType) -> Result<()> {
        if source.len() != self.bytes {
            return Err(err(
                K::Bounds,
                "writeback source bytes differ from logical payload",
            ));
        }
        if dtype == DLPackDType::Bool && source.iter().any(|&x| x > 1) {
            return Err(err(
                K::InvalidData,
                "writeback BOOL8 bytes must be canonical",
            ));
        }
        Ok(())
    }
    /// # Safety
    /// Destination is an actual writable range proven by the associated
    /// typed view. Source is disjoint initialized compact bytes of exact size.
    pub(crate) unsafe fn write(&self, dest: *mut u8, source: &[u8]) {
        debug_assert_eq!(self.pairs.len(), self.elements);
        for &(offset, logical) in &self.pairs {
            // No new fallible calculation: these indices were checked by
            // TypedViewPlan and exact logical byte validation before writes.
            unsafe {
                ptr::copy_nonoverlapping(
                    source.as_ptr().add(logical * self.width),
                    dest.add(offset),
                    self.width,
                );
            }
        }
    }
}

/// Allocation-proven exclusive CPU view. A successful constructor proves
/// shape, bounds and injectivity. Safe borrow disallows concurrent aliasing.
pub struct CpuBackedMut<'a> {
    backing: &'a mut [u8],
    view: TypedViewPlan,
    write: WritePlan,
}
impl<'a> CpuBackedMut<'a> {
    pub fn new(
        backing: &'a mut [u8],
        shape: &[usize],
        strides: &[i64],
        dtype: DLPackDType,
        byte_offset: u64,
        limits: ImportLimits,
    ) -> Result<Self> {
        if shape.len() > limits.max_rank || shape.len() > aixr_core::MAX_RANK {
            return Err(err(K::InvalidRank, "writeback rank exceeds limit"));
        }
        if strides.len() != shape.len() {
            return Err(err(K::InvalidStride, "writeback stride rank mismatch"));
        }
        let view = TypedViewPlan::new(
            shape.to_vec(),
            strides.to_vec(),
            dtype,
            byte_offset,
            backing.len(),
            limits,
        )?;
        let write = WritePlan::new(&view)?;
        Ok(Self {
            backing,
            view,
            write,
        })
    }
    pub fn plan(&self) -> &TypedViewPlan {
        &self.view
    }

    /// Exact native-endian scalar bytes in logical C-order, independent of
    /// physical destination strides; failures leave all backing bytes intact.
    pub fn copy_from_bytes(&mut self, source: &[u8]) -> Result<()> {
        self.write.validate_bytes(source, self.view.dtype)?;
        // SAFETY: both valid slice references, exclusive destination borrow;
        // WritePlan proves disjoint destination intervals and exact source extents.
        unsafe { self.write.write(self.backing.as_mut_ptr(), source) };
        Ok(())
    }
    pub fn copy_from_native(&mut self, source: &NativeTensor, limits: ImportLimits) -> Result<()> {
        let (view, write, backing) = (&self.view, &self.write, &mut self.backing);
        with_native_bytes(source, view.dtype, &view.shape, limits, |bytes| {
            write.validate_bytes(bytes, view.dtype)?;
            // SAFETY: exclusive backing borrow and previously validated plan.
            unsafe { write.write(backing.as_mut_ptr(), bytes) };
            Ok(())
        })
    }
}

pub(crate) fn with_native_bytes<T>(
    source: &NativeTensor,
    dtype: DLPackDType,
    shape: &[usize],
    limits: ImportLimits,
    f: impl FnOnce(&[u8]) -> Result<T>,
) -> Result<T> {
    if source.dtype() != dtype {
        return Err(err(K::UnsupportedDType, "writeback dtype mismatch"));
    }
    if source.shape() != shape {
        return Err(err(K::InvalidShape, "writeback shape mismatch"));
    }
    // Independent compact snapshot covers noncontiguous source storage and
    // all 17 scalar encodings; it is automatically released after scatter.
    // No native writable pointer escapes and the source token remains live.
    let staged = export_versioned_native_copy(source, limits)?;
    let desc = unsafe { ptr::addr_of!((*staged.as_ptr()).dl_tensor).read() };
    let bytes = source.logical_bytes()?;
    if bytes == 0 {
        return f(&[]);
    }
    let slice = unsafe { std::slice::from_raw_parts(desc.data.cast::<u8>(), bytes) };
    f(slice)
}

/// Writable versioned destination may be borrowed for the entire synchronous
/// call, never acquired/consumed. Known owned allocations must still match
/// their original registered backing and metadata.
unsafe fn managed_destination(
    dest: *mut DLManagedTensorVersioned,
    backing: usize,
) -> Result<(DLTensor, StrideConvention)> {
    let prefix = unsafe { pointers::read(dest.cast::<VersionedPrefix>()) }?;
    if prefix.version.major != DLPACK_MAJOR || prefix.version.minor > DLPACK_MINOR {
        return Err(err(
            K::UnsupportedVersion,
            "unsupported writable destination version",
        ));
    }
    pointers::check(dest.cast_const(), 1)?;
    if unsafe { crate::export::validate_known_extent(dest) }?.is_some_and(|n| backing > n) {
        return Err(err(
            K::Bounds,
            "writeback destination extent exceeds registered allocation",
        ));
    }
    let flags = unsafe { ptr::addr_of!((*dest).flags).read() };
    if flags & !FLAG_IS_COPIED != 0 {
        return Err(err(
            K::UnsupportedFlags,
            "destination is readonly or flags unsupported",
        ));
    }
    let desc = unsafe { ptr::addr_of!((*dest).dl_tensor).read() };
    let convention = if prefix.version.minor < 2 {
        StrideConvention::AllowNullCompact
    } else {
        StrideConvention::Explicit
    };
    Ok((desc, convention))
}

/// Copy a native owned tensor into an exclusive foreign CPU view.
/// Supports arbitrary injective signed element strides and checked byte
/// offsets. Borrowed source handles are refused to prevent writing a retained
/// read-only foreign alias. Descriptor/deleter ownership is unchanged.
///
/// # Safety
/// dest must be a live valid versioned descriptor with truthful readable
/// metadata and genuinely writable backing extent from its data pointer.
/// No concurrent access or retained aliases (including other read-only
/// handles), and metadata is disjoint from the written payload. The
/// destination token is exclusively borrowed, never consumed by this call.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_tensor_copy_into_versioned(
    source: DlHandle,
    dest: *mut DLManagedTensorVersioned,
    backing_bytes: usize,
) -> Status {
    boundary(|| {
        let source = tensor(source)?;
        if source.is_borrowed() {
            return Err(err(
                K::CopyRequired,
                "writeback requires independently owned source",
            ));
        }
        let limits = ImportLimits::default();
        let (desc, convention) = unsafe { managed_destination(dest, backing_bytes) }?;
        let view = unsafe { plan_typed_descriptor(&desc, backing_bytes, convention, limits) }?;
        let plan = WritePlan::new(&view)?;
        let owned = source.materialize()?;
        with_native_bytes(&owned, view.dtype, &view.shape, limits, |bytes| {
            plan.validate_bytes(bytes, view.dtype)?;
            // SAFETY: caller guarantees writable distinct backing and lifetime;
            // typed descriptor and WritePlan verified every interval before commit.
            unsafe { plan.write(desc.data.cast::<u8>(), bytes) };
            Ok(())
        })
    })
}
