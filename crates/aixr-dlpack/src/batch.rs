//! Transactional native managed CPU batch interchange. Distinct from a
//! sequence of independent imports: there is one registry publication and
//! ownership transition, even when a later producer is malformed.
use crate::{
    abi::{DLManagedTensorVersioned, VersionedPrefix},
    c_api::{boundary, insert_batch, release_batch, DlHandle, Status},
    error::{err, ErrorKind as K, Result},
    layout::{plan_typed_descriptor, ImportLimits},
    pointers, InteropTensor, VersionedOwner,
};
use std::{collections::BTreeSet, mem::size_of};

pub const MAX_MANAGED_BATCH: usize = 256;
pub const MAX_BATCH_LOGICAL_BYTES: usize = 128 * 1024 * 1024;

fn range<T>(p: *const T, count: usize) -> Result<(usize, usize)> {
    pointers::check(p, count)?;
    let start = p as usize;
    let end = start
        .checked_add(
            count
                .checked_mul(size_of::<T>())
                .ok_or_else(|| err(K::Overflow, "batch array size"))?,
        )
        .ok_or_else(|| err(K::Overflow, "batch array address"))?;
    Ok((start, end))
}
fn disjoint(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 == a.1 || b.0 == b.1 || a.1 <= b.0 || b.1 <= a.0
}

fn preflight_count(count: usize) -> Result<()> {
    if count == 0 || count > MAX_MANAGED_BATCH {
        return Err(err(K::Limit, "managed batch count out of range"));
    }
    Ok(())
}

/// Copy all uniquely acquired producers into independent native tensors.
/// Every acquired owner is dropped, exactly once, even on a later error.
/// First validate all plans and aggregate logical quota, before any payload
/// allocation or copying. No handle registry changes here.
///
/// # Safety
/// Each owner has live immutable payload and metadata for the given extent;
/// producer callback is valid and non-unwinding. All owners are unique.
pub unsafe fn copy_managed_batch(
    owners: Vec<(VersionedOwner, usize)>,
    limits: ImportLimits,
) -> Result<Vec<InteropTensor>> {
    preflight_count(owners.len())?;
    let mut total = 0usize;
    for (owner, extent) in &owners {
        let (desc, convention) = unsafe { owner.checked_descriptor() }?;
        let extent = owner.bound_backing_bytes(*extent)?;
        let plan = unsafe { plan_typed_descriptor(&desc, extent, convention, limits) }?;
        total = total
            .checked_add(plan.logical_bytes)
            .ok_or_else(|| err(K::Overflow, "batch logical bytes"))?;
        if total > MAX_BATCH_LOGICAL_BYTES {
            return Err(err(K::Limit, "batch logical byte cap"));
        }
    }
    let mut tensors = Vec::new();
    tensors
        .try_reserve_exact(owners.len())
        .map_err(|_| err(K::Allocation, "batch tensor table"))?;
    for (owner, extent) in &owners {
        tensors.push(InteropTensor::Owned(unsafe {
            owner.copy_native_tensor(*extent, limits)
        }?));
    }
    // Producers can re-enter arbitrary C APIs from callbacks. There is no
    // registry lock and nothing has been published yet.
    drop(owners);
    Ok(tensors)
}

/// Atomically consume a finite batch of versioned producer slots and publish
/// one native copy handle per slot. Array/duplicate/prefix errors leave every
/// source and output slot unchanged. After acquisition all sources are
/// cleared, all callbacks run once, and later errors publish no output.
///
/// # Safety
/// The arrays have count live entries, source slots own distinct initialized
/// producer prefixes and readable backing metadata/payload, and arrays are
/// disjoint from each other's ranges and all producer-owned backing/metadata.
/// No concurrent mutation; output slots are unowned. Callbacks may re-enter
/// the registry but must not mutate these arrays or unwind.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_import_versioned_batch(
    sources: *mut *mut DLManagedTensorVersioned,
    backing_bytes: *const usize,
    count: usize,
    output: *mut DlHandle,
) -> Status {
    boundary(|| {
        preflight_count(count)?;
        let src = range(sources.cast_const(), count)?;
        let ext = range(backing_bytes, count)?;
        let dst = range(output.cast_const(), count)?;
        if !disjoint(src, ext) || !disjoint(src, dst) || !disjoint(ext, dst) {
            return Err(err(K::InvalidData, "managed batch arrays overlap"));
        }
        let ptrs = unsafe { pointers::copy(sources.cast_const(), count) }?;
        let extents = unsafe { pointers::copy(backing_bytes, count) }?;
        let mut seen = BTreeSet::new();
        let mut prefixes = Vec::new();
        prefixes
            .try_reserve_exact(count)
            .map_err(|_| err(K::Allocation, "prefix table"))?;
        // Prefix alignment/range and uniqueness must be preflighted across
        // every slot before ownership can change. Unknown major uses only
        // the stable prefix.
        for &p in &ptrs {
            let prefix = range(p.cast::<VersionedPrefix>().cast_const(), 1)?;
            if !seen.insert(prefix.0)
                || !disjoint(prefix, src)
                || !disjoint(prefix, ext)
                || !disjoint(prefix, dst)
                || prefixes.iter().any(|&other| !disjoint(prefix, other))
            {
                return Err(err(
                    K::InvalidData,
                    "duplicate or overlapping managed prefix",
                ));
            }
            prefixes.push(prefix);
        }
        let mut owners = Vec::new();
        owners
            .try_reserve_exact(count)
            .map_err(|_| err(K::Allocation, "batch ownership table"))?;
        for (i, (p, extent)) in ptrs.into_iter().zip(extents).enumerate() {
            let owner = unsafe { VersionedOwner::take(p) }?;
            // Previously preflighted valid disjoint slot. Clear before
            // further work to avoid exposing a consumed producer callback.
            unsafe { sources.add(i).write(std::ptr::null_mut()) };
            owners.push((owner, extent));
        }
        let tensors = unsafe { copy_managed_batch(owners, ImportLimits::default()) }?;
        let handles = insert_batch(tensors)?;
        unsafe { std::ptr::copy_nonoverlapping(handles.as_ptr(), output, count) };
        Ok(())
    })
}

/// Release all distinct handles atomically, or release none if any token is
/// stale/foreign/duplicated. Caller storage is not mutated.
///
/// # Safety
/// handles points to count live initialized handles.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_release_batch(
    handles: *const DlHandle,
    count: usize,
) -> Status {
    boundary(|| {
        preflight_count(count)?;
        let handles = unsafe { pointers::copy(handles, count) }?;
        release_batch(&handles)
    })
}

/// Fixed-size pointer-free ABI descriptor snapshot. This is not serialized
/// DLPack or a foreign ownership token: only validated metadata and the byte
/// range relative to the producer data base are returned.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ManagedDescriptorInfo {
    pub major: u32,
    pub minor: u32,
    pub flags: u64,
    pub dtype: crate::abi::DLDataType,
    pub rank: u32,
    pub shape: [i64; 64],
    pub strides: [i64; 64],
    pub elements: u64,
    pub logical_bytes: u64,
    pub backing_bytes: u64,
    pub byte_offset: u64,
    pub min_byte: u64,
    pub max_end: u64,
}
/// Non-consuming native batch inspection, including versioned stable-prefix
/// handling, true extent and signed-stride/touched-span validation. No
/// payload reads, no producer callback and no handles; outputs are written
/// only after every record passes. Source and output arrays must be disjoint
/// and output must not overlap foreign descriptors or their backing.
///
/// # Safety
/// Source pointers refer to live initialized stable managed prefixes and,
/// for supported versions, complete immutable descriptors/metadata, truthful
/// backing extents. Arrays are valid disjoint storage, no concurrent mutation.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_inspect_versioned_batch(
    sources: *const *mut DLManagedTensorVersioned,
    backing_bytes: *const usize,
    count: usize,
    output: *mut ManagedDescriptorInfo,
) -> Status {
    use crate::abi::*;
    use crate::layout::StrideConvention;
    boundary(|| {
        preflight_count(count)?;
        let src = range(sources, count)?;
        let ext = range(backing_bytes, count)?;
        let dst = range(output.cast_const(), count)?;
        if !disjoint(src, dst) || !disjoint(ext, dst) || !disjoint(src, ext) {
            return Err(err(K::InvalidData, "inspection arrays overlap"));
        }
        let ptrs = unsafe { pointers::copy(sources, count) }?;
        let extents = unsafe { pointers::copy(backing_bytes, count) }?;
        let mut infos = Vec::new();
        infos
            .try_reserve_exact(count)
            .map_err(|_| err(K::Allocation, "inspection metadata allocation"))?;
        for (p, extent) in ptrs.into_iter().zip(extents) {
            let prefix = range(p.cast::<VersionedPrefix>(), 1)?;
            if !disjoint(prefix, dst) {
                return Err(err(K::InvalidData, "inspection output overlaps prefix"));
            }
            let v = unsafe { std::ptr::addr_of!((*p.cast::<VersionedPrefix>()).version).read() };
            if v.major != DLPACK_MAJOR || v.minor > DLPACK_MINOR {
                return Err(err(
                    K::UnsupportedVersion,
                    "unsupported inspection DLPack version",
                ));
            }
            let descriptor = range(p, 1)?;
            if !disjoint(descriptor, dst) {
                return Err(err(K::InvalidData, "inspection output overlaps descriptor"));
            }
            unsafe { crate::export::validate_known_extent(p) }?;
            if crate::export::known_extent(p).is_some_and(|known| extent > known) {
                return Err(err(K::Bounds, "inspection exceeds known allocation"));
            }
            let flags = unsafe { std::ptr::addr_of!((*p).flags).read() };
            if flags & !(FLAG_READ_ONLY | FLAG_IS_COPIED) != 0 {
                return Err(err(K::UnsupportedFlags, "unsupported inspection flags"));
            }
            let d = unsafe { std::ptr::addr_of!((*p).dl_tensor).read() };
            let convention = if v.minor < 2 {
                StrideConvention::AllowNullCompact
            } else {
                StrideConvention::Explicit
            };
            let plan =
                unsafe { plan_typed_descriptor(&d, extent, convention, ImportLimits::default()) }?;
            let mut shape = [0i64; 64];
            let mut strides = [0i64; 64];
            for (i, (&s, &st)) in plan.shape.iter().zip(&plan.strides).enumerate() {
                shape[i] = i64::try_from(s)
                    .map_err(|_| err(K::Overflow, "inspection shape conversion"))?;
                strides[i] = st;
            }
            infos.push(ManagedDescriptorInfo {
                major: v.major,
                minor: v.minor,
                flags,
                dtype: d.dtype,
                rank: u32::try_from(plan.shape.len())
                    .map_err(|_| err(K::Overflow, "inspection rank"))?,
                shape,
                strides,
                elements: plan.elements as u64,
                logical_bytes: plan.logical_bytes as u64,
                backing_bytes: extent as u64,
                byte_offset: plan.byte_offset as u64,
                min_byte: plan.min_byte as u64,
                max_end: plan.max_end as u64,
            });
        }
        unsafe { std::ptr::copy_nonoverlapping(infos.as_ptr(), output, count) };
        Ok(())
    })
}
