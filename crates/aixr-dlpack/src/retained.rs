//! Exclusively adopted mutable CPU backing. The foreign owner stays alive
//! through every operation; logical geometry and contents are serialized.
//! Version tokens are optimistic aliases, not pointers. Every successful
//! mutation/rebind invalidates all previous observations.
use crate::{
    abi::*,
    c_api::{boundary, insert, tensor, DlHandle, Status},
    error::{err, ErrorKind as K, Result},
    layout::{plan_typed_descriptor, ImportLimits, TypedViewPlan},
    pointers,
    writeback::{with_native_bytes, WritePlan},
    NativeTensor, VersionedOwner,
};
use std::{
    collections::BTreeMap,
    sync::{atomic::AtomicU64, Arc, Mutex, MutexGuard, OnceLock},
};

const MAX_BINDINGS: usize = 512;
const MAX_BACKING: usize = 512 * 1024 * 1024;
const NAMESPACE: u64 = 0xD1A1_0000_0000_0000;

struct State {
    _owner: VersionedOwner,
    base: *mut u8,
    extent: usize,
    view: TypedViewPlan,
    write: WritePlan,
    version: u64,
    closed: bool,
    reserved: bool,
}
// Safety: adoption requires transferred exclusive access and a producer
// callback callable on arbitrary threads; access is serialized by mutex.
unsafe impl Send for State {}

/// A retained producer token. Clones retain the original owner and share
/// the same version clock; they cannot expose a writable pointer.
#[derive(Clone)]
pub struct RetainedMutable(Arc<Mutex<State>>);

impl RetainedMutable {
    /// Consume a unique managed producer token.
    /// # Safety
    /// Metadata is live and initialized; backing is actually readable and
    /// writable, of the supplied extent, disjoint from descriptor metadata.
    /// The producer and all other aliases relinquish data access until the
    /// final owner callback. Callback is valid and may run on any thread.
    pub unsafe fn adopt(
        owner: VersionedOwner,
        extent: usize,
        limits: ImportLimits,
    ) -> Result<Self> {
        if extent > MAX_BACKING {
            return Err(err(K::Limit, "retained backing cap"));
        }
        let (desc, conv) = unsafe { owner.checked_descriptor() }?;
        if unsafe { owner.checked_flags() }? & FLAG_READ_ONLY != 0 {
            return Err(err(K::UnsupportedFlags, "retained owner is readonly"));
        }
        let extent = owner.bound_backing_bytes(extent)?;
        let view = unsafe { plan_typed_descriptor(&desc, extent, conv, limits) }?;
        pointers::check(desc.data.cast::<u8>(), extent)?;
        let write = WritePlan::new(&view)?;
        Ok(Self(Arc::new(Mutex::new(State {
            _owner: owner,
            base: desc.data.cast(),
            extent,
            view,
            write,
            version: 1,
            closed: false,
            reserved: false,
        }))))
    }
    /// Replace a retained allocation with a newly adopted producer, preserving
    /// shared alias identity and advancing version. The old original deleter
    /// runs after locks are released. Candidate is independently validated.
    /// # Safety
    /// Same exclusive foreign backing and callback requirements as adopt.
    pub unsafe fn replace(
        &self,
        expected: u64,
        owner: VersionedOwner,
        extent: usize,
        limits: ImportLimits,
    ) -> Result<u64> {
        let mut replacement = unsafe { Self::candidate(owner, extent, limits) }?;
        let mut current = self.lock()?;
        let next = current.next(expected)?;
        if replacement.view.dtype != current.view.dtype {
            return Err(err(
                K::UnsupportedDType,
                "replacement backing dtype mismatch",
            ));
        }
        replacement.version = next;
        let old = std::mem::replace(&mut *current, replacement);
        drop(current);
        drop(old);
        Ok(next)
    }
    unsafe fn candidate(
        owner: VersionedOwner,
        extent: usize,
        limits: ImportLimits,
    ) -> Result<State> {
        let fresh = unsafe { Self::adopt(owner, extent, limits) }?;
        Arc::try_unwrap(fresh.0)
            .map_err(|_| err(K::Native, "fresh candidate unexpectedly aliased"))?
            .into_inner()
            .map_err(|_| err(K::Native, "fresh candidate poisoned"))
    }
    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        let g = self
            .0
            .try_lock()
            .map_err(|_| err(K::InvalidHandle, "retained operation busy or poisoned"))?;
        if g.closed {
            return Err(err(K::InvalidHandle, "retained binding closed"));
        }
        Ok(g)
    }
    pub fn version(&self) -> Result<u64> {
        Ok(self.lock()?.version)
    }
    pub fn snapshot(&self, expected: u64, limits: ImportLimits) -> Result<NativeTensor> {
        let s = self.lock()?;
        s.check(expected)?;
        s.snapshot(limits)
    }
    /// Mutate backing, advancing the shared version only after validation.
    pub fn write(&self, expected: u64, source: &NativeTensor, limits: ImportLimits) -> Result<u64> {
        let mut s = self.lock()?;
        let next = s.next(expected)?;
        with_native_bytes(source, s.view.dtype, &s.view.shape, limits, |bytes| {
            s.write.validate_bytes(bytes, s.view.dtype)?;
            // Safety: retained exclusive producer extent; staged source is independent.
            unsafe { s.write.write(s.base, bytes) };
            Ok(())
        })?;
        s.version = next;
        Ok(next)
    }
    /// Rebind logical geometry, not the underlying allocation. Invalid
    /// shape, stride, overlapping elements or extent leave old view intact.
    pub fn rebind(
        &self,
        expected: u64,
        shape: &[usize],
        strides: &[i64],
        offset: u64,
        limits: ImportLimits,
    ) -> Result<u64> {
        let mut s = self.lock()?;
        let next = s.next(expected)?;
        if shape.len() != strides.len()
            || shape.len() > limits.max_rank
            || shape.len() > aixr_core::MAX_RANK
        {
            return Err(err(K::InvalidRank, "rebind rank invalid"));
        }
        let view = TypedViewPlan::new(
            shape.to_vec(),
            strides.to_vec(),
            s.view.dtype,
            offset,
            s.extent,
            limits,
        )?;
        let write = WritePlan::new(&view)?;
        s.view = view;
        s.write = write;
        s.version = next;
        Ok(next)
    }
}
// Exclusive asynchronous destination reservation. Existing bytes/geometry are
// unchanged until commit; release/write/rebind reject while reserved.
pub(crate) struct OutputReservation {
    binding: RetainedMutable,
    version: u64,
    proposed: Option<(TypedViewPlan, WritePlan)>,
    pinned: bool,
}
impl RetainedMutable {
    pub(crate) fn reserve_output(
        &self,
        expected: u64,
        dtype: crate::DLPackDType,
        shape: &[usize],
        strides: &[i64],
        offset: u64,
        limits: ImportLimits,
    ) -> Result<OutputReservation> {
        let mut s = self.lock()?;
        let version = s.next(expected)?;
        if dtype != s.view.dtype {
            return Err(err(K::UnsupportedDType, "output binding dtype mismatch"));
        }
        let view = TypedViewPlan::new(
            shape.to_vec(),
            strides.to_vec(),
            dtype,
            offset,
            s.extent,
            limits,
        )?;
        let write = WritePlan::new(&view)?;
        s.reserved = true;
        Ok(OutputReservation {
            binding: self.clone(),
            version,
            proposed: Some((view, write)),
            pinned: true,
        })
    }
}
impl OutputReservation {
    pub(crate) fn unpin(&mut self) {
        if self.pinned {
            self.binding
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reserved = false;
            self.pinned = false;
        }
    }
    pub(crate) fn commit(&mut self, source: &NativeTensor, limits: ImportLimits) -> Result<u64> {
        let mut s = self
            .binding
            .0
            .lock()
            .map_err(|_| err(K::InvalidHandle, "retained output poisoned"))?;
        let (view, write) = self
            .proposed
            .take()
            .ok_or_else(|| err(K::InvalidHandle, "output reservation consumed"))?;
        // No competing write/rebind/release while reserved.
        with_native_bytes(source, view.dtype, &view.shape, limits, |bytes| {
            write.validate_bytes(bytes, view.dtype)?;
            unsafe { write.write(s.base, bytes) };
            Ok(())
        })?;
        s.view = view;
        s.write = write;
        s.version = self.version;
        Ok(s.version)
    }
}
impl Drop for OutputReservation {
    fn drop(&mut self) {
        self.unpin();
    }
}
impl State {
    fn check(&self, expected: u64) -> Result<()> {
        if expected != self.version {
            return Err(err(K::InvalidHandle, "stale retained alias version"));
        }
        Ok(())
    }
    fn next(&self, expected: u64) -> Result<u64> {
        self.check(expected)?;
        if self.reserved {
            return Err(err(K::InvalidHandle, "retained output reserved"));
        }
        self.version
            .checked_add(1)
            .ok_or_else(|| err(K::Overflow, "retained version exhausted"))
    }
    fn snapshot(&self, limits: ImportLimits) -> Result<NativeTensor> {
        let mut shape = self
            .view
            .shape
            .iter()
            .map(|&d| i64::try_from(d).map_err(|_| err(K::Overflow, "dimension exceeds i64")))
            .collect::<Result<Vec<_>>>()?;
        let mut strides = self.view.strides.clone();
        let desc = DLTensor {
            data: self.base.cast(),
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim: shape.len() as i32,
            dtype: self.view.dtype.abi(),
            shape: shape.as_mut_ptr(),
            strides: strides.as_mut_ptr(),
            byte_offset: self.view.byte_offset as u64,
        };
        // Safety: serialized initialized foreign backing; copied metadata.
        unsafe {
            crate::copy_native_borrowed(
                &desc,
                self.extent,
                crate::StrideConvention::Explicit,
                limits,
            )
        }
    }
}
#[derive(Default)]
struct Registry {
    entries: BTreeMap<DlHandle, (RetainedMutable, usize)>,
    bytes: usize,
}
fn registry() -> &'static Mutex<Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(Registry::default()))
}
static NEXT: AtomicU64 = AtomicU64::new(1);
pub(crate) fn lookup(h: DlHandle) -> Result<RetainedMutable> {
    registry()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .entries
        .get(&h)
        .map(|(b, _)| b.clone())
        .ok_or_else(|| err(K::InvalidHandle, "invalid retained handle"))
}
fn register(binding: RetainedMutable, extent: usize) -> Result<DlHandle> {
    let mut reg = registry().lock().unwrap_or_else(|p| p.into_inner());
    if reg.entries.len() >= MAX_BINDINGS || extent > MAX_BACKING - reg.bytes {
        return Err(err(K::Limit, "retained registry quota"));
    }
    let handle = crate::epoch::allocate(NAMESPACE, &NEXT)?;
    reg.entries.insert(handle, (binding, extent));
    reg.bytes += extent;
    Ok(handle)
}
/// # Safety
/// As in RetainedMutable::adopt, plus distinct valid output/ownership slots.
/// Successfully acquired tokens are cleared even if later validation fails.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_retained_adopt(
    source: *mut *mut DLManagedTensorVersioned,
    extent: usize,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let ptr = unsafe { pointers::read(source.cast_const()) }?;
        let owner = unsafe { VersionedOwner::take(ptr) }?;
        unsafe { pointers::write(source, std::ptr::null_mut()) }?;
        let binding = unsafe { RetainedMutable::adopt(owner, extent, ImportLimits::default()) }?;
        let h = register(binding, extent)?;
        unsafe { pointers::write(out, h) }
    })
}
/// # Safety
/// Valid writable result slot.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_retained_version(h: DlHandle, out: *mut u64) -> Status {
    boundary(|| unsafe { pointers::write(out, lookup(h)?.version()?) })
}
/// # Safety
/// Valid writable tensor result slot, not aliasing foreign backing.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_retained_snapshot(
    h: DlHandle,
    version: u64,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        let native = lookup(h)?.snapshot(version, ImportLimits::default())?;
        let new = insert(native.into())?;
        unsafe { pointers::write(out, new) }
    })
}
/// # Safety
/// Valid writable next-version slot disjoint from retained backing.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_retained_write(
    h: DlHandle,
    version: u64,
    source: DlHandle,
    next: *mut u64,
) -> Status {
    boundary(|| {
        pointers::check(next.cast_const(), 1)?;
        let source = tensor(source)?;
        if source.is_borrowed() {
            return Err(err(
                K::InvalidHandle,
                "retained write requires independent owned source",
            ));
        }
        let version = lookup(h)?.write(version, &source.materialize()?, ImportLimits::default())?;
        unsafe { pointers::write(next, version) }
    })
}
/// # Safety
/// Valid initialized rank-length arrays and distinct writable next slot.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_retained_rebind(
    h: DlHandle,
    version: u64,
    shape: *const usize,
    strides: *const i64,
    rank: usize,
    offset: u64,
    next: *mut u64,
) -> Status {
    boundary(|| {
        pointers::check(next.cast_const(), 1)?;
        let limits = ImportLimits::default();
        if rank > limits.max_rank || rank > aixr_core::MAX_RANK {
            return Err(err(K::InvalidRank, "rebind rank exceeds limit"));
        }
        let shape = unsafe { pointers::copy(shape, rank) }?;
        let strides = unsafe { pointers::copy(strides, rank) }?;
        let v = lookup(h)?.rebind(version, &shape, &strides, offset, limits)?;
        unsafe { pointers::write(next, v) }
    })
}
/// Replace actual foreign backing, not only view geometry. New owner is
/// consumed after successful stable prefix acquisition. Failure preserves
/// existing binding/version and releases candidate normally.
/// # Safety
/// Same owner/slot/exclusive backing obligations as retained adoption.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_retained_replace(
    h: DlHandle,
    expected: u64,
    source: *mut *mut DLManagedTensorVersioned,
    extent: usize,
    next: *mut u64,
) -> Status {
    boundary(|| {
        pointers::check(next.cast_const(), 1)?;
        let binding = lookup(h)?;
        let ptr = unsafe { pointers::read(source.cast_const()) }?;
        let owner = unsafe { VersionedOwner::take(ptr) }?;
        unsafe { pointers::write(source, std::ptr::null_mut()) }?;
        let mut replacement =
            unsafe { RetainedMutable::candidate(owner, extent, ImportLimits::default()) }?;
        let mut current = binding.lock()?;
        let version = current.next(expected)?;
        if replacement.view.dtype != current.view.dtype {
            return Err(err(K::UnsupportedDType, "replacement dtype mismatch"));
        }
        let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        let old_charge = reg
            .entries
            .get(&h)
            .ok_or_else(|| err(K::InvalidHandle, "replacement binding absent"))?
            .1;
        let new_total = reg.bytes - old_charge;
        if extent > MAX_BACKING - new_total {
            return Err(err(K::Limit, "replacement backing quota"));
        }
        replacement.version = version;
        let old = std::mem::replace(&mut *current, replacement);
        reg.bytes = new_total + extent;
        reg.entries
            .get_mut(&h)
            .expect("binding previously checked")
            .1 = extent;
        drop(reg);
        drop(current);
        drop(old);
        unsafe { pointers::write(next, version) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_dlpack_retained_release(h: DlHandle) -> Status {
    boundary(|| {
        let binding = lookup(h)?;
        let mut state = binding.lock()?;
        if state.reserved {
            return Err(err(K::InvalidHandle, "retained output reserved"));
        }
        let mut reg = registry().lock().unwrap_or_else(|p| p.into_inner());
        let (entry, extent) = reg
            .entries
            .remove(&h)
            .ok_or_else(|| err(K::InvalidHandle, "retained binding absent"))?;
        state.closed = true;
        reg.bytes -= extent;
        drop(reg);
        drop(state);
        // Original foreign deleter may reenter; no registry/state lock held.
        drop(entry);
        drop(binding);
        Ok(())
    })
}
