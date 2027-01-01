//! Foreign managed ownership is consumed into a scoped guard; actual data is copied.
use crate::{
    abi::*,
    error::{err, ErrorKind as K, Result},
    layout::{
        plan_descriptor, plan_typed_descriptor, DLPackDType, ImportLimits, StrideConvention,
        ViewPlan,
    },
    pointers, NativeTensor,
};
use crate::{Complex32, Complex64, ComplexBFloat, ComplexHalf, ComplexTensor};
use aixr_core::{DType, Tensor};
use aixr_integer::{
    BoolTensor, I16Tensor, I32Tensor, I64Tensor, I8Tensor, U16Tensor, U32Tensor, U64Tensor,
    U8Tensor,
};
use aixr_precision::{CompactTensor, FloatFormat};
use std::ptr;

pub struct LegacyOwner {
    ptr: *mut DLManagedTensor,
    deleter: Option<LegacyDeleter>,
}
pub struct VersionedOwner {
    ptr: *mut DLManagedTensorVersioned,
    version: DLPackVersion,
    deleter: Option<VersionedDeleter>,
}
impl LegacyOwner {
    /// Take exactly one ownership token from a producer. If this fails pointer
    /// validation, ownership was not acquired and no callback is attempted.
    ///
    /// # Safety
    /// ptr must be a live producer-owned managed descriptor and its deleter must
    /// be NULL or a valid, non-unwinding callback. Ownership is unique on success.
    pub unsafe fn take(ptr: *mut DLManagedTensor) -> Result<Self> {
        pointers::check(ptr.cast_const(), 1)?;
        // SAFETY: producer guarantees valid legacy descriptor layout.
        let deleter = unsafe { ptr::addr_of!((*ptr).deleter).read() };
        Ok(Self { ptr, deleter })
    }
    /// Copy a tensor while the producer allocation is retained by this owner.
    ///
    /// # Safety
    /// Caller guarantees actual initialized readable metadata/data throughout the
    /// copy; backing_bytes is the real available extent from dl_tensor.data.
    pub unsafe fn copy_tensor(&self, backing_bytes: usize, limits: ImportLimits) -> Result<Tensor> {
        let desc = unsafe { ptr::addr_of!((*self.ptr).dl_tensor).read() };
        unsafe {
            copy_borrowed(
                &desc,
                backing_bytes,
                StrideConvention::AllowNullCompact,
                limits,
            )
        }
    }
    /// Copy any supported scalar native CPU dtype while ownership is live.
    /// # Safety
    /// Same readable extent and lifetime obligations as copy_tensor.
    pub unsafe fn copy_native_tensor(
        &self,
        backing_bytes: usize,
        limits: ImportLimits,
    ) -> Result<NativeTensor> {
        let desc = unsafe { ptr::addr_of!((*self.ptr).dl_tensor).read() };
        unsafe {
            copy_native_borrowed(
                &desc,
                backing_bytes,
                StrideConvention::AllowNullCompact,
                limits,
            )
        }
    }
}
impl Drop for LegacyOwner {
    fn drop(&mut self) {
        if let Some(f) = self.deleter.take() {
            // SAFETY: ownership token was acquired exactly once and callback valid.
            unsafe { f(self.ptr) };
        }
    }
}
impl VersionedOwner {
    /// Acquire the stable prefix only. Unknown major ABI must still have its
    /// original deleter called, without inspecting flags or tensor fields.
    ///
    /// # Safety
    /// ptr points to a live uniquely owned versioned managed descriptor with the
    /// stable prefix and a valid non-unwinding callback (or NULL).
    pub unsafe fn take(ptr: *mut DLManagedTensorVersioned) -> Result<Self> {
        let prefix = ptr.cast::<VersionedPrefix>();
        pointers::check(prefix.cast_const(), 1)?;
        // Read only version/deleter, not manager_ctx, flags or DLTensor.
        let version = unsafe { ptr::addr_of!((*prefix).version).read() };
        let deleter = if crate::export::known_extent(ptr).is_some() {
            // Our registered producer's original callback is authoritative.
            Some(crate::export::drop_versioned as VersionedDeleter)
        } else {
            unsafe { ptr::addr_of!((*prefix).deleter).read() }
        };
        Ok(Self {
            ptr,
            version,
            deleter,
        })
    }
    pub(crate) unsafe fn checked_flags(&self) -> Result<u64> {
        // Full descriptor validation is performed before reading flags.
        unsafe {
            self.checked_descriptor()?;
            Ok(ptr::addr_of!((*self.ptr).flags).read())
        }
    }
    pub fn version(&self) -> DLPackVersion {
        self.version
    }
    /// # Safety
    /// Caller guarantees true available backing extent, initialized metadata and
    /// readable data for every addressed element while the owner holds it.
    pub unsafe fn copy_tensor(&self, backing_bytes: usize, limits: ImportLimits) -> Result<Tensor> {
        let (desc, convention) = unsafe { self.checked_descriptor() }?;
        let backing_bytes = self.bound_backing_bytes(backing_bytes)?;
        unsafe { copy_borrowed(&desc, backing_bytes, convention, limits) }
    }
    /// Copy any supported scalar native CPU dtype after validating the
    /// versioned stable prefix and flags.
    /// # Safety
    /// Same readable extent and lifetime obligations as copy_tensor.
    pub unsafe fn copy_native_tensor(
        &self,
        backing_bytes: usize,
        limits: ImportLimits,
    ) -> Result<NativeTensor> {
        let (desc, convention) = unsafe { self.checked_descriptor() }?;
        let backing_bytes = self.bound_backing_bytes(backing_bytes)?;
        unsafe { copy_native_borrowed(&desc, backing_bytes, convention, limits) }
    }
    pub(crate) fn bound_backing_bytes(&self, supplied: usize) -> Result<usize> {
        if crate::export::known_extent(self.ptr).is_some_and(|known| supplied > known) {
            return Err(err(
                K::Bounds,
                "supplied extent exceeds known producer allocation",
            ));
        }
        Ok(supplied)
    }
    pub(crate) unsafe fn checked_descriptor(&self) -> Result<(DLTensor, StrideConvention)> {
        let v = self.version;
        if v.major != DLPACK_MAJOR || v.minor > DLPACK_MINOR {
            return Err(err(K::UnsupportedVersion, "unsupported DLPack version"));
        }
        pointers::check(self.ptr.cast_const(), 1)?;
        unsafe { crate::export::validate_known_extent(self.ptr) }?;
        // Only now is the full versioned data layout known.
        let flags = unsafe { ptr::addr_of!((*self.ptr).flags).read() };
        if flags & !(FLAG_READ_ONLY | FLAG_IS_COPIED) != 0 {
            return Err(err(
                K::UnsupportedFlags,
                "unknown or unsupported subbyte/padding flags",
            ));
        }
        let desc = unsafe { ptr::addr_of!((*self.ptr).dl_tensor).read() };
        let convention = if v.minor < 2 {
            StrideConvention::AllowNullCompact
        } else {
            StrideConvention::Explicit
        };
        Ok((desc, convention))
    }
}
impl Drop for VersionedOwner {
    fn drop(&mut self) {
        if let Some(f) = self.deleter.take() {
            unsafe { f(self.ptr) }
        }
    }
}
/// Copy a plain borrowed CPU descriptor. Does not call a producer deleter.
///
/// # Safety
/// Caller guarantees descriptor arrays, true byte extent and initialization, and
/// no concurrent mutation/free while reading. The checked extent cannot prove
/// actual allocation ownership or pointer provenance.
pub unsafe fn copy_borrowed(
    desc: &DLTensor,
    backing_bytes: usize,
    convention: StrideConvention,
    limits: ImportLimits,
) -> Result<Tensor> {
    let plan = unsafe { plan_descriptor(desc, backing_bytes, convention, limits) }?;
    match plan.dtype {
        DType::F32 => {
            let data = unsafe { copy_values::<f32, _>(desc, &plan) }?;
            Tensor::from_f32(data, &plan.shape).map_err(Into::into)
        }
        DType::F64 => {
            let data = unsafe { copy_values::<f64, _>(desc, &plan) }?;
            Tensor::from_f64(data, &plan.shape).map_err(Into::into)
        }
    }
}
/// Read a descriptor only into scalar types with all bit patterns valid.
/// Caller must ensure T corresponds exactly to the validated scalar dtype.
unsafe fn copy_values<T: Copy, D: Copy + Into<DLPackDType>>(
    desc: &DLTensor,
    plan: &ViewPlan<D>,
) -> Result<Vec<T>> {
    if std::mem::size_of::<T>() != plan.dtype.into().size_bytes() {
        return Err(err(K::Native, "internal scalar copy size mismatch"));
    }
    let mut data = Vec::new();
    data.try_reserve_exact(plan.elements)
        .map_err(|_| err(K::Allocation, "native tensor copy allocation failed"))?;
    for i in 0..plan.elements {
        let offset = plan.offset_of(i)?;
        // SAFETY: checked signed-stride address is inside producer-guaranteed extent.
        data.push(unsafe {
            desc.data
                .cast::<u8>()
                .add(offset)
                .cast::<T>()
                .read_unaligned()
        });
    }
    Ok(data)
}

/// Copy a plain borrowed CPU descriptor into a native scalar tensor;
/// this does not invoke a producer deleter. BOOL8 is read as bytes first,
/// and noncanonical bytes are rejected without creating an invalid Rust bool.
/// # Safety
/// Same allocation extent, pointer validity and nonmutation obligations as copy_borrowed.
pub unsafe fn copy_native_borrowed(
    desc: &DLTensor,
    backing_bytes: usize,
    convention: StrideConvention,
    limits: ImportLimits,
) -> Result<NativeTensor> {
    let plan = unsafe { plan_typed_descriptor(desc, backing_bytes, convention, limits) }?;
    Ok(match plan.dtype {
        DLPackDType::F32 => NativeTensor::Float(Tensor::from_f32(
            unsafe { copy_values::<f32, _>(desc, &plan) }?,
            &plan.shape,
        )?),
        DLPackDType::F64 => NativeTensor::Float(Tensor::from_f64(
            unsafe { copy_values::<f64, _>(desc, &plan) }?,
            &plan.shape,
        )?),
        DLPackDType::I8 => {
            I8Tensor::from_vec(unsafe { copy_values::<i8, _>(desc, &plan) }?, &plan.shape)?.into()
        }
        DLPackDType::I16 => {
            I16Tensor::from_vec(unsafe { copy_values::<i16, _>(desc, &plan) }?, &plan.shape)?.into()
        }
        DLPackDType::U16 => {
            U16Tensor::from_vec(unsafe { copy_values::<u16, _>(desc, &plan) }?, &plan.shape)?.into()
        }
        DLPackDType::U32 => {
            U32Tensor::from_vec(unsafe { copy_values::<u32, _>(desc, &plan) }?, &plan.shape)?.into()
        }
        DLPackDType::U64 => {
            U64Tensor::from_vec(unsafe { copy_values::<u64, _>(desc, &plan) }?, &plan.shape)?.into()
        }
        DLPackDType::Complex32 => ComplexTensor::from_vec(
            unsafe { copy_values::<ComplexHalf, _>(desc, &plan) }?,
            &plan.shape,
        )?
        .into(),
        DLPackDType::BComplex32 => ComplexTensor::from_vec(
            unsafe { copy_values::<ComplexBFloat, _>(desc, &plan) }?,
            &plan.shape,
        )?
        .into(),
        DLPackDType::Complex64 => ComplexTensor::from_vec(
            unsafe { copy_values::<Complex32, _>(desc, &plan) }?,
            &plan.shape,
        )?
        .into(),
        DLPackDType::Complex128 => ComplexTensor::from_vec(
            unsafe { copy_values::<Complex64, _>(desc, &plan) }?,
            &plan.shape,
        )?
        .into(),
        DLPackDType::F16 | DLPackDType::BF16 => CompactTensor::from_bits(
            if plan.dtype == DLPackDType::F16 {
                FloatFormat::F16
            } else {
                FloatFormat::Bf16
            },
            &plan.shape,
            unsafe { copy_values::<u16, _>(desc, &plan) }?,
        )?
        .into(),
        DLPackDType::I32 => NativeTensor::I32(I32Tensor::from_vec(
            unsafe { copy_values::<i32, _>(desc, &plan) }?,
            &plan.shape,
        )?),
        DLPackDType::I64 => NativeTensor::I64(I64Tensor::from_vec(
            unsafe { copy_values::<i64, _>(desc, &plan) }?,
            &plan.shape,
        )?),
        DLPackDType::U8 => NativeTensor::U8(U8Tensor::from_vec(
            unsafe { copy_values::<u8, _>(desc, &plan) }?,
            &plan.shape,
        )?),
        DLPackDType::Bool => {
            let mut values = Vec::new();
            values
                .try_reserve_exact(plan.elements)
                .map_err(|_| err(K::Allocation, "Boolean copy allocation failed"))?;
            for i in 0..plan.elements {
                let offset = plan.offset_of(i)?;
                let byte = unsafe { desc.data.cast::<u8>().add(offset).read() };
                values.push(match byte {
                    0 => false,
                    1 => true,
                    _ => return Err(err(K::InvalidData, "noncanonical BOOL8 byte")),
                });
            }
            NativeTensor::Bool(BoolTensor::from_vec(values, &plan.shape)?)
        }
    })
}

/// Acquire and consume the legacy token, invoking its deleter exactly once
/// after a successful copy or any later rejection.
///
/// # Safety
/// Same obligations as LegacyOwner::take and copy_tensor.
pub unsafe fn import_legacy_copy(
    ptr: *mut DLManagedTensor,
    backing_bytes: usize,
    limits: ImportLimits,
) -> Result<Tensor> {
    let owner = unsafe { LegacyOwner::take(ptr) }?;
    unsafe { owner.copy_tensor(backing_bytes, limits) }
}
/// Acquire and consume a versioned token including on unsupported ABI major.
///
/// # Safety
/// Same obligations as VersionedOwner::take and copy_tensor.
pub unsafe fn import_versioned_copy(
    ptr: *mut DLManagedTensorVersioned,
    backing_bytes: usize,
    limits: ImportLimits,
) -> Result<Tensor> {
    let owner = unsafe { VersionedOwner::take(ptr) }?;
    unsafe { owner.copy_tensor(backing_bytes, limits) }
}

/// Consume a legacy CPU token and copy any supported native scalar dtype.
/// # Safety
/// Same ownership and readable extent obligations as import_legacy_copy.
pub unsafe fn import_legacy_native_copy(
    ptr: *mut DLManagedTensor,
    backing_bytes: usize,
    limits: ImportLimits,
) -> Result<NativeTensor> {
    let owner = unsafe { LegacyOwner::take(ptr) }?;
    unsafe { owner.copy_native_tensor(backing_bytes, limits) }
}

/// Consume a versioned CPU token and copy any supported native scalar dtype.
/// # Safety
/// Same ownership and readable extent obligations as import_versioned_copy.
pub unsafe fn import_versioned_native_copy(
    ptr: *mut DLManagedTensorVersioned,
    backing_bytes: usize,
    limits: ImportLimits,
) -> Result<NativeTensor> {
    let owner = unsafe { VersionedOwner::take(ptr) }?;
    unsafe { owner.copy_native_tensor(backing_bytes, limits) }
}
