//! Opt-in read-only, foreign-owner-backed native CPU views. Metadata is
//! copied for safety; data storage retains the original producer allocation.
use crate::{
    abi::*,
    error::{err, ErrorKind as K, Result},
    export_versioned_native_copy,
    layout::{plan_typed_descriptor, DLPackDType, ImportLimits, TypedViewPlan},
    NativeTensor, VersionedExport, VersionedOwner,
};
use crate::{Complex32, Complex64, ComplexBFloat, ComplexHalf, ComplexTensor};
use aixr_core::Tensor;
use aixr_integer::{
    BoolTensor, I16Tensor, I32Tensor, I64Tensor, I8Tensor, U16Tensor, U32Tensor, U64Tensor,
    U8Tensor,
};
use aixr_precision::{CompactTensor, FloatFormat};
use std::{ffi::c_void, ptr::NonNull, sync::Arc};

/// Negotiation applies to this interchange operation. RequireNoCopy also
/// rejects a producer token flagged as an already-created independent copy;
/// PreferNoCopy may retain that allocation without a second payload copy.
#[repr(i32)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum CopyMode {
    #[default]
    Copy = 0,
    PreferNoCopy = 1,
    RequireNoCopy = 2,
}
impl TryFrom<i32> for CopyMode {
    type Error = crate::Error;
    fn try_from(v: i32) -> Result<Self> {
        match v {
            0 => Ok(Self::Copy),
            1 => Ok(Self::PreferNoCopy),
            2 => Ok(Self::RequireNoCopy),
            _ => Err(err(K::InvalidData, "unknown interchange copy mode")),
        }
    }
}
struct Backing {
    owner: VersionedOwner,
    base: *const u8,
    plan: TypedViewPlan,
    producer_copied: bool,
    backing_bytes: usize,
}
// SAFETY: constructor is unsafe and explicitly requires readable, initialized,
// immutable CPU allocation and a producer callback callable on any thread.
// No public method writes memory, and every read/export keeps the Arc alive.
unsafe impl Send for Backing {}
unsafe impl Sync for Backing {}

#[derive(Clone)]
pub struct BorrowedTensor(Arc<Backing>);
impl std::fmt::Debug for BorrowedTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BorrowedTensor")
            .field("plan", self.plan())
            .field("producer_copied", &self.producer_copied())
            .field("backing_bytes", &self.backing_bytes())
            .finish_non_exhaustive()
    }
}
impl BorrowedTensor {
    pub fn plan(&self) -> &TypedViewPlan {
        &self.0.plan
    }
    pub fn dtype(&self) -> DLPackDType {
        self.plan().dtype
    }
    pub fn shape(&self) -> &[usize] {
        &self.plan().shape
    }
    pub fn numel(&self) -> usize {
        self.plan().elements
    }
    pub fn logical_bytes(&self) -> usize {
        self.plan().logical_bytes
    }
    /// Upstream producer flag; this view makes no additional payload copy.
    pub fn producer_copied(&self) -> bool {
        self.0.producer_copied
    }
    pub fn backing_bytes(&self) -> usize {
        self.0.backing_bytes
    }
    pub fn producer_version(&self) -> DLPackVersion {
        self.0.owner.version()
    }
    // All read element types have valid bit patterns (BOOL read as u8).
    unsafe fn value<T: Copy>(&self, index: usize) -> Result<T> {
        if std::mem::size_of::<T>() != self.dtype().size_bytes() {
            return Err(err(K::Native, "borrowed scalar size mismatch"));
        }
        let offset = self.plan().offset_of(index)?;
        // SAFETY: immutable producer-backed allocation retained for this call;
        // signed byte offset prechecked. Unaligned scalar accesses supported.
        Ok(unsafe { self.0.base.add(offset).cast::<T>().read_unaligned() })
    }
    fn get<T: Copy>(&self, index: usize, dtype: DLPackDType) -> Result<T> {
        if self.dtype() != dtype {
            return Err(err(K::UnsupportedDType, "read dtype differs"));
        }
        unsafe { self.value(index) }
    }
    pub fn get_f32(&self, index: usize) -> Result<f32> {
        self.get(index, DLPackDType::F32)
    }
    pub fn get_f64(&self, index: usize) -> Result<f64> {
        self.get(index, DLPackDType::F64)
    }
    pub fn get_i8(&self, index: usize) -> Result<i8> {
        self.get(index, DLPackDType::I8)
    }
    pub fn get_i16(&self, index: usize) -> Result<i16> {
        self.get(index, DLPackDType::I16)
    }
    pub fn get_u16(&self, index: usize) -> Result<u16> {
        self.get(index, DLPackDType::U16)
    }
    pub fn get_u32(&self, index: usize) -> Result<u32> {
        self.get(index, DLPackDType::U32)
    }
    pub fn get_u64(&self, index: usize) -> Result<u64> {
        self.get(index, DLPackDType::U64)
    }
    pub fn get_complex32(&self, index: usize) -> Result<ComplexHalf> {
        self.get(index, DLPackDType::Complex32)
    }
    pub fn get_bcomplex32(&self, index: usize) -> Result<ComplexBFloat> {
        self.get(index, DLPackDType::BComplex32)
    }
    pub fn get_complex64(&self, index: usize) -> Result<Complex32> {
        self.get(index, DLPackDType::Complex64)
    }
    pub fn get_complex128(&self, index: usize) -> Result<Complex64> {
        self.get(index, DLPackDType::Complex128)
    }
    pub fn get_f16_bits(&self, index: usize) -> Result<u16> {
        self.get(index, DLPackDType::F16)
    }
    pub fn get_bf16_bits(&self, index: usize) -> Result<u16> {
        self.get(index, DLPackDType::BF16)
    }
    pub fn get_i32(&self, index: usize) -> Result<i32> {
        self.get(index, DLPackDType::I32)
    }
    pub fn get_i64(&self, index: usize) -> Result<i64> {
        self.get(index, DLPackDType::I64)
    }
    pub fn get_u8(&self, index: usize) -> Result<u8> {
        self.get(index, DLPackDType::U8)
    }
    pub fn get_bool(&self, index: usize) -> Result<bool> {
        Ok(self.get::<u8>(index, DLPackDType::Bool)? == 1)
    }
    fn read_values<T: Copy>(&self, dtype: DLPackDType) -> Result<Vec<T>> {
        if self.dtype() != dtype {
            return Err(err(K::UnsupportedDType, "read dtype differs"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(self.numel())
            .map_err(|_| err(K::Allocation, "borrowed read allocation failed"))?;
        for i in 0..self.numel() {
            // SAFETY: all exposed dtype-specialized callers supply identical native scalar T.
            out.push(unsafe { self.value(i) }?);
        }
        Ok(out)
    }
    pub fn read_f32(&self) -> Result<Vec<f32>> {
        self.read_values(DLPackDType::F32)
    }
    pub fn read_f64(&self) -> Result<Vec<f64>> {
        self.read_values(DLPackDType::F64)
    }
    pub fn read_i8(&self) -> Result<Vec<i8>> {
        self.read_values(DLPackDType::I8)
    }
    pub fn read_i16(&self) -> Result<Vec<i16>> {
        self.read_values(DLPackDType::I16)
    }
    pub fn read_u16(&self) -> Result<Vec<u16>> {
        self.read_values(DLPackDType::U16)
    }
    pub fn read_u32(&self) -> Result<Vec<u32>> {
        self.read_values(DLPackDType::U32)
    }
    pub fn read_u64(&self) -> Result<Vec<u64>> {
        self.read_values(DLPackDType::U64)
    }
    pub fn read_complex32(&self) -> Result<Vec<ComplexHalf>> {
        self.read_values(DLPackDType::Complex32)
    }
    pub fn read_bcomplex32(&self) -> Result<Vec<ComplexBFloat>> {
        self.read_values(DLPackDType::BComplex32)
    }
    pub fn read_complex64(&self) -> Result<Vec<Complex32>> {
        self.read_values(DLPackDType::Complex64)
    }
    pub fn read_complex128(&self) -> Result<Vec<Complex64>> {
        self.read_values(DLPackDType::Complex128)
    }
    pub fn read_f16_bits(&self) -> Result<Vec<u16>> {
        self.read_values(DLPackDType::F16)
    }
    pub fn read_bf16_bits(&self) -> Result<Vec<u16>> {
        self.read_values(DLPackDType::BF16)
    }
    pub fn read_i32(&self) -> Result<Vec<i32>> {
        self.read_values(DLPackDType::I32)
    }
    pub fn read_i64(&self) -> Result<Vec<i64>> {
        self.read_values(DLPackDType::I64)
    }
    pub fn read_u8(&self) -> Result<Vec<u8>> {
        self.read_values(DLPackDType::U8)
    }
    pub fn read_bool8(&self) -> Result<Vec<u8>> {
        self.read_values(DLPackDType::Bool)
    }
    /// Explicitly construct independent native owned data for CPU operators.
    pub fn materialize(&self) -> Result<NativeTensor> {
        Ok(match self.dtype() {
            DLPackDType::F32 => Tensor::from_f32(self.read_f32()?, self.shape())?.into(),
            DLPackDType::F64 => Tensor::from_f64(self.read_f64()?, self.shape())?.into(),
            DLPackDType::I8 => I8Tensor::from_vec(self.read_i8()?, self.shape())?.into(),
            DLPackDType::I16 => I16Tensor::from_vec(self.read_i16()?, self.shape())?.into(),
            DLPackDType::U16 => U16Tensor::from_vec(self.read_u16()?, self.shape())?.into(),
            DLPackDType::U32 => U32Tensor::from_vec(self.read_u32()?, self.shape())?.into(),
            DLPackDType::U64 => U64Tensor::from_vec(self.read_u64()?, self.shape())?.into(),
            DLPackDType::Complex32 => {
                ComplexTensor::from_vec(self.read_complex32()?, self.shape())?.into()
            }
            DLPackDType::BComplex32 => {
                ComplexTensor::from_vec(self.read_bcomplex32()?, self.shape())?.into()
            }
            DLPackDType::Complex64 => {
                ComplexTensor::from_vec(self.read_complex64()?, self.shape())?.into()
            }
            DLPackDType::Complex128 => {
                ComplexTensor::from_vec(self.read_complex128()?, self.shape())?.into()
            }
            DLPackDType::F16 => {
                CompactTensor::from_bits(FloatFormat::F16, self.shape(), self.read_f16_bits()?)?
                    .into()
            }
            DLPackDType::BF16 => {
                CompactTensor::from_bits(FloatFormat::Bf16, self.shape(), self.read_bf16_bits()?)?
                    .into()
            }
            DLPackDType::I32 => I32Tensor::from_vec(self.read_i32()?, self.shape())?.into(),
            DLPackDType::I64 => I64Tensor::from_vec(self.read_i64()?, self.shape())?.into(),
            DLPackDType::U8 => U8Tensor::from_vec(self.read_u8()?, self.shape())?.into(),
            DLPackDType::Bool => {
                let mut data = Vec::new();
                data.try_reserve_exact(self.numel())
                    .map_err(|_| err(K::Allocation, "Boolean materialization allocation failed"))?;
                for i in 0..self.numel() {
                    data.push(self.get_bool(i)?);
                }
                BoolTensor::from_vec(data, self.shape())?.into()
            }
        })
    }
}
#[derive(Debug, Clone)]
pub enum InteropTensor {
    Owned(NativeTensor),
    Borrowed(BorrowedTensor),
}
impl From<NativeTensor> for InteropTensor {
    fn from(v: NativeTensor) -> Self {
        Self::Owned(v)
    }
}
impl InteropTensor {
    pub fn dtype(&self) -> DLPackDType {
        match self {
            Self::Owned(t) => t.dtype(),
            Self::Borrowed(t) => t.dtype(),
        }
    }
    pub fn shape(&self) -> &[usize] {
        match self {
            Self::Owned(t) => t.shape(),
            Self::Borrowed(t) => t.shape(),
        }
    }
    pub fn numel(&self) -> usize {
        match self {
            Self::Owned(t) => t.numel(),
            Self::Borrowed(t) => t.numel(),
        }
    }
    pub fn logical_bytes(&self) -> Result<usize> {
        match self {
            Self::Owned(t) => t.logical_bytes(),
            Self::Borrowed(t) => Ok(t.logical_bytes()),
        }
    }
    /// Quota conservatively charges known readable backing extent or logical payload,
    /// whichever is larger. Allocation beyond the supplied extent is unknown.
    pub(crate) fn charge_bytes(&self) -> Result<usize> {
        match self {
            Self::Owned(t) => t.logical_bytes(),
            Self::Borrowed(t) => Ok(t.logical_bytes().max(t.backing_bytes())),
        }
    }
    pub fn is_borrowed(&self) -> bool {
        matches!(self, Self::Borrowed(_))
    }
    pub fn materialize(&self) -> Result<NativeTensor> {
        match self {
            Self::Owned(t) => Ok(t.clone()),
            Self::Borrowed(t) => t.materialize(),
        }
    }
}
/// Consume already acquired ownership, returning either an independent copy
/// (default), retained read-only view, or explicit unsupported-copy error.
///
/// # Safety
/// For Copy, usual truthful readable extent/metadata and no concurrent
/// mutation during copy. For either non-default mode, caller additionally
/// guarantees immutable readable CPU backing and valid owner until its
/// deleter, and the producer callback may run on any thread. For any possible
/// borrowed result, all aliased writers must remain disabled until the last
/// native/exported reference is released. Flags alone cannot prove this.
pub unsafe fn import_owner(
    owner: VersionedOwner,
    backing_bytes: usize,
    limits: ImportLimits,
    mode: CopyMode,
) -> Result<InteropTensor> {
    if mode == CopyMode::Copy {
        return Ok(unsafe { owner.copy_native_tensor(backing_bytes, limits) }?.into());
    }
    let (desc, convention) = unsafe { owner.checked_descriptor() }?;
    let backing_bytes = owner.bound_backing_bytes(backing_bytes)?;
    let flags = unsafe { owner.checked_flags() }?;
    if mode == CopyMode::RequireNoCopy && flags & FLAG_IS_COPIED != 0 {
        return Err(err(K::CopyRequired, "producer already made a copy"));
    }
    if flags & FLAG_READ_ONLY == 0 {
        if mode == CopyMode::RequireNoCopy {
            return Err(err(
                K::CopyRequired,
                "read-only producer flag required for no-copy import",
            ));
        }
        return Ok(unsafe { owner.copy_native_tensor(backing_bytes, limits) }?.into());
    }
    let plan = unsafe { plan_typed_descriptor(&desc, backing_bytes, convention, limits) }?;
    let borrowed = BorrowedTensor(Arc::new(Backing {
        owner,
        base: desc.data.cast(),
        plan,
        producer_copied: flags & FLAG_IS_COPIED != 0,
        backing_bytes,
    }));
    if borrowed.dtype() == DLPackDType::Bool {
        for i in 0..borrowed.numel() {
            // SAFETY: checked exact BOOL8 data storage; only byte read.
            if unsafe { borrowed.value::<u8>(i) }? > 1 {
                return Err(err(K::InvalidData, "noncanonical BOOL8 byte"));
            }
        }
    }
    Ok(InteropTensor::Borrowed(borrowed))
}
/// Consume versioned managed token using copy negotiation.
/// # Safety
/// Same obligations as VersionedOwner::take and import_owner.
pub unsafe fn import_versioned_native(
    ptr: *mut DLManagedTensorVersioned,
    backing_bytes: usize,
    limits: ImportLimits,
    mode: CopyMode,
) -> Result<InteropTensor> {
    let owner = unsafe { VersionedOwner::take(ptr) }?;
    unsafe { import_owner(owner, backing_bytes, limits, mode) }
}

struct BorrowManager {
    source: BorrowedTensor,
    shape: Vec<i64>,
    strides: Vec<i64>,
}
/// A new managed reference retaining the same read-only foreign backing.
pub struct BorrowedVersionedExport(Option<NonNull<DLManagedTensorVersioned>>);
impl BorrowedVersionedExport {
    pub fn as_ptr(&self) -> *mut DLManagedTensorVersioned {
        self.0.expect("live export").as_ptr()
    }
    pub fn into_raw(mut self) -> *mut DLManagedTensorVersioned {
        self.0.take().expect("live export").as_ptr()
    }
}
impl Drop for BorrowedVersionedExport {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            unsafe { release_view(p.as_ptr()) }
        }
    }
}
unsafe extern "C" fn release_view(p: *mut DLManagedTensorVersioned) {
    if p.is_null() {
        return;
    }
    // SAFETY: exactly-one-token consumer releases our own descriptor and
    // private metadata owner. Last Arc releases original producer callback.
    let managed = unsafe { Box::from_raw(p) };
    drop(unsafe { Box::from_raw(managed.manager_ctx.cast::<BorrowManager>()) });
}
fn export_view(view: &BorrowedTensor, limits: ImportLimits) -> Result<BorrowedVersionedExport> {
    // Reapply caller export policy to exact signed-stride descriptor.
    let plan = TypedViewPlan::new(
        view.plan().shape.clone(),
        view.plan().strides.clone(),
        view.dtype(),
        u64::try_from(view.plan().byte_offset)
            .map_err(|_| err(K::Overflow, "byte offset overflow"))?,
        view.plan().max_end,
        limits,
    )?;
    let shape = plan
        .shape
        .iter()
        .map(|d| i64::try_from(*d).map_err(|_| err(K::InvalidShape, "shape conversion overflow")))
        .collect::<Result<Vec<_>>>()?;
    let mut manager = Box::new(BorrowManager {
        source: view.clone(),
        shape,
        strides: plan.strides,
    });
    let ndim = i32::try_from(manager.shape.len())
        .map_err(|_| err(K::InvalidRank, "export rank overflow"))?;
    let desc = DLTensor {
        data: manager.source.0.base.cast::<c_void>().cast_mut(),
        device: DLDevice {
            device_type: K_DL_CPU,
            device_id: 0,
        },
        ndim,
        dtype: view.dtype().abi(),
        shape: if ndim == 0 {
            std::ptr::null_mut()
        } else {
            manager.shape.as_mut_ptr()
        },
        strides: if ndim == 0 {
            std::ptr::null_mut()
        } else {
            manager.strides.as_mut_ptr()
        },
        byte_offset: u64::try_from(plan.byte_offset)
            .map_err(|_| err(K::Overflow, "byte offset overflow"))?,
    };
    let managed = Box::new(DLManagedTensorVersioned {
        version: DLPackVersion {
            major: DLPACK_MAJOR,
            minor: DLPACK_MINOR,
        },
        manager_ctx: Box::into_raw(manager).cast(),
        deleter: Some(release_view),
        flags: FLAG_READ_ONLY,
        dl_tensor: desc,
    });
    Ok(BorrowedVersionedExport(Some(NonNull::from(Box::leak(
        managed,
    )))))
}
pub enum NegotiatedVersionedExport {
    Copy(VersionedExport),
    Borrowed(BorrowedVersionedExport),
}
impl NegotiatedVersionedExport {
    pub fn as_ptr(&self) -> *mut DLManagedTensorVersioned {
        match self {
            Self::Copy(t) => t.as_ptr(),
            Self::Borrowed(t) => t.as_ptr(),
        }
    }
    pub fn into_raw(self) -> *mut DLManagedTensorVersioned {
        match self {
            Self::Copy(t) => t.into_raw(),
            Self::Borrowed(t) => t.into_raw(),
        }
    }
}
/// Negotiate versioned export. Read-only no-copy is supported only for
/// validated foreign-owned views (never an immutable owned Rust Tensor).
/// Consumer must obey READ_ONLY, retain descriptor token and release once.
pub fn export_versioned_native(
    t: &InteropTensor,
    limits: ImportLimits,
    mode: CopyMode,
) -> Result<NegotiatedVersionedExport> {
    if mode != CopyMode::Copy {
        if let InteropTensor::Borrowed(v) = t {
            return Ok(NegotiatedVersionedExport::Borrowed(export_view(v, limits)?));
        }
        if mode == CopyMode::RequireNoCopy {
            return Err(err(
                K::CopyRequired,
                "owned native storage cannot be exported as a no-copy pointer",
            ));
        }
    }
    if t.shape().len() > limits.max_rank {
        return Err(err(K::InvalidRank, "copy export rank exceeds limit"));
    }
    if t.numel() > limits.max_elements {
        return Err(err(K::Limit, "copy export element limit exceeded"));
    }
    let bytes = t.logical_bytes()?;
    if bytes > limits.max_logical_bytes || bytes > limits.max_touched_span_bytes {
        return Err(err(K::Limit, "copy export byte limit exceeded"));
    }
    let copy = t.materialize()?;
    Ok(NegotiatedVersionedExport::Copy(
        export_versioned_native_copy(&copy, limits)?,
    ))
}
