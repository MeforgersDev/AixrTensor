use crate::{DType, DeviceId, Error, Layout, Result};
use std::sync::Arc;

#[derive(Debug, Clone)]
enum Storage {
    F32(Arc<Vec<f32>>),
    F64(Arc<Vec<f64>>),
}

impl Storage {
    fn len(&self) -> usize {
        match self {
            Self::F32(data) => data.len(),
            Self::F64(data) => data.len(),
        }
    }

    fn dtype(&self) -> DType {
        match self {
            Self::F32(_) => DType::F32,
            Self::F64(_) => DType::F64,
        }
    }

    fn shared_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::F32(a), Self::F32(b)) => Arc::ptr_eq(a, b),
            (Self::F64(a), Self::F64(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// A read-only CPU tensor handle with owning, typed host storage.
///
/// Cloning or creating a view shares the original allocation. No public
/// method permits mutation of a shared allocation; copies and casts construct
/// new storage where necessary.
#[derive(Debug, Clone)]
pub struct Tensor {
    storage: Storage,
    layout: Layout,
}

impl Tensor {
    fn from_storage(storage: Storage, shape: &[usize]) -> Result<Self> {
        let layout = Layout::contiguous(shape)?;
        if layout.numel() != storage.len() {
            return Err(Error::Shape(format!(
                "shape {shape:?} requires {} elements, got {}",
                layout.numel(),
                storage.len()
            )));
        }
        storage
            .len()
            .checked_mul(storage.dtype().size_bytes())
            .ok_or(Error::Overflow)?;
        Ok(Self { storage, layout })
    }

    /// Own F32 data without silently converting the dtype.
    pub fn from_f32(data: Vec<f32>, shape: &[usize]) -> Result<Self> {
        Self::from_storage(Storage::F32(Arc::new(data)), shape)
    }

    /// Own F64 data without silently converting the dtype.
    pub fn from_f64(data: Vec<f64>, shape: &[usize]) -> Result<Self> {
        Self::from_storage(Storage::F64(Arc::new(data)), shape)
    }

    pub fn zeros(shape: &[usize], dtype: DType) -> Result<Self> {
        Self::full(shape, dtype, 0.0)
    }

    pub fn ones(shape: &[usize], dtype: DType) -> Result<Self> {
        Self::full(shape, dtype, 1.0)
    }

    /// Fill a new tensor with the given scalar, converting to its requested
    /// floating-point dtype exactly as specified by Rust's floating cast.
    pub fn full(shape: &[usize], dtype: DType, value: f64) -> Result<Self> {
        let numel = Layout::checked_numel(shape)?;
        numel
            .checked_mul(dtype.size_bytes())
            .ok_or(Error::Overflow)?;
        match dtype {
            DType::F32 => {
                let mut data = reserved_vec::<f32>(numel)?;
                data.resize(numel, value as f32);
                Self::from_f32(data, shape)
            }
            DType::F64 => {
                let mut data = reserved_vec::<f64>(numel)?;
                data.resize(numel, value);
                Self::from_f64(data, shape)
            }
        }
    }

    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    pub const fn device(&self) -> DeviceId {
        DeviceId::Cpu
    }

    pub fn shape(&self) -> &[usize] {
        self.layout.shape()
    }

    pub fn strides(&self) -> &[usize] {
        self.layout.strides()
    }

    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    pub fn rank(&self) -> usize {
        self.layout.rank()
    }

    pub fn numel(&self) -> usize {
        self.layout.numel()
    }

    pub fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    pub fn is_contiguous(&self) -> bool {
        self.layout.is_contiguous()
    }

    /// Logical bytes, which can exceed storage bytes when broadcasting.
    pub fn logical_bytes(&self) -> Result<usize> {
        self.numel()
            .checked_mul(self.dtype().size_bytes())
            .ok_or(Error::Overflow)
    }

    /// Physical host bytes in the shared allocation (not counting capacity
    /// or Arc bookkeeping).
    pub fn storage_bytes(&self) -> usize {
        self.storage.len() * self.dtype().size_bytes()
    }

    pub fn storage_len(&self) -> usize {
        self.storage.len()
    }

    pub fn shares_storage(&self, other: &Self) -> bool {
        self.storage.shared_with(&other.storage)
    }

    /// Sum the represented backing lengths of distinct live allocations.
    /// Views and aliased handles are counted only once; allocator capacity,
    /// Arc bookkeeping, other allocations, and process RSS are not included.
    /// Internal identities are used only while the input borrows are live.
    pub fn unique_storage_bytes<'a>(
        tensors: impl IntoIterator<Item = &'a Tensor>,
    ) -> Result<usize> {
        let mut seen = std::collections::HashSet::new();
        let mut bytes = 0usize;
        for tensor in tensors {
            let identity = match &tensor.storage {
                Storage::F32(values) => (DType::F32, Arc::as_ptr(values).cast::<()>()),
                Storage::F64(values) => (DType::F64, Arc::as_ptr(values).cast::<()>()),
            };
            if !seen.contains(&identity) {
                seen.try_reserve(1)
                    .map_err(|_| Error::Allocation("storage measurement identities".into()))?;
                seen.insert(identity);
                bytes = bytes
                    .checked_add(tensor.storage_bytes())
                    .ok_or(Error::Overflow)?;
            }
        }
        Ok(bytes)
    }

    // Internal borrowed backing for checked strided matrix views. A
    // physical slice alone must never be interpreted as logical layout.
    pub(crate) fn storage_f32(&self) -> Option<&[f32]> {
        match &self.storage {
            Storage::F32(v) => Some(v),
            _ => None,
        }
    }
    pub(crate) fn storage_f64(&self) -> Option<&[f64]> {
        match &self.storage {
            Storage::F64(v) => Some(v),
            _ => None,
        }
    }

    /// Obtain an immutable slice only if the logical layout is contiguous
    /// and the physical storage dtype is exactly F32.
    pub fn as_f32_slice(&self) -> Result<Option<&[f32]>> {
        let Storage::F32(data) = &self.storage else {
            return Err(Error::DType("expected f32 storage".into()));
        };
        if !self.is_contiguous() {
            return Ok(None);
        }
        let start = self.layout.offset();
        let stop = start.checked_add(self.numel()).ok_or(Error::Overflow)?;
        data.get(start..stop)
            .map(Some)
            .ok_or_else(|| Error::Bounds("contiguous view outside storage".into()))
    }

    /// Obtain an immutable slice only if the logical layout is contiguous
    /// and the physical storage dtype is exactly F64.
    pub fn as_f64_slice(&self) -> Result<Option<&[f64]>> {
        let Storage::F64(data) = &self.storage else {
            return Err(Error::DType("expected f64 storage".into()));
        };
        if !self.is_contiguous() {
            return Ok(None);
        }
        let start = self.layout.offset();
        let stop = start.checked_add(self.numel()).ok_or(Error::Overflow)?;
        data.get(start..stop)
            .map(Some)
            .ok_or_else(|| Error::Bounds("contiguous view outside storage".into()))
    }

    /// Read a logical multi-index and convert its scalar to F64.
    pub fn get_f64(&self, indices: &[usize]) -> Result<f64> {
        self.read_f64_at(self.layout.index_offset(indices)?)
    }

    /// Read a flat logical index and convert its scalar to F64.
    pub fn get_linear_f64(&self, flat: usize) -> Result<f64> {
        self.read_f64_at(self.layout.linear_offset(flat)?)
    }

    fn read_f64_at(&self, offset: usize) -> Result<f64> {
        let found = match &self.storage {
            Storage::F32(data) => data.get(offset).map(|&v| f64::from(v)),
            Storage::F64(data) => data.get(offset).copied(),
        };
        found.ok_or_else(|| Error::Bounds(format!("element offset {offset} outside storage")))
    }

    /// First nonfinite logical row-major element, without copying or widening
    /// storage. Handles noncontiguous, broadcast, scalar and empty views.
    pub fn first_non_finite(&self) -> Option<usize> {
        match &self.storage {
            Storage::F32(data) => self
                .layout
                .logical_offsets()
                .position(|i| !data[i].is_finite()),
            Storage::F64(data) => self
                .layout
                .logical_offsets()
                .position(|i| !data[i].is_finite()),
        }
    }

    /// Copy values in logical row-major order and convert them to F32.
    pub fn to_vec_f32(&self) -> Result<Vec<f32>> {
        let mut out = reserved_vec(self.numel())?;
        match &self.storage {
            Storage::F32(data) => {
                if let Some(slice) = self.as_f32_slice()? {
                    out.extend_from_slice(slice);
                } else {
                    out.extend(self.layout.logical_offsets().map(|i| data[i]));
                }
            }
            Storage::F64(data) => {
                if let Some(slice) = self.as_f64_slice()? {
                    out.extend(slice.iter().map(|&v| v as f32));
                } else {
                    out.extend(self.layout.logical_offsets().map(|i| data[i] as f32));
                }
            }
        }
        Ok(out)
    }

    /// Copy values in logical row-major order and convert them to F64.
    pub fn to_vec_f64(&self) -> Result<Vec<f64>> {
        let mut out = reserved_vec(self.numel())?;
        match &self.storage {
            Storage::F32(data) => {
                if let Some(slice) = self.as_f32_slice()? {
                    out.extend(slice.iter().map(|&v| f64::from(v)));
                } else {
                    out.extend(self.layout.logical_offsets().map(|i| f64::from(data[i])));
                }
            }
            Storage::F64(data) => {
                if let Some(slice) = self.as_f64_slice()? {
                    out.extend_from_slice(slice);
                } else {
                    out.extend(self.layout.logical_offsets().map(|i| data[i]));
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn checked_storage_view(&self, layout: &Layout) -> Result<Self> {
        let checked = Layout::new(
            layout.shape(),
            layout.strides(),
            layout.offset(),
            self.storage.len(),
        )?;
        Ok(self.with_layout(checked))
    }

    fn with_layout(&self, layout: Layout) -> Self {
        Self {
            storage: self.storage.clone(),
            layout,
        }
    }

    /// Reshape an already contiguous logical view, retaining shared storage.
    /// Call contiguous() explicitly before reshaping a noncontiguous tensor.
    pub fn reshape(&self, shape: &[usize]) -> Result<Self> {
        Ok(self.with_layout(self.layout.reshaped(shape, self.storage.len())?))
    }

    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        Ok(self.with_layout(self.layout.permuted(axes, self.storage.len())?))
    }

    pub fn transpose(&self, a: usize, b: usize) -> Result<Self> {
        Ok(self.with_layout(self.layout.transposed(a, b, self.storage.len())?))
    }

    /// Read-only zero-stride broadcasting to a larger compatible shape.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        Ok(self.with_layout(self.layout.broadcasted(shape, self.storage.len())?))
    }

    /// Slice [start, end) along one axis with a strictly positive step.
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        Ok(self.with_layout(
            self.layout
                .sliced(axis, start, end, step, self.storage.len())?,
        ))
    }

    /// Materialize a noncontiguous tensor into adjacent row-major storage.
    /// Contiguous logical views already satisfy this contract and are shared.
    pub fn contiguous(&self) -> Result<Self> {
        if self.is_contiguous() {
            return Ok(self.clone());
        }
        match self.dtype() {
            DType::F32 => Self::from_f32(self.to_vec_f32()?, self.shape()),
            DType::F64 => Self::from_f64(self.to_vec_f64()?, self.shape()),
        }
    }

    /// Convert the logical values to a new physical dtype. A no-op cast
    /// shares storage, while a real cast returns new contiguous storage.
    pub fn cast(&self, dtype: DType) -> Result<Self> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        match dtype {
            DType::F32 => Self::from_f32(self.to_vec_f32()?, self.shape()),
            DType::F64 => Self::from_f64(self.to_vec_f64()?, self.shape()),
        }
    }
}

fn reserved_vec<T>(numel: usize) -> Result<Vec<T>> {
    let bytes = numel
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(Error::Overflow)?;
    if bytes > isize::MAX as usize {
        return Err(Error::Overflow);
    }
    let mut data = Vec::new();
    data.try_reserve_exact(numel)
        .map_err(|err| Error::Allocation(format!("{bytes} bytes: {err}")))?;
    Ok(data)
}

impl Tensor {
    /// Rebuild a saved activation from logical data and checked original
    /// layout. Unaddressed backing positions are zero; repeated addresses must
    /// agree bit-for-bit. No original storage is shared or disclosed.
    pub fn restore_saved_layout(
        logical: &Tensor,
        layout: &Layout,
        storage_len: usize,
    ) -> Result<Self> {
        if logical.shape() != layout.shape() {
            return Err(Error::Shape("saved layout shape mismatch".into()));
        }
        let layout = Layout::new(
            layout.shape(),
            layout.strides(),
            layout.offset(),
            storage_len,
        )?;
        let mut seen = reserved_vec::<bool>(storage_len)?;
        seen.resize(storage_len, false);
        let base = match logical.dtype() {
            DType::F32 => {
                let mut data = reserved_vec::<f32>(storage_len)?;
                data.resize(storage_len, 0.);
                for (i, v) in layout.logical_offsets().zip(logical.to_vec_f32()?) {
                    if seen[i] && data[i].to_bits() != v.to_bits() {
                        return Err(Error::InvalidArgument(
                            "inconsistent repeated activation".into(),
                        ));
                    }
                    seen[i] = true;
                    data[i] = v;
                }
                Self::from_f32(data, &[storage_len])?
            }
            DType::F64 => {
                let mut data = reserved_vec::<f64>(storage_len)?;
                data.resize(storage_len, 0.);
                for (i, v) in layout.logical_offsets().zip(logical.to_vec_f64()?) {
                    if seen[i] && data[i].to_bits() != v.to_bits() {
                        return Err(Error::InvalidArgument(
                            "inconsistent repeated activation".into(),
                        ));
                    }
                    seen[i] = true;
                    data[i] = v;
                }
                Self::from_f64(data, &[storage_len])?
            }
        };
        Ok(base.with_layout(layout))
    }
}
