//! Common immutable owned tensor backing and logical indexing across the
//! CPU and native Vulkan providers. Addresses are scalar elements until
//! checked conversion to bytes. A view never lends a mutable native handle.
use crate::{bad, ext, Result};
use aixr_typed_graph as tg;
use serde::{Deserialize, Serialize};
use std::{ops::Range, sync::Arc};

/// Physical scalar element widths. Eleven representations are supported by
/// both host storage and the corresponding strict Vulkan storage kernels.
/// The existing typed graph dialect has six arithmetic/storage dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scalar {
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Bool,
}
impl Scalar {
    pub const fn bytes(self) -> usize {
        match self {
            Self::Bool | Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }
    pub fn graph_dtype(self) -> Result<tg::DType> {
        Ok(match self {
            Self::F32 => tg::DType::F32,
            Self::F64 => tg::DType::F64,
            Self::I32 => tg::DType::I32,
            Self::I64 => tg::DType::I64,
            Self::U8 => tg::DType::U8,
            Self::Bool => tg::DType::Bool,
            _ => return Err(bad("storage dtype unsupported by typed graph dialect")),
        })
    }
}
impl From<tg::DType> for Scalar {
    fn from(value: tg::DType) -> Self {
        match value {
            tg::DType::F32 => Self::F32,
            tg::DType::F64 => Self::F64,
            tg::DType::I32 => Self::I32,
            tg::DType::I64 => Self::I64,
            tg::DType::U8 => Self::U8,
            tg::DType::Bool => Self::Bool,
        }
    }
}

/// Every logical dimension can be linear or blocked independently.
/// A coordinate c contributes c*stride, or
/// floor(c/block)*outer_stride + (c%block)*inner_stride.
/// Negative strides and overlapping layouts are read-only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Axis {
    Linear {
        stride: i64,
    },
    Blocked {
        block: usize,
        outer_stride: i64,
        inner_stride: i64,
    },
    /// Repeated same-axis mixed-radix blocks, least-significant first.
    /// Padded origin and extent are explicit; strides may be signed.
    Nested {
        blocks: Vec<usize>,
        inner_strides: Vec<i64>,
        outer_stride: i64,
        origin: usize,
        padded_extent: usize,
    },
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutSpec {
    pub shape: Vec<usize>,
    pub axes: Vec<Axis>,
    pub offset: usize,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutLimits {
    pub max_rank: usize,
    pub max_elements: usize,
    pub max_backing_bytes: usize,
    /// Maximum host-side metadata bytes for explicit GPU gather remap.
    pub max_index_bytes: usize,
}
impl Default for LayoutLimits {
    fn default() -> Self {
        Self {
            max_rank: 16,
            max_elements: 16_777_216,
            max_backing_bytes: 512 * 1024 * 1024,
            max_index_bytes: 128 * 1024 * 1024,
        }
    }
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| bad("owned layout size overflow"))
}
fn checked_rank_count(shape: &[usize], l: &LayoutLimits) -> Result<usize> {
    if shape.len() > l.max_rank.min(64) || shape.iter().any(|d| *d > l.max_elements) {
        return Err(bad("owned layout rank or dimension limit"));
    }
    if shape.contains(&0) {
        return Ok(0);
    }
    let n = shape.iter().try_fold(1usize, |a, b| mul(a, *b))?;
    if n > l.max_elements {
        return Err(bad("owned layout element limit"));
    }
    Ok(n)
}
impl LayoutSpec {
    pub fn contiguous(shape: &[usize], l: &LayoutLimits) -> Result<Self> {
        let count = checked_rank_count(shape, l)?;
        let mut axes = vec![Axis::Linear { stride: 0 }; shape.len()];
        let mut stride = 1usize;
        for i in (0..shape.len()).rev() {
            match i64::try_from(stride) {
                Ok(s) => axes[i] = Axis::Linear { stride: s },
                Err(_) if count == 0 => {
                    axes.fill(Axis::Linear { stride: 0 });
                    break;
                }
                Err(_) => return Err(bad("contiguous stride overflow")),
            }
            match stride.checked_mul(shape[i]) {
                Some(v) => stride = v,
                None if count == 0 => {
                    axes.fill(Axis::Linear { stride: 0 });
                    break;
                }
                None => return Err(bad("contiguous size overflow")),
            }
        }
        Ok(Self {
            shape: shape.to_vec(),
            axes,
            offset: 0,
        })
    }
    pub fn affine(shape: Vec<usize>, strides: Vec<i64>, offset: usize) -> Self {
        Self {
            shape,
            axes: strides
                .into_iter()
                .map(|stride| Axis::Linear { stride })
                .collect(),
            offset,
        }
    }
}
fn wide_add(a: i128, b: i128) -> Result<i128> {
    a.checked_add(b)
        .ok_or_else(|| bad("owned layout address overflow"))
}
fn wide_mul(count: usize, stride: i64) -> Result<i128> {
    (count as i128)
        .checked_mul(i128::from(stride))
        .ok_or_else(|| bad("owned layout stride overflow"))
}
// Exact range extrema for a mixed-radix digit interval. Peel the
// most significant digit. At most two partial boundaries recurse; full
// middle blocks use independent full digit bounds (no element enumeration).
fn nested_period(blocks: &[usize]) -> Result<usize> {
    if blocks.len() < 2 || blocks.len() > 8 || blocks.iter().any(|b| *b < 2) {
        return Err(bad("nested block factors"));
    }
    blocks.iter().try_fold(1usize, |p, b| mul(p, *b))
}
fn full_digits(blocks: &[usize], strides: &[i64]) -> Result<(i128, i128)> {
    blocks
        .iter()
        .zip(strides)
        .try_fold((0, 0), |(lo, hi), (&b, &s)| {
            let v = wide_mul(b - 1, s)?;
            Ok((wide_add(lo, v.min(0))?, wide_add(hi, v.max(0))?))
        })
}
fn digit_interval(
    blocks: &[usize],
    strides: &[i64],
    outer: i64,
    lo: usize,
    hi: usize,
) -> Result<(i128, i128)> {
    if blocks.is_empty() {
        let a = wide_mul(lo, outer)?;
        let b = wide_mul(hi, outer)?;
        return Ok((a.min(b), a.max(b)));
    }
    let period = blocks.iter().try_fold(1usize, |p, b| mul(p, *b))?;
    let first = lo / period;
    let last = hi / period;
    let inner_blocks = &blocks[..blocks.len() - 1];
    let inner_strides = &strides[..strides.len() - 1];
    let next_outer = strides[strides.len() - 1];
    let shifted = |q, a, b| -> Result<(i128, i128)> {
        let (l, h) = digit_interval(inner_blocks, inner_strides, next_outer, a, b)?;
        let v = wide_mul(q, outer)?;
        Ok((wide_add(v, l)?, wide_add(v, h)?))
    };
    if first == last {
        return shifted(first, lo % period, hi % period);
    }
    let (l1, h1) = shifted(first, lo % period, period - 1)?;
    let (l2, h2) = shifted(last, 0, hi % period)?;
    let mut low = l1.min(l2);
    let mut high = h1.max(h2);
    if last - first > 1 {
        let (l, h) = full_digits(blocks, strides)?;
        let a = wide_mul(first + 1, outer)?;
        let b = wide_mul(last - 1, outer)?;
        low = low.min(wide_add(l, a.min(b))?);
        high = high.max(wide_add(h, a.max(b))?);
    }
    Ok((low, high))
}
impl Axis {
    fn validate_extent(&self, n: usize) -> Result<()> {
        match self {
            Self::Blocked { block: 0, .. } => Err(bad("zero block")),
            Self::Nested {
                blocks,
                inner_strides,
                origin,
                padded_extent,
                ..
            } => {
                let p = nested_period(blocks)?;
                if blocks.len() != inner_strides.len()
                    || *padded_extent % p != 0
                    || origin.checked_add(n).is_none_or(|end| end > *padded_extent)
                {
                    return Err(bad("nested padded extent"));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
    fn coordinate(&self, c: usize) -> Result<i128> {
        match *self {
            Self::Linear { stride } => wide_mul(c, stride),
            Self::Blocked {
                block,
                outer_stride,
                inner_stride,
            } => {
                if block == 0 {
                    return Err(bad("zero block"));
                }
                wide_add(
                    wide_mul(c / block, outer_stride)?,
                    wide_mul(c % block, inner_stride)?,
                )
            }
            Self::Nested {
                ref blocks,
                ref inner_strides,
                outer_stride,
                origin,
                ..
            } => {
                let mut c = origin
                    .checked_add(c)
                    .ok_or_else(|| bad("nested coordinate overflow"))?;
                let mut offset = 0;
                for (&base, &stride) in blocks.iter().zip(inner_strides) {
                    offset = wide_add(offset, wide_mul(c % base, stride)?)?;
                    c /= base;
                }
                wide_add(offset, wide_mul(c, outer_stride)?)
            }
        }
    }
    // Exact min and max for an independent coordinate. A short last tile
    // must not hide a prior full tile's extremum. Within a full rectangle,
    // extrema are at the endpoints of the two separable affine ranges.
    fn extrema(&self, n: usize) -> Result<(i128, i128)> {
        debug_assert!(n > 0);
        match *self {
            Self::Linear { stride } => {
                let e = wide_mul(n - 1, stride)?;
                Ok((0.min(e), 0.max(e)))
            }
            Self::Blocked {
                block,
                outer_stride,
                inner_stride,
            } => {
                if block == 0 {
                    return Err(bad("zero block"));
                }
                let full = n / block;
                let tail = n % block;
                let mut lo = i128::MAX;
                let mut hi = i128::MIN;
                if full > 0 {
                    let outer = wide_mul(full - 1, outer_stride)?;
                    let inner = wide_mul(block - 1, inner_stride)?;
                    lo = wide_add(outer.min(0), inner.min(0))?;
                    hi = wide_add(outer.max(0), inner.max(0))?;
                }
                if tail > 0 {
                    let outer = wide_mul(full, outer_stride)?;
                    let inner = wide_mul(tail - 1, inner_stride)?;
                    lo = lo.min(wide_add(outer, inner.min(0))?);
                    hi = hi.max(wide_add(outer, inner.max(0))?);
                }
                Ok((lo, hi))
            }
            Self::Nested {
                ref blocks,
                ref inner_strides,
                outer_stride,
                origin,
                ..
            } => digit_interval(
                blocks,
                inner_strides,
                outer_stride,
                origin,
                origin
                    .checked_add(n - 1)
                    .ok_or_else(|| bad("nested extent overflow"))?,
            ),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedLayout {
    spec: LayoutSpec,
    dtype: Scalar,
    storage_elements: usize,
    elements: usize,
    byte_span: Range<usize>,
    dense: bool,
}
impl CheckedLayout {
    pub fn new(
        spec: LayoutSpec,
        dtype: Scalar,
        storage_elements: usize,
        limits: &LayoutLimits,
    ) -> Result<Self> {
        let n = checked_rank_count(&spec.shape, limits)?;
        if spec.axes.len() != spec.shape.len() {
            return Err(bad("owned layout axis rank or block mismatch"));
        }
        for (&n, a) in spec.shape.iter().zip(&spec.axes) {
            a.validate_extent(n)?;
        }
        if mul(storage_elements, dtype.bytes())? > limits.max_backing_bytes
            || mul(n, dtype.bytes())? > limits.max_backing_bytes
            || spec.offset > storage_elements
        {
            return Err(bad("owned layout backing or logical byte limit"));
        }
        let mut low = spec.offset as i128;
        let mut high = low;
        if n != 0 {
            for (&dim, a) in spec.shape.iter().zip(&spec.axes) {
                let (min, max) = a.extrema(dim)?;
                low = wide_add(low, min)?;
                high = wide_add(high, max)?;
            }
            if low < 0 || high >= storage_elements as i128 {
                return Err(bad("owned layout reachable span exceeds backing"));
            }
            high = wide_add(high, 1)?;
        }
        let start = mul(usize::try_from(low).map_err(ext)?, dtype.bytes())?;
        let end = mul(usize::try_from(high).map_err(ext)?, dtype.bytes())?;
        let dense = if n == 0 {
            spec.offset == 0 && storage_elements == 0
        } else {
            let expected = LayoutSpec::contiguous(&spec.shape, limits)?;
            spec.offset == 0
                && storage_elements == n
                && spec
                    .shape
                    .iter()
                    .zip(&spec.axes)
                    .zip(&expected.axes)
                    .all(|((&dim, a), b)| dim <= 1 || a == b)
        };
        Ok(Self {
            spec,
            dtype,
            storage_elements,
            elements: n,
            byte_span: start..end,
            dense,
        })
    }
    pub fn spec(&self) -> &LayoutSpec {
        &self.spec
    }
    pub fn dtype(&self) -> Scalar {
        self.dtype
    }
    pub fn count(&self) -> usize {
        self.elements
    }
    pub fn storage_elements(&self) -> usize {
        self.storage_elements
    }
    pub fn byte_span(&self) -> Range<usize> {
        self.byte_span.clone()
    }
    pub fn is_dense_backing(&self) -> bool {
        self.dense
    }
    pub fn logical_bytes(&self) -> usize {
        self.elements * self.dtype.bytes()
    }
    pub fn offset_of(&self, indices: &[usize]) -> Result<usize> {
        if indices.len() != self.spec.shape.len()
            || indices.iter().zip(&self.spec.shape).any(|(i, d)| i >= d)
        {
            return Err(bad("owned layout coordinate outside logical extent"));
        }
        let mut addr = self.spec.offset as i128;
        for (&i, axis) in indices.iter().zip(&self.spec.axes) {
            addr = wide_add(addr, axis.coordinate(i)?)?;
        }
        usize::try_from(addr).map_err(ext)
    }
    pub fn linear_offset(&self, mut logical: usize) -> Result<usize> {
        if logical >= self.elements {
            return Err(bad("owned layout flat index outside logical extent"));
        }
        if self.dense {
            return Ok(logical);
        }
        let mut addr = self.spec.offset as i128;
        for (&dim, axis) in self.spec.shape.iter().zip(&self.spec.axes).rev() {
            addr = wide_add(addr, axis.coordinate(logical % dim)?)?;
            logical /= dim;
        }
        usize::try_from(addr).map_err(ext)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "provider", rename_all = "snake_case")]
pub enum DeviceIdentity {
    Cpu,
    Vulkan {
        uuid: [u8; 16],
        session: u64,
        driver: u32,
        adapter_kind: String,
    },
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Descriptor {
    pub dtype: Scalar,
    pub device: DeviceIdentity,
    pub layout: LayoutSpec,
    pub logical_bytes: usize,
    pub storage_elements: usize,
    pub byte_span: Range<usize>,
    pub resident_bytes: u64,
    /// Actual allocation/range bytes, not total allocator pool residency.
    pub allocation_bytes: u64,
}
#[derive(Clone, Debug)]
enum Backing {
    Cpu(Arc<[u8]>),
    #[cfg(feature = "vulkan")]
    Vulkan(aixr_vulkan::GpuTypedTensor),
}
#[derive(Clone, Debug)]
pub struct OwnedTensor {
    backing: Backing,
    layout: CheckedLayout,
    descriptor: Descriptor,
}
fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = vec![];
    v.try_reserve_exact(n).map_err(ext)?;
    Ok(v)
}
impl OwnedTensor {
    fn from_parts(
        backing: Backing,
        layout: CheckedLayout,
        device: DeviceIdentity,
        resident_bytes: u64,
        allocation_bytes: u64,
    ) -> Self {
        let descriptor = Descriptor {
            dtype: layout.dtype,
            device,
            layout: layout.spec.clone(),
            logical_bytes: layout.logical_bytes(),
            storage_elements: layout.storage_elements,
            byte_span: layout.byte_span(),
            resident_bytes,
            allocation_bytes,
        };
        Self {
            backing,
            layout,
            descriptor,
        }
    }
    /// Own the entire explicit canonical little-endian host storage.
    pub fn host(
        bytes: Vec<u8>,
        dtype: Scalar,
        spec: LayoutSpec,
        limits: &LayoutLimits,
    ) -> Result<Self> {
        if !bytes.len().is_multiple_of(dtype.bytes())
            || (dtype == Scalar::Bool && bytes.iter().any(|x| *x > 1))
        {
            return Err(bad("owned host scalar width or BOOL payload invalid"));
        }
        let layout = CheckedLayout::new(spec, dtype, bytes.len() / dtype.bytes(), limits)?;
        let size = u64::try_from(bytes.len()).map_err(ext)?;
        Ok(Self::from_parts(
            Backing::Cpu(bytes.into()),
            layout,
            DeviceIdentity::Cpu,
            size,
            size,
        ))
    }
    pub fn host_binary(value: tg::BinaryLiteral, limits: &LayoutLimits) -> Result<Self> {
        let spec = LayoutSpec::contiguous(&value.shape, limits)?;
        let tensor = Self::host(value.bytes, value.dtype.into(), spec, limits)?;
        if !tensor.layout.is_dense_backing() {
            return Err(bad(
                "binary value must have exactly its logical scalar count",
            ));
        }
        Ok(tensor)
    }
    pub fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }
    pub fn checked_layout(&self) -> &CheckedLayout {
        &self.layout
    }
    pub fn view(&self, spec: LayoutSpec, limits: &LayoutLimits) -> Result<Self> {
        let layout = CheckedLayout::new(
            spec,
            self.layout.dtype,
            self.layout.storage_elements,
            limits,
        )?;
        Ok(Self::from_parts(
            self.backing.clone(),
            layout,
            self.descriptor.device.clone(),
            self.descriptor.resident_bytes,
            self.descriptor.allocation_bytes,
        ))
    }
    pub fn shares_storage(&self, other: &Self) -> bool {
        match (&self.backing, &other.backing) {
            (Backing::Cpu(a), Backing::Cpu(b)) => Arc::ptr_eq(a, b),
            #[cfg(feature = "vulkan")]
            (Backing::Vulkan(a), Backing::Vulkan(b)) => a.shares_storage(b),
            #[cfg(feature = "vulkan")]
            _ => false,
        }
    }
    pub fn host_bytes(&self) -> Result<&[u8]> {
        match &self.backing {
            Backing::Cpu(bytes) if self.layout.is_dense_backing() => Ok(bytes),
            Backing::Cpu(_) => Err(bad("host layout must be explicitly materialized")),
            #[cfg(feature = "vulkan")]
            Backing::Vulkan(_) => Err(bad("Vulkan storage must be explicitly downloaded")),
        }
    }
    /// Explicit host copy for noncontiguous data; true dense handles alias.
    pub fn materialize_host(&self, limits: &LayoutLimits) -> Result<Self> {
        #[cfg(not(feature = "vulkan"))]
        let Backing::Cpu(storage) = &self.backing;
        #[cfg(feature = "vulkan")]
        let storage = match &self.backing {
            Backing::Cpu(storage) => storage,
            #[cfg(feature = "vulkan")]
            Backing::Vulkan(_) => {
                return Err(bad(
                    "materialize_host cannot implicitly download native storage",
                ))
            }
        };
        let layout = CheckedLayout::new(
            self.layout.spec.clone(),
            self.layout.dtype,
            self.layout.storage_elements,
            limits,
        )?;
        if layout.is_dense_backing() {
            return Ok(self.clone());
        }
        let mut bytes = reserve(layout.logical_bytes())?;
        let width = layout.dtype.bytes();
        for index in 0..layout.elements {
            let p = layout.linear_offset(index)? * width;
            bytes.extend_from_slice(&storage[p..p + width]);
        }
        Self::host(
            bytes,
            layout.dtype,
            LayoutSpec::contiguous(&layout.spec.shape, limits)?,
            limits,
        )
    }
    pub fn host_literal(&self, limits: &LayoutLimits) -> Result<tg::BinaryLiteral> {
        let dense = self.materialize_host(limits)?;
        let raw = dense.host_bytes()?;
        let mut bytes = reserve(raw.len())?;
        bytes.extend_from_slice(raw);
        Ok(tg::BinaryLiteral {
            shape: dense.layout.spec.shape.clone(),
            dtype: dense.layout.dtype.graph_dtype()?,
            bytes,
        })
    }
}

#[cfg(feature = "vulkan")]
mod device {
    use super::*;
    use aixr_vulkan::{
        GpuTypedTensor, TypedDType, TypedHostData, TypedLayout, TypedReductionLimits, TypedValues,
        VulkanBackend,
    };
    impl Scalar {
        pub fn vk(self) -> TypedDType {
            match self {
                Self::F32 => TypedDType::F32,
                Self::F64 => TypedDType::F64,
                Self::I8 => TypedDType::I8,
                Self::I16 => TypedDType::I16,
                Self::I32 => TypedDType::I32,
                Self::I64 => TypedDType::I64,
                Self::U8 => TypedDType::U8,
                Self::U16 => TypedDType::U16,
                Self::U32 => TypedDType::U32,
                Self::U64 => TypedDType::U64,
                Self::Bool => TypedDType::Bool,
            }
        }
    }
    impl From<TypedDType> for Scalar {
        fn from(d: TypedDType) -> Self {
            match d {
                TypedDType::F32 => Self::F32,
                TypedDType::F64 => Self::F64,
                TypedDType::I8 => Self::I8,
                TypedDType::I16 => Self::I16,
                TypedDType::I32 => Self::I32,
                TypedDType::I64 => Self::I64,
                TypedDType::U8 => Self::U8,
                TypedDType::U16 => Self::U16,
                TypedDType::U32 => Self::U32,
                TypedDType::U64 => Self::U64,
                TypedDType::Bool => Self::Bool,
            }
        }
    }
    impl DeviceIdentity {
        pub fn vulkan(gpu: &VulkanBackend) -> Self {
            Self::Vulkan {
                uuid: gpu.info().uuid,
                session: gpu.session_id(),
                driver: gpu.info().driver_version,
                adapter_kind: format!("{:?}", gpu.info().kind),
            }
        }
    }
    fn upload(
        gpu: &VulkanBackend,
        bytes: &[u8],
        dtype: Scalar,
        shape: &[usize],
    ) -> Result<GpuTypedTensor> {
        macro_rules! ints {
            ($n:literal, $ty:ty, $variant:ident) => {{
                let mut data = reserve(bytes.len() / $n)?;
                data.extend(
                    bytes
                        .as_chunks::<$n>()
                        .0
                        .iter()
                        .map(|x| <$ty>::from_le_bytes(*x)),
                );
                gpu.upload_typed(TypedHostData::$variant(&data), shape)
                    .map_err(ext)
            }};
        }
        match dtype {
            Scalar::I16 => ints!(2, i16, I16),
            Scalar::I32 => ints!(4, i32, I32),
            Scalar::I64 => ints!(8, i64, I64),
            Scalar::U16 => ints!(2, u16, U16),
            Scalar::U32 => ints!(4, u32, U32),
            Scalar::U64 => ints!(8, u64, U64),
            Scalar::F32 => ints!(4, u32, F32Bits),
            Scalar::F64 => ints!(8, u64, F64Bits),
            Scalar::U8 => gpu
                .upload_typed(TypedHostData::U8(bytes), shape)
                .map_err(ext),
            Scalar::I8 => {
                let mut data = reserve(bytes.len())?;
                data.extend(bytes.iter().map(|b| *b as i8));
                gpu.upload_typed(TypedHostData::I8(&data), shape)
                    .map_err(ext)
            }
            Scalar::Bool => {
                let mut data = reserve(bytes.len())?;
                data.extend(bytes.iter().map(|b| *b != 0));
                gpu.upload_typed(TypedHostData::Bool(&data), shape)
                    .map_err(ext)
            }
        }
    }
    fn to_bytes(v: TypedValues, count: usize) -> Result<Vec<u8>> {
        let dtype: Scalar = v.dtype().into();
        if v.len() != count {
            return Err(bad("Vulkan readback scalar count mismatch"));
        }
        let mut bytes = reserve(mul(count, dtype.bytes())?)?;
        macro_rules! put {
            ($v:ident) => {
                for n in $v {
                    bytes.extend_from_slice(&n.to_le_bytes());
                }
            };
        }
        match v {
            TypedValues::I16(v) => put!(v),
            TypedValues::I32(v) => put!(v),
            TypedValues::I64(v) => put!(v),
            TypedValues::U16(v) => put!(v),
            TypedValues::U32(v) | TypedValues::F32Bits(v) => put!(v),
            TypedValues::U64(v) | TypedValues::F64Bits(v) => put!(v),
            TypedValues::U8(v) => bytes.extend(v),
            TypedValues::I8(v) => bytes.extend(v.into_iter().map(|n| n as u8)),
            TypedValues::Bool(v) => bytes.extend(v.into_iter().map(u8::from)),
        }
        Ok(bytes)
    }
    fn direct(spec: &LayoutSpec) -> Option<TypedLayout> {
        let mut strides = vec![];
        let mut blk = None;
        for (i, axis) in spec.axes.iter().enumerate() {
            if matches!(axis, Axis::Nested { .. }) {
                return None;
            }
            // Unused strides carry no address contribution. Normalize them
            // before admitting shader uint metadata.
            if spec.shape.contains(&0) || spec.shape[i] <= 1 {
                strides.push(0);
                continue;
            }
            match *axis {
                Axis::Linear { stride } => strides.push(u32::try_from(stride).ok()? as usize),
                Axis::Blocked {
                    block,
                    outer_stride,
                    inner_stride,
                } if blk.is_none() => {
                    strides.push(u32::try_from(outer_stride).ok()? as usize);
                    blk = Some((
                        i,
                        u32::try_from(block).ok()? as usize,
                        u32::try_from(inner_stride).ok()? as usize,
                    ));
                }
                Axis::Blocked { .. } | Axis::Nested { .. } => return None,
            }
        }
        Some(match blk {
            None => TypedLayout::Affine {
                shape: spec.shape.clone(),
                strides,
                offset: spec.offset,
            },
            Some((axis, block, inner_stride)) => TypedLayout::Blocked {
                shape: spec.shape.clone(),
                outer_strides: strides,
                offset: spec.offset,
                block_axis: axis,
                block,
                inner_stride,
            },
        })
    }
    impl OwnedTensor {
        /// Validate the exact registered native context with a metadata-only reshape;
        /// no raw imported handle or arbitrary pointer is accepted.
        pub fn from_vulkan(
            gpu: &VulkanBackend,
            tensor: GpuTypedTensor,
            spec: LayoutSpec,
            limits: &LayoutLimits,
        ) -> Result<Self> {
            let dtype = tensor.dtype().into();
            let layout = CheckedLayout::new(spec, dtype, tensor.len(), limits)?;
            let checked = gpu.typed_reshape(&tensor, tensor.shape()).map_err(ext)?;
            let resident = checked.resident_bytes();
            let allocation = checked.allocation_bytes();
            Ok(Self::from_parts(
                Backing::Vulkan(checked),
                layout,
                DeviceIdentity::vulkan(gpu),
                resident,
                allocation,
            ))
        }
        pub fn dense_vulkan(
            gpu: &VulkanBackend,
            tensor: GpuTypedTensor,
            limits: &LayoutLimits,
        ) -> Result<Self> {
            let spec = LayoutSpec::contiguous(tensor.shape(), limits)?;
            Self::from_vulkan(gpu, tensor, spec, limits)
        }
        /// Preserve padding and alias mapping by transferring the complete
        /// explicit host backing. Materialize before upload to avoid padding traffic.
        pub fn upload_backing(&self, gpu: &VulkanBackend, limits: &LayoutLimits) -> Result<Self> {
            let checked = CheckedLayout::new(
                self.layout.spec.clone(),
                self.layout.dtype,
                self.layout.storage_elements,
                limits,
            )?;
            let Backing::Cpu(raw) = &self.backing else {
                return Err(bad("upload requires host backing; explicit download first"));
            };
            let v = upload(gpu, raw, checked.dtype, &[checked.storage_elements])?;
            Self::from_vulkan(gpu, v, checked.spec, limits)
        }
        fn checked_device(&self, gpu: &VulkanBackend) -> Result<&GpuTypedTensor> {
            if self.descriptor.device != DeviceIdentity::vulkan(gpu) {
                return Err(bad("owned storage belongs to a different device context"));
            }
            match &self.backing {
                Backing::Vulkan(v) => Ok(v),
                _ => Err(bad("Vulkan storage required")),
            }
        }
        /// Native dense alias, native affine/one-axis blocked remap, or native
        /// gather using checked host-generated address metadata. Actual tensor
        /// values never transit CPU for same-context materialization.
        pub fn materialize_vulkan(
            &self,
            gpu: &VulkanBackend,
            limits: &LayoutLimits,
        ) -> Result<Self> {
            let native = self.checked_device(gpu)?;
            let checked = CheckedLayout::new(
                self.layout.spec.clone(),
                self.layout.dtype,
                self.layout.storage_elements,
                limits,
            )?;
            let result = if checked.dense {
                gpu.typed_reshape(native, &checked.spec.shape)
                    .map_err(ext)?
            } else if let Some(layout) = direct(&checked.spec) {
                let view = gpu.typed_view(native, layout).map_err(ext)?;
                gpu.materialize_typed_view(&view).map_err(ext)?
            } else {
                if mul(checked.elements, 8)? > limits.max_index_bytes {
                    return Err(bad("signed/multi-block native gather index budget"));
                }
                let flat = gpu
                    .typed_reshape(native, &[checked.storage_elements])
                    .map_err(ext)?;
                gpu.validate_typed_gather_axis(
                    flat.shape(),
                    &checked.spec.shape,
                    0,
                    checked.dtype.vk(),
                    TypedReductionLimits::default(),
                )
                .map_err(ext)?;
                gpu.validate_typed_shape_dtype(&checked.spec.shape, TypedDType::I64)
                    .map_err(ext)?;
                let mut ids = reserve(checked.elements)?;
                for index in 0..checked.elements {
                    ids.push(i64::try_from(checked.linear_offset(index)?).map_err(ext)?);
                }
                let indices = gpu
                    .upload_typed(TypedHostData::I64(&ids), &checked.spec.shape)
                    .map_err(ext)?;
                gpu.typed_gather_axis(&flat, &indices, 0, TypedReductionLimits::default())
                    .map_err(ext)?
            };
            Self::dense_vulkan(gpu, result, limits)
        }
        pub fn native_dense(&self, gpu: &VulkanBackend) -> Result<&GpuTypedTensor> {
            let v = self.checked_device(gpu)?;
            if !self.layout.dense || v.shape() != self.layout.spec.shape {
                return Err(bad("native value requires explicit dense materialization"));
            }
            Ok(v)
        }
        /// Explicitly materialize native layout then read back its logical payload.
        pub fn download(&self, gpu: &VulkanBackend, limits: &LayoutLimits) -> Result<Self> {
            let dense = self.materialize_vulkan(gpu, limits)?;
            let v = dense.checked_device(gpu)?;
            let raw = to_bytes(gpu.download_typed(v).map_err(ext)?, dense.layout.elements)?;
            Self::host(raw, dense.layout.dtype, dense.layout.spec.clone(), limits)
        }
    }
}
