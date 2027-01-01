//! Checked DLPack signed-stride view planning; independent of physical pointer reads.
use crate::{
    abi::*,
    error::{err, ErrorKind as K, Result},
    pointers,
};
use aixr_core::{DType, Layout, MAX_RANK};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportLimits {
    pub max_rank: usize,
    pub max_elements: usize,
    pub max_logical_bytes: usize,
    pub max_touched_span_bytes: usize,
}
impl Default for ImportLimits {
    fn default() -> Self {
        Self {
            max_rank: MAX_RANK,
            max_elements: 16_777_216,
            max_logical_bytes: 128 * 1024 * 1024,
            max_touched_span_bytes: 1024 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrideConvention {
    /// Legacy DLPack or versioned 1.0/1.1: NULL strides denote compact row-major.
    AllowNullCompact,
    /// Versioned >=1.2: explicit strides required when rank nonzero.
    Explicit,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewPlan<D = DType> {
    pub shape: Vec<usize>,
    pub strides: Vec<i64>,
    pub dtype: D,
    pub elements: usize,
    pub logical_bytes: usize,
    pub byte_offset: usize,
    /// Inclusive first and exclusive last byte of all addressed elements.
    /// Empty shapes have an empty addressed range.
    pub min_byte: usize,
    pub max_end: usize,
}
fn add(a: i128, b: i128) -> Result<i128> {
    a.checked_add(b)
        .ok_or_else(|| err(K::Overflow, "signed stride arithmetic overflow"))
}
fn mul(a: i128, b: i128) -> Result<i128> {
    a.checked_mul(b)
        .ok_or_else(|| err(K::Overflow, "signed stride arithmetic overflow"))
}
/// The supported scalar DLPack CPU dtypes; no packed/subbyte or vector lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DLPackDType {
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
    F16,
    BF16,
    Complex32,
    BComplex32,
    Complex64,
    Complex128,
    Bool,
}
impl DLPackDType {
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 | Self::Complex32 | Self::BComplex32 => 4,
            Self::F64 | Self::I64 | Self::U64 | Self::Complex64 => 8,
            Self::Complex128 => 16,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }
    pub const fn abi(self) -> DLDataType {
        DLDataType {
            code: match self {
                Self::F16 | Self::F32 | Self::F64 => K_DL_FLOAT,
                Self::I8 | Self::I16 | Self::I32 | Self::I64 => K_DL_INT,
                Self::U8 | Self::U16 | Self::U32 | Self::U64 => K_DL_UINT,
                Self::BF16 => K_DL_BFLOAT,
                Self::Complex32 | Self::Complex64 | Self::Complex128 => K_DL_COMPLEX,
                Self::BComplex32 => K_DL_BCOMPLEX,
                Self::Bool => K_DL_BOOL,
            },
            bits: (self.size_bytes() * 8) as u8,
            lanes: 1,
        }
    }
    pub fn from_abi(d: DLDataType) -> Result<Self> {
        if d.lanes != 1 {
            return Err(err(K::UnsupportedDType, "DLPack requires one scalar lane"));
        }
        Ok(match (d.code, d.bits) {
            (K_DL_FLOAT, 16) => Self::F16,
            (K_DL_BFLOAT, 16) => Self::BF16,
            (K_DL_COMPLEX, 32) => Self::Complex32,
            (K_DL_BCOMPLEX, 32) => Self::BComplex32,
            (K_DL_COMPLEX, 64) => Self::Complex64,
            (K_DL_COMPLEX, 128) => Self::Complex128,
            (K_DL_INT, 8) => Self::I8,
            (K_DL_INT, 16) => Self::I16,
            (K_DL_UINT, 16) => Self::U16,
            (K_DL_UINT, 32) => Self::U32,
            (K_DL_UINT, 64) => Self::U64,
            (K_DL_FLOAT, 32) => Self::F32,
            (K_DL_FLOAT, 64) => Self::F64,
            (K_DL_INT, 32) => Self::I32,
            (K_DL_INT, 64) => Self::I64,
            (K_DL_UINT, 8) => Self::U8,
            (K_DL_BOOL, 8) => Self::Bool,
            _ => return Err(err(K::UnsupportedDType, "unsupported scalar DLPack dtype")),
        })
    }
    pub(crate) fn float(self) -> Result<DType> {
        match self {
            Self::F32 => Ok(DType::F32),
            Self::F64 => Ok(DType::F64),
            _ => Err(err(
                K::UnsupportedDType,
                "float-only Rust API; use typed copy",
            )),
        }
    }
}
impl From<DType> for DLPackDType {
    fn from(value: DType) -> Self {
        match value {
            DType::F32 => Self::F32,
            DType::F64 => Self::F64,
        }
    }
}
pub type TypedViewPlan = ViewPlan<DLPackDType>;

pub(crate) fn compact_strides(shape: &[usize]) -> Result<Vec<i64>> {
    if shape.contains(&0) {
        // Empty tensors have no reachable elements. Canonical zero strides
        // avoid overflow for otherwise unused enormous suffix products.
        return Ok(vec![0; shape.len()]);
    }
    let mut out = vec![0; shape.len()];
    let mut stride = 1i64;
    for i in (0..shape.len()).rev() {
        out[i] = stride;
        if i != 0 {
            stride = stride
                .checked_mul(
                    i64::try_from(shape[i])
                        .map_err(|_| err(K::Overflow, "compact stride overflow"))?,
                )
                .ok_or_else(|| err(K::Overflow, "compact stride overflow"))?;
        }
    }
    Ok(out)
}
impl<D: Copy + Into<DLPackDType>> ViewPlan<D> {
    /// Pure shape/offset/stride validation, independent of foreign pointers.
    pub fn new(
        shape: Vec<usize>,
        strides: Vec<i64>,
        dtype: D,
        byte_offset: u64,
        backing_bytes: usize,
        limits: ImportLimits,
    ) -> Result<Self> {
        if shape.len() > limits.max_rank || shape.len() > MAX_RANK {
            return Err(err(K::InvalidRank, "rank exceeds import limit"));
        }
        if shape
            .iter()
            .any(|&d| u64::try_from(d).is_err() || d as u128 > i64::MAX as u128)
        {
            return Err(err(K::InvalidShape, "dimension cannot fit DLPack i64"));
        }
        if shape.len() != strides.len() {
            return Err(err(K::InvalidStride, "stride count differs from rank"));
        }
        let elements = Layout::checked_numel(&shape)?;
        if elements > limits.max_elements {
            return Err(err(K::Limit, "logical element limit exceeded"));
        }
        let size = dtype.into().size_bytes();
        let logical_bytes = elements
            .checked_mul(size)
            .ok_or_else(|| err(K::Overflow, "logical byte count overflow"))?;
        if logical_bytes > limits.max_logical_bytes {
            return Err(err(K::Limit, "logical byte limit exceeded"));
        }
        let byte_offset = usize::try_from(byte_offset)
            .map_err(|_| err(K::Overflow, "byte_offset exceeds host size_t"))?;
        if byte_offset > backing_bytes {
            return Err(err(K::Bounds, "byte_offset exceeds backing allocation"));
        }
        if elements == 0 {
            return Ok(Self {
                shape,
                strides,
                dtype,
                elements,
                logical_bytes,
                byte_offset,
                min_byte: byte_offset,
                max_end: byte_offset,
            });
        }
        let mut min = 0i128;
        let mut max = 0i128;
        for (&dim, &stride) in shape.iter().zip(&strides) {
            let delta = mul(
                i128::try_from(dim - 1)
                    .map_err(|_| err(K::Overflow, "dimension stride overflow"))?,
                i128::from(stride),
            )?;
            if delta < 0 {
                min = add(min, delta)?;
            } else {
                max = add(max, delta)?;
            }
        }
        let start =
            i128::try_from(byte_offset).map_err(|_| err(K::Overflow, "byte_offset overflow"))?;
        let element_size =
            i128::try_from(size).map_err(|_| err(K::Overflow, "element size overflow"))?;
        let min = add(start, mul(min, element_size)?)?;
        let end = add(add(start, mul(max, element_size)?)?, element_size)?;
        if min < 0 {
            return Err(err(
                K::Bounds,
                "negative stride touches before backing base",
            ));
        }
        let min_byte = usize::try_from(min)
            .map_err(|_| err(K::Overflow, "minimum addressed byte overflow"))?;
        let max_end = usize::try_from(end)
            .map_err(|_| err(K::Overflow, "maximum addressed byte overflow"))?;
        if max_end > backing_bytes {
            return Err(err(K::Bounds, "strided view exceeds backing allocation"));
        }
        if max_end > isize::MAX as usize {
            return Err(err(
                K::Overflow,
                "addressed span exceeds pointer arithmetic range",
            ));
        }
        if max_end - min_byte > limits.max_touched_span_bytes {
            return Err(err(K::Limit, "strided touched byte span exceeds limit"));
        }
        Ok(Self {
            shape,
            strides,
            dtype,
            elements,
            logical_bytes,
            byte_offset,
            min_byte,
            max_end,
        })
    }
    /// Checked logical row-major index to absolute offset within the supplied backing.
    pub fn offset_of(&self, mut flat: usize) -> Result<usize> {
        if self.shape.len() != self.strides.len() || self.shape.contains(&0) {
            return Err(err(K::InvalidShape, "empty or inconsistent view index"));
        }
        if flat >= self.elements {
            return Err(err(K::Bounds, "logical index out of bounds"));
        }
        let mut delta = 0i128;
        for (&dim, &stride) in self.shape.iter().zip(&self.strides).rev() {
            let coord = flat % dim;
            flat /= dim;
            delta = add(
                delta,
                mul(
                    i128::try_from(coord).map_err(|_| err(K::Overflow, "index overflow"))?,
                    i128::from(stride),
                )?,
            )?;
        }
        let byte = add(
            i128::try_from(self.byte_offset).map_err(|_| err(K::Overflow, "offset overflow"))?,
            mul(delta, self.dtype.into().size_bytes() as i128)?,
        )?;
        let byte = usize::try_from(byte).map_err(|_| err(K::Bounds, "negative byte address"))?;
        if byte < self.min_byte
            || byte
                .checked_add(self.dtype.into().size_bytes())
                .is_none_or(|n| n > self.max_end)
        {
            return Err(err(K::Bounds, "computed offset outside validated span"));
        }
        Ok(byte)
    }
}
/// Read only the metadata arrays, validating rank/device/dtype before accessing them.
///
/// # Safety
/// DLTensor shape and stride arrays are valid initialized readable storage for
/// ndim elements. Caller supplies the true known extent of the data allocation.
pub unsafe fn plan_descriptor(
    desc: &DLTensor,
    backing_bytes: usize,
    convention: StrideConvention,
    limits: ImportLimits,
) -> Result<ViewPlan> {
    unsafe {
        plan_descriptor_impl(desc, backing_bytes, convention, limits, |d| {
            DLPackDType::from_abi(d)?.float()
        })
    }
}
/// Checked native scalar descriptor planning, including signed strides.
/// # Safety
/// Same obligations as plan_descriptor.
pub unsafe fn plan_typed_descriptor(
    desc: &DLTensor,
    backing_bytes: usize,
    convention: StrideConvention,
    limits: ImportLimits,
) -> Result<TypedViewPlan> {
    unsafe {
        plan_descriptor_impl(
            desc,
            backing_bytes,
            convention,
            limits,
            DLPackDType::from_abi,
        )
    }
}
unsafe fn plan_descriptor_impl<D: Copy + Into<DLPackDType>>(
    desc: &DLTensor,
    backing_bytes: usize,
    convention: StrideConvention,
    limits: ImportLimits,
    dtype_fn: impl FnOnce(DLDataType) -> Result<D>,
) -> Result<ViewPlan<D>> {
    if desc.device.device_type != K_DL_CPU || desc.device.device_id != 0 {
        return Err(err(K::UnsupportedDevice, "only CPU device 0 supported"));
    }
    let dtype = dtype_fn(desc.dtype)?;
    let rank = usize::try_from(desc.ndim).map_err(|_| err(K::InvalidRank, "negative ndim"))?;
    if rank > MAX_RANK || rank > limits.max_rank {
        return Err(err(K::InvalidRank, "ndim exceeds limit"));
    }
    let raw = unsafe { pointers::copy(desc.shape.cast_const(), rank) }?;
    let shape = raw
        .into_iter()
        .map(|d| {
            usize::try_from(d)
                .map_err(|_| err(K::InvalidShape, "negative or unrepresentable dimension"))
        })
        .collect::<Result<Vec<_>>>()?;
    let strides = if desc.strides.is_null() {
        if rank != 0 && convention == StrideConvention::Explicit {
            return Err(err(
                K::InvalidStride,
                "DLPack >=1.2 requires explicit strides",
            ));
        }
        compact_strides(&shape)?
    } else {
        unsafe { pointers::copy(desc.strides.cast_const(), rank) }?
    };
    let plan = ViewPlan::new(
        shape,
        strides,
        dtype,
        desc.byte_offset,
        backing_bytes,
        limits,
    )?;
    if plan.elements != 0 {
        if desc.data.is_null() {
            return Err(err(K::Null, "null nonempty CPU data"));
        }
        if (desc.data as usize).checked_add(plan.max_end).is_none() {
            return Err(err(K::Overflow, "data address range overflow"));
        }
    } else if desc.data.is_null() && plan.byte_offset != 0 {
        return Err(err(K::Bounds, "null empty tensor has nonzero byte_offset"));
    }
    Ok(plan)
}
