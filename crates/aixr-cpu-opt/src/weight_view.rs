//! Checked foreign byte views for retained GEMM activations. Signed strides
//! are in elements, offset in bytes. The backing slice provides provenance
//! and length. Negative/zero strides and unaligned byte offsets are read
//! through little-endian byte decoding; no typed pointer or unsafe aliasing.
use crate::{CpuError, Result, WeightTileEvidence};
use aixr_precision::FloatFormat;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewElement {
    F32,
    F64,
    Compact(FloatFormat),
}
impl ViewElement {
    pub fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
            Self::Compact(_) => 2,
        }
    }
}
#[derive(Debug, Clone, Copy)]
pub struct WeightByteView<'a> {
    data: &'a [u8],
    rows: usize,
    k: usize,
    element: ViewElement,
    offset: i128,
    row_stride: i128,
    col_stride: i128,
}
fn bad(s: &str) -> CpuError {
    CpuError::InvalidConfig(s.into())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(CpuError::Overflow)
}
impl<'a> WeightByteView<'a> {
    pub fn new(
        data: &'a [u8],
        shape: [usize; 2],
        element: ViewElement,
        offset_bytes: usize,
        row_stride_elements: i64,
        col_stride_elements: i64,
    ) -> Result<Self> {
        let [rows, k] = shape;
        let size = element.element_bytes() as i128;
        let offset = offset_bytes as i128;
        let rs = i128::from(row_stride_elements) * size;
        let cs = i128::from(col_stride_elements) * size;
        let count = mul(rows, k)?;
        if count == 0 {
            if offset_bytes > data.len() {
                return Err(bad("empty view byte offset outside backing"));
            }
        } else {
            let r = (rows - 1) as i128;
            let c = (k - 1) as i128;
            let dr = r.checked_mul(rs).ok_or(CpuError::Overflow)?;
            let dc = c.checked_mul(cs).ok_or(CpuError::Overflow)?;
            let lo = offset
                .checked_add(dr.min(0))
                .and_then(|x| x.checked_add(dc.min(0)))
                .ok_or(CpuError::Overflow)?;
            let hi = offset
                .checked_add(dr.max(0))
                .and_then(|x| x.checked_add(dc.max(0)))
                .and_then(|x| x.checked_add(size))
                .ok_or(CpuError::Overflow)?;
            if lo < 0 || hi > data.len() as i128 {
                return Err(bad("strided view span outside backing"));
            }
        }
        mul(count, element.element_bytes())?;
        Ok(Self {
            data,
            rows,
            k,
            element,
            offset,
            row_stride: rs,
            col_stride: cs,
        })
    }
    pub fn shape(self) -> [usize; 2] {
        [self.rows, self.k]
    }
    pub fn element(self) -> ViewElement {
        self.element
    }
    pub fn backing_bytes(self) -> usize {
        self.data.len()
    }
    pub fn logical_bytes(self) -> usize {
        self.rows * self.k * self.element.element_bytes()
    }
    pub fn is_contiguous(self) -> bool {
        self.col_stride == self.element.element_bytes() as i128
            && self.row_stride == (self.k as i128) * (self.element.element_bytes() as i128)
    }
    fn byte_index(self, index: usize) -> usize {
        debug_assert!(index < self.rows * self.k);
        // Constructor proves all four signed corner extrema fit backing.
        (self.offset
            + (index / self.k) as i128 * self.row_stride
            + (index % self.k) as i128 * self.col_stride) as usize
    }
    pub(crate) fn element_bytes(self, index: usize) -> &'a [u8] {
        let p = self.byte_index(index);
        &self.data[p..p + self.element.element_bytes()]
    }
    pub(crate) fn f32(self, index: usize) -> f32 {
        let b = self.element_bytes(index);
        match self.element {
            ViewElement::F32 => f32::from_le_bytes(b.try_into().expect("validated element")),
            ViewElement::Compact(f) => {
                f.decode_f32(u16::from_le_bytes(b.try_into().expect("validated element")))
            }
            ViewElement::F64 => unreachable!("validated F32 view admission"),
        }
    }
    pub(crate) fn f64(self, index: usize) -> f64 {
        match self.element {
            ViewElement::F64 => f64::from_le_bytes(
                self.element_bytes(index)
                    .try_into()
                    .expect("validated element"),
            ),
            _ => f64::from(self.f32(index)),
        }
    }
    /// Explicit caller-authorized materialization preserving exact bytes.
    pub fn materialize(self, cap: usize, mut cancel: impl FnMut() -> bool) -> Result<Vec<u8>> {
        let size = self.logical_bytes();
        if size > cap {
            return Err(bad("explicit view materialization cap"));
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(size)
            .map_err(|_| CpuError::Allocation { elements: size })?;
        if result.capacity() > cap {
            return Err(bad("actual view materialization capacity cap"));
        }
        if cancel() {
            return Err(CpuError::Cancelled);
        }
        for i in 0..self.rows * self.k {
            if i % 64 == 0 && cancel() {
                return Err(CpuError::Cancelled);
            }
            result.extend_from_slice(self.element_bytes(i));
        }
        if cancel() {
            return Err(CpuError::Cancelled);
        }
        Ok(result)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewRoute {
    Direct,
    Materialize { max_capacity_bytes: usize },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightViewEvidence {
    pub route: ViewRoute,
    pub source_backing_bytes: usize,
    pub logical_input_bytes: usize,
    pub source_contiguous: bool,
    pub materialized_capacity_bytes: usize,
    pub tile: WeightTileEvidence,
}
