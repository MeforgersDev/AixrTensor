use crate::{
    error::{mul, reserve},
    FloatClass, FloatFormat, PrecisionError, Result,
};
use aixr_core::{DType, Layout, Tensor};
use serde::Serialize;

/// Exact logical compact payload accounting; metadata bytes are the shape
/// entries' payload only, not full object/allocator overhead.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CompactStorage {
    pub elements: usize,
    pub payload_bytes: usize,
    pub shape_entries_payload_bytes: usize,
}

/// Immutable row-major compact floating-point storage.
///
/// Raw bits are retained (including signaling NaNs and NaN payloads);
/// numeric conversion applies FloatFormat's documented NaN policy.
#[derive(Debug, Clone)]
pub struct CompactTensor {
    format: FloatFormat,
    shape: Vec<usize>,
    bits: Box<[u16]>,
}

impl CompactTensor {
    fn element_count(shape: &[usize]) -> Result<usize> {
        let n = Layout::checked_numel(shape)?;
        mul(n, 2, "compact tensor bytes")?;
        Ok(n)
    }

    pub fn from_bits(format: FloatFormat, shape: &[usize], bits: Vec<u16>) -> Result<Self> {
        let expected = Self::element_count(shape)?;
        if expected != bits.len() {
            return Err(PrecisionError::Shape(format!(
                "shape {shape:?} requires {expected} compact values, got {}",
                bits.len()
            )));
        }
        Ok(Self {
            format,
            shape: shape.to_vec(),
            bits: bits.into_boxed_slice(),
        })
    }

    pub fn from_f32(format: FloatFormat, shape: &[usize], values: &[f32]) -> Result<Self> {
        let n = Self::element_count(shape)?;
        if n != values.len() {
            return Err(PrecisionError::Shape(format!(
                "expected {n} f32 values, got {}",
                values.len()
            )));
        }
        let mut bits = reserve(n)?;
        bits.extend(values.iter().map(|&value| format.encode_f32(value)));
        Self::from_bits(format, shape, bits)
    }

    /// Convert binary64 directly; no f32 intermediate rounding.
    pub fn from_f64(format: FloatFormat, shape: &[usize], values: &[f64]) -> Result<Self> {
        let n = Self::element_count(shape)?;
        if n != values.len() {
            return Err(PrecisionError::Shape(format!(
                "expected {n} f64 values, got {}",
                values.len()
            )));
        }
        let mut bits = reserve(n)?;
        bits.extend(values.iter().map(|&value| format.encode_f64(value)));
        Self::from_bits(format, shape, bits)
    }

    /// Pack logical core values in row-major order, including strided views.
    /// The compact buffer is allocated directly; no full dense intermediate
    /// conversion is required. Existing F64 values are rounded directly.
    pub fn from_tensor(format: FloatFormat, tensor: &Tensor) -> Result<Self> {
        let n = Self::element_count(tensor.shape())?;
        let mut bits = reserve(n)?;
        match tensor.dtype() {
            DType::F32 => {
                if let Some(slice) = tensor.as_f32_slice()? {
                    bits.extend(slice.iter().map(|&value| format.encode_f32(value)));
                } else {
                    for flat in 0..n {
                        bits.push(format.encode_f32(tensor.get_linear_f64(flat)? as f32));
                    }
                }
            }
            DType::F64 => {
                if let Some(slice) = tensor.as_f64_slice()? {
                    bits.extend(slice.iter().map(|&value| format.encode_f64(value)));
                } else {
                    for flat in 0..n {
                        bits.push(format.encode_f64(tensor.get_linear_f64(flat)?));
                    }
                }
            }
        }
        Self::from_bits(format, tensor.shape(), bits)
    }

    /// Read packed little-endian words; trailing or missing bytes are errors.
    pub fn from_le_bytes(format: FloatFormat, shape: &[usize], bytes: &[u8]) -> Result<Self> {
        let n = Self::element_count(shape)?;
        let size = mul(n, 2, "compact byte input")?;
        if bytes.len() != size {
            return Err(PrecisionError::Shape(format!(
                "expected {size} packed bytes, got {}",
                bytes.len()
            )));
        }
        let mut bits = reserve(n)?;
        let (words, remainder) = bytes.as_chunks::<2>();
        debug_assert!(remainder.is_empty());
        bits.extend(words.iter().copied().map(u16::from_le_bytes));
        Self::from_bits(format, shape, bits)
    }

    pub fn to_le_bytes(&self) -> Result<Vec<u8>> {
        let mut bytes = reserve(self.payload_bytes())?;
        for &word in self.bits.iter() {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        Ok(bytes)
    }

    pub const fn format(&self) -> FloatFormat {
        self.format
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn rank(&self) -> usize {
        self.shape.len()
    }
    pub fn numel(&self) -> usize {
        self.bits.len()
    }
    pub fn is_empty(&self) -> bool {
        self.bits.is_empty()
    }
    pub fn bits(&self) -> &[u16] {
        &self.bits
    }

    pub fn payload_bytes(&self) -> usize {
        // Checked by all constructors.
        self.bits.len() * 2
    }

    pub fn storage(&self) -> CompactStorage {
        CompactStorage {
            elements: self.numel(),
            payload_bytes: self.payload_bytes(),
            shape_entries_payload_bytes: self.shape.len() * std::mem::size_of::<usize>(),
        }
    }

    pub fn get_bits(&self, index: usize) -> Result<u16> {
        self.bits.get(index).copied().ok_or_else(|| {
            PrecisionError::Bounds(format!("index {index} exceeds {}", self.numel()))
        })
    }

    pub fn class_at(&self, index: usize) -> Result<FloatClass> {
        Ok(self.format.classify(self.get_bits(index)?))
    }

    pub fn get_f32(&self, index: usize) -> Result<f32> {
        Ok(self.format.decode_f32(self.get_bits(index)?))
    }

    pub fn get_f64(&self, index: usize) -> Result<f64> {
        Ok(self.format.decode_f64(self.get_bits(index)?))
    }

    /// Explicit dense materialization for external interop/reference use.
    /// Fused compact matmul never invokes this method.
    pub fn to_tensor(&self, dtype: DType) -> Result<Tensor> {
        match dtype {
            DType::F32 => {
                let mut dense = reserve(self.numel())?;
                dense.extend(self.bits.iter().map(|&word| self.format.decode_f32(word)));
                Ok(Tensor::from_f32(dense, self.shape())?)
            }
            DType::F64 => {
                let mut dense = reserve(self.numel())?;
                dense.extend(self.bits.iter().map(|&word| self.format.decode_f64(word)));
                Ok(Tensor::from_f64(dense, self.shape())?)
            }
        }
    }
}
