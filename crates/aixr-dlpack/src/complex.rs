//! Native contiguous complex scalar storage. DLPack's complex bit width
//! refers to the complete real/imaginary pair, never a pair of vector lanes.
//! Storage and interchange retain raw IEEE payloads; arithmetic is explicit
//! native floating computation and therefore follows IEEE NaN behavior.
use crate::{Error, Result};
use aixr_core::{Error as CoreError, Layout};
use std::sync::Arc;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex32 {
    pub re: f32,
    pub im: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

mod private {
    pub trait Sealed {}
}
pub trait ComplexScalar: private::Sealed + Copy + std::fmt::Debug + Send + Sync + 'static {
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn conj(self) -> Self;
}
macro_rules! complex_impl {
    ($c:ident) => {
        impl private::Sealed for $c {}
        impl ComplexScalar for $c {
            fn add(self, rhs: Self) -> Self {
                Self {
                    re: self.re + rhs.re,
                    im: self.im + rhs.im,
                }
            }
            fn sub(self, rhs: Self) -> Self {
                Self {
                    re: self.re - rhs.re,
                    im: self.im - rhs.im,
                }
            }
            fn mul(self, rhs: Self) -> Self {
                Self {
                    re: self.re * rhs.re - self.im * rhs.im,
                    im: self.re * rhs.im + self.im * rhs.re,
                }
            }
            fn conj(self) -> Self {
                Self {
                    re: self.re,
                    im: -self.im,
                }
            }
        }
    };
}
complex_impl!(Complex32);
complex_impl!(Complex64);

#[derive(Debug, Clone)]
pub struct ComplexTensor<T: ComplexScalar> {
    shape: Vec<usize>,
    storage: Arc<Vec<T>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplexOp {
    Add,
    Sub,
    Mul,
}

impl<T: ComplexScalar> ComplexTensor<T> {
    pub fn from_vec(data: Vec<T>, shape: &[usize]) -> Result<Self> {
        if data.len() != Layout::checked_numel(shape)? {
            return Err(CoreError::Shape("complex storage length mismatch".into()).into());
        }
        data.len()
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(CoreError::Overflow)?;
        Ok(Self {
            shape: shape.to_vec(),
            storage: Arc::new(data),
        })
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn numel(&self) -> usize {
        self.storage.len()
    }
    pub fn as_slice(&self) -> &[T] {
        &self.storage
    }
    pub fn to_vec(&self) -> Result<Vec<T>> {
        let mut data = Vec::new();
        data.try_reserve_exact(self.numel())
            .map_err(|e| Error::from(CoreError::Allocation(e.to_string())))?;
        data.extend_from_slice(self.as_slice());
        Ok(data)
    }
    pub fn payload_bytes(&self) -> usize {
        self.numel() * std::mem::size_of::<T>()
    }
    /// Elementwise exact-shape or scalar broadcast native computation.
    pub fn arithmetic(&self, rhs: &Self, op: ComplexOp) -> Result<Self> {
        let shape = if self.shape == rhs.shape || rhs.shape.is_empty() {
            self.shape()
        } else if self.shape.is_empty() {
            rhs.shape()
        } else {
            return Err(CoreError::Shape(
                "complex arithmetic requires equal shape or scalar".into(),
            )
            .into());
        };
        let n = Layout::checked_numel(shape)?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(n)
            .map_err(|e| CoreError::Allocation(e.to_string()))?;
        for i in 0..n {
            let l = self.storage[if self.shape.is_empty() { 0 } else { i }];
            let r = rhs.storage[if rhs.shape.is_empty() { 0 } else { i }];
            output.push(match op {
                ComplexOp::Add => l.add(r),
                ComplexOp::Sub => l.sub(r),
                ComplexOp::Mul => l.mul(r),
            });
        }
        Self::from_vec(output, shape)
    }
    pub fn conj(&self) -> Result<Self> {
        let mut data = self.to_vec()?;
        data.iter_mut().for_each(|x| *x = x.conj());
        Self::from_vec(data, self.shape())
    }
}

/// DLPack complex32: pair of IEEE binary16 components. Raw words retain all
/// payloads until explicit arithmetic converts components to F32 and rounds
/// each output back to binary16.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComplexHalf {
    pub re_bits: u16,
    pub im_bits: u16,
}

/// DLPack v1.4 kDLBcomplex complex32: pair of BF16 components.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComplexBFloat {
    pub re_bits: u16,
    pub im_bits: u16,
}

macro_rules! compact_complex {
    ($name:ident, $format:expr) => {
        impl $name {
            pub fn from_f32(re: f32, im: f32) -> Self {
                Self {
                    re_bits: $format.encode_f32(re),
                    im_bits: $format.encode_f32(im),
                }
            }
            pub fn components(self) -> (f32, f32) {
                (
                    $format.decode_f32(self.re_bits),
                    $format.decode_f32(self.im_bits),
                )
            }
        }
        impl private::Sealed for $name {}
        impl ComplexScalar for $name {
            fn add(self, rhs: Self) -> Self {
                let (ar, ai) = self.components();
                let (br, bi) = rhs.components();
                Self::from_f32(ar + br, ai + bi)
            }
            fn sub(self, rhs: Self) -> Self {
                let (ar, ai) = self.components();
                let (br, bi) = rhs.components();
                Self::from_f32(ar - br, ai - bi)
            }
            fn mul(self, rhs: Self) -> Self {
                let (ar, ai) = self.components();
                let (br, bi) = rhs.components();
                Self::from_f32(ar * br - ai * bi, ar * bi + ai * br)
            }
            fn conj(self) -> Self {
                // Sign manipulation is bit preserving, including NaN payload.
                Self {
                    re_bits: self.re_bits,
                    im_bits: self.im_bits ^ 0x8000,
                }
            }
        }
    };
}
compact_complex!(ComplexHalf, aixr_precision::FloatFormat::F16);
compact_complex!(ComplexBFloat, aixr_precision::FloatFormat::Bf16);
