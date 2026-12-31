//! Explicit direct-strided CPU route for retained rank-2 RHS. No hidden
//! contiguous tensor allocation. This scalar path is selected by its own API
//! even if the same packed RHS can execute AVX2 with contiguous byte inputs.
use super::resident::{check, mul, ResidentRhs, Storage};
use crate::{CpuCapabilities, CpuError, KernelPolicy, Result};
use aixr_core::{DType, Tensor};
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StridedTileEvidence {
    pub lhs_contiguous: bool,
    pub lhs_logical_bytes: usize,
    pub lhs_storage_bytes: usize,
    pub rhs_capacity_bytes: usize,
    pub scalar_reads: usize,
    pub outputs: usize,
    /// No dense LHS materialization or intermediate result storage.
    pub dense_materialization_bytes: usize,
}

impl ResidentRhs {
    /// Pack the logical [K,N] view directly, including transpose, positive
    /// stride slicing, offsets and zero-stride broadcast. Layout checking
    /// uses native Tensor's checked addressing while writing a single pack.
    pub fn from_tensor_view(rhs: &Tensor, budget: usize, policy: KernelPolicy) -> Result<Self> {
        let [k, n] = rhs.shape() else {
            return Err(CpuError::Shape(
                "resident RHS view requires rank two".into(),
            ));
        };
        let (k, n) = (*k, *n);
        if policy == KernelPolicy::Avx2Fma {
            return Err(CpuError::InvalidConfig(
                "strict resident view disallows FMA".into(),
            ));
        }
        let kernel = CpuCapabilities::detect().resolve(policy)?;
        macro_rules! pack {
            ($t:ty,$width:literal,$variant:ident) => {{
                let count = mul(mul(n.div_ceil($width), k)?, $width)?;
                let wanted = mul(count, std::mem::size_of::<$t>())?;
                if wanted > budget {
                    return Err(CpuError::InvalidConfig("resident view budget".into()));
                }
                let mut packed = Vec::new();
                packed
                    .try_reserve_exact(count)
                    .map_err(|_| CpuError::Allocation { elements: count })?;
                if mul(packed.capacity(), std::mem::size_of::<$t>())? > budget {
                    return Err(CpuError::InvalidConfig(
                        "actual resident view capacity exceeds budget".into(),
                    ));
                }
                packed.resize(count, 0. as $t);
                for i in 0..rhs.numel() {
                    let p = i / n;
                    let col = i % n;
                    packed[(col / $width * k + p) * $width + col % $width] =
                        rhs.get_linear_f64(i)? as $t;
                }
                Self {
                    k,
                    n,
                    width: $width,
                    kernel,
                    storage: Storage::$variant(packed),
                }
            }};
        }
        Ok(match rhs.dtype() {
            DType::F32 => pack!(f32, 8, F32),
            DType::F64 => pack!(f64, 4, F64),
        })
    }

    /// Explicit native scalar strided route. Input logical shape [...,K]
    /// folds leading dimensions into rows without changing storage or views.
    /// Every checked address is read directly, never copied to a byte buffer.
    pub fn multiply_strided_tile(
        &self,
        lhs: &Tensor,
        range: Range<usize>,
        out: &mut [u8],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<StridedTileEvidence> {
        if lhs.dtype() != self.dtype() || lhs.shape().last() != Some(&self.k) {
            return Err(CpuError::Shape(
                "strided GEMM lhs dtype or trailing dimension".into(),
            ));
        }
        let rows = lhs.shape()[..lhs.rank() - 1]
            .iter()
            .try_fold(1usize, |acc, &dim| mul(acc, dim))?;
        let bytes = self.dtype().size_bytes();
        if mul(rows, self.k)? != lhs.numel()
            || range.start > range.end
            || range.end > mul(rows, self.n)?
            || out.len() != mul(range.end - range.start, bytes)?
        {
            return Err(CpuError::Shape("strided GEMM extent".into()));
        }
        let reads = mul(range.len(), self.k)?;
        check(&mut cancelled)?;
        macro_rules! run {
            ($t:ty,$b:expr,$size:literal) => {
                for flat in range.clone() {
                    check(&mut cancelled)?;
                    let row = flat / self.n;
                    let col = flat % self.n;
                    let mut acc = 0. as $t;
                    for p in 0..self.k {
                        if p % 64 == 0 {
                            check(&mut cancelled)?;
                        }
                        let a = lhs.get_linear_f64(row * self.k + p)? as $t;
                        let b = $b[(col / self.width * self.k + p) * self.width + col % self.width];
                        acc += a * b;
                    }
                    let dest = (flat - range.start) * $size;
                    out[dest..dest + $size].copy_from_slice(&acc.to_le_bytes());
                }
            };
        }
        match &self.storage {
            Storage::F32(b) => run!(f32, b, 4),
            Storage::F64(b) => run!(f64, b, 8),
        }
        check(&mut cancelled)?;
        Ok(StridedTileEvidence {
            lhs_contiguous: lhs.is_contiguous(),
            lhs_logical_bytes: lhs.logical_bytes()?,
            lhs_storage_bytes: lhs.storage_bytes(),
            rhs_capacity_bytes: self.capacity_bytes(),
            scalar_reads: reads,
            outputs: range.len(),
            dense_materialization_bytes: 0,
        })
    }
}

impl ResidentRhs {
    /// Direct checked signed-stride byte-view route for owned dense packs.
    /// This explicit scalar path never creates a contiguous activation copy.
    pub(crate) fn multiply_byte_view(
        &self,
        view: crate::WeightByteView<'_>,
        range: Range<usize>,
        out: &mut [u8],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<crate::WeightTileEvidence> {
        let [m, k] = view.shape();
        let elem = match self.dtype() {
            DType::F32 => crate::ViewElement::F32,
            DType::F64 => crate::ViewElement::F64,
        };
        if k != self.k
            || view.element() != elem
            || range.start > range.end
            || range.end > mul(m, self.n)?
            || out.len() != mul(range.len(), self.dtype().size_bytes())?
        {
            return Err(CpuError::Shape("resident direct byte view extent".into()));
        }
        check(&mut cancelled)?;
        macro_rules! run {
            ($t:ty,$b:expr,$getter:ident,$size:literal) => {
                for flat in range.clone() {
                    check(&mut cancelled)?;
                    let row = flat / self.n;
                    let col = flat % self.n;
                    let mut acc = 0. as $t;
                    for p in 0..self.k {
                        if p % 64 == 0 {
                            check(&mut cancelled)?
                        }
                        acc += view.$getter(row * self.k + p)
                            * $b[(col / self.width * self.k + p) * self.width + col % self.width];
                    }
                    let i = (flat - range.start) * $size;
                    out[i..i + $size].copy_from_slice(&acc.to_le_bytes());
                }
            };
        }
        match &self.storage {
            Storage::F32(b) => run!(f32, b, f32, 4),
            Storage::F64(b) => run!(f64, b, f64, 8),
        }
        check(&mut cancelled)?;
        Ok(crate::WeightTileEvidence {
            scalar_outputs: range.len(),
            ..Default::default()
        })
    }
}
