//! Native CPU tensor operators. All inputs are read in logical row-major
//! order, so transposed, sliced and broadcast views preserve their values.
//! Float32 arithmetic is performed in float32; mixed inputs promote to F64.
//! Reductions and matrix products use the selected dtype's accumulation.
//! There are no implicit transfers or external numerical runtimes.

mod attention;
mod attention_backward;
mod attention_ragged;
mod convolution;
mod eager;
mod encoding;
mod indexing;
mod math;
mod matmul_kernels;
mod matmul_panels;
mod norm;
mod reduction;
mod scan;

pub use attention::{scaled_dot_product_attention, AttentionMask, AttentionOptions};
pub use attention_backward::{
    streaming_attention_backward, streaming_attention_forward, streaming_attention_jvp,
    streaming_attention_vjp_jvp, StreamingAttentionDropout, StreamingAttentionGradients,
    StreamingAttentionLimits, StreamingAttentionOptions, StreamingAttentionTangents,
};
pub use attention_ragged::{
    ragged_scaled_dot_product_attention, ragged_scaled_dot_product_attention_backward,
    RaggedAttentionGradients, RaggedAttentionLimits, RaggedAttentionOptions, RaggedAttentionResult,
    RaggedBlockMask, RaggedPositions, RaggedScorePolicy,
};
pub use convolution::{avg_pool2d, conv2d, max_pool2d, Conv2dOptions, Pool2dOptions};
pub use eager::{
    argmax, argmin, index_update, random_uniform, slice_update, sort, stddev, topk, variance,
    where_select, IndexResult, SortResult,
};
pub use encoding::{
    f32_range, f32_range_len, f64_range, f64_range_len, integer_range, integer_range_len, one_hot,
    one_hot_shape, one_hot_values,
};
pub use indexing::{concat, gather, index_select, scatter_add, stack};
pub use math::{
    abs, add, clamp, cos, div, equal, exp, greater, log, matmul, matmul_with_execution, maximum,
    minimum, mul, neg, powi, relu, sigmoid, silu, sin, softplus, sqrt, sub, tanh, unary_chain,
    MatmulExecution, MatmulOutcome, UnaryChainStep, MAX_UNARY_CHAIN_STEPS,
};
pub use matmul_panels::{PreparedMatmul, PreparedMatmulOutcome};
pub use norm::{layer_norm, rms_norm};
pub use reduction::{log_softmax, logsumexp, max, mean, min, softmax, sum};
pub use scan::{cumulative_sum, scan_add_in_place, triangular, triangular_mask_in_place};

use crate::{DType, Error, Result, Tensor};
use std::{
    borrow::Cow,
    ops::{Add, Div, Mul, Neg, Sub},
};

/// A deliberately small internal floating-point interface. Each native
/// implementation evaluates arithmetic at its own storage precision.
trait Float:
    Copy
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    const NAN: Self;
    const INF: Self;
    const NEG_INF: Self;
    fn from_usize(value: usize) -> Self;
    fn from_f64(value: f64) -> Self;
    fn abs(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn tanh(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn ln_1p(self) -> Self;
    fn powi(self, n: i32) -> Self;
    fn is_nan(self) -> bool;
    fn is_sign_negative(self) -> bool;
    fn read(input: &Tensor) -> Result<Vec<Self>>;
    fn matmul_read(input: &Tensor) -> Result<Cow<'_, [Self]>>;
    fn matmul_dense(
        a: &[Self],
        b: &[Self],
        out: &mut [Self],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<()>;
    fn matmul_storage(input: &Tensor) -> Option<&[Self]>;
    fn matmul_views(
        a: matmul_panels::MatrixView<'_, Self>,
        b: matmul_panels::MatrixView<'_, Self>,
        out: &mut [Self],
    ) -> Result<()>;
    fn tensor(data: Vec<Self>, shape: &[usize]) -> Result<Tensor>;
}

macro_rules! native_float {
    ($t:ty, $read:ident, $construct:ident, $dtype:ident, $slice:ident, $kernel:ident, $storage:ident) => {
        impl Float for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const NAN: Self = <$t>::NAN;
            const INF: Self = <$t>::INFINITY;
            const NEG_INF: Self = <$t>::NEG_INFINITY;
            fn from_usize(value: usize) -> Self {
                value as Self
            }
            fn from_f64(value: f64) -> Self {
                value as Self
            }
            fn abs(self) -> Self {
                self.abs()
            }
            fn exp(self) -> Self {
                self.exp()
            }
            fn ln(self) -> Self {
                self.ln()
            }
            fn sqrt(self) -> Self {
                self.sqrt()
            }
            fn sin(self) -> Self {
                self.sin()
            }
            fn cos(self) -> Self {
                self.cos()
            }
            fn ln_1p(self) -> Self {
                self.ln_1p()
            }
            fn powi(self, n: i32) -> Self {
                self.powi(n)
            }
            fn tanh(self) -> Self {
                self.tanh()
            }
            fn is_nan(self) -> bool {
                self.is_nan()
            }
            fn is_sign_negative(self) -> bool {
                self.is_sign_negative()
            }
            fn read(input: &Tensor) -> Result<Vec<Self>> {
                input.$read()
            }
            fn matmul_read(input: &Tensor) -> Result<Cow<'_, [Self]>> {
                if input.dtype() == DType::$dtype {
                    if let Some(s) = input.$slice()? {
                        return Ok(Cow::Borrowed(s));
                    }
                }
                Ok(Cow::Owned(input.$read()?))
            }
            fn matmul_dense(
                a: &[Self],
                b: &[Self],
                out: &mut [Self],
                m: usize,
                k: usize,
                n: usize,
            ) -> Result<()> {
                // The final single-thread comparison found packing overhead
                // dominates short dense panels; keep the register kernel
                // for fewer than 24 rows. Strided views retain their own route.
                if m >= 24 && matmul_panels::use_packed(m, k, n) {
                    return matmul_panels::$kernel(
                        matmul_panels::MatrixView::dense(a, m, k)?,
                        matmul_panels::MatrixView::dense(b, k, n)?,
                        out,
                    );
                }
                matmul_kernels::$kernel(a, b, out, m, k, n);
                Ok(())
            }
            fn matmul_storage(input: &Tensor) -> Option<&[Self]> {
                input.$storage()
            }
            fn matmul_views(
                a: matmul_panels::MatrixView<'_, Self>,
                b: matmul_panels::MatrixView<'_, Self>,
                out: &mut [Self],
            ) -> Result<()> {
                matmul_panels::$kernel(a, b, out)
            }
            fn tensor(data: Vec<Self>, shape: &[usize]) -> Result<Tensor> {
                Tensor::$construct(data, shape)
            }
        }
    };
}
native_float!(
    f32,
    to_vec_f32,
    from_f32,
    F32,
    as_f32_slice,
    matrix_f32,
    storage_f32
);
native_float!(
    f64,
    to_vec_f64,
    from_f64,
    F64,
    as_f64_slice,
    matrix_f64,
    storage_f64
);

fn promoted(a: &Tensor, b: &Tensor) -> DType {
    if a.dtype() == DType::F64 || b.dtype() == DType::F64 {
        DType::F64
    } else {
        DType::F32
    }
}

fn checked_numel(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d).ok_or(Error::Overflow))
}

fn checked_product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}

fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| Error::InvalidArgument(format!("unable to reserve {n} result elements")))?;
    Ok(out)
}

fn initialized<T: Copy>(n: usize, value: T) -> Result<Vec<T>> {
    let mut out = reserve(n)?;
    out.resize(n, value);
    Ok(out)
}

/// Logical row-major strides, not the physical storage strides of a view.
/// Only used to address data already materialized into logical order.
fn row_major_strides(shape: &[usize]) -> Result<Vec<usize>> {
    let mut strides = vec![0; shape.len()];
    let mut stride = 1usize;
    for axis in (0..shape.len()).rev() {
        strides[axis] = stride;
        stride = checked_product(stride, shape[axis])?;
    }
    Ok(strides)
}

/// Compute the IEEE-style trailing-dimension broadcasting shape. In
/// particular, a singleton dimension broadcasts to zero, not vice versa by
/// numeric max (which would incorrectly make an empty result nonempty).
fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut shape = vec![1; rank];
    let a_pad = rank - a.len();
    let b_pad = rank - b.len();
    for axis in 0..rank {
        let x = if axis < a_pad { 1 } else { a[axis - a_pad] };
        let y = if axis < b_pad { 1 } else { b[axis - b_pad] };
        shape[axis] = if x == y || y == 1 {
            x
        } else if x == 1 {
            y
        } else {
            return Err(Error::Shape(format!(
                "dimensions {x} and {y} cannot broadcast at aligned axis {axis}"
            )));
        };
    }
    Ok(shape)
}

/// Build strides for indexing a logical input over an output broadcast shape.
/// All broadcasting axes have stride zero.
fn broadcast_strides(input: &[usize], output: &[usize]) -> Result<Vec<usize>> {
    if input.len() > output.len() {
        return Err(Error::Shape("input rank exceeds broadcast rank".into()));
    }
    let logical = row_major_strides(input)?;
    let pad = output.len() - input.len();
    let mut strides = vec![0; output.len()];
    for axis in 0..input.len() {
        let dim = input[axis];
        let dst = output[axis + pad];
        if dim != dst && dim != 1 {
            return Err(Error::Shape("incompatible broadcast dimension".into()));
        }
        if dim != 1 {
            strides[axis + pad] = logical[axis];
        }
    }
    Ok(strides)
}

/// Convert a flat logical index into a strided index. Callers ensure
/// the domain has nonzero element count and its shape/strides are checked.
fn strided_offset(mut flat: usize, shape: &[usize], strides: &[usize]) -> usize {
    let mut offset = 0usize;
    for axis in (0..shape.len()).rev() {
        let coord = flat % shape[axis];
        flat /= shape[axis];
        offset += coord * strides[axis];
    }
    offset
}

fn ensure_axis(shape: &[usize], axis: usize) -> Result<()> {
    if axis >= shape.len() {
        return Err(Error::Bounds(format!(
            "axis {axis} out of bounds for rank {}",
            shape.len()
        )));
    }
    Ok(())
}

/// NaNs are contagious; signed zeros are ordered consistently.
fn max_value<T: Float>(a: T, b: T) -> T {
    if a.is_nan() || b.is_nan() {
        T::NAN
    } else if a > b || (a == b && !a.is_sign_negative()) {
        a
    } else {
        b
    }
}

fn min_value<T: Float>(a: T, b: T) -> T {
    if a.is_nan() || b.is_nan() {
        T::NAN
    } else if a < b || (a == b && a.is_sign_negative()) {
        a
    } else {
        b
    }
}
