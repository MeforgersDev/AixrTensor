use crate::gradient::sum_to_shape;
use crate::tape::{BinaryOp, ReductionOp, UnaryOp};
use aixr_core::{ops, DType, Error, Layout, Result, Tensor};

pub(crate) fn scalar(value: f64, dtype: DType) -> Result<Tensor> {
    Tensor::full(&[], dtype, value)
}

fn mask(input: &Tensor, f: impl Fn(f64) -> f64) -> Result<Tensor> {
    // The branching derivative is defined in logical order. Tensor storage
    // selection remains native and retains the original dtype.
    match input.dtype() {
        DType::F32 => {
            let mut data = input.to_vec_f32()?;
            for value in &mut data {
                *value = f(f64::from(*value)) as f32;
            }
            Tensor::from_f32(data, input.shape())
        }
        DType::F64 => {
            let mut data = input.to_vec_f64()?;
            for value in &mut data {
                *value = f(*value);
            }
            Tensor::from_f64(data, input.shape())
        }
    }
}

pub(crate) fn unary(op: UnaryOp, input: &Tensor, output: &Tensor, grad: &Tensor) -> Result<Tensor> {
    let one = || scalar(1.0, output.dtype());
    match op {
        UnaryOp::Neg => ops::neg(grad),
        UnaryOp::Abs => {
            // Use the zero subgradient at the origin; NaNs are propagated.
            let derivative = mask(input, |x| {
                if x.is_nan() {
                    f64::NAN
                } else if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            })?;
            ops::mul(grad, &derivative)
        }
        UnaryOp::Exp => ops::mul(grad, output),
        UnaryOp::Log => ops::div(grad, input),
        UnaryOp::Sqrt => {
            let denom = ops::mul(&scalar(2.0, output.dtype())?, output)?;
            ops::div(grad, &denom)
        }
        UnaryOp::Relu => {
            // Use the zero subgradient at x=0; NaNs are propagated.
            let derivative = mask(input, |x| {
                if x.is_nan() {
                    f64::NAN
                } else if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            })?;
            ops::mul(grad, &derivative)
        }
        UnaryOp::Clamp { lo, hi } => {
            // Native F32 forward converts the scalar bounds before testing.
            let (lo, hi) = if input.dtype() == DType::F32 {
                (f64::from(lo as f32), f64::from(hi as f32))
            } else {
                (lo, hi)
            };
            let derivative = mask(input, |x| {
                if x.is_nan() {
                    f64::NAN
                } else if lo < hi && x >= lo && x <= hi {
                    1.0
                } else {
                    0.0
                }
            })?;
            ops::mul(grad, &derivative)
        }
        UnaryOp::Tanh => {
            let y2 = ops::mul(output, output)?;
            let derivative = ops::sub(&one()?, &y2)?;
            ops::mul(grad, &derivative)
        }
        UnaryOp::Sigmoid => {
            let complement = ops::sub(&one()?, output)?;
            let derivative = ops::mul(output, &complement)?;
            ops::mul(grad, &derivative)
        }
        UnaryOp::Silu => {
            // y=x*sigmoid(x); y'=sigmoid(x)+y*(1-sigmoid(x)).
            let sigmoid = ops::sigmoid(input)?;
            let remainder = ops::sub(&one()?, &sigmoid)?;
            let derivative = ops::add(&sigmoid, &ops::mul(output, &remainder)?)?;
            ops::mul(grad, &derivative)
        }
    }
}

pub(crate) fn binary(
    op: BinaryOp,
    left: &Tensor,
    right: &Tensor,
    output: &Tensor,
    grad: &Tensor,
    is_left: bool,
) -> Result<Tensor> {
    if op == BinaryOp::Matmul {
        return matmul(left, right, grad, is_left);
    }

    let full = match (op, is_left) {
        (BinaryOp::Add, _) | (BinaryOp::Sub, true) => grad.clone(),
        (BinaryOp::Sub, false) => ops::neg(grad)?,
        (BinaryOp::Mul, true) => ops::mul(grad, right)?,
        (BinaryOp::Mul, false) => ops::mul(grad, left)?,
        (BinaryOp::Div, true) => ops::div(grad, right)?,
        // y=a/b; dy/db=-y/b. Reuse y to avoid overflowing b*b for
        // finite, large divisors.
        (BinaryOp::Div, false) => {
            let factor = ops::div(output, right)?;
            ops::neg(&ops::mul(grad, &factor)?)?
        }
        (BinaryOp::Maximum | BinaryOp::Minimum, _) => {
            let (a, b) = if is_left {
                (left, right)
            } else {
                (right, left)
            };
            let winner = if op == BinaryOp::Maximum {
                ops::greater(a, b)?
            } else {
                ops::greater(b, a)?
            };
            let ties = ops::equal(a, b)?;
            let half = scalar(0.5, output.dtype())?;
            let derivative = ops::add(&winner, &ops::mul(&half, &ties)?)?;
            // Ordered comparisons do not themselves propagate NaNs.
            // The native extremum does: mark undefined VJPs explicitly.
            let domain = mask(output, |x| if x.is_nan() { f64::NAN } else { 1.0 })?;
            ops::mul(grad, &ops::mul(&derivative, &domain)?)?
        }
        (BinaryOp::Matmul, _) => unreachable!("matmul handled separately"),
    };
    sum_to_shape(&full, if is_left { left.shape() } else { right.shape() })
}

/// Lift vector operands to one-row/one-column matrices and restore the
/// corresponding squeezed dimensions of the upstream gradient. Then the
/// ordinary two native matrix products give broadcast-batched adjoints;
/// the existing broadcast reverse reduction sums each expanded batch axis.
fn matmul(left: &Tensor, right: &Tensor, grad: &Tensor, is_left: bool) -> Result<Tensor> {
    let target = if is_left { left } else { right };
    // If the product has no output elements, the objective contains no
    // terms. If k is zero, there are no input matrix elements. Return the
    // shaped zero directly instead of expanding enormous empty batches.
    if grad.numel() == 0 || left.shape()[left.rank() - 1] == 0 {
        return Tensor::zeros(target.shape(), grad.dtype());
    }
    let left_vector = left.rank() == 1;
    let right_vector = right.rank() == 1;
    let a = if left_vector {
        left.contiguous()?.reshape(&[1, left.shape()[0]])?
    } else {
        left.clone()
    };
    let b = if right_vector {
        right.contiguous()?.reshape(&[right.shape()[0], 1])?
    } else {
        right.clone()
    };
    let g = if left_vector || right_vector {
        let mut shape = grad.shape().to_vec();
        if right_vector {
            shape.push(1);
        }
        if left_vector {
            // Insert a singleton just before the (possibly restored) final
            // matrix column dimension. Both vectors: scalar -> [1, 1].
            shape.insert(shape.len() - 1, 1);
        }
        grad.contiguous()?.reshape(&shape)?
    } else {
        grad.clone()
    };
    let (full, promoted_shape) = if is_left {
        (
            ops::matmul(&g, &b.transpose(b.rank() - 2, b.rank() - 1)?)?,
            a.shape(),
        )
    } else {
        (
            ops::matmul(&a.transpose(a.rank() - 2, a.rank() - 1)?, &g)?,
            b.shape(),
        )
    };
    let reduced = sum_to_shape(&full, promoted_shape)?;
    if target.rank() == 1 {
        reduced.contiguous()?.reshape(target.shape())
    } else {
        Ok(reduced)
    }
}

fn expand_reduction(
    input: &Tensor,
    reduced: &Tensor,
    axes: &[usize],
    keepdim: bool,
) -> Result<Tensor> {
    let expanded = if keepdim {
        reduced.clone()
    } else {
        let mut shape = input.shape().to_vec();
        for &axis in axes {
            let dim = shape
                .get_mut(axis)
                .ok_or_else(|| Error::Bounds("invalid saved reduction axis".into()))?;
            *dim = 1;
        }
        reduced.contiguous()?.reshape(&shape)?
    };
    expanded.broadcast_to(input.shape())
}

pub(crate) fn reduce(
    kind: ReductionOp,
    input: &Tensor,
    output: &Tensor,
    grad: &Tensor,
    axes: &[usize],
    keepdim: bool,
    mean_count: Option<usize>,
) -> Result<Tensor> {
    // No axes is the identity, including NaN and Inf input lanes.
    if axes.is_empty() {
        return Ok(grad.clone());
    }
    let broadcast = expand_reduction(input, grad, axes, keepdim)?;
    match kind {
        ReductionOp::Sum => Ok(broadcast),
        ReductionOp::Mean => {
            let count = mean_count.filter(|&n| n > 0).ok_or_else(|| {
                Error::InvalidArgument("mean over an empty reduction domain".into())
            })?;
            ops::div(&broadcast, &scalar(count as f64, broadcast.dtype())?)
        }
        ReductionOp::LogSumExp => {
            let result = expand_reduction(input, output, axes, keepdim)?;
            let probabilities = ops::exp(&ops::sub(input, &result)?)?;
            ops::mul(&broadcast, &probabilities)
        }
        ReductionOp::Max | ReductionOp::Min => {
            let result = expand_reduction(input, output, axes, keepdim)?;
            let same = ops::equal(input, &result)?;
            let tie_count = ops::sum(&same, axes, true)?;
            let shares = ops::div(&same, &tie_count)?;
            ops::mul(&broadcast, &shares)
        }
    }
}

pub(crate) fn gather(
    input: &Tensor,
    grad: &Tensor,
    axis: usize,
    indices: &[usize],
) -> Result<Tensor> {
    let base = Tensor::zeros(input.shape(), grad.dtype())?;
    ops::scatter_add(&base, axis, indices, grad)
}

pub(crate) fn index_select(
    input: &Tensor,
    grad: &Tensor,
    axis: usize,
    indices: &[usize],
) -> Result<Tensor> {
    if axis >= grad.shape().len() || grad.shape()[axis] != indices.len() {
        return Err(Error::Shape("invalid saved index-select shape".into()));
    }
    // Expand the one-dimensional selection indices into the full row-major
    // gather shape. Native scatter_add accumulates duplicate indices.
    let mut full = Vec::new();
    full.try_reserve_exact(grad.numel())
        .map_err(|_| Error::Allocation("index-select VJP indices".into()))?;
    if grad.numel() > 0 {
        let inner = Layout::checked_numel(&grad.shape()[axis + 1..])?;
        for flat in 0..grad.numel() {
            let index = (flat / inner) % indices.len();
            full.push(indices[index]);
        }
    }
    gather(input, grad, axis, &full)
}

pub(crate) fn softmax(output: &Tensor, grad: &Tensor, axis: usize) -> Result<Tensor> {
    let gy = ops::mul(grad, output)?;
    let reduced = ops::sum(&gy, &[axis], true)?;
    let centered = ops::sub(grad, &reduced)?;
    ops::mul(output, &centered)
}

pub(crate) fn log_softmax(output: &Tensor, grad: &Tensor, axis: usize) -> Result<Tensor> {
    let reduced = ops::sum(grad, &[axis], true)?;
    let correction = ops::mul(&ops::exp(output)?, &reduced)?;
    ops::sub(grad, &correction)
}

pub(crate) fn inverse_permutation(axes: &[usize]) -> Result<Vec<usize>> {
    let mut inverse = vec![usize::MAX; axes.len()];
    for (i, &axis) in axes.iter().enumerate() {
        let entry = inverse
            .get_mut(axis)
            .ok_or_else(|| Error::Bounds("invalid saved permutation axis".into()))?;
        if *entry != usize::MAX {
            return Err(Error::Shape("duplicate permutation axis".into()));
        }
        *entry = i;
    }
    Ok(inverse)
}

fn scatter_slice_values<T: Copy + Default>(
    data: &[T],
    grad_shape: &[usize],
    input_shape: &[usize],
    axis: usize,
    start: usize,
    step: usize,
) -> Result<Vec<T>> {
    if grad_shape.len() != input_shape.len() || axis >= input_shape.len() || step == 0 {
        return Err(Error::Shape("malformed saved slice".into()));
    }
    for i in 0..input_shape.len() {
        if i != axis && grad_shape[i] != input_shape[i] {
            return Err(Error::Shape(
                "slice gradient has wrong non-sliced dimension".into(),
            ));
        }
    }
    let len = Layout::checked_numel(input_shape)?;
    if Layout::checked_numel(grad_shape)? != data.len() {
        return Err(Error::Shape("slice gradient data/shape mismatch".into()));
    }
    let mut scattered = Vec::new();
    scattered
        .try_reserve_exact(len)
        .map_err(|_| Error::Allocation("slice gradient allocation".into()))?;
    scattered.resize(len, T::default());
    if data.is_empty() {
        return Ok(scattered);
    }

    // Row-major logical offsets, independent of the parent's physical
    // storage. Positive slicing is injective, so assignment is sufficient.
    for (flat, &value) in data.iter().enumerate() {
        let mut remaining = flat;
        let mut stride = 1usize;
        let mut destination = 0usize;
        for i in (0..grad_shape.len()).rev() {
            let mut coordinate = remaining % grad_shape[i];
            remaining /= grad_shape[i];
            if i == axis {
                coordinate = coordinate
                    .checked_mul(step)
                    .and_then(|x| start.checked_add(x))
                    .ok_or(Error::Overflow)?;
            }
            if coordinate >= input_shape[i] {
                return Err(Error::Bounds(
                    "slice gradient scatter outside parent".into(),
                ));
            }
            destination = coordinate
                .checked_mul(stride)
                .and_then(|x| destination.checked_add(x))
                .ok_or(Error::Overflow)?;
            stride = stride.checked_mul(input_shape[i]).ok_or(Error::Overflow)?;
        }
        let entry = scattered
            .get_mut(destination)
            .ok_or_else(|| Error::Bounds("slice gradient destination outside parent".into()))?;
        *entry = value;
    }
    Ok(scattered)
}

pub(crate) fn slice(
    input: &Tensor,
    grad: &Tensor,
    axis: usize,
    start: usize,
    step: usize,
) -> Result<Tensor> {
    match input.dtype() {
        DType::F32 => Tensor::from_f32(
            scatter_slice_values(
                &grad.to_vec_f32()?,
                grad.shape(),
                input.shape(),
                axis,
                start,
                step,
            )?,
            input.shape(),
        ),
        DType::F64 => Tensor::from_f64(
            scatter_slice_values(
                &grad.to_vec_f64()?,
                grad.shape(),
                input.shape(),
                axis,
                start,
                step,
            )?,
            input.shape(),
        ),
    }
}
