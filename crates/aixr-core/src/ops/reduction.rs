use super::*;

#[derive(Clone, Copy)]
enum Reduce {
    Sum,
    Mean,
    Max,
    Min,
    LogSumExp,
}

struct ReductionLayout {
    shape: Vec<usize>,
    reduced: Vec<bool>,
    count: usize,
}

impl ReductionLayout {
    fn new(input: &[usize], axes: &[usize], keepdim: bool) -> Result<Self> {
        let mut reduced = vec![false; input.len()];
        for &axis in axes {
            ensure_axis(input, axis)?;
            if reduced[axis] {
                return Err(Error::InvalidArgument(format!(
                    "duplicate reduction axis {axis}"
                )));
            }
            reduced[axis] = true;
        }
        let selected: Vec<usize> = input
            .iter()
            .zip(&reduced)
            .filter_map(|(&d, &r)| r.then_some(d))
            .collect();
        let count = checked_numel(&selected)?;
        let shape = input
            .iter()
            .zip(&reduced)
            .filter_map(|(&d, &r)| if r { keepdim.then_some(1) } else { Some(d) })
            .collect();
        Ok(Self {
            shape,
            reduced,
            count,
        })
    }

    /// Output strides lifted to input rank: reductions have stride zero.
    fn input_to_output_strides(&self, keepdim: bool) -> Result<Vec<usize>> {
        let logical = row_major_strides(&self.shape)?;
        let mut strides = Vec::with_capacity(self.reduced.len());
        let mut out_axis = 0;
        for &reduced in &self.reduced {
            if reduced {
                strides.push(0);
                if keepdim {
                    out_axis += 1;
                }
            } else {
                strides.push(logical[out_axis]);
                out_axis += 1;
            }
        }
        Ok(strides)
    }
}

fn reduction_typed<T: Float>(
    a: &Tensor,
    layout: &ReductionLayout,
    keepdim: bool,
    op: Reduce,
) -> Result<Tensor> {
    let n = checked_numel(&layout.shape)?;
    if n == 0 {
        return T::tensor(Vec::new(), &layout.shape);
    }
    if layout.count == 0 && matches!(op, Reduce::Max | Reduce::Min) {
        return Err(Error::InvalidArgument(
            "max/min of an empty reduction is undefined".into(),
        ));
    }
    let initial = match op {
        Reduce::Sum | Reduce::Mean => T::ZERO,
        Reduce::Max | Reduce::LogSumExp => T::NEG_INF,
        Reduce::Min => T::INF,
    };
    let mut output = initialized(n, initial)?;
    let input = T::read(a)?;
    if !input.is_empty() {
        let strides = layout.input_to_output_strides(keepdim)?;
        for (i, &value) in input.iter().enumerate() {
            let dest = strided_offset(i, a.shape(), &strides);
            output[dest] = match op {
                Reduce::Sum | Reduce::Mean => output[dest] + value,
                Reduce::Max | Reduce::LogSumExp => max_value(output[dest], value),
                Reduce::Min => min_value(output[dest], value),
            };
        }
        if matches!(op, Reduce::LogSumExp) {
            let mut sums = initialized(n, T::ZERO)?;
            for (i, &value) in input.iter().enumerate() {
                let dest = strided_offset(i, a.shape(), &strides);
                let max = output[dest];
                // For ±Inf or NaN maxima, the result is already known.
                if !max.is_nan() && max != T::INF && max != T::NEG_INF {
                    sums[dest] = sums[dest] + (value - max).exp();
                }
            }
            for (value, sum) in output.iter_mut().zip(sums) {
                if !value.is_nan() && *value != T::INF && *value != T::NEG_INF {
                    *value = *value + sum.ln();
                }
            }
        }
    }
    if matches!(op, Reduce::Mean) {
        let divisor = T::from_usize(layout.count);
        for value in &mut output {
            *value = if layout.count == 0 {
                T::NAN
            } else {
                *value / divisor
            };
        }
    }
    T::tensor(output, &layout.shape)
}
fn reduce(a: &Tensor, axes: &[usize], keepdim: bool, op: Reduce) -> Result<Tensor> {
    let layout = ReductionLayout::new(a.shape(), axes, keepdim)?;
    // Empty axis list explicitly denotes no reduction.
    if axes.is_empty() {
        return a.contiguous();
    }
    match a.dtype() {
        DType::F32 => reduction_typed::<f32>(a, &layout, keepdim, op),
        DType::F64 => reduction_typed::<f64>(a, &layout, keepdim, op),
    }
}
macro_rules! reduction_op {
    ($name:ident, $variant:ident, $doc:literal) => {
        #[doc = $doc]
        pub fn $name(a: &Tensor, axes: &[usize], keepdim: bool) -> Result<Tensor> {
            reduce(a, axes, keepdim, Reduce::$variant)
        }
    };
}
reduction_op!(
    sum,
    Sum,
    "Sum over explicit axes. Empty slices sum to zero; no axes is identity."
);
reduction_op!(
    mean,
    Mean,
    "Mean over explicit axes. Mean of an empty slice is NaN."
);
reduction_op!(
    max,
    Max,
    "Maximum over explicit axes. Empty nonzero-output lanes are errors."
);
reduction_op!(
    min,
    Min,
    "Minimum over explicit axes. Empty nonzero-output lanes are errors."
);
reduction_op!(
    logsumexp,
    LogSumExp,
    "Stable log(sum(exp(x))) over explicit axes. Empty slices yield -Inf."
);

fn normalized_typed<T: Float>(a: &Tensor, axis: usize, logarithmic: bool) -> Result<Tensor> {
    let shape = a.shape();
    let input = T::read(a)?;
    let len = input.len();
    if len == 0 {
        return T::tensor(Vec::new(), shape);
    }
    let width = shape[axis];
    let outer = checked_numel(&shape[..axis])?;
    let inner = checked_numel(&shape[axis + 1..])?;
    let mut output = initialized(len, T::ZERO)?;
    for o in 0..outer {
        for i in 0..inner {
            let base = o * width * inner + i;
            let mut maximum = T::NEG_INF;
            let mut positive_infinities = 0usize;
            for k in 0..width {
                let v = input[base + k * inner];
                maximum = max_value(maximum, v);
                positive_infinities += usize::from(v == T::INF);
            }
            // NaNs contaminate the lane. All -Inf is an undefined softmax
            // (zero denominator). A lane containing +Inf has a well-defined
            // limiting distribution when those infinities have equal weight.
            if maximum.is_nan() || maximum == T::NEG_INF {
                for k in 0..width {
                    output[base + k * inner] = T::NAN;
                }
                continue;
            }
            if maximum == T::INF {
                let count = T::from_usize(positive_infinities);
                for k in 0..width {
                    let index = base + k * inner;
                    output[index] = if input[index] == T::INF {
                        if logarithmic {
                            -count.ln()
                        } else {
                            T::ONE / count
                        }
                    } else if logarithmic {
                        T::NEG_INF
                    } else {
                        T::ZERO
                    };
                }
                continue;
            }
            let mut denominator = T::ZERO;
            for k in 0..width {
                let index = base + k * inner;
                let shifted = input[index] - maximum;
                let e = shifted.exp();
                denominator = denominator + e;
                output[index] = if logarithmic { shifted } else { e };
            }
            if logarithmic {
                let log_denom = denominator.ln();
                for k in 0..width {
                    let index = base + k * inner;
                    output[index] = output[index] - log_denom;
                }
            } else {
                for k in 0..width {
                    let index = base + k * inner;
                    output[index] = output[index] / denominator;
                }
            }
        }
    }
    T::tensor(output, shape)
}
fn normalized(a: &Tensor, axis: usize, logarithmic: bool) -> Result<Tensor> {
    ensure_axis(a.shape(), axis)?;
    match a.dtype() {
        DType::F32 => normalized_typed::<f32>(a, axis, logarithmic),
        DType::F64 => normalized_typed::<f64>(a, axis, logarithmic),
    }
}
/// Numerically stable softmax along one axis. NaN propagates; all-negative-
/// infinity lanes yield NaN and positive infinities split the probability.
pub fn softmax(a: &Tensor, axis: usize) -> Result<Tensor> {
    normalized(a, axis, false)
}
/// Stable log-softmax, not log(softmax(x)), avoiding probability underflow.
pub fn log_softmax(a: &Tensor, axis: usize) -> Result<Tensor> {
    normalized(a, axis, true)
}
