use super::*;
#[derive(Clone, Copy)]
enum NormKind {
    Layer,
    Rms,
}

fn normalize<T: Float>(
    a: &Tensor,
    axes: usize,
    epsilon: f64,
    scale: Option<&Tensor>,
    bias: Option<&Tensor>,
    kind: NormKind,
) -> Result<Tensor> {
    let mut data = T::read(a)?;
    if data.is_empty() {
        return T::tensor(data, a.shape());
    }
    let suffix = &a.shape()[a.shape().len() - axes..];
    let width = checked_numel(suffix)?;
    let scale = scale.map(T::read).transpose()?;
    let bias = bias.map(T::read).transpose()?;
    let root_eps = T::from_f64(epsilon).sqrt();
    for lane in data.chunks_exact_mut(width) {
        // Work in a scaled domain. The scale incorporates sqrt(epsilon),
        // preventing intermediate squares and the denominator from overflowing
        // on very large finite inputs. Nonfinite input has undefined variance.
        let magnitude = lane.iter().fold(root_eps, |m, x| max_value(m, x.abs()));
        if magnitude.is_nan() || magnitude == T::INF {
            lane.fill(T::NAN);
            continue;
        }
        let mut square_sum = T::ZERO;
        let mut mean = T::ZERO;
        if matches!(kind, NormKind::Layer) {
            // Use a scaled difference about the first element so a nearly
            // constant input need not lose all its variation to division.
            let anchor = lane[0];
            for (i, &x) in lane.iter().enumerate() {
                let difference = x - anchor;
                let normalized = if difference == T::INF || difference == T::NEG_INF {
                    x / magnitude - anchor / magnitude
                } else {
                    difference / magnitude
                };
                let delta = normalized - mean;
                mean = mean + delta / T::from_usize(i + 1);
                square_sum = square_sum + delta * (normalized - mean);
            }
        } else {
            for &x in lane.iter() {
                let normalized = x / magnitude;
                square_sum = square_sum + normalized * normalized;
            }
        }
        let variance = max_value(square_sum / T::from_usize(width), T::ZERO);
        let scaled_eps = root_eps / magnitude;
        // sqrt(variance + scaled_eps²) with a scaled hypot-style formula,
        // retaining tiny epsilon without first squaring it into underflow.
        let variance_root = variance.sqrt();
        let large = max_value(variance_root, scaled_eps);
        let small = min_value(variance_root, scaled_eps);
        let denom = if large == T::ZERO {
            T::ZERO
        } else {
            let ratio = small / large;
            large * (T::ONE + ratio * ratio).sqrt()
        };
        let anchor = lane[0];
        for (i, x) in lane.iter_mut().enumerate() {
            let normalized = if matches!(kind, NormKind::Layer) {
                let difference = *x - anchor;
                let centered = if difference == T::INF || difference == T::NEG_INF {
                    *x / magnitude - anchor / magnitude
                } else {
                    difference / magnitude
                };
                centered - mean
            } else {
                *x / magnitude
            };
            // All-constant layers have exactly zero numerator, even when
            // epsilon is too small relative to magnitude to be representable.
            let mut y = if denom == T::ZERO && normalized == T::ZERO {
                T::ZERO
            } else {
                normalized / denom
            };
            if let Some(s) = &scale {
                y = y * s[i];
            }
            if let Some(b) = &bias {
                y = y + b[i];
            }
            *x = y;
        }
    }
    T::tensor(data, a.shape())
}
fn validate(
    a: &Tensor,
    axes: usize,
    epsilon: f64,
    scale: Option<&Tensor>,
    bias: Option<&Tensor>,
) -> Result<DType> {
    if axes == 0 || axes > a.shape().len() {
        return Err(Error::Bounds(
            "norm requires a nonempty trailing axis set".into(),
        ));
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(Error::InvalidArgument(
            "norm epsilon must be finite and positive".into(),
        ));
    }
    let suffix = &a.shape()[a.shape().len() - axes..];
    if suffix.contains(&0) && checked_numel(&a.shape()[..a.shape().len() - axes])? != 0 {
        return Err(Error::InvalidArgument(
            "cannot normalize an empty lane".into(),
        ));
    }
    let mut dtype = a.dtype();
    for t in [scale, bias].into_iter().flatten() {
        if t.shape() != suffix {
            return Err(Error::Shape(
                "norm affine tensor must match normalized shape".into(),
            ));
        }
        if t.dtype() == DType::F64 {
            dtype = DType::F64;
        }
    }
    if dtype == DType::F32 && (epsilon as f32 == 0.0 || !(epsilon as f32).is_finite()) {
        return Err(Error::InvalidArgument(
            "epsilon is outside native F32 range".into(),
        ));
    }
    Ok(dtype)
}
/// Layer normalization over a nonempty set of trailing dimensions. Optional
/// affine scale and bias have the exact normalized shape. Uses population
/// variance and epsilon inside the square root.
pub fn layer_norm(
    a: &Tensor,
    trailing_axes: usize,
    epsilon: f64,
    scale: Option<&Tensor>,
    bias: Option<&Tensor>,
) -> Result<Tensor> {
    match validate(a, trailing_axes, epsilon, scale, bias)? {
        DType::F32 => normalize::<f32>(a, trailing_axes, epsilon, scale, bias, NormKind::Layer),
        DType::F64 => normalize::<f64>(a, trailing_axes, epsilon, scale, bias, NormKind::Layer),
    }
}
/// RMS normalization over a nonempty set of trailing dimensions, with
/// optional affine scale and no centering or bias.
pub fn rms_norm(
    a: &Tensor,
    trailing_axes: usize,
    epsilon: f64,
    scale: Option<&Tensor>,
) -> Result<Tensor> {
    match validate(a, trailing_axes, epsilon, scale, None)? {
        DType::F32 => normalize::<f32>(a, trailing_axes, epsilon, scale, None, NormKind::Rms),
        DType::F64 => normalize::<f64>(a, trailing_axes, epsilon, scale, None, NormKind::Rms),
    }
}
