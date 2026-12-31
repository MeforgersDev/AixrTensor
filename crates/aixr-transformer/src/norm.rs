use crate::primitives::ensure_finite;
use aixr_autograd::{Tape, Var};
use aixr_core::{ops, DType, Error, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    Layer,
    Rms,
}
#[derive(Debug, Clone, Copy, Default)]
pub struct NormParams<'a> {
    pub scale: Option<&'a Var>,
    pub bias: Option<&'a Var>,
}

pub(crate) fn normalize(
    tape: &mut Tape,
    input: &Var,
    trailing_axes: usize,
    epsilon: f64,
    kind: NormKind,
    params: NormParams<'_>,
) -> Result<Var> {
    let x = tape.value(input)?;
    if trailing_axes == 0 || trailing_axes > x.rank() {
        return Err(Error::Bounds(
            "normalization requires nonempty trailing axes".into(),
        ));
    }
    let suffix = &x.shape()[x.rank() - trailing_axes..];
    if suffix.contains(&0) {
        return Err(Error::Shape("normalization lane has zero width".into()));
    }
    let dtype = x.dtype();
    if !epsilon.is_finite()
        || epsilon <= 0.0
        || dtype == DType::F32 && (!(epsilon as f32).is_finite() || epsilon as f32 == 0.0)
    {
        return Err(Error::InvalidArgument(
            "normalization epsilon must be finite positive in input dtype".into(),
        ));
    }
    if kind == NormKind::Rms && params.bias.is_some() {
        return Err(Error::Unsupported("RMSNorm bias is not supported".into()));
    }
    for param in [params.scale, params.bias].into_iter().flatten() {
        let p = tape.value(param)?;
        if p.shape() != suffix {
            return Err(Error::Shape(
                "normalization affine parameters must match normalized shape".into(),
            ));
        }
        if p.dtype() != dtype {
            return Err(Error::DType("normalization affine dtype mismatch".into()));
        }
        ensure_finite(p, "normalization affine parameter")?;
    }
    ensure_finite(x, "normalization input")?;
    let axes: Vec<usize> = (x.rank() - trailing_axes..x.rank()).collect();

    // Use a per-lane positive reference magnitude (at least sqrt(epsilon))
    // to avoid directly squaring huge finite input values. Scale and
    // epsilon-transform are constants on the tape: for *any* fixed scale>0,
    //
    // normalized(x) = (x/scale - mean(x/scale))
    //                 / sqrt(var(x/scale) + epsilon/scale^2).
    //
    // This identity is independent of the choice of scale, so taking the
    // derivative while holding that scale fixed is mathematically valid.
    // The RMS variant has the same identity without centering.
    let root_eps = Tensor::full(&[], dtype, epsilon.sqrt())?;
    let magnitude = ops::max(&ops::abs(x)?, &axes, true)?;
    let scale_value = ops::maximum(&magnitude, &root_eps)?;
    ensure_finite(&scale_value, "normalization magnitude")?;
    let eps_scaled = ops::div(&root_eps, &scale_value)?;
    let eps_scaled = ops::mul(&eps_scaled, &eps_scaled)?;
    let scale = tape.constant(scale_value)?;
    let eps = tape.constant(eps_scaled)?;
    let scaled = tape.div(input, &scale)?;
    let centered = if kind == NormKind::Layer {
        // Center differences from one lane anchor first, retaining better
        // precision for nearly constant values. The anchor's VJP cancels
        // algebraically through subtraction of the lane mean.
        let mut anchor = scaled.clone();
        for &axis in &axes {
            anchor = tape.slice(&anchor, axis, 0, 1, 1)?;
        }
        let differences = tape.sub(&scaled, &anchor)?;
        let mean = tape.mean(&differences, &axes, true)?;
        tape.sub(&differences, &mean)?
    } else {
        scaled
    };
    let squares = tape.square(&centered)?;
    let variance = tape.mean(&squares, &axes, true)?;
    let adjusted = tape.add(&variance, &eps)?;
    let denom = tape.sqrt(&adjusted)?;
    // Extreme constant lanes can underflow the scaled epsilon in the
    // chosen dtype. Reject a nonrepresentable denominator rather than
    // returning a falsely valid zero/NaN gradient.
    if tape
        .value(&denom)?
        .to_vec_f64()?
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.0)
    {
        return Err(Error::InvalidArgument(
            "normalization denominator not representable in selected dtype".into(),
        ));
    }
    let mut y = tape.div(&centered, &denom)?;
    if let Some(gain) = params.scale {
        y = tape.mul(&y, gain)?;
    }
    if let Some(bias) = params.bias {
        y = tape.add(&y, bias)?;
    }
    ensure_finite(tape.value(&y)?, "normalization output")?;
    Ok(y)
}

/// Differentiable population-variance layer normalization, with optional
/// exact normalized-shape affine gain and bias.
pub fn layer_norm(
    tape: &mut Tape,
    input: &Var,
    trailing_axes: usize,
    epsilon: f64,
    params: NormParams<'_>,
) -> Result<Var> {
    normalize(tape, input, trailing_axes, epsilon, NormKind::Layer, params)
}

/// Differentiable RMS normalization with an optional affine gain.
pub fn rms_norm(
    tape: &mut Tape,
    input: &Var,
    trailing_axes: usize,
    epsilon: f64,
    gain: Option<&Var>,
) -> Result<Var> {
    normalize(
        tape,
        input,
        trailing_axes,
        epsilon,
        NormKind::Rms,
        NormParams {
            scale: gain,
            bias: None,
        },
    )
}
