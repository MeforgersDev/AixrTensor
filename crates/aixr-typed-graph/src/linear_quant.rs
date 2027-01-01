//! Native affine U8 quantization and dequantization. This deliberately
//! bounded dialect never silently reinterprets other quantized storage
//! formats. It preserves the chosen rounding dtype and integer code.
use crate::{bad, Result};
use aixr_core::{DType, Layout, Tensor};
use aixr_integer::U8Tensor;

struct Channels {
    width: usize,
    trailing: usize,
    count: usize,
}

impl Channels {
    fn new(shape: &[usize], scale: &Tensor, zero: &U8Tensor, axis: Option<usize>) -> Result<Self> {
        if scale.shape() != zero.shape() {
            return Err(bad("linear quant scale and zero point shape mismatch"));
        }
        let (width, trailing) = if let Some(axis) = axis {
            let width = *shape
                .get(axis)
                .ok_or_else(|| bad("linear quant axis outside rank"))?;
            if scale.shape() != [width] {
                return Err(bad("linear quant channel extent mismatch"));
            }
            (width, Layout::checked_numel(&shape[axis + 1..])?)
        } else {
            if !scale.shape().is_empty() {
                return Err(bad("linear quant per-tensor parameters must be scalar"));
            }
            (1, 1)
        };
        Ok(Self {
            width,
            trailing,
            count: Layout::checked_numel(shape)?,
        })
    }
    fn at(&self, i: usize) -> usize {
        // Called only for an actual logical element; then the selected
        // channel axis and trailing product are both strictly positive.
        (i / self.trailing) % self.width
    }
}
macro_rules! quantize_typed {
    ($input:expr, $scale:expr, $zero:expr, $channels:expr, $ty:ty, $read:ident) => {{
        let values = $input.$read()?;
        let scales = $scale.$read()?;
        let zeroes = $zero.to_vec()?;
        if scales.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(bad("linear quant scale must be positive finite"));
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact($channels.count)
            .map_err(|_| bad("linear quant allocation failed"))?;
        for (i, &x) in values.iter().enumerate() {
            if !x.is_finite() {
                return Err(bad(format!("linear quant nonfinite input at lane {i}")));
            }
            let c = $channels.at(i);
            let z = <$ty>::from(zeroes[c]);
            // Round first, then add an integral zero point. Saturating at
            // U8 bounds before the cast handles very small positive scale
            // (including division overflow) without invoking unchecked casts.
            let q = (x / scales[c]).round_ties_even() + z;
            output.push(q.clamp(0., 255.) as u8);
        }
        U8Tensor::from_vec(output, $input.shape())?
    }};
}
pub(crate) fn quantize(
    input: &Tensor,
    scale: &Tensor,
    zero: &U8Tensor,
    axis: Option<usize>,
) -> Result<U8Tensor> {
    if input.dtype() != scale.dtype() {
        return Err(bad("linear quant input/scale mismatch"));
    }
    let channels = Channels::new(input.shape(), scale, zero, axis)?;
    Ok(match input.dtype() {
        DType::F32 => quantize_typed!(input, scale, zero, channels, f32, to_vec_f32),
        DType::F64 => quantize_typed!(input, scale, zero, channels, f64, to_vec_f64),
    })
}
macro_rules! dequantize_typed {
    ($input:expr, $scale:expr, $zero:expr, $channels:expr, $ty:ty, $read:ident, $create:ident) => {{
        let values = $input.to_vec()?;
        let scales = $scale.$read()?;
        let zeroes = $zero.to_vec()?;
        if scales.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(bad("linear dequant scale must be positive finite"));
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact($channels.count)
            .map_err(|_| bad("linear dequant allocation failed"))?;
        for (i, &q) in values.iter().enumerate() {
            let c = $channels.at(i);
            let d = i16::from(q) - i16::from(zeroes[c]);
            let x = <$ty>::from(d) * scales[c];
            if !x.is_finite() {
                return Err(bad(format!("linear dequant overflow at lane {i}")));
            }
            output.push(x);
        }
        Tensor::$create(output, $input.shape())?
    }};
}
pub(crate) fn dequantize(
    input: &U8Tensor,
    scale: &Tensor,
    zero: &U8Tensor,
    axis: Option<usize>,
) -> Result<Tensor> {
    let channels = Channels::new(input.shape(), scale, zero, axis)?;
    Ok(match scale.dtype() {
        DType::F32 => dequantize_typed!(input, scale, zero, channels, f32, to_vec_f32, from_f32),
        DType::F64 => dequantize_typed!(input, scale, zero, channels, f64, to_vec_f64, from_f64),
    })
}
