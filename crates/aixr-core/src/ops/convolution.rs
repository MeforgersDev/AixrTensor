//! Native NCHW convolutions and pooling. Kernels are deterministic reference
//! CPU paths: no image-to-column temporary or hidden backend transfer.

use super::*;

/// Spatial parameters for NCHW convolution. Padding is
/// [[top, bottom], [left, right]], stride/dilation are [height, width].
#[derive(Clone, Copy, Debug)]
pub struct Conv2dOptions {
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [[usize; 2]; 2],
    pub groups: usize,
}
impl Default for Conv2dOptions {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            dilation: [1, 1],
            padding: [[0, 0], [0, 0]],
            groups: 1,
        }
    }
}

fn spatial_extent(
    input: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    pad: [usize; 2],
) -> Result<usize> {
    if kernel == 0 || stride == 0 || dilation == 0 {
        return Err(Error::InvalidArgument(
            "kernel, stride and dilation must be positive".into(),
        ));
    }
    let effective = checked_add(checked_product(kernel - 1, dilation)?, 1)?;
    let padded = checked_add(checked_add(input, pad[0])?, pad[1])?;
    if padded < effective {
        Ok(0)
    } else {
        checked_add((padded - effective) / stride, 1)
    }
}

/// Translate a padded output/kernel coordinate to a valid input coordinate.
/// Out-of-image coordinates represent explicit zero padding.
fn sample_coordinate(
    output: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    pad_before: usize,
    input: usize,
) -> Option<usize> {
    output
        .checked_mul(stride)?
        .checked_add(kernel.checked_mul(dilation)?)?
        .checked_sub(pad_before)
        .filter(|&coordinate| coordinate < input)
}

#[derive(Clone, Copy)]
struct ConvShape {
    batch: usize,
    input_channels: usize,
    input_height: usize,
    input_width: usize,
    output_channels: usize,
    kernel_height: usize,
    kernel_width: usize,
    group_inputs: usize,
    group_outputs: usize,
    output_height: usize,
    output_width: usize,
}

fn conv_shape(
    a: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: Conv2dOptions,
) -> Result<ConvShape> {
    if a.shape().len() != 4 || weight.shape().len() != 4 {
        return Err(Error::Shape(
            "conv2d requires NCHW input and OIHW weights".into(),
        ));
    }
    let [batch, input_channels, input_height, input_width]: [usize; 4] =
        a.shape().try_into().unwrap();
    let [output_channels, group_inputs, kernel_height, kernel_width]: [usize; 4] =
        weight.shape().try_into().unwrap();
    if options.groups == 0
        || input_channels == 0
        || output_channels == 0
        || input_channels % options.groups != 0
        || output_channels % options.groups != 0
        || group_inputs != input_channels / options.groups
    {
        return Err(Error::Shape("invalid conv2d group/channel counts".into()));
    }
    if let Some(b) = bias {
        if b.shape() != [output_channels] {
            return Err(Error::Shape(
                "conv2d bias must have shape [out_channels]".into(),
            ));
        }
    }
    let output_height = spatial_extent(
        input_height,
        kernel_height,
        options.stride[0],
        options.dilation[0],
        options.padding[0],
    )?;
    let output_width = spatial_extent(
        input_width,
        kernel_width,
        options.stride[1],
        options.dilation[1],
        options.padding[1],
    )?;
    Ok(ConvShape {
        batch,
        input_channels,
        input_height,
        input_width,
        output_channels,
        kernel_height,
        kernel_width,
        group_inputs,
        group_outputs: output_channels / options.groups,
        output_height,
        output_width,
    })
}

fn conv_typed<T: Float>(
    a: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: Conv2dOptions,
    shape: ConvShape,
) -> Result<Tensor> {
    let output_shape = [
        shape.batch,
        shape.output_channels,
        shape.output_height,
        shape.output_width,
    ];
    let n = checked_numel(&output_shape)?;
    let mut output = reserve(n)?;
    if n == 0 {
        return T::tensor(output, &output_shape);
    }
    let source = T::read(a)?;
    let weights = T::read(weight)?;
    let bias = bias.map(T::read).transpose()?;
    for batch in 0..shape.batch {
        for oc in 0..shape.output_channels {
            let first_input_channel = (oc / shape.group_outputs) * shape.group_inputs;
            for oy in 0..shape.output_height {
                for ox in 0..shape.output_width {
                    let mut sum = T::ZERO;
                    for ic in 0..shape.group_inputs {
                        for ky in 0..shape.kernel_height {
                            let Some(y) = sample_coordinate(
                                oy,
                                ky,
                                options.stride[0],
                                options.dilation[0],
                                options.padding[0][0],
                                shape.input_height,
                            ) else {
                                continue;
                            };
                            for kx in 0..shape.kernel_width {
                                let Some(x) = sample_coordinate(
                                    ox,
                                    kx,
                                    options.stride[1],
                                    options.dilation[1],
                                    options.padding[1][0],
                                    shape.input_width,
                                ) else {
                                    continue;
                                };
                                let src =
                                    (((batch * shape.input_channels + first_input_channel + ic)
                                        * shape.input_height
                                        + y)
                                        * shape.input_width)
                                        + x;
                                let w = (((oc * shape.group_inputs + ic) * shape.kernel_height
                                    + ky)
                                    * shape.kernel_width)
                                    + kx;
                                sum = sum + source[src] * weights[w];
                            }
                        }
                    }
                    if let Some(ref b) = bias {
                        sum = sum + b[oc];
                    }
                    output.push(sum);
                }
            }
        }
    }
    T::tensor(output, &output_shape)
}

/// NCHW grouped 2D cross-correlation (deep-learning convolution).
/// Weights have [out_channels, in_channels/groups, kernel_h, kernel_w].
/// Uses zero padding, arbitrary asymmetric pads, stride and dilation.
/// Padding samples are omitted from arithmetic, so a nonfinite weight
/// outside the valid input is not multiplied by a conceptual zero.
pub fn conv2d(
    a: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    options: Conv2dOptions,
) -> Result<Tensor> {
    let shape = conv_shape(a, weight, bias, options)?;
    let dtype = if bias.is_some_and(|b| b.dtype() == DType::F64) {
        DType::F64
    } else {
        promoted(a, weight)
    };
    match dtype {
        DType::F32 => conv_typed::<f32>(a, weight, bias, options, shape),
        DType::F64 => conv_typed::<f64>(a, weight, bias, options, shape),
    }
}

/// Spatial pooling parameters. Average pooling can optionally include
/// conceptual padded zeros in its divisor.
#[derive(Clone, Copy, Debug)]
pub struct Pool2dOptions {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [[usize; 2]; 2],
    pub count_include_pad: bool,
}
impl Default for Pool2dOptions {
    fn default() -> Self {
        Self {
            kernel: [2, 2],
            stride: [2, 2],
            dilation: [1, 1],
            padding: [[0, 0], [0, 0]],
            count_include_pad: false,
        }
    }
}
fn pool_shape(a: &Tensor, options: Pool2dOptions) -> Result<[usize; 4]> {
    if a.shape().len() != 4 {
        return Err(Error::Shape("pool2d requires NCHW rank 4".into()));
    }
    Ok([
        a.shape()[0],
        a.shape()[1],
        spatial_extent(
            a.shape()[2],
            options.kernel[0],
            options.stride[0],
            options.dilation[0],
            options.padding[0],
        )?,
        spatial_extent(
            a.shape()[3],
            options.kernel[1],
            options.stride[1],
            options.dilation[1],
            options.padding[1],
        )?,
    ])
}
fn pool_typed<T: Float>(
    a: &Tensor,
    options: Pool2dOptions,
    shape: [usize; 4],
    average: bool,
) -> Result<Tensor> {
    let n = checked_numel(&shape)?;
    let mut output = reserve(n)?;
    if n == 0 {
        return T::tensor(output, &shape);
    }
    let full_count = checked_product(options.kernel[0], options.kernel[1])?;
    let source = T::read(a)?;
    let input_height = a.shape()[2];
    let input_width = a.shape()[3];
    for batch in 0..shape[0] {
        for channel in 0..shape[1] {
            for oy in 0..shape[2] {
                for ox in 0..shape[3] {
                    let mut value = if average { T::ZERO } else { T::NEG_INF };
                    let mut valid = 0usize;
                    for ky in 0..options.kernel[0] {
                        let Some(y) = sample_coordinate(
                            oy,
                            ky,
                            options.stride[0],
                            options.dilation[0],
                            options.padding[0][0],
                            input_height,
                        ) else {
                            continue;
                        };
                        for kx in 0..options.kernel[1] {
                            let Some(x) = sample_coordinate(
                                ox,
                                kx,
                                options.stride[1],
                                options.dilation[1],
                                options.padding[1][0],
                                input_width,
                            ) else {
                                continue;
                            };
                            let index =
                                ((batch * shape[1] + channel) * input_height + y) * input_width + x;
                            let sample = source[index];
                            value = if average {
                                value + sample
                            } else {
                                max_value(value, sample)
                            };
                            valid += 1;
                        }
                    }
                    if average {
                        let divisor = if options.count_include_pad {
                            full_count
                        } else {
                            valid
                        };
                        value = if divisor == 0 {
                            T::NAN
                        } else {
                            value / T::from_usize(divisor)
                        };
                    }
                    output.push(value);
                }
            }
        }
    }
    T::tensor(output, &shape)
}
/// NCHW max pool; completely padded windows produce -Inf, NaN input
/// propagates, and count_include_pad only affects average pooling.
pub fn max_pool2d(a: &Tensor, options: Pool2dOptions) -> Result<Tensor> {
    let shape = pool_shape(a, options)?;
    match a.dtype() {
        DType::F32 => pool_typed::<f32>(a, options, shape, false),
        DType::F64 => pool_typed::<f64>(a, options, shape, false),
    }
}
/// NCHW average pool. With count_include_pad=false, a completely padded
/// window yields NaN; with count_include_pad=true, it yields zero.
pub fn avg_pool2d(a: &Tensor, options: Pool2dOptions) -> Result<Tensor> {
    let shape = pool_shape(a, options)?;
    match a.dtype() {
        DType::F32 => pool_typed::<f32>(a, options, shape, true),
        DType::F64 => pool_typed::<f64>(a, options, shape, true),
    }
}
