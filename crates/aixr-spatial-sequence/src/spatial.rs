use crate::util::{finite, native_vec, reserve};
use aixr_autograd::{Tape, Var};
use aixr_core::{Error, Layout, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialLimits {
    pub max_patch_elements: usize,
    pub max_source_elements: usize,
    pub max_groups: usize,
    pub max_output_elements: usize,
}
impl Default for SpatialLimits {
    fn default() -> Self {
        Self {
            max_patch_elements: 16 * 1024 * 1024,
            max_source_elements: 16 * 1024 * 1024,
            max_groups: 4096,
            max_output_elements: 16 * 1024 * 1024,
        }
    }
}
impl SpatialLimits {
    fn patch(self, shape: &[usize]) -> Result<usize> {
        let n = Layout::checked_numel(shape)?;
        if n > self.max_patch_elements {
            return Err(Error::Bounds("unfold patch element limit exceeded".into()));
        }
        Ok(n)
    }
    fn output(self, shape: &[usize]) -> Result<usize> {
        let n = Layout::checked_numel(shape)?;
        if n > self.max_output_elements {
            return Err(Error::Bounds(
                "spatial output element limit exceeded".into(),
            ));
        }
        Ok(n)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window2d {
    pub kernel: [usize; 2],
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    /// Top, bottom, left, right zero/ignored padding depending on operation.
    pub padding: [usize; 4],
}
impl Window2d {
    pub fn output_hw(self, input: [usize; 2]) -> Result<[usize; 2]> {
        if self.kernel.contains(&0) || self.stride.contains(&0) || self.dilation.contains(&0) {
            return Err(Error::InvalidArgument(
                "kernel/stride/dilation must be positive".into(),
            ));
        }
        let axis =
            |size: usize, k: usize, s: usize, d: usize, p0: usize, p1: usize| -> Result<usize> {
                let effective = (k - 1)
                    .checked_mul(d)
                    .and_then(|v| v.checked_add(1))
                    .ok_or(Error::Overflow)?;
                let padded = size
                    .checked_add(p0)
                    .and_then(|v| v.checked_add(p1))
                    .ok_or(Error::Overflow)?;
                if padded < effective {
                    Ok(0)
                } else {
                    ((padded - effective) / s)
                        .checked_add(1)
                        .ok_or(Error::Overflow)
                }
            };
        Ok([
            axis(
                input[0],
                self.kernel[0],
                self.stride[0],
                self.dilation[0],
                self.padding[0],
                self.padding[1],
            )?,
            axis(
                input[1],
                self.kernel[1],
                self.stride[1],
                self.dilation[1],
                self.padding[2],
                self.padding[3],
            )?,
        ])
    }

    fn source(
        self,
        oy: usize,
        ox: usize,
        ky: usize,
        kx: usize,
        input: [usize; 2],
    ) -> Result<Option<(usize, usize)>> {
        let y = oy
            .checked_mul(self.stride[0])
            .and_then(|a| {
                ky.checked_mul(self.dilation[0])
                    .and_then(|b| a.checked_add(b))
            })
            .ok_or(Error::Overflow)?;
        let x = ox
            .checked_mul(self.stride[1])
            .and_then(|a| {
                kx.checked_mul(self.dilation[1])
                    .and_then(|b| a.checked_add(b))
            })
            .ok_or(Error::Overflow)?;
        let (Some(y), Some(x)) = (
            y.checked_sub(self.padding[0]),
            x.checked_sub(self.padding[2]),
        ) else {
            return Ok(None);
        };
        Ok((y < input[0] && x < input[1]).then_some((y, x)))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Conv2dConfig {
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [usize; 4],
    pub groups: usize,
    pub limits: SpatialLimits,
}
impl Default for Conv2dConfig {
    fn default() -> Self {
        Self {
            stride: [1, 1],
            dilation: [1, 1],
            padding: [0; 4],
            groups: 1,
            limits: SpatialLimits::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Conv1dConfig {
    pub stride: usize,
    pub dilation: usize,
    pub padding: [usize; 2],
    pub groups: usize,
    pub limits: SpatialLimits,
}
impl Default for Conv1dConfig {
    fn default() -> Self {
        Self {
            stride: 1,
            dilation: 1,
            padding: [0; 2],
            groups: 1,
            limits: SpatialLimits::default(),
        }
    }
}

#[derive(Debug)]
pub struct UnfoldResult {
    pub patches: Var,
    pub output_hw: [usize; 2],
}

fn input_shape(tape: &Tape, input: &Var) -> Result<[usize; 4]> {
    let x = tape.value(input)?;
    let shape: [usize; 4] = x
        .shape()
        .try_into()
        .map_err(|_| Error::Shape("spatial input must be NCHW rank four".into()))?;
    if shape[1] == 0 {
        return Err(Error::Shape(
            "spatial channel count must be positive".into(),
        ));
    }
    Ok(shape)
}

fn flatten_with_pad(
    tape: &mut Tape,
    input: &Var,
    pad: f64,
    limits: SpatialLimits,
) -> Result<(Var, usize)> {
    let data = tape.value(input)?;
    let n = data.numel();
    let dtype = data.dtype();
    let total = n.checked_add(1).ok_or(Error::Overflow)?;
    if total > limits.max_source_elements {
        return Err(Error::Bounds(
            "spatial padded source element limit exceeded".into(),
        ));
    }
    let contig = tape.contiguous(input)?;
    let flat = tape.reshape(&contig, &[n])?;
    let sentinel = tape.constant(Tensor::full(&[1], dtype, pad)?)?;
    let joined = tape.concat(&[flat, sentinel], 0)?;
    Ok((joined, n))
}

fn flat_index(c: usize, y: usize, x: usize, b: usize, shape: [usize; 4]) -> Result<usize> {
    let [_, channels, height, width] = shape;
    b.checked_mul(channels)
        .and_then(|v| v.checked_add(c))
        .and_then(|v| v.checked_mul(height))
        .and_then(|v| v.checked_add(y))
        .and_then(|v| v.checked_mul(width))
        .and_then(|v| v.checked_add(x))
        .ok_or(Error::Overflow)
}

#[derive(Clone, Copy)]
struct UnfoldPlan {
    shape: [usize; 4],
    window: Window2d,
    hw: [usize; 2],
    channel_start: usize,
    channel_count: usize,
    limits: SpatialLimits,
}
impl UnfoldPlan {
    fn dimensions(self) -> Result<(usize, usize)> {
        let rows = Layout::checked_numel(&[self.shape[0], self.hw[0], self.hw[1]])?;
        let width = Layout::checked_numel(&[
            self.channel_count,
            self.window.kernel[0],
            self.window.kernel[1],
        ])?;
        self.limits.patch(&[rows, width])?;
        Ok((rows, width))
    }
    fn indices(self, sentinel: usize) -> Result<Vec<usize>> {
        let (rows, width) = self.dimensions()?;
        let len = rows.checked_mul(width).ok_or(Error::Overflow)?;
        let mut indices = reserve(len, "unfold gather indices")?;
        let stop = self
            .channel_start
            .checked_add(self.channel_count)
            .ok_or(Error::Overflow)?;
        if stop > self.shape[1] {
            return Err(Error::Bounds("unfold channel group outside input".into()));
        }
        if len == 0 {
            return Ok(indices);
        }
        for b in 0..self.shape[0] {
            for oy in 0..self.hw[0] {
                for ox in 0..self.hw[1] {
                    for c in self.channel_start..stop {
                        for ky in 0..self.window.kernel[0] {
                            for kx in 0..self.window.kernel[1] {
                                let index = match self.window.source(
                                    oy,
                                    ox,
                                    ky,
                                    kx,
                                    [self.shape[2], self.shape[3]],
                                )? {
                                    Some((y, x)) => flat_index(c, y, x, b, self.shape)?,
                                    None => sentinel,
                                };
                                indices.push(index);
                            }
                        }
                    }
                }
            }
        }
        Ok(indices)
    }
    fn gather(self, tape: &mut Tape, source: &Var, sentinel: usize) -> Result<Var> {
        let (rows, width) = self.dimensions()?;
        let indices = self.indices(sentinel)?;
        let selected = tape.index_select(source, 0, &indices)?;
        tape.reshape(&selected, &[rows, width])
    }
}

/// Differentiable zero-padded NCHW im2col. Logical rows are ordered by
/// batch, output-y, output-x; columns by input channel, kernel-y, kernel-x.
/// The gather VJP sums overlapping contributions into the source pixels.
pub fn unfold2d(
    tape: &mut Tape,
    input: &Var,
    window: Window2d,
    limits: SpatialLimits,
) -> Result<UnfoldResult> {
    let shape = input_shape(tape, input)?;
    let hw = window.output_hw([shape[2], shape[3]])?;
    let plan = UnfoldPlan {
        shape,
        window,
        hw,
        channel_start: 0,
        channel_count: shape[1],
        limits,
    };
    plan.dimensions()?;
    let (source, sentinel) = flatten_with_pad(tape, input, 0., limits)?;
    let patches = plan.gather(tape, &source, sentinel)?;
    Ok(UnfoldResult {
        patches,
        output_hw: hw,
    })
}

/// Native differentiable grouped 2D cross-correlation (deep-learning
/// convolution). Input NCHW, weight [out_channels,in_channels/groups,kH,kW],
/// optional bias [out_channels]. No kernel reversal; asymmetric zero padding,
/// dilation and stride are explicit. Materialized patches are bounded.
pub fn conv2d(
    tape: &mut Tape,
    input: &Var,
    weight: &Var,
    bias: Option<&Var>,
    config: Conv2dConfig,
) -> Result<Var> {
    let x = input_shape(tape, input)?;
    let wt = tape.value(weight)?;
    let w: [usize; 4] = wt
        .shape()
        .try_into()
        .map_err(|_| Error::Shape("conv2d weight must be rank four".into()))?;
    if config.groups > config.limits.max_groups {
        return Err(Error::Bounds("convolution group limit exceeded".into()));
    }
    if config.groups == 0
        || w.contains(&0)
        || !x[1].is_multiple_of(config.groups)
        || !w[0].is_multiple_of(config.groups)
        || w[1] != x[1] / config.groups
    {
        return Err(Error::Shape(
            "conv2d channels/groups/kernel mismatch".into(),
        ));
    }
    let dtype = tape.value(input)?.dtype();
    if wt.dtype() != dtype {
        return Err(Error::DType("conv2d weight dtype mismatch".into()));
    }
    if let Some(bias) = bias {
        let b = tape.value(bias)?;
        if b.shape() != [w[0]] || b.dtype() != dtype {
            return Err(Error::Shape("conv2d bias mismatch".into()));
        }
    }
    let window = Window2d {
        kernel: [w[2], w[3]],
        stride: config.stride,
        dilation: config.dilation,
        padding: config.padding,
    };
    let hw = window.output_hw([x[2], x[3]])?;
    config.limits.output(&[x[0], w[0], hw[0], hw[1]])?;
    // Check the aggregate materialized patch volume across all groups,
    // not just one group. The reverse tape retains all group tensors.
    config
        .limits
        .patch(&[x[0], hw[0], hw[1], x[1], w[2], w[3]])?;
    let (source, sentinel) = flatten_with_pad(tape, input, 0., config.limits)?;
    let out_per_group = w[0] / config.groups;
    let mut outputs = reserve(config.groups, "convolution group outputs")?;
    for group in 0..config.groups {
        let channel_start = group.checked_mul(w[1]).ok_or(Error::Overflow)?;
        let plan = UnfoldPlan {
            shape: x,
            window,
            hw,
            channel_start,
            channel_count: w[1],
            limits: config.limits,
        };
        let (_, patch_width) = plan.dimensions()?;
        let patches = plan.gather(tape, &source, sentinel)?;
        let start = group.checked_mul(out_per_group).ok_or(Error::Overflow)?;
        let end = start.checked_add(out_per_group).ok_or(Error::Overflow)?;
        let group_weight = tape.slice(weight, 0, start, end, 1)?;
        let group_weight = tape.contiguous(&group_weight)?;
        let matrix = tape.reshape(&group_weight, &[out_per_group, patch_width])?;
        let matrix = tape.transpose(&matrix, 0, 1)?;
        let values = tape.matmul(&patches, &matrix)?;
        let nhwc = tape.reshape(&values, &[x[0], hw[0], hw[1], out_per_group])?;
        outputs.push(tape.permute(&nhwc, &[0, 3, 1, 2])?);
    }
    let output = if outputs.len() == 1 {
        outputs.remove(0)
    } else {
        tape.concat(&outputs, 1)?
    };
    if let Some(bias) = bias {
        let contiguous = tape.contiguous(bias)?;
        let b = tape.reshape(&contiguous, &[1, w[0], 1, 1])?;
        tape.add(&output, &b)
    } else {
        Ok(output)
    }
}

/// Rank-three [batch,channels,length] temporal convolution.
pub fn conv1d(
    tape: &mut Tape,
    input: &Var,
    weight: &Var,
    bias: Option<&Var>,
    config: Conv1dConfig,
) -> Result<Var> {
    let x: [usize; 3] = tape
        .value(input)?
        .shape()
        .try_into()
        .map_err(|_| Error::Shape("conv1d input rank must be three".into()))?;
    let w: [usize; 3] = tape
        .value(weight)?
        .shape()
        .try_into()
        .map_err(|_| Error::Shape("conv1d weight rank must be three".into()))?;
    let x_contig = tape.contiguous(input)?;
    let w_contig = tape.contiguous(weight)?;
    let x4 = tape.reshape(&x_contig, &[x[0], x[1], 1, x[2]])?;
    let w4 = tape.reshape(&w_contig, &[w[0], w[1], 1, w[2]])?;
    let output = conv2d(
        tape,
        &x4,
        &w4,
        bias,
        Conv2dConfig {
            stride: [1, config.stride],
            dilation: [1, config.dilation],
            padding: [0, 0, config.padding[0], config.padding[1]],
            groups: config.groups,
            limits: config.limits,
        },
    )?;
    let shape = tape.value(&output)?.shape().to_vec();
    let contig = tape.contiguous(&output)?;
    tape.reshape(&contig, &[shape[0], shape[1], shape[3]])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolKind {
    /// Padding is -Inf and does not contribute to finite-input max results.
    /// Fully padded windows are rejected. Ties split gradients equally.
    Max,
    /// Padded values contribute zero, optionally included in the divisor.
    Average { include_padding: bool },
}
#[derive(Debug, Clone, Copy)]
pub struct Pool2dConfig {
    pub window: Window2d,
    pub kind: PoolKind,
    pub limits: SpatialLimits,
}
#[derive(Debug, Clone, Copy)]
pub struct Pool1dConfig {
    pub kernel: usize,
    pub stride: usize,
    pub dilation: usize,
    pub padding: [usize; 2],
    pub kind: PoolKind,
    pub limits: SpatialLimits,
}

/// Native differentiable pooling over each independent NCHW channel.
/// Max uses equal-share tie subgradients from the native tape. Average
/// exclusion counts only in-bounds cells, and rejects fully padded lanes.
pub fn pool2d(tape: &mut Tape, input: &Var, config: Pool2dConfig) -> Result<Var> {
    let shape = input_shape(tape, input)?;
    let hw = config.window.output_hw([shape[2], shape[3]])?;
    let out_shape = [shape[0], shape[1], hw[0], hw[1]];
    let rows = config.limits.output(&out_shape)?;
    let width = Layout::checked_numel(&config.window.kernel)?;
    let patch_len = config.limits.patch(&[rows, width])?;
    let dtype = tape.value(input)?.dtype();
    if config.kind == PoolKind::Max {
        finite(tape.value(input)?, "max pooling input")?;
    }
    let pad = if config.kind == PoolKind::Max {
        f64::NEG_INFINITY
    } else {
        0.
    };
    let (source, sentinel) = flatten_with_pad(tape, input, pad, config.limits)?;
    let mut indices = reserve(patch_len, "pool gather indices")?;
    let mut counts = reserve(rows, "pool valid window counts")?;
    if rows > 0 {
        for b in 0..shape[0] {
            for c in 0..shape[1] {
                for oy in 0..hw[0] {
                    for ox in 0..hw[1] {
                        let mut valid = 0usize;
                        for ky in 0..config.window.kernel[0] {
                            for kx in 0..config.window.kernel[1] {
                                let index = match config.window.source(
                                    oy,
                                    ox,
                                    ky,
                                    kx,
                                    [shape[2], shape[3]],
                                )? {
                                    Some((y, x)) => {
                                        valid += 1;
                                        flat_index(c, y, x, b, shape)?
                                    }
                                    None => sentinel,
                                };
                                indices.push(index);
                            }
                        }
                        if valid == 0
                            && matches!(
                                config.kind,
                                PoolKind::Max
                                    | PoolKind::Average {
                                        include_padding: false
                                    }
                            )
                        {
                            return Err(Error::InvalidArgument(
                                "pooling window contains no in-bounds values".into(),
                            ));
                        }
                        counts.push(valid as f64);
                    }
                }
            }
        }
    }
    let selected = tape.index_select(&source, 0, &indices)?;
    let patches = tape.reshape(&selected, &[rows, width])?;
    let reduced = match config.kind {
        PoolKind::Max => tape.max(&patches, &[1], false)?,
        PoolKind::Average {
            include_padding: true,
        } => tape.mean(&patches, &[1], false)?,
        PoolKind::Average {
            include_padding: false,
        } => {
            let sum = tape.sum(&patches, &[1], false)?;
            let count = tape.constant(native_vec(counts, &[rows], dtype)?)?;
            tape.div(&sum, &count)?
        }
    };
    tape.reshape(&reduced, &out_shape)
}

/// Rank-three temporal pooling with the same window and padding semantics.
pub fn pool1d(tape: &mut Tape, input: &Var, config: Pool1dConfig) -> Result<Var> {
    let x: [usize; 3] = tape
        .value(input)?
        .shape()
        .try_into()
        .map_err(|_| Error::Shape("pool1d requires rank-three input".into()))?;
    let contig = tape.contiguous(input)?;
    let x4 = tape.reshape(&contig, &[x[0], x[1], 1, x[2]])?;
    let output = pool2d(
        tape,
        &x4,
        Pool2dConfig {
            window: Window2d {
                kernel: [1, config.kernel],
                stride: [1, config.stride],
                dilation: [1, config.dilation],
                padding: [0, 0, config.padding[0], config.padding[1]],
            },
            kind: config.kind,
            limits: config.limits,
        },
    )?;
    let shape = tape.value(&output)?.shape().to_vec();
    tape.reshape(&output, &[shape[0], shape[1], shape[3]])
}
