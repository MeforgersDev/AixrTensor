use crate::{Error, Result};
pub use aixr_core::ops::{Conv2dOptions, Pool2dOptions};

/// Limit the worst-case number of kernel taps (including padded positions)
/// visited by a single spatial operation. A separate fixed per-output cap
/// prevents an individual shader invocation from executing unbounded loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatialWorkLimit {
    pub max_taps: u64,
}
impl SpatialWorkLimit {
    pub const DEFAULT: Self = Self {
        max_taps: 100_000_000,
    };
    pub const MAX_TAPS_PER_OUTPUT: u64 = 1_048_576;
}
impl Default for SpatialWorkLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolKind {
    Maximum,
    Average,
}

fn dim(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Overflow)
}
fn count(shape: [u32; 4]) -> Result<usize> {
    // Validate suffix address products even for zero batches/channels.
    shape
        .into_iter()
        .rev()
        .try_fold(1u32, |n, v| n.checked_mul(v).ok_or(Error::Overflow))
        .map(|v| v as usize)
}
fn shape32(shape: [usize; 4]) -> Result<[u32; 4]> {
    Ok([
        dim(shape[0])?,
        dim(shape[1])?,
        dim(shape[2])?,
        dim(shape[3])?,
    ])
}
fn shape_usize(shape: [u32; 4]) -> [usize; 4] {
    shape.map(|v| v as usize)
}
fn check_count(shape: [u32; 4], actual: usize, name: &str) -> Result<()> {
    let expected = count(shape)?;
    if actual != expected {
        return Err(Error::InvalidShape(format!(
            "{name} len {actual}, expected {expected}"
        )));
    }
    Ok(())
}
fn extent(input: u32, kernel: u32, stride: u32, dilation: u32, pad: [u32; 2]) -> Result<u32> {
    if kernel == 0 || stride == 0 || dilation == 0 {
        return Err(Error::InvalidShape(
            "kernel, stride and dilation must be positive".into(),
        ));
    }
    let effective = (kernel - 1)
        .checked_mul(dilation)
        .and_then(|v| v.checked_add(1))
        .ok_or(Error::Overflow)?;
    let padded = input
        .checked_add(pad[0])
        .and_then(|v| v.checked_add(pad[1]))
        .ok_or(Error::Overflow)?;
    // Any output/kernel sampling coordinate is at most padded-1, hence
    // shader (output*stride+kernel*dilation) cannot overflow u32.
    if padded < effective {
        Ok(0)
    } else {
        ((padded - effective) / stride)
            .checked_add(1)
            .ok_or(Error::Overflow)
    }
}
struct Window {
    kernel: [u32; 2],
    stride: [u32; 2],
    dilation: [u32; 2],
    pad: [[u32; 2]; 2],
}
impl Window {
    fn new(
        kernel: [usize; 2],
        stride: [usize; 2],
        dilation: [usize; 2],
        pad: [[usize; 2]; 2],
    ) -> Result<Self> {
        Ok(Self {
            kernel: [dim(kernel[0])?, dim(kernel[1])?],
            stride: [dim(stride[0])?, dim(stride[1])?],
            dilation: [dim(dilation[0])?, dim(dilation[1])?],
            pad: [
                [dim(pad[0][0])?, dim(pad[0][1])?],
                [dim(pad[1][0])?, dim(pad[1][1])?],
            ],
        })
    }
    fn output_hw(&self, input: [u32; 4]) -> Result<[u32; 2]> {
        Ok([
            extent(
                input[2],
                self.kernel[0],
                self.stride[0],
                self.dilation[0],
                self.pad[0],
            )?,
            extent(
                input[3],
                self.kernel[1],
                self.stride[1],
                self.dilation[1],
                self.pad[1],
            )?,
        ])
    }
    fn taps(&self, channels: u32, outputs: usize, limit: SpatialWorkLimit) -> Result<()> {
        // Empty output performs no work and never reads a kernel tap.
        if outputs == 0 {
            return Ok(());
        }
        let per = u64::from(self.kernel[0])
            .checked_mul(u64::from(self.kernel[1]))
            .and_then(|v| v.checked_mul(u64::from(channels)))
            .ok_or(Error::Overflow)?;
        let maximum = SpatialWorkLimit::MAX_TAPS_PER_OUTPUT;
        if per > maximum {
            return Err(Error::Limit {
                name: "spatial taps per output",
                requested: per,
                maximum,
            });
        }
        let total = per.checked_mul(outputs as u64).ok_or(Error::Overflow)?;
        if total > limit.max_taps {
            return Err(Error::Limit {
                name: "spatial tap budget",
                requested: total,
                maximum: limit.max_taps,
            });
        }
        Ok(())
    }
    fn parameters(&self) -> [u32; 8] {
        [
            self.kernel[0],
            self.kernel[1],
            self.stride[0],
            self.stride[1],
            self.dilation[0],
            self.dilation[1],
            self.pad[0][0],
            self.pad[1][0],
        ]
    }
}
pub(crate) struct ConvPlan {
    pub(crate) output_shape: [usize; 4],
    pub(crate) output_count: usize,
    pub(crate) params: [u32; 20],
}
impl ConvPlan {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        input_shape: [usize; 4],
        weight_shape: [usize; 4],
        input_len: usize,
        weight_len: usize,
        bias_len: Option<usize>,
        options: Conv2dOptions,
        limit: SpatialWorkLimit,
    ) -> Result<Self> {
        let input = shape32(input_shape)?;
        let weights = shape32(weight_shape)?;
        check_count(input, input_len, "conv2d input")?;
        check_count(weights, weight_len, "conv2d weights")?;
        let groups = dim(options.groups)?;
        if groups == 0
            || input[1] == 0
            || weights[0] == 0
            || input[1] % groups != 0
            || weights[0] % groups != 0
            || weights[1] != input[1] / groups
        {
            return Err(Error::InvalidShape(
                "invalid conv2d groups/channel counts".into(),
            ));
        }
        if bias_len.is_some_and(|n| n != weights[0] as usize) {
            return Err(Error::InvalidShape(
                "conv2d bias length differs from output channels".into(),
            ));
        }
        let window = Window::new(
            [weight_shape[2], weight_shape[3]],
            options.stride,
            options.dilation,
            options.padding,
        )?;
        let hw = window.output_hw(input)?;
        let output = [input[0], weights[0], hw[0], hw[1]];
        let output_count = count(output)?;
        window.taps(weights[1], output_count, limit)?;
        let mut params = [0; 20];
        params[..9].copy_from_slice(&[
            output_count as u32,
            input[1],
            input[2],
            input[3],
            weights[0],
            hw[0],
            hw[1],
            weights[1],
            weights[0] / groups,
        ]);
        params[9..17].copy_from_slice(&window.parameters());
        params[17] = u32::from(bias_len.is_some());
        Ok(Self {
            output_shape: shape_usize(output),
            output_count,
            params,
        })
    }
}
pub(crate) struct PoolPlan {
    pub(crate) output_shape: [usize; 4],
    pub(crate) output_count: usize,
    pub(crate) params: [u32; 16],
}
impl PoolPlan {
    pub(crate) fn new(
        input_shape: [usize; 4],
        input_len: usize,
        options: Pool2dOptions,
        kind: PoolKind,
        limit: SpatialWorkLimit,
    ) -> Result<Self> {
        let input = shape32(input_shape)?;
        check_count(input, input_len, "pool2d input")?;
        let window = Window::new(
            options.kernel,
            options.stride,
            options.dilation,
            options.padding,
        )?;
        let hw = window.output_hw(input)?;
        let output = [input[0], input[1], hw[0], hw[1]];
        let output_count = count(output)?;
        window.taps(1, output_count, limit)?;
        let mut params = [0; 16];
        params[..6].copy_from_slice(&[
            output_count as u32,
            input[1],
            input[2],
            input[3],
            hw[0],
            hw[1],
        ]);
        params[6..14].copy_from_slice(&window.parameters());
        params[14] = u32::from(kind == PoolKind::Average);
        params[15] = u32::from(options.count_include_pad);
        Ok(Self {
            output_shape: shape_usize(output),
            output_count,
            params,
        })
    }
}

/// The same checked shape/work plan consumed by actual native Conv2D. No
/// device context, allocations or dispatch. Adapter-specific range and
/// dispatch admission remain checks of the execution path.
#[allow(clippy::too_many_arguments)]
pub fn preflight_conv2d(
    input_shape: [usize; 4],
    weight_shape: [usize; 4],
    input_len: usize,
    weight_len: usize,
    bias_len: Option<usize>,
    options: Conv2dOptions,
    limit: SpatialWorkLimit,
) -> Result<[usize; 4]> {
    Ok(ConvPlan::new(
        input_shape,
        weight_shape,
        input_len,
        weight_len,
        bias_len,
        options,
        limit,
    )?
    .output_shape)
}
/// Same host-only checked plan used by native pool execution.
pub fn preflight_pool2d(
    shape: [usize; 4],
    input_len: usize,
    options: Pool2dOptions,
    kind: PoolKind,
    limit: SpatialWorkLimit,
) -> Result<[usize; 4]> {
    Ok(PoolPlan::new(shape, input_len, options, kind, limit)?.output_shape)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shape_extent_groups_and_work_budget() {
        assert_eq!(extent(5, 3, 2, 2, [2, 1]).unwrap(), 2);
        assert_eq!(extent(2, 3, 1, 1, [0, 0]).unwrap(), 0);
        assert!(extent(u32::MAX, 1, 1, 1, [1, 0]).is_err());
        let options = Conv2dOptions {
            groups: 2,
            ..Default::default()
        };
        let p = ConvPlan::new(
            [1, 4, 3, 5],
            [6, 2, 2, 3],
            60,
            72,
            Some(6),
            options,
            SpatialWorkLimit::DEFAULT,
        )
        .unwrap();
        assert_eq!(p.output_shape, [1, 6, 2, 3]);
        assert_eq!(p.output_count, 36);
        assert!(matches!(
            ConvPlan::new(
                [1, 4, 3, 5],
                [6, 2, 2, 3],
                60,
                72,
                Some(6),
                options,
                SpatialWorkLimit { max_taps: 431 }
            ),
            Err(Error::Limit {
                name: "spatial tap budget",
                ..
            })
        ));
        assert!(ConvPlan::new(
            [1, 4, 3, 5],
            [6, 1, 2, 3],
            60,
            36,
            None,
            options,
            SpatialWorkLimit::DEFAULT
        )
        .is_err());
        let p = PoolPlan::new(
            [2, 0, 4, 4],
            0,
            Pool2dOptions::default(),
            PoolKind::Average,
            SpatialWorkLimit { max_taps: 0 },
        )
        .unwrap();
        assert_eq!(p.output_shape, [2, 0, 2, 2]);
    }
}
