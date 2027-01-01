use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GpuResizeCoordinate {
    HalfPixel = 0,
    PytorchHalfPixel = 1,
    AlignCorners = 2,
    Asymmetric = 3,
    TfHalfPixelForNearest = 4,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GpuResizeNearest {
    RoundPreferFloor = 1,
    RoundPreferCeil = 2,
    Floor = 3,
    Ceil = 4,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuResizeInterpolation {
    Linear,
    Nearest(GpuResizeNearest),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GpuGridInterpolation {
    Bilinear = 0,
    Nearest = 1,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GpuGridPadding {
    Zeros = 0,
    Border = 1,
    Reflection = 2,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuGridOptions {
    pub interpolation: GpuGridInterpolation,
    pub padding: GpuGridPadding,
    pub align_corners: bool,
    pub round_before_padding: bool,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuConvTranspose2dOptions {
    pub groups: usize,
    pub stride: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [[usize; 2]; 2],
    pub output_padding: [usize; 2],
}
const MAX_DIM: usize = 16_384;
fn invalid_shape(s: &str) -> Error {
    Error::InvalidShape(s.into())
}
fn dims(s: &[usize]) -> Result<()> {
    if s.iter().any(|&x| x > MAX_DIM) {
        return Err(invalid_shape("native spatial dimension exceeds 16384"));
    }
    Ok(())
}
fn count(s: &[usize]) -> Result<usize> {
    // Validate all address suffixes even when N=0.
    s.iter()
        .rev()
        .try_fold(1u32, |n, &x| n.checked_mul(x as u32).ok_or(Error::Overflow))
        .map(|x| x as usize)
}
fn input_shape(b: &GpuBuffer, shape: [usize; 4], allow_zero_batch: bool) -> Result<()> {
    dims(&shape)?;
    if shape[1..].contains(&0) || (!allow_zero_batch && shape[0] == 0) || count(&shape)? != b.len()
    {
        return Err(invalid_shape(
            "native spatial NCHW input shape/length mismatch",
        ));
    }
    Ok(())
}
fn check_taps(out: usize, terms: usize, limit: crate::SpatialWorkLimit) -> Result<()> {
    let work = (out as u64)
        .checked_mul(terms as u64)
        .ok_or(Error::Overflow)?;
    if work > limit.max_taps {
        return Err(Error::Limit {
            name: "spatial candidate taps",
            requested: work,
            maximum: limit.max_taps,
        });
    }
    if terms as u64 > crate::SpatialWorkLimit::MAX_TAPS_PER_OUTPUT {
        return Err(Error::Limit {
            name: "spatial taps per output",
            requested: terms as u64,
            maximum: crate::SpatialWorkLimit::MAX_TAPS_PER_OUTPUT,
        });
    }
    Ok(())
}
fn extent(n: usize, k: usize, s: usize, d: usize, pad: [usize; 2], extra: usize) -> Result<usize> {
    if n == 0 || k == 0 || s == 0 || d == 0 || extra >= s.max(d) {
        return Err(invalid_shape(
            "invalid ConvTranspose input/window/output padding",
        ));
    }
    let n = (n - 1)
        .checked_mul(s)
        .and_then(|x| x.checked_add((k - 1).checked_mul(d)?))
        .and_then(|x| x.checked_add(1))
        .and_then(|x| x.checked_add(extra))
        .ok_or(Error::Overflow)?;
    let n = n
        .checked_sub(pad[0].checked_add(pad[1]).ok_or(Error::Overflow)?)
        .ok_or_else(|| invalid_shape("negative ConvTranspose output"))?;
    if n == 0 || n > MAX_DIM {
        return Err(invalid_shape("ConvTranspose output outside 1..=16384"));
    }
    Ok(n)
}
impl VulkanBackend {
    /// Explicit NCHW F32 Resize over extent-derived spatial axes. Integer
    /// rational nearest selection preserves exact half-pixel tie policy.
    /// No implicit antialias, arbitrary scales, ROI, or host fallback.
    pub fn resize2d_buffers(
        &self,
        input: &GpuBuffer,
        shape: [usize; 4],
        output_hw: [usize; 2],
        coordinate: GpuResizeCoordinate,
        interpolation: GpuResizeInterpolation,
        limit: crate::SpatialWorkLimit,
    ) -> Result<(GpuBuffer, [usize; 4])> {
        self.check(input)?;
        input_shape(input, shape, true)?;
        dims(&output_hw)?;
        if output_hw.contains(&0)
            || matches!(interpolation, GpuResizeInterpolation::Linear)
                && coordinate == GpuResizeCoordinate::TfHalfPixelForNearest
        {
            return Err(invalid_shape("invalid Resize output or coordinate mode"));
        }
        let os = [shape[0], shape[1], output_hw[0], output_hw[1]];
        let n = count(&os)?;
        let selector = match interpolation {
            GpuResizeInterpolation::Linear => 0,
            GpuResizeInterpolation::Nearest(x) => x as u32,
        };
        check_taps(n, if selector == 0 { 4 } else { 1 }, limit)?;
        memory::f32_buffer_bytes(n, self.info().max_storage_buffer_range)?;
        if n != 0 {
            Kernel::Resample2d.check_descriptor_limits(&self.ctx)?;
            check_dispatch(
                [groups_for(n as u32, 64), 1, 1],
                self.info().max_compute_work_group_count,
            )?;
            self.require_finite(input, "Resize input")?;
        }
        let out = self.empty_or_output(n)?;
        if n != 0 {
            self.dispatch_allocations(
                Kernel::Resample2d,
                &[&input.allocation, &input.allocation],
                &out,
                &[
                    n as u32,
                    shape[2] as u32,
                    shape[3] as u32,
                    os[2] as u32,
                    os[3] as u32,
                    shape[1] as u32,
                    0,
                    selector,
                    coordinate as u32,
                    0,
                    0,
                ],
                [groups_for(n as u32, 64), 1, 1],
            )?;
            self.require_finite(&out, "Resize output")?;
        }
        Ok((out, os))
    }
    /// Explicit NCHW F32 grid sample, grid [N,Ho,Wo,2]. Coordinates are
    /// bounded to normalized [-16,16], reject nonfinite/large via a native
    /// output validation flag, and do not read back grid payloads.
    pub fn grid_sample2d_buffers(
        &self,
        input: &GpuBuffer,
        grid: &GpuBuffer,
        shape: [usize; 4],
        output_hw: [usize; 2],
        options: GpuGridOptions,
        limit: crate::SpatialWorkLimit,
    ) -> Result<(GpuBuffer, [usize; 4])> {
        self.check(input)?;
        self.check(grid)?;
        input_shape(input, shape, true)?;
        dims(&output_hw)?;
        let gshape = [shape[0], output_hw[0], output_hw[1], 2];
        if grid.len() != count(&gshape)? {
            return Err(invalid_shape("GridSample expects NHW2 grid"));
        }
        let os = [shape[0], shape[1], output_hw[0], output_hw[1]];
        let n = count(&os)?;
        let selector = options.interpolation as u32;
        check_taps(n, if selector == 0 { 4 } else { 1 }, limit)?;
        memory::f32_buffer_bytes(n, self.info().max_storage_buffer_range)?;
        if n != 0 {
            Kernel::Resample2d.check_descriptor_limits(&self.ctx)?;
            check_dispatch(
                [groups_for(n as u32, 64), 1, 1],
                self.info().max_compute_work_group_count,
            )?;
            self.require_finite(input, "GridSample input")?;
        }
        let out = self.empty_or_output(n)?;
        if n != 0 {
            self.dispatch_allocations(
                Kernel::Resample2d,
                &[&input.allocation, &grid.allocation],
                &out,
                &[
                    n as u32,
                    shape[2] as u32,
                    shape[3] as u32,
                    os[2] as u32,
                    os[3] as u32,
                    shape[1] as u32,
                    1,
                    selector,
                    options.padding as u32,
                    u32::from(options.align_corners),
                    u32::from(options.round_before_padding),
                ],
                [groups_for(n as u32, 64), 1, 1],
            )?;
            self.require_finite(
                &out,
                "GridSample output or coordinate outside supported envelope",
            )?;
        }
        Ok((out, os))
    }
    /// Transposed 2D convolution gathers only contributing coordinates into
    /// one output scalar per invocation. ONNX [C_in,C_out/group,K_h,K_w]
    /// weights; no dense expansion, atomics or CPU work.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose2d_buffers(
        &self,
        input: &GpuBuffer,
        weights: &GpuBuffer,
        shape: [usize; 4],
        weight_shape: [usize; 4],
        bias: Option<&GpuBuffer>,
        opt: GpuConvTranspose2dOptions,
        limit: crate::SpatialWorkLimit,
    ) -> Result<(GpuBuffer, [usize; 4])> {
        self.check(input)?;
        self.check(weights)?;
        if let Some(b) = bias {
            self.check(b)?;
        }
        input_shape(input, shape, true)?;
        dims(&weight_shape)?;
        dims(&opt.stride)?;
        dims(&opt.dilation)?;
        dims(&opt.output_padding)?;
        dims(&opt.padding[0])?;
        dims(&opt.padding[1])?;
        if opt.groups == 0
            || !shape[1].is_multiple_of(opt.groups)
            || weight_shape.contains(&0)
            || weight_shape[0] != shape[1]
            || weights.len() != count(&weight_shape)?
        {
            return Err(invalid_shape(
                "invalid ConvTranspose groups or weight shape",
            ));
        }
        let co = weight_shape[1]
            .checked_mul(opt.groups)
            .ok_or(Error::Overflow)?;
        dims(&[co])?;
        if bias.is_some_and(|b| b.len() != co) {
            return Err(invalid_shape("ConvTranspose bias length mismatch"));
        }
        let oh = extent(
            shape[2],
            weight_shape[2],
            opt.stride[0],
            opt.dilation[0],
            opt.padding[0],
            opt.output_padding[0],
        )?;
        let ow = extent(
            shape[3],
            weight_shape[3],
            opt.stride[1],
            opt.dilation[1],
            opt.padding[1],
            opt.output_padding[1],
        )?;
        let os = [shape[0], co, oh, ow];
        let n = count(&os)?;
        let gi = shape[1] / opt.groups;
        let terms = count(&[gi, weight_shape[2], weight_shape[3]])?;
        check_taps(n, terms, limit)?;
        memory::f32_buffer_bytes(n, self.info().max_storage_buffer_range)?;
        let groups = [groups_for(n as u32, 64), 1, 1];
        if n != 0 {
            Kernel::ConvTranspose2d.check_descriptor_limits(&self.ctx)?;
            check_dispatch(groups, self.info().max_compute_work_group_count)?;
        }
        let p = [
            n,
            shape[1],
            shape[2],
            shape[3],
            co,
            oh,
            ow,
            gi,
            weight_shape[1],
            weight_shape[2],
            weight_shape[3],
            opt.stride[0],
            opt.stride[1],
            opt.dilation[0],
            opt.dilation[1],
            opt.padding[0][0],
            opt.padding[1][0],
            usize::from(bias.is_some()),
        ]
        .map(|x| x as u32);
        let out = self.empty_or_output(n)?;
        if n != 0 {
            self.dispatch_allocations(
                Kernel::ConvTranspose2d,
                &[
                    &input.allocation,
                    &weights.allocation,
                    &bias.unwrap_or(input).allocation,
                ],
                &out,
                &p,
                groups,
            )?;
        }
        Ok((out, os))
    }
}
