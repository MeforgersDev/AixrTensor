//! Native NCHW CPU sampling with explicit coordinate conventions, padding,
//! deterministic interpolation, and analytic scatter/grid adjoints. F64
//! accumulation for both supported storage dtypes is deliberate; results
//! are cast back to the original dtype after checking representability.
use crate::util::reserve;
use aixr_core::{DType, Error, Layout, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridInterpolation {
    Bilinear,
    Nearest,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridPadding {
    Zeros,
    Border,
    Reflection,
}
/// Nearest ties at reflected half-integer boundaries differ between
/// source ecosystems. PadThenRound is PyTorch-style; RoundThenPad follows
/// ONNX Runtime's original-coordinate nearest selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridNearestConvention {
    PadThenRound,
    RoundThenPad,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridSample2dConfig {
    pub interpolation: GridInterpolation,
    pub padding: GridPadding,
    pub align_corners: bool,
    pub nearest_convention: GridNearestConvention,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeCoordinate {
    HalfPixel,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
    TfHalfPixelForNearest,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeNearest {
    RoundPreferFloor,
    RoundPreferCeil,
    Floor,
    Ceil,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeInterpolation {
    Linear,
    Nearest(ResizeNearest),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resize2dConfig {
    pub output_hw: [usize; 2],
    pub coordinate: ResizeCoordinate,
    pub interpolation: ResizeInterpolation,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResampleLimits {
    pub max_input_elements: usize,
    pub max_output_elements: usize,
    pub max_grid_points: usize,
    pub max_stencil_terms: usize,
    pub max_temporary_bytes: usize,
}
impl Default for ResampleLimits {
    fn default() -> Self {
        Self {
            max_input_elements: 16 * 1024 * 1024,
            max_output_elements: 16 * 1024 * 1024,
            max_grid_points: 4 * 1024 * 1024,
            max_stencil_terms: 64 * 1024 * 1024,
            max_temporary_bytes: 512 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResampleReport {
    pub input_shape: [usize; 4],
    pub output_shape: [usize; 4],
    pub grid_points: usize,
    pub candidate_terms: usize,
    pub stencil_bytes: usize,
    pub active_terms: usize,
}
#[derive(Debug, Clone, Copy)]
struct Stencil {
    // Pixel offsets within one input channel. None denotes zero padding.
    indices: [Option<usize>; 4],
    weights: [f64; 4],
    dx: [f64; 4],
    dy: [f64; 4],
    terms: usize,
}
#[derive(Debug, Clone)]
pub struct ResamplePlan2d {
    report: ResampleReport,
    stencils: Vec<Stencil>,
    grid_gradient: bool,
    dtype: DType,
    limits: ResampleLimits,
}
pub struct ResampleBackward {
    pub input_gradient: Tensor,
    /// Present for grid sampling; derivatives with respect to normalized
    /// input grid coordinates, shape [N, Ho, Wo, 2] with x,y ordering.
    pub grid_gradient: Option<Tensor>,
}
fn invalid(s: &str) -> Error {
    Error::InvalidArgument(s.into())
}
fn bound(s: &str) -> Error {
    Error::Bounds(s.into())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn cap(actual: usize, maximum: usize, message: &str) -> Result<usize> {
    if actual > maximum {
        Err(bound(message))
    } else {
        Ok(actual)
    }
}
fn shape4(input: &Tensor) -> Result<[usize; 4]> {
    let s: [usize; 4] = input
        .shape()
        .try_into()
        .map_err(|_| invalid("resample input must be NCHW rank 4"))?;
    if s.contains(&0) || s.iter().any(|&n| n > 1 << 26) {
        return Err(invalid(
            "resample positive input dimensions limited to 2^26",
        ));
    }
    Ok(s)
}
fn zeros(n: usize, msg: &str) -> Result<Vec<f64>> {
    let mut v = reserve(n, msg)?;
    v.resize(n, 0.);
    Ok(v)
}
fn finite_vec(input: &Tensor) -> Result<Vec<f64>> {
    let x = input.to_vec_f64()?;
    if x.iter().any(|v| !v.is_finite()) {
        return Err(invalid("resample requires finite values"));
    }
    Ok(x)
}
fn native(data: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Tensor> {
    if data
        .iter()
        .any(|v| !v.is_finite() || (dtype == DType::F32 && !(*v as f32).is_finite()))
    {
        return Err(invalid("nonfinite resample output or gradient"));
    }
    match dtype {
        DType::F64 => Tensor::from_f64(data, shape),
        DType::F32 => {
            let mut out = reserve(data.len(), "resample F32")?;
            out.extend(data.into_iter().map(|v| v as f32));
            Tensor::from_f32(out, shape)
        }
    }
}
fn normalized(value: f64, size: usize, align: bool) -> Result<(f64, f64)> {
    // Coordinates far outside the exact fractional-integer range cannot
    // provide trustworthy nearest/reflection semantics. Reject explicitly.
    if !value.is_finite() || value.abs() > 1e9 {
        return Err(invalid(
            "grid coordinate nonfinite or absolute value exceeds 1e9",
        ));
    }
    let scale = if align {
        (size - 1) as f64 / 2.
    } else {
        size as f64 / 2.
    };
    let x = if align {
        (value + 1.) * scale
    } else {
        (value + 1.) * scale - 0.5
    };
    if !x.is_finite() || x.abs() > (1u64 << 52) as f64 {
        return Err(invalid(
            "grid pixel coordinate exceeds exact integer envelope",
        ));
    }
    Ok((x, scale))
}
fn clip(x: f64, size: usize) -> (f64, f64) {
    let hi = (size - 1) as f64;
    if x <= 0. {
        (0., 0.)
    } else if x >= hi {
        (hi, 0.)
    } else {
        (x, 1.)
    }
}
fn pad(x: f64, size: usize, padding: GridPadding, align: bool) -> (f64, f64) {
    match padding {
        GridPadding::Zeros => (x, 1.),
        GridPadding::Border => clip(x, size),
        GridPadding::Reflection => {
            // Reflection interval is [0,size-1] for aligned corner centers,
            // [-1/2,size-1/2] otherwise; after reflection, clip to centers.
            let (lo, hi) = if align {
                (0., (size - 1) as f64)
            } else {
                (-0.5, size as f64 - 0.5)
            };
            let span = hi - lo;
            if span == 0. {
                return (0., 0.);
            }
            let r = (x - lo).rem_euclid(2. * span);
            let (v, sign) = if r <= span {
                (lo + r, 1.)
            } else {
                (hi - (r - span), -1.)
            };
            let (v, derivative) = clip(v, size);
            (v, derivative * sign)
        }
    }
}
fn pixel(x: i64, y: i64, h: usize, w: usize) -> Option<usize> {
    let x = usize::try_from(x).ok()?;
    let y = usize::try_from(y).ok()?;
    if x < w && y < h {
        Some(y * w + x)
    } else {
        None
    }
}
#[derive(Clone, Copy)]
enum StencilMode {
    Linear,
    Nearest(ResizeNearest),
}
fn nearest(x: f64, mode: ResizeNearest) -> f64 {
    match mode {
        ResizeNearest::RoundPreferFloor => {
            let floor = x.floor();
            if x - floor <= 0.5 {
                floor
            } else {
                floor + 1.
            }
        }
        ResizeNearest::RoundPreferCeil => {
            let floor = x.floor();
            if x - floor < 0.5 {
                floor
            } else {
                floor + 1.
            }
        }
        ResizeNearest::Floor => x.floor(),
        ResizeNearest::Ceil => x.ceil(),
    }
}
fn linear(x: f64, y: f64, dx: f64, dy: f64, h: usize, w: usize) -> Stencil {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let tx = x - ix as f64;
    let ty = y - iy as f64;
    Stencil {
        indices: [
            pixel(ix, iy, h, w),
            pixel(ix + 1, iy, h, w),
            pixel(ix, iy + 1, h, w),
            pixel(ix + 1, iy + 1, h, w),
        ],
        weights: [
            (1. - tx) * (1. - ty),
            tx * (1. - ty),
            (1. - tx) * ty,
            tx * ty,
        ],
        dx: [-(1. - ty) * dx, (1. - ty) * dx, -ty * dx, ty * dx],
        dy: [-(1. - tx) * dy, -tx * dy, (1. - tx) * dy, tx * dy],
        terms: 4,
    }
}
fn single(x: f64, y: f64, h: usize, w: usize) -> Stencil {
    Stencil {
        indices: [pixel(x as i64, y as i64, h, w), None, None, None],
        weights: [1., 0., 0., 0.],
        dx: [0.; 4],
        dy: [0.; 4],
        terms: 1,
    }
}
fn resize_coordinate(i: usize, input: usize, output: usize, mode: ResizeCoordinate) -> f64 {
    let ratio = input as f64 / output as f64;
    match mode {
        ResizeCoordinate::HalfPixel => (i as f64 + 0.5) * ratio - 0.5,
        ResizeCoordinate::PytorchHalfPixel => {
            if output > 1 {
                (i as f64 + 0.5) * ratio - 0.5
            } else {
                0.
            }
        }
        ResizeCoordinate::AlignCorners => {
            if output > 1 {
                i as f64 * (input - 1) as f64 / (output - 1) as f64
            } else {
                0.
            }
        }
        ResizeCoordinate::Asymmetric => i as f64 * ratio,
        ResizeCoordinate::TfHalfPixelForNearest => (i as f64 + 0.5) * ratio,
    }
}
impl ResamplePlan2d {
    fn admission(
        input: [usize; 4],
        output_hw: [usize; 2],
        terms: usize,
        limits: ResampleLimits,
    ) -> Result<ResampleReport> {
        if output_hw.iter().any(|&x| x > 1 << 26) {
            return Err(invalid("resample output dimension exceeds 2^26"));
        }
        let output = [input[0], input[1], output_hw[0], output_hw[1]];
        let grid_points = cap(
            mul(input[0], mul(output_hw[0], output_hw[1])?)?,
            limits.max_grid_points,
            "resample grid cap",
        )?;
        cap(
            Layout::checked_numel(&input)?,
            limits.max_input_elements,
            "resample input cap",
        )?;
        let out_count = cap(
            Layout::checked_numel(&output)?,
            limits.max_output_elements,
            "resample output cap",
        )?;
        let candidate_terms = cap(
            mul(out_count, terms)?,
            limits.max_stencil_terms,
            "resample stencil work cap",
        )?;
        let stencil_bytes = cap(
            mul(grid_points, std::mem::size_of::<Stencil>())?,
            limits.max_temporary_bytes,
            "resample plan byte cap",
        )?;
        Ok(ResampleReport {
            input_shape: input,
            output_shape: output,
            grid_points,
            candidate_terms,
            stencil_bytes,
            active_terms: 0,
        })
    }
    /// Grid shape [N,Ho,Wo,2], normalized x/y coordinates, same native
    /// dtype as input. Prepared stencils are reusable across identical
    /// input geometry; plan retains no input data or pointer.
    pub fn grid(
        input: &Tensor,
        grid: &Tensor,
        config: GridSample2dConfig,
        limits: ResampleLimits,
    ) -> Result<Self> {
        let shape = shape4(input)?;
        if grid.rank() != 4
            || grid.shape()[0] != shape[0]
            || grid.shape()[3] != 2
            || grid.dtype() != input.dtype()
        {
            return Err(invalid("grid shape/dtype mismatch: expected NHW2"));
        }
        let hw = [grid.shape()[1], grid.shape()[2]];
        let terms = if config.interpolation == GridInterpolation::Nearest {
            1
        } else {
            4
        };
        let mut report = Self::admission(shape, hw, terms, limits)?;
        cap(
            add(report.stencil_bytes, mul(grid.numel(), 8)?)?,
            limits.max_temporary_bytes,
            "resample grid planning bytes",
        )?;
        let grid = finite_vec(grid)?;
        let mut stencils = reserve(report.grid_points, "grid stencils")?;
        let (h, w) = (shape[2], shape[3]);
        for xy in grid.as_chunks::<2>().0 {
            let (mut x, sx) = normalized(xy[0], w, config.align_corners)?;
            let (mut y, sy) = normalized(xy[1], h, config.align_corners)?;
            if config.interpolation == GridInterpolation::Nearest && input.dtype() == DType::F32 {
                let source = |value: f64, size: usize| -> f64 {
                    let v = value as f32;
                    if config.align_corners {
                        f64::from((v + 1.) / 2. * (size - 1) as f32)
                    } else if config.nearest_convention == GridNearestConvention::RoundThenPad {
                        f64::from(((v + 1.) * size as f32 - 1.) / 2.)
                    } else {
                        f64::from((v + 1.) / 2. * size as f32 - 0.5)
                    }
                };
                x = source(xy[0], w);
                y = source(xy[1], h);
            }
            let round_before = config.interpolation == GridInterpolation::Nearest
                && config.nearest_convention == GridNearestConvention::RoundThenPad;
            if round_before {
                x = x.round_ties_even();
                y = y.round_ties_even();
            }
            let (x, px) = pad(x, w, config.padding, config.align_corners);
            let (y, py) = pad(y, h, config.padding, config.align_corners);
            let stencil = match config.interpolation {
                GridInterpolation::Bilinear => linear(x, y, sx * px, sy * py, h, w),
                GridInterpolation::Nearest => {
                    single(x.round_ties_even(), y.round_ties_even(), h, w)
                }
            };
            report.active_terms = add(
                report.active_terms,
                mul(
                    shape[1],
                    stencil.indices[..stencil.terms]
                        .iter()
                        .filter(|p| p.is_some())
                        .count(),
                )?,
            )?;
            stencils.push(stencil);
        }
        Ok(Self {
            report,
            stencils,
            grid_gradient: true,
            dtype: input.dtype(),
            limits,
        })
    }
    /// Resize based on explicit output sizes. Border extension is fixed;
    /// no antialias, cubic, extrapolated ROI or arbitrary scales claimed.
    pub fn resize(input: &Tensor, config: Resize2dConfig, limits: ResampleLimits) -> Result<Self> {
        let shape = shape4(input)?;
        if config.output_hw.contains(&0) {
            return Err(invalid("resize needs nonzero output dimensions"));
        }
        let mode = match config.interpolation {
            ResizeInterpolation::Linear => {
                if config.coordinate == ResizeCoordinate::TfHalfPixelForNearest {
                    return Err(invalid("tf_half_pixel_for_nn only with nearest"));
                }
                StencilMode::Linear
            }
            ResizeInterpolation::Nearest(mode) => StencilMode::Nearest(mode),
        };
        let mut report = Self::admission(
            shape,
            config.output_hw,
            if matches!(mode, StencilMode::Linear) {
                4
            } else {
                1
            },
            limits,
        )?;
        let mut stencils = reserve(report.grid_points, "resize stencils")?;
        let (h, w) = (shape[2], shape[3]);
        let (oh, ow) = (config.output_hw[0], config.output_hw[1]);
        for _n in 0..shape[0] {
            for iy in 0..oh {
                for ix in 0..ow {
                    let y = resize_coordinate(iy, h, oh, config.coordinate);
                    let x = resize_coordinate(ix, w, ow, config.coordinate);
                    let stencil = match mode {
                        StencilMode::Linear => {
                            let (x, _) = clip(x, w);
                            let (y, _) = clip(y, h);
                            linear(x, y, 0., 0., h, w)
                        }
                        StencilMode::Nearest(mode) => single(
                            nearest(x, mode).clamp(0., (w - 1) as f64),
                            nearest(y, mode).clamp(0., (h - 1) as f64),
                            h,
                            w,
                        ),
                    };
                    report.active_terms = add(
                        report.active_terms,
                        mul(
                            shape[1],
                            stencil.indices[..stencil.terms]
                                .iter()
                                .filter(|p| p.is_some())
                                .count(),
                        )?,
                    )?;
                    stencils.push(stencil);
                }
            }
        }
        Ok(Self {
            report,
            stencils,
            grid_gradient: false,
            dtype: input.dtype(),
            limits,
        })
    }
    pub fn report(&self) -> &ResampleReport {
        &self.report
    }
    fn check_input(&self, input: &Tensor) -> Result<()> {
        if input.shape() != self.report.input_shape || input.dtype() != self.dtype {
            return Err(invalid("resample plan input shape or dtype changed"));
        }
        Ok(())
    }
    fn scratch(&self, values: usize) -> Result<()> {
        // Account temporary F64 vectors + cast output allocation, as well
        // as immutable plan stencils retained during execution.
        cap(
            add(self.report.stencil_bytes, mul(values, 8)?)?,
            self.limits.max_temporary_bytes,
            "resample execution byte cap",
        )?;
        Ok(())
    }
    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.check_input(input)?;
        let output_count = Layout::checked_numel(&self.report.output_shape)?;
        self.scratch(add(input.numel(), mul(output_count, 2)?)?)?;
        let x = finite_vec(input)?;
        let mut output = zeros(output_count, "resample output")?;
        let [n, c, h, w] = self.report.input_shape;
        let [_, _, oh, ow] = self.report.output_shape;
        let in_plane = h * w;
        let out_plane = oh * ow;
        for batch in 0..n {
            for channel in 0..c {
                let base = (batch * c + channel) * in_plane;
                let out = (batch * c + channel) * out_plane;
                for p in 0..out_plane {
                    let stencil = &self.stencils[batch * out_plane + p];
                    let mut value = 0.;
                    for j in 0..stencil.terms {
                        if let Some(index) = stencil.indices[j] {
                            value += x[base + index] * stencil.weights[j];
                        }
                    }
                    output[out + p] = value;
                }
            }
        }
        native(output, &self.report.output_shape, self.dtype)
    }
    /// Analytic reverse pass, deterministic accumulation order. At nearest
    /// discontinuities grid gradient is defined as zero. For bilinear exact
    /// integer pixel positions choose right-side cell derivative; clipped
    /// padding and reflection cusps use zero derivative at their boundary.
    pub fn backward(&self, input: &Tensor, output_gradient: &Tensor) -> Result<ResampleBackward> {
        self.check_input(input)?;
        if output_gradient.shape() != self.report.output_shape
            || output_gradient.dtype() != self.dtype
        {
            return Err(invalid("resample output gradient geometry/dtype mismatch"));
        }
        let grid_count = if self.grid_gradient {
            mul(self.report.grid_points, 2)?
        } else {
            0
        };
        self.scratch(add(
            add(mul(input.numel(), 3)?, output_gradient.numel())?,
            mul(grid_count, 2)?,
        )?)?;
        let x = finite_vec(input)?;
        let upstream = finite_vec(output_gradient)?;
        let mut dx = zeros(input.numel(), "resample input gradient")?;
        let mut dg = zeros(grid_count, "resample grid gradient")?;
        let [n, c, h, w] = self.report.input_shape;
        let [_, _, oh, ow] = self.report.output_shape;
        let in_plane = h * w;
        let out_plane = oh * ow;
        for batch in 0..n {
            for channel in 0..c {
                let base = (batch * c + channel) * in_plane;
                let out = (batch * c + channel) * out_plane;
                for p in 0..out_plane {
                    let stencil = &self.stencils[batch * out_plane + p];
                    let g = upstream[out + p];
                    let (mut gx, mut gy) = (0., 0.);
                    for j in 0..stencil.terms {
                        if let Some(index) = stencil.indices[j] {
                            dx[base + index] += g * stencil.weights[j];
                            if self.grid_gradient {
                                gx += x[base + index] * stencil.dx[j];
                                gy += x[base + index] * stencil.dy[j];
                            }
                        }
                    }
                    if self.grid_gradient {
                        let at = (batch * out_plane + p) * 2;
                        dg[at] += g * gx;
                        dg[at + 1] += g * gy;
                    }
                }
            }
        }
        let input_gradient = native(dx, &self.report.input_shape, self.dtype)?;
        let grid_gradient = if self.grid_gradient {
            Some(native(dg, &[n, oh, ow, 2], self.dtype)?)
        } else {
            None
        };
        Ok(ResampleBackward {
            input_gradient,
            grid_gradient,
        })
    }
}
pub fn grid_sample2d(
    input: &Tensor,
    grid: &Tensor,
    config: GridSample2dConfig,
    limits: ResampleLimits,
) -> Result<Tensor> {
    ResamplePlan2d::grid(input, grid, config, limits)?.forward(input)
}
pub fn resize2d(input: &Tensor, config: Resize2dConfig, limits: ResampleLimits) -> Result<Tensor> {
    ResamplePlan2d::resize(input, config, limits)?.forward(input)
}
