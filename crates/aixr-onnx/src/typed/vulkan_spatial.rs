//! Explicit single-op native Vulkan spatial specialization. No CPU execution
//! or fallback; general graph scheduling remains the typed graph route.
use super::*;
use aixr_vulkan::{
    GpuConvTranspose2dOptions, GpuGridInterpolation, GpuGridOptions, GpuGridPadding,
    GpuResizeCoordinate, GpuResizeInterpolation, GpuResizeNearest, SpatialWorkLimit, VulkanBackend,
};
use tg::{DType, Data, Literal, TensorSet};

fn checked_shape<const N: usize>(v: &Literal) -> Result<[usize; N]> {
    if v.data.dtype() != DType::F32 {
        return Err(invalid("native spatial Vulkan requires F32"));
    }
    v.shape
        .as_slice()
        .try_into()
        .map_err(|_| invalid("native spatial Vulkan rank mismatch"))
}
fn payload(v: &Literal) -> Result<Vec<f32>> {
    match &v.data {
        Data::F32(values) => Ok(values.iter().map(|x| x.value() as f32).collect()),
        _ => Err(invalid("native spatial Vulkan F32 payload required")),
    }
}
fn gpu_err(e: aixr_vulkan::Error) -> crate::ImportError {
    invalid(format!("native spatial Vulkan: {e}"))
}
fn text(n: &mut Node, key: &str, default: &str) -> Result<String> {
    match n.attrs.remove(key) {
        None => Ok(default.into()),
        Some(Attr::String(v)) => Ok(v),
        _ => Err(invalid("native spatial string attr")),
    }
}
fn int(n: &mut Node, key: &str, default: i64) -> Result<i64> {
    Compiler::take_int(n, key, Some(default))
}
fn dims<const N: usize>(n: &mut Node, key: &str, default: [usize; N]) -> Result<[usize; N]> {
    let Some(v) = Compiler::axes_attr(n, key)? else {
        return Ok(default);
    };
    v.into_iter()
        .map(|x| usize::try_from(x).map_err(|_| invalid("negative spatial attribute")))
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| invalid("spatial vector rank"))
}
fn no_attrs(n: &Node) -> Result<()> {
    if n.attrs.is_empty() {
        Ok(())
    } else {
        Err(invalid("unsupported native Vulkan spatial attribute"))
    }
}
enum Plan {
    Resize {
        shape: [usize; 4],
        hw: [usize; 2],
        coordinate: GpuResizeCoordinate,
        interpolation: GpuResizeInterpolation,
    },
    Grid {
        shape: [usize; 4],
        hw: [usize; 2],
        opts: GpuGridOptions,
    },
    Conv {
        shape: [usize; 4],
        weights: [usize; 4],
        opts: GpuConvTranspose2dOptions,
        bias: bool,
    },
}
impl TypedOnnxModel {
    /// Optional strict native F32 single-spatial-node device route. Inputs,
    /// attrs and symbolic declarations pass the regular CPU *compile*
    /// admission first (without executing it). Unsupported graphs return an
    /// error rather than a CPU result. Static sizes and explicit Conv pads
    /// are the initial bounded profile.
    pub fn run_spatial_vulkan(
        &self,
        external: &TensorSet,
        bounds: &BTreeMap<String, ShapeBounds>,
        gpu: &VulkanBackend,
        work: SpatialWorkLimit,
    ) -> Result<TensorSet> {
        if self.model.nodes.len() != 1
            || self.model.outputs.len() != 1
            || self.model.nodes[0].outputs.len() != 1
            || self.model.outputs[0].name != self.model.nodes[0].outputs[0]
        {
            return Err(invalid(
                "native spatial Vulkan requires one node/one output",
            ));
        }
        let mut n = self.model.nodes[0].clone();
        if !matches!(n.op.as_str(), "Resize" | "GridSample" | "ConvTranspose") {
            return Err(invalid("unsupported native spatial Vulkan operator"));
        }
        let original = self.specialize(external, bounds)?;
        let validated = tg::validate(&original, &self.limits).map_err(err)?;
        let output = &self.model.outputs[0].name;
        let wanted = validated
            .values()
            .get(output)
            .ok_or_else(|| invalid("missing verified output"))?
            .shape
            .clone();
        let get = |id: &str| {
            external
                .get(id)
                .or_else(|| self.model.constants.get(id))
                .ok_or_else(|| invalid("native spatial input missing"))
        };
        let x = get(&n.inputs[0])?;
        let shape = checked_shape::<4>(x)?;
        let plan = match n.op.as_str() {
            "Resize" => {
                if n.inputs.len() != 4 || !n.inputs[1].is_empty() || !n.inputs[2].is_empty() {
                    return Err(invalid("native Vulkan Resize expects fixed sizes input"));
                }
                let size = get(&n.inputs[3])?;
                let sizes = match &size.data {
                    Data::I64(d) => d,
                    _ => return Err(invalid("Resize sizes must be I64")),
                };
                let axes = Compiler::axes_attr(&mut n, "axes")?;
                if axes.is_some() {
                    return Err(invalid("native Vulkan Resize subset axes unsupported"));
                }
                if sizes.len() != 4 || sizes[0] != shape[0] as i64 || sizes[1] != shape[1] as i64 {
                    return Err(invalid("native Vulkan Resize only H/W sizes"));
                }
                let hw = [
                    usize::try_from(sizes[2]).map_err(|_| invalid("negative Resize H"))?,
                    usize::try_from(sizes[3]).map_err(|_| invalid("negative Resize W"))?,
                ];
                let coordinate =
                    match text(&mut n, "coordinate_transformation_mode", "half_pixel")?.as_str() {
                        "half_pixel" => GpuResizeCoordinate::HalfPixel,
                        "pytorch_half_pixel" => GpuResizeCoordinate::PytorchHalfPixel,
                        "align_corners" => GpuResizeCoordinate::AlignCorners,
                        "asymmetric" => GpuResizeCoordinate::Asymmetric,
                        _ => return Err(invalid("unsupported native Vulkan Resize coordinates")),
                    };
                let nearest = match text(&mut n, "nearest_mode", "round_prefer_floor")?.as_str() {
                    "round_prefer_floor" => GpuResizeNearest::RoundPreferFloor,
                    "round_prefer_ceil" => GpuResizeNearest::RoundPreferCeil,
                    "floor" => GpuResizeNearest::Floor,
                    "ceil" => GpuResizeNearest::Ceil,
                    _ => return Err(invalid("unsupported native Vulkan Resize nearest")),
                };
                let interpolation = match text(&mut n, "mode", "nearest")?.as_str() {
                    "linear" => GpuResizeInterpolation::Linear,
                    "nearest" => GpuResizeInterpolation::Nearest(nearest),
                    _ => return Err(invalid("unsupported native Vulkan Resize filter")),
                };
                no_attrs(&n)?;
                Plan::Resize {
                    shape,
                    hw,
                    coordinate,
                    interpolation,
                }
            }
            "GridSample" => {
                let grid = get(&n.inputs[1])?;
                let gs = checked_shape::<4>(grid)?;
                if gs[0] != shape[0] || gs[3] != 2 {
                    return Err(invalid("native Vulkan GridSample grid"));
                }
                let interpolation = match text(&mut n, "mode", "bilinear")?.as_str() {
                    "bilinear" => GpuGridInterpolation::Bilinear,
                    "nearest" => GpuGridInterpolation::Nearest,
                    _ => return Err(invalid("unsupported native Vulkan GridSample filter")),
                };
                let padding = match text(&mut n, "padding_mode", "zeros")?.as_str() {
                    "zeros" => GpuGridPadding::Zeros,
                    "border" => GpuGridPadding::Border,
                    "reflection" => GpuGridPadding::Reflection,
                    _ => return Err(invalid("unsupported native Vulkan GridSample padding")),
                };
                let align_corners = int(&mut n, "align_corners", 0)? == 1;
                no_attrs(&n)?;
                Plan::Grid {
                    shape,
                    hw: [gs[1], gs[2]],
                    opts: GpuGridOptions {
                        interpolation,
                        padding,
                        align_corners,
                        round_before_padding: true,
                    },
                }
            }
            _ => {
                let w = get(&n.inputs[1])?;
                let weights = checked_shape::<4>(w)?;
                let groups = usize::try_from(int(&mut n, "group", 1)?)
                    .map_err(|_| invalid("negative Conv group"))?;
                let stride = dims(&mut n, "strides", [1; 2])?;
                let dilation = dims(&mut n, "dilations", [1; 2])?;
                let p = dims(&mut n, "pads", [0; 4])?;
                let output_padding = dims(&mut n, "output_padding", [0; 2])?;
                let kernel = dims(&mut n, "kernel_shape", [weights[2], weights[3]])?;
                if kernel != [weights[2], weights[3]]
                    || text(&mut n, "auto_pad", "NOTSET")? != "NOTSET"
                {
                    return Err(invalid(
                        "unsupported native Vulkan ConvTranspose automatic geometry",
                    ));
                }
                no_attrs(&n)?;
                let bias = n.inputs.get(2).is_some_and(|s| !s.is_empty());
                Plan::Conv {
                    shape,
                    weights,
                    opts: GpuConvTranspose2dOptions {
                        groups,
                        stride,
                        dilation,
                        padding: [[p[0], p[2]], [p[1], p[3]]],
                        output_padding,
                    },
                    bias,
                }
            }
        };
        // No upload or dispatch was issued while validating the route.
        let gx = gpu.upload(&payload(x)?).map_err(gpu_err)?;
        let (result, shape) = match plan {
            Plan::Resize {
                shape,
                hw,
                coordinate,
                interpolation,
            } => gpu.resize2d_buffers(&gx, shape, hw, coordinate, interpolation, work),
            Plan::Grid { shape, hw, opts } => {
                let g = gpu.upload(&payload(get(&n.inputs[1])?)?).map_err(gpu_err)?;
                gpu.grid_sample2d_buffers(&gx, &g, shape, hw, opts, work)
            }
            Plan::Conv {
                shape,
                weights,
                opts,
                bias,
            } => {
                let w = gpu.upload(&payload(get(&n.inputs[1])?)?).map_err(gpu_err)?;
                let b = if bias {
                    Some(gpu.upload(&payload(get(&n.inputs[2])?)?).map_err(gpu_err)?)
                } else {
                    None
                };
                gpu.conv_transpose2d_buffers(&gx, &w, shape, weights, b.as_ref(), opts, work)
            }
        }
        .map_err(gpu_err)?;
        if shape.as_slice() != wanted {
            return Err(invalid(
                "native Vulkan output shape differs from admitted graph",
            ));
        }
        let data = gpu.download(&result).map_err(gpu_err)?;
        Ok(TensorSet::from([(
            output.clone(),
            Literal {
                shape: shape.to_vec(),
                data: Data::F32(
                    data.into_iter()
                        .map(|x| tg::FloatScalar::from_value(f64::from(x)))
                        .collect(),
                ),
            },
        )]))
    }
}
