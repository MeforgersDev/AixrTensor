//! Multi-output and spatial ONNX lowerings to ordinary checked native
//! tensor graph operations. No external runtime, host input computation, or
//! opaque device fallback is introduced by this importer.
use super::*;
use tg::{
    Binary, Compare, DType, Data, FloatReduce, FloatScalar, IntegerBinary, IntegerReduce, Logical,
    Op, Overflow,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Coordinates {
    HalfPixel,
    HalfPixelSymmetric,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
    Crop,
}
#[derive(Clone, Copy)]
enum Nearest {
    PreferFloor,
    PreferCeil,
    Floor,
    Ceil,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Padding {
    Zeros,
    Border,
    Reflection,
}
impl Nearest {
    fn index(self, x: f64) -> f64 {
        match self {
            Self::PreferFloor => {
                if x - x.floor() <= 0.5 {
                    x.floor()
                } else {
                    x.ceil()
                }
            }
            Self::PreferCeil => {
                if x - x.floor() < 0.5 {
                    x.floor()
                } else {
                    x.ceil()
                }
            }
            Self::Floor => x.floor(),
            Self::Ceil => x.ceil(),
        }
    }
}
impl Coordinates {
    fn position(self, i: usize, source: usize, dest: usize, scale: f64) -> f64 {
        match self {
            Self::HalfPixel => (i as f64 + 0.5) / scale - 0.5,
            Self::HalfPixelSymmetric => {
                let adjustment = dest as f64 / (source as f64 * scale);
                let offset = source as f64 * 0.5 * (1.0 - adjustment);
                offset + (i as f64 + 0.5) / scale - 0.5
            }
            Self::PytorchHalfPixel if dest == 1 => 0.0,
            Self::PytorchHalfPixel => (i as f64 + 0.5) / scale - 0.5,
            Self::AlignCorners if dest == 1 => 0.0,
            Self::AlignCorners => i as f64 * (source - 1) as f64 / (dest - 1) as f64,
            Self::Asymmetric => i as f64 / scale,
            Self::Crop => unreachable!("crop uses ROI-aware coordinate path"),
        }
    }
}

fn cubic_weight(distance: f64, a: f64) -> f64 {
    if distance <= 1.0 {
        ((a + 2.0) * distance - (a + 3.0)) * distance * distance + 1.0
    } else if distance < 2.0 {
        ((a * distance - 5.0 * a) * distance + 8.0 * a) * distance - 4.0 * a
    } else {
        0.0
    }
}
impl Compiler<'_> {
    fn string(n: &mut Node, key: &str, default: &str) -> Result<String> {
        match n.attrs.remove(key) {
            None => Ok(default.to_string()),
            Some(Attr::String(s)) => Ok(s),
            _ => Err(invalid(format!("{key} must be STRING"))),
        }
    }
    fn real_attr(n: &mut Node, key: &str, default: f32) -> Result<f64> {
        match n.attrs.remove(key) {
            None => Ok(f64::from(default)),
            Some(Attr::Float(v)) if v.is_finite() => Ok(f64::from(v)),
            _ => Err(invalid(format!("{key} must be finite FLOAT"))),
        }
    }
    fn no_attrs(n: &Node) -> Result<()> {
        if n.attrs.is_empty() {
            Ok(())
        } else {
            Err(invalid(format!("unexpected attrs of {}", n.op)))
        }
    }
    fn optional(n: &Node, ix: usize) -> Option<&str> {
        n.inputs
            .get(ix)
            .filter(|x| !x.is_empty())
            .map(String::as_str)
    }
    fn literal(&mut self, shape: Vec<usize>, data: Data) -> Result<String> {
        let id = self.generated()?;
        self.constant(id.clone(), tg::Literal { shape, data })?;
        Ok(id)
    }
    fn float(&mut self, dt: DType, shape: Vec<usize>, values: Vec<f64>) -> Result<String> {
        let data = match dt {
            DType::F32 => Data::F32(
                values
                    .into_iter()
                    .map(|v| FloatScalar::from_value(f64::from(v as f32)))
                    .collect(),
            ),
            DType::F64 => Data::F64(values.into_iter().map(FloatScalar::from_value).collect()),
            _ => return Err(invalid("floating constant dtype")),
        };
        self.literal(shape, data)
    }
    fn scalar(&mut self, dt: DType, value: f64) -> Result<String> {
        self.float(dt, vec![], vec![value])
    }
    fn reshape_value(&mut self, id: String, shape: Vec<usize>) -> Result<String> {
        self.tmp(vec![id], Op::Reshape { shape })
    }
    fn floating(&mut self, a: String, b: String, op: Binary) -> Result<String> {
        self.tmp(vec![a, b], Op::FloatBinary { op })
    }
    fn integer(&mut self, a: String, b: String, op: IntegerBinary) -> Result<String> {
        self.tmp(
            vec![a, b],
            Op::IntegerBinary {
                op,
                overflow: Overflow::Checked,
            },
        )
    }
    fn cmp(&mut self, a: String, b: String, op: Compare) -> Result<String> {
        self.tmp(vec![a, b], Op::Compare { op })
    }
    fn logic(&mut self, a: String, b: String, op: Logical) -> Result<String> {
        self.tmp(vec![a, b], Op::Logical { op })
    }
    fn not(&mut self, a: String) -> Result<String> {
        self.tmp(vec![a], Op::Not)
    }
    fn select(&mut self, pred: String, a: String, b: String) -> Result<String> {
        self.tmp(vec![pred, a, b], Op::Select)
    }
    fn reduce_integer(&mut self, id: String, axis: usize, op: IntegerReduce) -> Result<String> {
        self.tmp(
            vec![id],
            Op::IntegerReduceAxes {
                op,
                axes: vec![axis],
                keepdim: true,
                overflow: Overflow::Checked,
            },
        )
    }
    fn checked_vector(&self, len: usize, dt: DType) -> Result<()> {
        count(len, self.l.max_elements, "ONNX vector length")?;
        let bytes = len
            .checked_mul(dt.bytes())
            .ok_or_else(|| invalid("ONNX vector byte overflow"))?;
        count(
            add(self.logical_bytes, bytes)?,
            self.l.max_logical_bytes,
            "ONNX vector allocation budget",
        )
    }

    /// Split-13 is one SSA producer with one output per slice. Optional sizes
    /// may be specialization values, so keys include contents; all output
    /// names retain their exact identity and can be independently consumed.
    pub(super) fn lower_split(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 1, 2)?;
        let axis = Self::axis(Self::take_int(&mut n, "axis", Some(0))?, a.shape.len())?;
        let requested = if n.attrs.contains_key("num_outputs") {
            if self.opset < 18 {
                return Err(invalid("Split num_outputs requires opset18"));
            }
            Some(
                usize::try_from(Self::take_int(&mut n, "num_outputs", None)?)
                    .map_err(|_| invalid("negative Split num_outputs"))?,
            )
        } else {
            None
        };
        Self::no_attrs(&n)?;
        if n.outputs.is_empty() || n.outputs.iter().any(String::is_empty) {
            return Err(invalid("Split outputs required"));
        }
        let size = a.shape[axis];
        let explicit = Self::optional(&n, 1);
        if self.opset >= 18 && requested.is_some() == explicit.is_some() {
            return Err(invalid(
                "Split-18 requires exactly one of split or num_outputs",
            ));
        }
        if requested.is_some_and(|v| v == 0 || v != n.outputs.len()) {
            return Err(invalid("Split num_outputs must match arity"));
        }
        let lengths = match explicit {
            Some(v) => self
                .const_ints(v)?
                .into_iter()
                .map(|x| usize::try_from(x).map_err(|_| invalid("negative Split length")))
                .collect::<Result<Vec<_>>>()?,
            None if requested.is_some() => {
                let count = n.outputs.len();
                let width = size.div_ceil(count);
                let prefix = width
                    .checked_mul(count - 1)
                    .ok_or_else(|| invalid("Split axis overflow"))?;
                let last = size
                    .checked_sub(prefix)
                    .ok_or_else(|| invalid("Split num_outputs creates negative last chunk"))?;
                let mut v = vec![width; count];
                v[count - 1] = last;
                v
            }
            None => {
                if !size.is_multiple_of(n.outputs.len()) {
                    return Err(invalid("Split-13 equal division required"));
                }
                vec![size / n.outputs.len(); n.outputs.len()]
            }
        };
        if lengths.len() != n.outputs.len()
            || lengths.iter().try_fold(0usize, |s, &x| add(s, x))? != size
        {
            return Err(invalid("Split lengths must exactly cover input axis"));
        }
        let mut start = 0;
        for (out, len) in n.outputs.into_iter().zip(lengths) {
            let end = add(start, len)?;
            self.emit(
                out,
                vec![n.inputs[0].clone()],
                Op::Slice {
                    axis,
                    start,
                    end,
                    step: 1,
                },
            )?;
            start = end;
        }
        Ok(())
    }

    /// Inference Dropout has a required data output and optional mask. We do
    /// not silently reinterpret a training-mode graph as inference.
    pub(super) fn lower_dropout(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 1, 3)?;
        if n.outputs.len() > 2 || !a.dtype.is_float() {
            return Err(invalid("Dropout inference dtype/output arity"));
        }
        if n.attrs.contains_key("seed") {
            let _ = Self::take_int(&mut n, "seed", None)?;
        }
        Self::no_attrs(&n)?;
        if let Some(v) = Self::optional(&n, 2) {
            match self.constants.get(v) {
                Some(tg::Literal {
                    shape,
                    data: Data::Bool(v),
                }) if shape.is_empty() && v == &[false] => {}
                _ => {
                    return Err(invalid(
                        "only constant false Dropout training_mode admitted",
                    ))
                }
            }
        }
        if let Some(v) = Self::optional(&n, 1) {
            match self.constants.get(v) {
                Some(tg::Literal {
                    shape,
                    data: Data::F32(v) | Data::F64(v),
                }) if shape.is_empty() && v.len() == 1 && (0.0..1.0).contains(&v[0].value()) => {}
                _ => return Err(invalid("Dropout ratio must be constant scalar in [0,1)")),
            }
        }
        self.emit(
            n.output,
            vec![n.inputs[0].clone()],
            Op::Reshape {
                shape: a.shape.clone(),
            },
        )?;
        if let Some(mask) = n.outputs.get(1).filter(|x| !x.is_empty()) {
            let yes = self.literal(vec![], Data::Bool(vec![true]))?;
            self.emit(mask.clone(), vec![yes], Op::Broadcast { shape: a.shape })?;
        }
        Ok(())
    }

    /// TopK-11 is implemented as a bounded deterministic sequence of native
    /// masked extrema and integer-index reductions. Work is O(K * elements),
    /// not quadratic in the selected axis. Selection preserves I64 exactly,
    /// resolves ties to lower original indices, and treats NaN as after all
    /// ordered values. Unsorted mode may legally return the same sorted set.
    pub(super) fn lower_topk(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 2, 2)?;
        if n.outputs.len() != 2
            || n.outputs.iter().any(String::is_empty)
            || !(a.dtype.is_float() || a.dtype.is_integer())
        {
            return Err(invalid("TopK requires two named outputs and numeric input"));
        }
        let rank = a.shape.len();
        let axis = Self::axis(Self::take_int(&mut n, "axis", Some(-1))?, rank)?;
        let largest = Self::flag(&mut n, "largest", true)?;
        let _sorted = Self::flag(&mut n, "sorted", true)?;
        Self::no_attrs(&n)?;
        let metadata = self.const_ints(&n.inputs[1])?;
        if metadata.len() != 1 {
            return Err(invalid("TopK K must be rank-one single value"));
        }
        let k = usize::try_from(metadata[0]).map_err(|_| invalid("negative TopK K"))?;
        let width = a.shape[axis];
        if k == 0 || k > width {
            return Err(invalid("TopK K outside selected axis"));
        }
        // Bound all generated work before even allocating the index vector.
        // Exact node/edge/logical-byte admissions still occur at each emit.
        let nodes_per_step = if a.dtype.is_float() { 14 } else { 10 };
        let planned = k
            .checked_mul(nodes_per_step)
            .ok_or_else(|| invalid("TopK node bound overflow"))?;
        count(
            add(self.graph.nodes.len(), planned)?,
            self.l.max_nodes,
            "TopK node preflight",
        )?;
        let n_i64 = i64::try_from(width).map_err(|_| invalid("TopK width overflow"))?;
        self.checked_vector(width, DType::I64)?;
        let mut permutation: Vec<_> = (0..rank).filter(|&i| i != axis).collect();
        permutation.push(axis);
        let mut moved_shape: Vec<usize> = permutation.iter().map(|&i| a.shape[i]).collect();
        let rows = moved_shape[..rank - 1].iter().try_fold(1usize, |s, &d| {
            s.checked_mul(d)
                .ok_or_else(|| invalid("TopK row count overflow"))
        })?;
        let moved = if axis == rank - 1 {
            n.inputs[0].clone()
        } else {
            self.tmp(
                vec![n.inputs[0].clone()],
                Op::Permute {
                    axes: permutation.clone(),
                },
            )?
        };
        let matrix = self.reshape_value(moved, vec![rows, width])?;
        let indices = self.i64_constant(vec![1, width], (0..n_i64).collect())?;
        let beyond = self.i64_constant(vec![], vec![n_i64])?;
        let yes = self.literal(vec![], Data::Bool(vec![true]))?;
        let mut active = self.tmp(
            vec![yes],
            Op::Broadcast {
                shape: vec![rows, width],
            },
        )?;
        let sentinel = match a.dtype {
            DType::F32 | DType::F64 => self.scalar(
                a.dtype,
                if largest {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                },
            )?,
            DType::I64 => {
                self.i64_constant(vec![], vec![if largest { i64::MIN } else { i64::MAX }])?
            }
            DType::I32 => self.literal(
                vec![],
                Data::I32(vec![if largest { i32::MIN } else { i32::MAX }]),
            )?,
            DType::U8 => self.literal(vec![], Data::U8(vec![if largest { 0 } else { u8::MAX }]))?,
            _ => return Err(invalid("TopK dtype")),
        };
        let ordered = if a.dtype.is_float() {
            Some(self.cmp(matrix.clone(), matrix.clone(), Compare::Eq)?)
        } else {
            None
        };
        let mut selected_values = Vec::with_capacity(k);
        let mut selected_indices = Vec::with_capacity(k);
        for _ in 0..k {
            let valid = if let Some(ord) = &ordered {
                self.logic(active.clone(), ord.clone(), Logical::And)?
            } else {
                active.clone()
            };
            let masked = self.select(valid.clone(), matrix.clone(), sentinel.clone())?;
            let best = if a.dtype.is_float() {
                self.tmp(
                    vec![masked],
                    Op::FloatReduceAxes {
                        op: if largest {
                            FloatReduce::Max
                        } else {
                            FloatReduce::Min
                        },
                        axes: vec![1],
                        keepdim: true,
                    },
                )?
            } else {
                self.reduce_integer(
                    masked,
                    1,
                    if largest {
                        IntegerReduce::Max
                    } else {
                        IntegerReduce::Min
                    },
                )?
            };
            let matches = self.cmp(matrix.clone(), best, Compare::Eq)?;
            let matches = self.logic(matches, valid.clone(), Logical::And)?;
            let candidates = if ordered.is_some() {
                let any = self.tmp(
                    vec![valid],
                    Op::BoolReduceAxes {
                        op: tg::BoolReduce::Any,
                        axes: vec![1],
                        keepdim: true,
                    },
                )?;
                self.select(any, matches, active.clone())?
            } else {
                matches
            };
            let choices = self.select(candidates, indices.clone(), beyond.clone())?;
            let index = self.reduce_integer(choices, 1, IntegerReduce::Min)?;
            let value = self.tmp(vec![matrix.clone(), index.clone()], Op::Gather { axis: 1 })?;
            let chosen = self.cmp(indices.clone(), index.clone(), Compare::Eq)?;
            let unchosen = self.not(chosen)?;
            active = self.logic(active, unchosen, Logical::And)?;
            selected_values.push(value);
            selected_indices.push(index);
        }
        moved_shape[rank - 1] = k;
        let inverse: Vec<_> = (0..rank)
            .map(|i| permutation.iter().position(|&x| x == i).unwrap())
            .collect();
        for (out, parts) in n
            .outputs
            .into_iter()
            .zip([selected_values, selected_indices])
        {
            let concat = if parts.len() == 1 {
                parts[0].clone()
            } else {
                self.tmp(parts, Op::Concat { axis: 1 })?
            };
            if axis == rank - 1 {
                self.emit(
                    out,
                    vec![concat],
                    Op::Reshape {
                        shape: moved_shape.clone(),
                    },
                )?;
            } else {
                let moved = self.reshape_value(concat, moved_shape.clone())?;
                self.emit(
                    out,
                    vec![moved],
                    Op::Permute {
                        axes: inverse.clone(),
                    },
                )?;
            }
        }
        Ok(())
    }

    fn float_vector(&self, id: &str) -> Result<Vec<f64>> {
        match self.constants.get(id) {
            Some(tg::Literal {
                shape,
                data: Data::F32(v),
            }) if shape.len() == 1 => Ok(v.iter().map(|x| x.value()).collect()),
            _ => Err(invalid("Resize scales/ROI must be constant rank-one F32")),
        }
    }

    /// Generic separable nearest/linear/cubic interpolation using checked index
    /// vectors and native gather/multiply/add. Explicit scales preserve the
    /// caller's scale, rather than silently substituting output/input ratios.
    pub(super) fn lower_resize(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 3, 4)?;
        let rank = a.shape.len();
        if rank == 0 || a.shape.contains(&0) {
            return Err(invalid("Resize requires nonempty axes"));
        }
        let coord =
            match Self::string(&mut n, "coordinate_transformation_mode", "half_pixel")?.as_str() {
                "half_pixel" => Coordinates::HalfPixel,
                "half_pixel_symmetric" if self.opset >= 19 => Coordinates::HalfPixelSymmetric,
                "pytorch_half_pixel" => Coordinates::PytorchHalfPixel,
                "align_corners" => Coordinates::AlignCorners,
                "asymmetric" => Coordinates::Asymmetric,
                "tf_crop_and_resize" => Coordinates::Crop,
                _ => return Err(invalid("unsupported Resize coordinate mode")),
            };
        let mode = Self::string(&mut n, "mode", "nearest")?;
        let nearest = match Self::string(&mut n, "nearest_mode", "round_prefer_floor")?.as_str() {
            "round_prefer_floor" => Nearest::PreferFloor,
            "round_prefer_ceil" => Nearest::PreferCeil,
            "floor" => Nearest::Floor,
            "ceil" => Nearest::Ceil,
            _ => return Err(invalid("unsupported Resize nearest mode")),
        };
        let taps = match mode.as_str() {
            "nearest" => 1,
            "linear" if a.dtype.is_float() => 2,
            "cubic" if a.dtype.is_float() => 4,
            _ => return Err(invalid("Resize supports nearest or floating linear/cubic")),
        };
        let cubic_a = Self::real_attr(&mut n, "cubic_coeff_a", -0.75)?;
        let exclude = Self::flag(&mut n, "exclude_outside", false)?;
        let extrap = Self::real_attr(&mut n, "extrapolation_value", 0.0)?;
        let axes = if self.opset >= 18 {
            Self::axes_attr(&mut n, "axes")?
                .map(|v| Self::axes(&v, rank))
                .transpose()?
                .unwrap_or_else(|| (0..rank).collect())
        } else {
            (0..rank).collect()
        };
        if axes.is_empty() {
            return Err(invalid("Resize axes cannot be empty"));
        }
        let antialias = if self.opset >= 18 {
            Self::flag(&mut n, "antialias", false)?
        } else {
            false
        };
        if antialias && (taps == 1 || coord == Coordinates::Crop) {
            return Err(invalid(
                "Resize antialias supports linear/cubic non-crop only",
            ));
        }
        let aspect = if self.opset >= 18 {
            Self::string(&mut n, "keep_aspect_ratio_policy", "stretch")?
        } else {
            "stretch".to_owned()
        };
        if !matches!(aspect.as_str(), "stretch" | "not_larger" | "not_smaller") {
            return Err(invalid("invalid Resize aspect ratio policy"));
        }
        Self::no_attrs(&n)?;
        let mut roi = Self::optional(&n, 1)
            .map(|v| self.float_vector(v))
            .transpose()?
            .unwrap_or_default();
        if coord == Coordinates::Crop {
            if !a.dtype.is_float()
                || roi.len() != add(axes.len(), axes.len())?
                || roi.iter().any(|x| !x.is_finite())
            {
                return Err(invalid(
                    "tf_crop_and_resize requires floating input and finite 2*rank ROI",
                ));
            }
            let mut full = vec![0.; rank];
            full.extend(vec![1.; rank]);
            for (i, &a) in axes.iter().enumerate() {
                full[a] = roi[i];
                full[rank + a] = roi[axes.len() + i];
            }
            roi = full;
        } else if !roi.is_empty() {
            return Err(invalid(
                "nonempty Resize ROI unsupported outside tf_crop_and_resize",
            ));
        }
        let mut scales = Self::optional(&n, 2)
            .map(|v| self.float_vector(v))
            .transpose()?
            .unwrap_or_default();
        let mut sizes = Self::optional(&n, 3)
            .map(|v| self.const_ints(v))
            .transpose()?
            .unwrap_or_default();
        if !scales.is_empty() {
            if scales.len() != axes.len() || aspect != "stretch" {
                return Err(invalid("Resize scales axes/aspect mismatch"));
            }
            let mut full = vec![1.; rank];
            for (i, &a) in axes.iter().enumerate() {
                full[a] = scales[i];
            }
            scales = full;
        }
        if !sizes.is_empty() {
            if sizes.len() != axes.len() || sizes.iter().any(|&v| v <= 0) {
                return Err(invalid("Resize sizes axes mismatch"));
            }
            let mut full = a.shape.iter().map(|&v| v as i64).collect::<Vec<_>>();
            if aspect == "stretch" {
                for (i, &axis) in axes.iter().enumerate() {
                    full[axis] = sizes[i];
                }
            } else {
                let ratios = axes
                    .iter()
                    .zip(&sizes)
                    .map(|(&axis, &size)| size as f64 / a.shape[axis] as f64);
                let ratio = if aspect == "not_larger" {
                    ratios.fold(f64::INFINITY, f64::min)
                } else {
                    ratios.fold(0., f64::max)
                };
                for &axis in &axes {
                    let dim = (ratio * a.shape[axis] as f64).round();
                    if !dim.is_finite() || dim < 1. || dim > self.l.max_elements as f64 {
                        return Err(invalid("Resize aspect-derived dimension exceeds limits"));
                    }
                    full[axis] = dim as i64;
                }
            }
            sizes = full;
        }
        let (dest, scales) = match (scales.is_empty(), sizes.is_empty()) {
            (false, true) => {
                if scales.len() != rank || scales.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                    return Err(invalid("invalid Resize scales"));
                }
                let shape = a
                    .shape
                    .iter()
                    .zip(&scales)
                    .map(|(&d, &s)| {
                        let out = (d as f64 * s).floor();
                        if out < 1.0 || !out.is_finite() || out > self.l.max_elements as f64 {
                            return Err(invalid("Resize derived axis outside limits"));
                        }
                        Ok(out as usize)
                    })
                    .collect::<Result<Vec<_>>>()?;
                (shape, scales)
            }
            (true, false) => {
                if sizes.len() != rank {
                    return Err(invalid("Resize sizes rank mismatch"));
                }
                let dest = sizes
                    .into_iter()
                    .map(|x| usize::try_from(x).map_err(|_| invalid("negative Resize size")))
                    .collect::<Result<Vec<_>>>()?;
                if dest.iter().any(|&x| x == 0 || x > self.l.max_elements) {
                    return Err(invalid("Resize output axis outside limits"));
                }
                let scales = dest
                    .iter()
                    .zip(&a.shape)
                    .map(|(&d, &s)| d as f64 / s as f64)
                    .collect();
                (dest, scales)
            }
            _ => {
                return Err(invalid(
                    "Resize requires exactly one nonempty scales or sizes input",
                ))
            }
        };
        tg::native_value_info(dest.clone(), a.dtype, self.l).map_err(err)?;
        let mut source = n.inputs[0].clone();
        let mut outside: Option<String> = None;
        for axis in 0..rank {
            let old = a.shape[axis];
            let new = dest[axis];
            let scale = scales[axis];
            let base_taps = taps;
            let downsample = antialias && scale < 1.0;
            let filter_scale = if downsample { scale } else { 1.0 };
            let radius = if downsample {
                (base_taps as f64 * 0.5 / scale).ceil()
            } else {
                base_taps as f64 * 0.5
            };
            if radius > 2048.0 || !radius.is_finite() {
                return Err(invalid("Resize antialias filter radius exceeds cap"));
            }
            let taps = if downsample {
                2 * radius as usize
            } else {
                base_taps
            };
            if old == new && scale == 1.0 && coord != Coordinates::Crop {
                continue;
            }
            self.checked_vector(new, DType::I64)?;
            let max = (old - 1) as f64;
            let position = |i: usize| {
                if coord == Coordinates::Crop {
                    let begin = roi[axis];
                    let end = roi[axis + rank];
                    if new == 1 {
                        0.5 * (begin + end) * max
                    } else {
                        begin * max + i as f64 * (end - begin) * max / (new - 1) as f64
                    }
                } else {
                    coord.position(i, old, new, scale)
                }
            };
            let mut axis_shape = vec![1; rank];
            axis_shape[axis] = new;
            if coord == Coordinates::Crop {
                let invalid = (0..new)
                    .map(|i| {
                        let x = position(i);
                        !x.is_finite() || x < 0.0 || x > max
                    })
                    .collect::<Vec<_>>();
                if invalid.iter().any(|&x| x) {
                    let flag = self.literal(axis_shape.clone(), Data::Bool(invalid))?;
                    outside = Some(if let Some(prev) = outside {
                        self.logic(prev, flag, Logical::Or)?
                    } else {
                        flag
                    });
                }
            }
            let pos = |i| {
                let v = position(i);
                if coord == Coordinates::Crop {
                    v.clamp(0.0, max)
                } else {
                    v
                }
            };
            if taps == 1 {
                let ix = (0..new)
                    .map(|i| nearest.index(pos(i)).clamp(0.0, max) as i64)
                    .collect();
                let ids = self.i64_constant(vec![new], ix)?;
                source = self.tmp(vec![source, ids], Op::GatherAxis { axis })?;
                continue;
            }
            // Preflight all vector payload before allocating the combined
            // stencil. Graph admission accounts for additional temporaries.
            let vectors = new
                .checked_mul(taps)
                .and_then(|n| n.checked_mul(8 + a.dtype.bytes()))
                .ok_or_else(|| invalid("Resize stencil budget overflow"))?;
            count(
                add(self.logical_bytes, vectors)?,
                self.l.max_logical_bytes,
                "Resize stencil bytes",
            )?;
            let mut indices = (0..taps)
                .map(|_| Vec::with_capacity(new))
                .collect::<Vec<Vec<i64>>>();
            let mut weights = (0..taps)
                .map(|_| Vec::with_capacity(new))
                .collect::<Vec<Vec<f64>>>();
            for i in 0..new {
                let x = pos(i);
                if !x.is_finite() {
                    return Err(invalid("nonfinite Resize coordinate"));
                }
                let floor = x.floor();
                let mut taps_for_x = vec![(0i64, 0f64); taps];
                for (tap, part) in taps_for_x.iter_mut().enumerate() {
                    let offset = tap as i64 - radius as i64 + 1;
                    let at = floor + offset as f64;
                    let d = (x - at).abs() * filter_scale;
                    let weight = if base_taps == 2 {
                        (1.0 - d).max(0.0)
                    } else {
                        cubic_weight(d, cubic_a)
                    };
                    let valid = at >= 0.0 && at <= max;
                    *part = (
                        at.clamp(0.0, max) as i64,
                        if exclude && !valid { 0.0 } else { weight },
                    );
                }
                let sum = taps_for_x[..taps].iter().map(|x| x.1).sum::<f64>();
                if (exclude || downsample) && (!sum.is_finite() || sum == 0.0) {
                    return Err(invalid("empty Resize exclude_outside stencil"));
                }
                for (tap, (ix, w)) in taps_for_x[..taps].iter().enumerate() {
                    let w = if exclude || downsample { *w / sum } else { *w };
                    if !w.is_finite() {
                        return Err(invalid("nonfinite Resize weight"));
                    }
                    indices[tap].push(*ix);
                    weights[tap].push(w);
                }
            }
            // An exact one-hot stencil must retain the original bits
            // (not add +0 to -0 or evaluate an irrelevant infinity).
            let mut exact_indices = vec![0i64; new];
            let mut exact_flags = vec![false; new];
            for i in 0..new {
                if let Some(tap) = (0..taps).find(|&t| {
                    weights[t][i] == 1.0 && (0..taps).all(|u| t == u || weights[u][i] == 0.0)
                }) {
                    exact_flags[i] = true;
                    exact_indices[i] = indices[tap][i];
                }
            }
            let exact = if exact_flags.iter().any(|&v| v) {
                let ids = self.i64_constant(vec![new], exact_indices)?;
                let exact = self.tmp(vec![source.clone(), ids], Op::GatherAxis { axis })?;
                let mask = self.literal(axis_shape.clone(), Data::Bool(exact_flags))?;
                Some((mask, exact))
            } else {
                None
            };
            let mut weighted = None;
            for (ix, wt) in indices.into_iter().zip(weights) {
                let ids = self.i64_constant(vec![new], ix)?;
                let gathered = self.tmp(vec![source.clone(), ids], Op::GatherAxis { axis })?;
                let weight = self.float(a.dtype, axis_shape.clone(), wt)?;
                let zero = self.scalar(a.dtype, 0.0)?;
                let use_it = self.cmp(weight.clone(), zero.clone(), Compare::Ne)?;
                let safe = self.select(use_it, gathered, zero)?;
                let term = self.floating(safe, weight, Binary::Mul)?;
                weighted = Some(if let Some(prev) = weighted {
                    self.floating(prev, term, Binary::Add)?
                } else {
                    term
                });
            }
            source = weighted.ok_or_else(|| invalid("Resize empty stencil"))?;
            if let Some((mask, exact)) = exact {
                source = self.select(mask, exact, source)?;
            }
        }
        if let Some(guard) = outside {
            let fill = self.scalar(a.dtype, extrap)?;
            source = self.select(guard, fill, source)?;
        }
        self.emit(n.output, vec![source], Op::Reshape { shape: dest })?;
        Ok(())
    }

    /// Reflect relative to the correct align_corners interval. Native binary
    /// subtract/select implements remainder without converting dynamic floats
    /// to host integers. A finite explicit 2^48-period range keeps the graph
    /// bounded and admits practical repeated reflections; the guard rejects
    /// before producing any sampled output for larger coordinates.
    fn reflect_coordinate(
        &mut self,
        pos: String,
        dt: DType,
        size: usize,
        align: bool,
    ) -> Result<(String, Option<String>)> {
        let span = if align {
            (size - 1) as f64
        } else {
            size as f64
        };
        if span == 0.0 {
            let shape = self.info(&pos)?.shape.clone();
            let zero = self.scalar(dt, 0.0)?;
            return Ok((self.tmp(vec![zero], Op::Broadcast { shape })?, None));
        }
        let lower = self.scalar(dt, if align { 0.0 } else { -0.5 })?;
        let shifted = self.floating(pos, lower.clone(), Binary::Sub)?;
        let negative = if align {
            None
        } else {
            let zero = self.scalar(dt, 0.0)?;
            Some(self.cmp(shifted.clone(), zero, Compare::Lt)?)
        };
        let distance = self.tmp(
            vec![shifted],
            Op::FloatUnary {
                op: tg::FloatUnary::Abs,
            },
        )?;
        let period = 2.0 * span;
        let limit = self.scalar(dt, period * 281_474_976_710_656.0)?;
        let valid = self.cmp(distance.clone(), limit, Compare::Lt)?;
        let nan = self.scalar(dt, f64::NAN)?;
        let guarded = self.select(valid, distance, nan)?;
        let mut rem = self.tmp(vec![guarded], Op::FloatAssertFinite)?;
        for pow in (0..48).rev() {
            let step = self.scalar(dt, period * (1u64 << pow) as f64)?;
            let subtract = self.cmp(rem.clone(), step.clone(), Compare::Ge)?;
            let reduced = self.floating(rem.clone(), step, Binary::Sub)?;
            rem = self.select(subtract, reduced, rem)?;
        }
        // ONNX nearest rounds the unnormalised coordinate before applying
        // padding. Reflection about a half-integer flips even/odd tie
        // parity when the local orientation is negative. Preserve that
        // information even though continuous reflection is used for linear.
        let tie_flip = if let Some(negative) = negative {
            let midpoint = self.scalar(dt, span)?;
            let reflected = self.cmp(rem.clone(), midpoint, Compare::Gt)?;
            Some(self.logic(negative, reflected, Logical::Xor)?)
        } else {
            None
        };
        let cycle = self.scalar(dt, period)?;
        let backwards = self.floating(cycle, rem.clone(), Binary::Sub)?;
        let folded = self.floating(rem, backwards, Binary::Min)?;
        Ok((self.floating(folded, lower, Binary::Add)?, tie_flip))
    }
    fn grid_axis(
        &mut self,
        grid: &str,
        batch_points: (usize, usize),
        size: usize,
        component: usize,
        dt: DType,
        config: (bool, Padding),
    ) -> Result<GridAxis> {
        let (n, l) = batch_points;
        let (align, padding) = config;
        if dt == DType::F32 && size > 16_777_216 {
            return Err(invalid(
                "GridSample exact F32 integer coordinates exceed limit",
            ));
        }
        self.checked_vector(size, dt)?;
        let g = self.tmp(
            vec![grid.to_string()],
            Op::Slice {
                axis: 2,
                start: component,
                end: component + 1,
                step: 1,
            },
        )?;
        let g = self.tmp(vec![g], Op::FloatAssertFinite)?;
        let one = self.scalar(dt, 1.0)?;
        let half = self.scalar(dt, 0.5)?;
        let scale = self.scalar(
            dt,
            if align {
                (size - 1) as f64
            } else {
                size as f64
            },
        )?;
        // (g + 1) * size / 2 - .5; aligned: (g + 1) * (size-1)/2.
        // Multiplying by .5 before scale avoids needless overflow.
        let plus = self.floating(g, one.clone(), Binary::Add)?;
        let mul = self.floating(plus, half.clone(), Binary::Mul)?;
        let pos = self.floating(mul, scale, Binary::Mul)?;
        let pos = if align {
            pos
        } else {
            self.floating(pos, half, Binary::Sub)?
        };
        let (pos, tie_flip) = if padding == Padding::Reflection {
            self.reflect_coordinate(pos, dt, size, align)?
        } else {
            (pos, None)
        };
        let border = padding != Padding::Zeros;
        let lower_limit = self.scalar(dt, if border { 0.0 } else { -1.0 })?;
        let upper_limit = self.scalar(
            dt,
            if border {
                (size - 1) as f64
            } else {
                size as f64
            },
        )?;
        let pos = self.floating(pos, lower_limit, Binary::Max)?;
        let pos = self.floating(pos, upper_limit, Binary::Min)?;
        // floor of bounded x: count integer lattice positions <= x, minus 1.
        // Vectorized native comparisons keep the runtime grid in graph
        // storage. Intermediate O(N*L*axis) is bounded by native admission.
        let coords = self.float(dt, vec![1, 1, size], (0..size).map(|i| i as f64).collect())?;
        let ge = self.cmp(pos.clone(), coords, Compare::Ge)?;
        let ints = self.tmp(
            vec![ge],
            Op::Cast {
                to: DType::I64,
                mode: tg::CastMode::Exact,
            },
        )?;
        let sum = self.reduce_integer(ints, 2, IntegerReduce::Sum)?;
        let one_i = self.i64_constant(vec![], vec![1])?;
        let lo = self.integer(sum, one_i.clone(), IntegerBinary::Sub)?;
        let hi = self.integer(lo.clone(), one_i, IntegerBinary::Add)?;
        let floor_f = self.tmp(
            vec![lo.clone()],
            Op::Cast {
                to: dt,
                mode: tg::CastMode::Exact,
            },
        )?;
        let frac = self.floating(pos, floor_f, Binary::Sub)?;
        let frac = self.reshape_value(frac, vec![n, l])?;
        let lo = self.reshape_value(lo, vec![n, l])?;
        let hi = self.reshape_value(hi, vec![n, l])?;
        let tie_flip = tie_flip
            .map(|x| self.reshape_value(x, vec![n, l]))
            .transpose()?;
        Ok(GridAxis {
            lo,
            hi,
            frac,
            tie_flip,
        })
    }
    fn grid_nearest(&mut self, axis: &GridAxis, dt: DType) -> Result<String> {
        let half = self.scalar(dt, 0.5)?;
        let greater = self.cmp(axis.frac.clone(), half.clone(), Compare::Gt)?;
        let ties = self.cmp(axis.frac.clone(), half, Compare::Eq)?;
        let two = self.i64_constant(vec![], vec![2])?;
        let zero = self.i64_constant(vec![], vec![0])?;
        let rem = self.integer(axis.lo.clone(), two, IntegerBinary::Rem)?;
        let odd = self.cmp(rem, zero, Compare::Ne)?;
        let odd = if let Some(flip) = &axis.tie_flip {
            self.logic(odd, flip.clone(), Logical::Xor)?
        } else {
            odd
        };
        let tie_odd = self.logic(ties, odd, Logical::And)?;
        let upper = self.logic(greater, tie_odd, Logical::Or)?;
        self.select(upper, axis.hi.clone(), axis.lo.clone())
    }
    fn grid_valid_index(&mut self, id: String, size: usize) -> Result<(String, String)> {
        let zero = self.i64_constant(vec![], vec![0])?;
        let max = self.i64_constant(
            vec![],
            vec![i64::try_from(size - 1).map_err(|_| invalid("GridSample axis overflow"))?],
        )?;
        let ge = self.cmp(id.clone(), zero.clone(), Compare::Ge)?;
        let le = self.cmp(id.clone(), max.clone(), Compare::Le)?;
        let valid = self.logic(ge, le, Logical::And)?;
        let clipped = self.integer(id, zero, IntegerBinary::Max)?;
        let clipped = self.integer(clipped, max, IntegerBinary::Min)?;
        Ok((clipped, valid))
    }
    fn grid_read(
        &mut self,
        image: &str,
        x: String,
        y: String,
        spatial: (usize, usize),
        dt: DType,
        batch_points: (usize, usize),
    ) -> Result<String> {
        let (w, h) = spatial;
        let (n, l) = batch_points;
        let (x, x_valid) = self.grid_valid_index(x, w)?;
        let (y, y_valid) = self.grid_valid_index(y, h)?;
        let good = self.logic(x_valid, y_valid, Logical::And)?;
        let valid = self.reshape_value(good, vec![n, l, 1])?;
        let coord = self.tmp(vec![y, x], Op::Stack { axis: 2 })?;
        let sample = self.tmp(
            vec![image.to_string(), coord],
            Op::GatherNd { batch_dims: 1 },
        )?;
        let zero = self.scalar(dt, 0.0)?;
        self.select(valid, sample, zero)
    }
    fn grid_weight(
        &mut self,
        a: String,
        weight: String,
        dt: DType,
        n: usize,
        l: usize,
    ) -> Result<String> {
        let weight = self.reshape_value(weight, vec![n, l, 1])?;
        let zero = self.scalar(dt, 0.0)?;
        let use_a = self.cmp(weight.clone(), zero.clone(), Compare::Ne)?;
        let a = self.select(use_a, a, zero)?;
        self.floating(a, weight, Binary::Mul)
    }
    /// GridSample-16/17, dynamic NCHW grid. All data-dependent geometry,
    /// bounds, interpolation and gather execute as real typed native
    /// operations. The source image is never copied into importer metadata.
    /// Current profile: same F32/F64 input and grid, finite grid coordinates,
    /// nearest ties-even, bilinear and zero/border/reflection padding.
    /// Reflection range is guarded at 2^48 periods; bicubic unsupported.
    pub(super) fn lower_grid_sample(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 2, 2)?;
        if self.opset < 16 {
            return Err(invalid("GridSample requires opset16"));
        }
        let align = Self::flag(&mut n, "align_corners", false)?;
        let nearest = match Self::string(&mut n, "mode", "bilinear")?.as_str() {
            "nearest" => true,
            "bilinear" => false,
            _ => return Err(invalid("unsupported GridSample mode")),
        };
        let padding = match Self::string(&mut n, "padding_mode", "zeros")?.as_str() {
            "border" => Padding::Border,
            "zeros" => Padding::Zeros,
            "reflection" => Padding::Reflection,
            _ => return Err(invalid("unsupported GridSample padding")),
        };
        Self::no_attrs(&n)?;
        let grid = self.info(&n.inputs[1])?.clone();
        if a.shape.len() != 4
            || grid.shape.len() != 4
            || grid.dtype != a.dtype
            || !a.dtype.is_float()
            || grid.shape[0] != a.shape[0]
            || grid.shape[3] != 2
            || a.shape[2] == 0
            || a.shape[3] == 0
        {
            return Err(invalid(
                "GridSample requires NCHW and matching NHWout2 floating grid",
            ));
        }
        let (batch, c, h, w) = (a.shape[0], a.shape[1], a.shape[2], a.shape[3]);
        let (oh, ow) = (grid.shape[1], grid.shape[2]);
        let l = oh
            .checked_mul(ow)
            .ok_or_else(|| invalid("GridSample output area overflow"))?;
        tg::native_value_info(vec![batch, c, oh, ow], a.dtype, self.l).map_err(err)?;
        if batch == 0 || c == 0 || l == 0 {
            // Native GatherNd and reduce require meaningful coordinates;
            // no source values are needed for a truly empty result.
            let empty = self.float(a.dtype, vec![batch, c, oh, ow], vec![])?;
            self.emit(
                n.output,
                vec![empty],
                Op::Reshape {
                    shape: vec![batch, c, oh, ow],
                },
            )?;
            return Ok(());
        }
        let nhwc = self.tmp(
            vec![n.inputs[0].clone()],
            Op::Permute {
                axes: vec![0, 2, 3, 1],
            },
        )?;
        let grid = self.reshape_value(n.inputs[1].clone(), vec![batch, l, 2])?;
        let x = self.grid_axis(&grid, (batch, l), w, 0, a.dtype, (align, padding))?;
        let y = self.grid_axis(&grid, (batch, l), h, 1, a.dtype, (align, padding))?;
        let sample = if nearest {
            let ix = self.grid_nearest(&x, a.dtype)?;
            let iy = self.grid_nearest(&y, a.dtype)?;
            self.grid_read(&nhwc, ix, iy, (w, h), a.dtype, (batch, l))?
        } else {
            let one = self.scalar(a.dtype, 1.0)?;
            let x0 = self.floating(one.clone(), x.frac.clone(), Binary::Sub)?;
            let y0 = self.floating(one, y.frac.clone(), Binary::Sub)?;
            let mut terms = Vec::with_capacity(4);
            for (iy, wy) in [(y.lo, y0), (y.hi, y.frac)] {
                for (ix, wx) in [(x.lo.clone(), x0.clone()), (x.hi.clone(), x.frac.clone())] {
                    let sample =
                        self.grid_read(&nhwc, ix, iy.clone(), (w, h), a.dtype, (batch, l))?;
                    let weight = self.floating(wx, wy.clone(), Binary::Mul)?;
                    terms.push(self.grid_weight(sample, weight, a.dtype, batch, l)?);
                }
            }
            let top = self.floating(terms[0].clone(), terms[1].clone(), Binary::Add)?;
            let bottom = self.floating(terms[2].clone(), terms[3].clone(), Binary::Add)?;
            self.floating(top, bottom, Binary::Add)?
        };
        let nch = self.tmp(
            vec![sample],
            Op::Permute {
                axes: vec![0, 2, 1],
            },
        )?;
        self.emit(
            n.output,
            vec![nch],
            Op::Reshape {
                shape: vec![batch, c, oh, ow],
            },
        )?;
        Ok(())
    }
}

struct GridAxis {
    lo: String,
    hi: String,
    frac: String,
    tie_flip: Option<String>,
}

impl Compiler<'_> {
    /// Lower ONNX transposed convolution to native gather, multiply and
    /// reduction kernels. The same checked index plan is used by reverse
    /// tape execution in aixr-spatial-sequence.
    pub(super) fn lower_conv_transpose(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        use aixr_spatial_sequence::{ConvTransposeConfig, ConvTransposePlan};
        Self::arity(&n, 2, 3)?;
        let rank = a
            .shape
            .len()
            .checked_sub(2)
            .ok_or_else(|| invalid("ConvTranspose rank"))?;
        if !(1..=3).contains(&rank) || !a.dtype.is_float() {
            return Err(invalid("ConvTranspose rank/type"));
        }
        let w = self.info(&n.inputs[1])?.clone();
        if w.dtype != a.dtype || w.shape.len() != a.shape.len() {
            return Err(invalid("ConvTranspose weight"));
        }
        let vector =
            |n: &mut Node, key: &str, default: Vec<usize>, len: usize| -> Result<Vec<usize>> {
                let values = Self::axes_attr(n, key)?
                    .map(|v| {
                        v.into_iter()
                            .map(|i| {
                                usize::try_from(i).map_err(|_| invalid(format!("negative {key}")))
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                    .transpose()?
                    .unwrap_or(default);
                if values.len() != len {
                    return Err(invalid(format!("{key} rank mismatch")));
                }
                Ok(values)
            };
        let mut cfg = ConvTransposeConfig::new(rank);
        cfg.strides = vector(&mut n, "strides", cfg.strides, rank)?;
        cfg.dilations = vector(&mut n, "dilations", cfg.dilations, rank)?;
        cfg.output_padding = vector(&mut n, "output_padding", cfg.output_padding, rank)?;
        let explicit_pads = n.attrs.contains_key("pads");
        cfg.pads = vector(&mut n, "pads", cfg.pads, 2 * rank)?;
        cfg.groups = usize::try_from(Self::take_int(&mut n, "group", Some(1))?)
            .map_err(|_| invalid("group"))?;
        let kernel = vector(&mut n, "kernel_shape", w.shape[2..].to_vec(), rank)?;
        if kernel != w.shape[2..]
            || kernel.contains(&0)
            || cfg.strides.contains(&0)
            || cfg.dilations.contains(&0)
            || a.shape[2..].contains(&0)
        {
            return Err(invalid("ConvTranspose kernel or strides"));
        }
        let output = if n.attrs.contains_key("output_shape") {
            Some(vector(&mut n, "output_shape", vec![], rank)?)
        } else {
            None
        };
        let auto = Self::string(&mut n, "auto_pad", "NOTSET")?;
        match auto.as_str() {
            "NOTSET" => {}
            "VALID" if !explicit_pads => {}
            "SAME_UPPER" | "SAME_LOWER" if !explicit_pads => {
                for i in 0..rank {
                    let eff = kernel[i]
                        .checked_sub(1)
                        .and_then(|k| k.checked_mul(cfg.dilations[i]))
                        .and_then(|k| k.checked_add(1))
                        .ok_or_else(|| invalid("kernel overflow"))?;
                    let full = (a.shape[i + 2] - 1)
                        .checked_mul(cfg.strides[i])
                        .and_then(|v| v.checked_add(eff))
                        .and_then(|v| v.checked_add(cfg.output_padding[i]))
                        .ok_or_else(|| invalid("output overflow"))?;
                    let target = if let Some(ref o) = output {
                        o[i]
                    } else {
                        a.shape[i + 2]
                            .checked_mul(cfg.strides[i])
                            .ok_or_else(|| invalid("output overflow"))?
                    };
                    let padding = full
                        .checked_sub(target)
                        .ok_or_else(|| invalid("negative automatic pads"))?;
                    cfg.pads[i] = if auto == "SAME_LOWER" {
                        padding - padding / 2
                    } else {
                        padding / 2
                    };
                    cfg.pads[i + rank] = padding - cfg.pads[i];
                }
            }
            _ => {
                return Err(invalid(
                    "unsupported ConvTranspose auto_pad or conflicting pads",
                ))
            }
        }
        Self::no_attrs(&n)?;
        let remaining = self.l.max_logical_bytes.saturating_sub(self.logical_bytes);
        cfg.max_elements = self.l.max_elements.min(remaining / 32);
        let plan =
            ConvTransposePlan::new(&a.shape, &w.shape, &cfg).map_err(|e| invalid(e.to_string()))?;
        if output
            .as_ref()
            .is_some_and(|o| o.as_slice() != &plan.output_shape[2..])
        {
            return Err(invalid("output_shape conflicts with inferred geometry"));
        }
        let channels = plan.output_shape[1];
        if let Some(bias) = Self::optional(&n, 2) {
            let info = self.info(bias)?;
            if info.dtype != a.dtype || info.shape != [channels] {
                return Err(invalid("ConvTranspose bias"));
            }
        }
        let pad = |c: &mut Self, id: String, size: usize| -> Result<String> {
            let flat = c.reshape_value(id, vec![size])?;
            let z = c.float(a.dtype, vec![1], vec![0.])?;
            c.tmp(vec![flat, z], Op::Concat { axis: 0 })
        };
        let x = pad(self, n.inputs[0].clone(), plan.input_elements)?;
        let w = pad(self, n.inputs[1].clone(), plan.weight_elements)?;
        let shape = vec![plan.input_indices.len()];
        let xi = self.i64_constant(
            shape.clone(),
            plan.input_indices.into_iter().map(|i| i as i64).collect(),
        )?;
        let wi = self.i64_constant(
            shape,
            plan.weight_indices.into_iter().map(|i| i as i64).collect(),
        )?;
        let x = self.tmp(vec![x, xi], Op::GatherAxis { axis: 0 })?;
        let w = self.tmp(vec![w, wi], Op::GatherAxis { axis: 0 })?;
        let terms = self.floating(x, w, Binary::Mul)?;
        let len = plan
            .output_shape
            .iter()
            .try_fold(1usize, |p, &v| p.checked_mul(v))
            .ok_or_else(|| invalid("output overflow"))?;
        let matrix = self.reshape_value(terms, vec![len, plan.terms])?;
        let sum = self.tmp(
            vec![matrix],
            Op::FloatReduceAxes {
                op: FloatReduce::Sum,
                axes: vec![1],
                keepdim: false,
            },
        )?;
        let out = self.reshape_value(sum, plan.output_shape.clone())?;
        if let Some(bias) = Self::optional(&n, 2) {
            let mut bias_shape = vec![1; rank + 2];
            bias_shape[1] = channels;
            let bias = self.reshape_value(bias.to_string(), bias_shape)?;
            self.emit(
                n.outputs[0].clone(),
                vec![out, bias],
                Op::FloatBinary { op: Binary::Add },
            )?;
        } else {
            self.emit(
                n.outputs[0].clone(),
                vec![out],
                Op::Reshape {
                    shape: plan.output_shape,
                },
            )?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EinsumToken {
    Label(usize),
    Ellipsis,
}

fn einsum_tokens(s: &str) -> Result<Vec<EinsumToken>> {
    let mut out = Vec::new();
    let mut bytes = s.bytes().peekable();
    while let Some(b) = bytes.next() {
        match b {
            b'a'..=b'z' => out.push(EinsumToken::Label(usize::from(b - b'a') + 26)),
            b'A'..=b'Z' => out.push(EinsumToken::Label(usize::from(b - b'A'))),
            b'.' if bytes.next() == Some(b'.') && bytes.next() == Some(b'.') => {
                if out.contains(&EinsumToken::Ellipsis) {
                    return Err(invalid("duplicate Einsum ellipsis"));
                }
                out.push(EinsumToken::Ellipsis);
            }
            _ => return Err(invalid("invalid Einsum subscript")),
        }
    }
    Ok(out)
}

impl Compiler<'_> {
    /// General checked contraction lowering. Repeated labels select the
    /// diagonal; ONNX requires equal ellipsis widths. Materialized contraction volume
    /// is bounded before any coordinate arrays are allocated.
    pub(super) fn lower_einsum(&mut self, mut n: Node) -> Result<()> {
        let equation = Self::string(&mut n, "equation", "")?;
        let eq: String = equation
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        Self::no_attrs(&n)?;
        let (left, right) = eq
            .split_once("->")
            .map_or((eq.as_str(), None), |(a, b)| (a, Some(b)));
        let operands = left
            .split(',')
            .map(einsum_tokens)
            .collect::<Result<Vec<_>>>()?;
        if operands.len() != n.inputs.len() || operands.is_empty() {
            return Err(invalid("Einsum operand arity"));
        }
        let values = n
            .inputs
            .iter()
            .map(|x| self.info(x).cloned())
            .collect::<Result<Vec<_>>>()?;
        let dt = values[0].dtype;
        if !dt.is_float() || values.iter().any(|v| v.dtype != dt) {
            return Err(invalid("Einsum requires matching floating dtypes"));
        }
        let widths = operands
            .iter()
            .zip(&values)
            .map(|(labels, value)| {
                let explicit = labels
                    .iter()
                    .filter(|t| matches!(t, EinsumToken::Label(_)))
                    .count();
                let width = value
                    .shape
                    .len()
                    .checked_sub(explicit)
                    .ok_or_else(|| invalid("Einsum rank"))?;
                if !labels.contains(&EinsumToken::Ellipsis) && width != 0 {
                    return Err(invalid("Einsum rank mismatch"));
                }
                Ok(width)
            })
            .collect::<Result<Vec<_>>>()?;
        // ONNX Einsum-12 requires every occurrence of ellipsis to
        // represent the same number of dimensions (unlike NumPy).
        let mut ellipses = operands
            .iter()
            .zip(&widths)
            .filter(|(tokens, _)| tokens.contains(&EinsumToken::Ellipsis))
            .map(|(_, &width)| width);
        if let Some(first) = ellipses.next() {
            if ellipses.any(|width| width != first) {
                return Err(invalid("ONNX Einsum ellipsis widths differ"));
            }
        }
        let max_ellipsis = widths.iter().copied().max().unwrap_or(0);
        let expand = |tokens: &[EinsumToken], width: usize| -> Vec<usize> {
            tokens
                .iter()
                .flat_map(|t| match t {
                    EinsumToken::Label(x) => vec![*x],
                    EinsumToken::Ellipsis => {
                        (52 + max_ellipsis - width..52 + max_ellipsis).collect()
                    }
                })
                .collect()
        };
        let labels = operands
            .iter()
            .zip(&widths)
            .map(|(t, &w)| expand(t, w))
            .collect::<Vec<_>>();
        let mut dims = BTreeMap::<usize, usize>::new();
        let mut uses = BTreeMap::<usize, usize>::new();
        for (labels, v) in labels.iter().zip(&values) {
            let mut local = BTreeMap::new();
            for (&l, &d) in labels.iter().zip(&v.shape) {
                if local.insert(l, d).is_some_and(|prev| prev != d) {
                    return Err(invalid("Einsum diagonal dimensions differ"));
                }
                let extent = dims.entry(l).or_insert(d);
                if *extent != d && *extent != 1 && d != 1 {
                    return Err(invalid("Einsum broadcast dimensions differ"));
                }
                if *extent == 1 {
                    *extent = d;
                }
                *uses.entry(l).or_default() += 1;
            }
        }
        let output = if let Some(r) = right {
            expand(&einsum_tokens(r)?, max_ellipsis)
        } else {
            (52..52 + max_ellipsis)
                .chain(
                    uses.iter()
                        .filter(|(l, c)| **l < 52 && **c == 1)
                        .map(|(l, _)| *l),
                )
                .collect()
        };
        let set = output.iter().copied().collect::<BTreeSet<_>>();
        if set.len() != output.len() || output.iter().any(|l| !dims.contains_key(l)) {
            return Err(invalid("invalid Einsum output labels"));
        }
        let reduced = dims
            .keys()
            .filter(|l| !set.contains(l))
            .copied()
            .collect::<Vec<_>>();
        let shape = output.iter().map(|l| dims[l]).collect::<Vec<_>>();
        let reduction_shape = reduced.iter().map(|l| dims[l]).collect::<Vec<_>>();
        let product = |shape: &[usize]| {
            shape.iter().try_fold(1usize, |p, &d| {
                p.checked_mul(d)
                    .ok_or_else(|| invalid("Einsum volume overflow"))
            })
        };
        let elements = product(&shape)?;
        let contraction = product(&reduction_shape)?;
        let volume = elements
            .checked_mul(contraction)
            .ok_or_else(|| invalid("Einsum volume overflow"))?;
        self.checked_vector(elements, dt)?;
        if volume == 0 {
            let id = self.float(dt, shape.clone(), vec![0.; elements])?;
            self.emit(n.outputs.remove(0), vec![id], Op::Reshape { shape })?;
            return Ok(());
        }
        // Fast route for the ubiquitous rank-two matrix contraction.
        if labels.len() == 2
            && labels[0].len() == 2
            && labels[1].len() == 2
            && output == [labels[0][0], labels[1][1]]
            && reduced == [labels[0][1]]
            && labels[0][1] == labels[1][0]
            && values[0].shape[1] == values[1].shape[0]
        {
            self.emit(n.outputs.remove(0), n.inputs, Op::FloatMatmul)?;
            return Ok(());
        }
        // Pairwise unique-label contractions map to batched GEMM rather
        // than constructing O(output × reduction) repeated gather indices.
        // Shared output axes are batch dimensions; left/right-only axes are
        // collapsed into M/N, shared reduced axes into K. Reorder result
        // axes back to ONNX's explicit output order. A one-sided reduction
        // or diagonal still takes the general checked gather/reduce route.
        if labels.len() == 2
            && labels
                .iter()
                .all(|v| v.iter().copied().collect::<BTreeSet<_>>().len() == v.len())
            && reduced
                .iter()
                .all(|l| labels[0].contains(l) && labels[1].contains(l))
        {
            let batch: Vec<_> = output
                .iter()
                .copied()
                .filter(|l| labels[0].contains(l) && labels[1].contains(l))
                .collect();
            let lhs: Vec<_> = output
                .iter()
                .copied()
                .filter(|l| labels[0].contains(l) && !labels[1].contains(l))
                .collect();
            let rhs: Vec<_> = output
                .iter()
                .copied()
                .filter(|l| labels[1].contains(l) && !labels[0].contains(l))
                .collect();
            let lorder: Vec<_> = batch.iter().chain(&lhs).chain(&reduced).copied().collect();
            let rorder: Vec<_> = batch.iter().chain(&reduced).chain(&rhs).copied().collect();
            if lorder.len() == labels[0].len() && rorder.len() == labels[1].len() {
                let b = product(&batch.iter().map(|l| dims[l]).collect::<Vec<_>>())?;
                let m = product(&lhs.iter().map(|l| dims[l]).collect::<Vec<_>>())?;
                let nn = product(&rhs.iter().map(|l| dims[l]).collect::<Vec<_>>())?;
                let mut operands = Vec::new();
                for (i, order) in [lorder, rorder].into_iter().enumerate() {
                    let permutation = order
                        .iter()
                        .map(|l| {
                            labels[i]
                                .iter()
                                .position(|x| x == l)
                                .ok_or_else(|| invalid("Einsum contraction order"))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let moved = if permutation.iter().copied().eq(0..permutation.len()) {
                        n.inputs[i].clone()
                    } else {
                        self.tmp(vec![n.inputs[i].clone()], Op::Permute { axes: permutation })?
                    };
                    let target = order.iter().map(|l| dims[l]).collect::<Vec<_>>();
                    let expanded = if self.info(&moved)?.shape == target {
                        moved
                    } else {
                        self.tmp(vec![moved], Op::Broadcast { shape: target })?
                    };
                    let matrix_shape = if i == 0 {
                        vec![b, m, contraction]
                    } else {
                        vec![b, contraction, nn]
                    };
                    operands.push(self.reshape_value(expanded, matrix_shape)?);
                }
                let z = self.tmp(operands, Op::FloatMatmul)?;
                let canonical: Vec<_> = batch.iter().chain(&lhs).chain(&rhs).copied().collect();
                let z = self.reshape_value(z, canonical.iter().map(|l| dims[l]).collect())?;
                let axes = output
                    .iter()
                    .map(|l| canonical.iter().position(|x| x == l).unwrap())
                    .collect::<Vec<_>>();
                if axes.iter().copied().eq(0..axes.len()) {
                    self.emit(n.outputs.remove(0), vec![z], Op::Reshape { shape })?;
                } else {
                    self.emit(n.outputs.remove(0), vec![z], Op::Permute { axes })?;
                }
                return Ok(());
            }
        }
        self.checked_vector(volume, DType::I64)?;
        let iteration = output.iter().chain(&reduced).copied().collect::<Vec<_>>();
        let extents = iteration.iter().map(|l| dims[l]).collect::<Vec<_>>();
        let mut accumulated: Option<String> = None;
        for ((id, value), subscripts) in n.inputs.iter().zip(&values).zip(&labels) {
            let positions = subscripts
                .iter()
                .map(|l| {
                    iteration
                        .iter()
                        .position(|q| q == l)
                        .ok_or_else(|| invalid("Einsum label"))
                })
                .collect::<Result<Vec<_>>>()?;
            if subscripts.iter().copied().collect::<BTreeSet<_>>().len() == subscripts.len()
                && extents.len() <= self.l.max_rank
            {
                let mut order: Vec<_> = (0..positions.len()).collect();
                order.sort_by_key(|&i| positions[i]);
                let moved = if order.iter().copied().eq(0..order.len()) {
                    id.clone()
                } else {
                    self.tmp(vec![id.clone()], Op::Permute { axes: order })?
                };
                let mut expanded_shape = vec![1; extents.len()];
                for (&p, &d) in positions.iter().zip(&value.shape) {
                    expanded_shape[p] = d;
                }
                let aligned = self.reshape_value(moved, expanded_shape)?;
                let expanded = self.tmp(
                    vec![aligned],
                    Op::Broadcast {
                        shape: extents.clone(),
                    },
                )?;
                let gathered = self.reshape_value(expanded, vec![volume])?;
                accumulated = Some(if let Some(prior) = accumulated {
                    self.floating(prior, gathered, Binary::Mul)?
                } else {
                    gathered
                });
                continue;
            }
            let len = product(&value.shape)?;
            let flat = self.reshape_value(id.clone(), vec![len])?;
            let mut indices = Vec::new();
            indices
                .try_reserve_exact(volume)
                .map_err(|_| invalid("Einsum index budget"))?;
            let mut coordinate = vec![0; iteration.len()];
            for i in 0..volume {
                let mut r = i;
                for j in (0..extents.len()).rev() {
                    coordinate[j] = r % extents[j];
                    r /= extents[j];
                }
                let mut ix = 0usize;
                for (&p, &d) in positions.iter().zip(&value.shape) {
                    ix = ix
                        .checked_mul(d)
                        .and_then(|v| v.checked_add(if d == 1 { 0 } else { coordinate[p] }))
                        .ok_or_else(|| invalid("Einsum index overflow"))?;
                }
                indices.push(i64::try_from(ix).map_err(|_| invalid("Einsum index width"))?);
            }
            let index = self.i64_constant(vec![volume], indices)?;
            let gathered = self.tmp(vec![flat, index], Op::GatherAxis { axis: 0 })?;
            accumulated = Some(if let Some(prior) = accumulated {
                self.floating(prior, gathered, Binary::Mul)?
            } else {
                gathered
            });
        }
        let product = accumulated.ok_or_else(|| invalid("Einsum no operands"))?;
        let reduced_value = if reduced.is_empty() {
            product
        } else {
            let matrix = self.reshape_value(product, vec![elements, contraction])?;
            self.tmp(
                vec![matrix],
                Op::FloatReduceAxes {
                    op: FloatReduce::Sum,
                    axes: vec![1],
                    keepdim: false,
                },
            )?
        };
        self.emit(
            n.outputs.remove(0),
            vec![reduced_value],
            Op::Reshape { shape },
        )?;
        Ok(())
    }
}

struct RecurrentActivation {
    name: String,
    alpha: f32,
    beta: f32,
}

impl Compiler<'_> {
    fn recurrent_slice(
        &mut self,
        id: &str,
        axis: usize,
        start: usize,
        end: usize,
    ) -> Result<String> {
        self.tmp(
            vec![id.to_owned()],
            Op::Slice {
                axis,
                start,
                end,
                step: 1,
            },
        )
    }
    fn recurrent_gate(&mut self, id: &str, gate: usize, hidden: usize) -> Result<String> {
        self.recurrent_slice(id, 1, gate * hidden, (gate + 1) * hidden)
    }
    fn recurrent_affine(
        &mut self,
        data: &str,
        weights: &str,
        bias: Option<&str>,
    ) -> Result<String> {
        let result = self.tmp(vec![data.to_owned(), weights.to_owned()], Op::FloatMatmul)?;
        if let Some(b) = bias {
            self.floating(result, b.to_owned(), Binary::Add)
        } else {
            Ok(result)
        }
    }
    fn recurrent_activation(
        &mut self,
        mut input: String,
        activation: &RecurrentActivation,
        clip: Option<&(String, String)>,
    ) -> Result<String> {
        if let Some((lo, hi)) = clip {
            input = self.floating(input, lo.clone(), Binary::Max)?;
            input = self.floating(input, hi.clone(), Binary::Min)?;
        }
        use tg::FloatUnary as U;
        let op = match activation.name.as_str() {
            "sigmoid" => Some(U::Sigmoid),
            "tanh" => Some(U::Tanh),
            "relu" => Some(U::Relu),
            "softplus" => Some(U::Softplus),
            _ => None,
        };
        if let Some(op) = op {
            return self.tmp(vec![input], Op::FloatUnary { op });
        }
        let dt = self.info(&input)?.dtype;
        let zero = self.scalar(dt, 0.)?;
        let one = self.scalar(dt, 1.)?;
        let alpha = self.scalar(dt, activation.alpha.into())?;
        let beta = self.scalar(dt, activation.beta.into())?;
        match activation.name.as_str() {
            "affine" | "hardsigmoid" => {
                let scaled = self.floating(input, alpha, Binary::Mul)?;
                let shifted = self.floating(scaled, beta, Binary::Add)?;
                if activation.name == "hardsigmoid" {
                    let low = self.floating(shifted, zero, Binary::Max)?;
                    self.floating(low, one, Binary::Min)
                } else {
                    Ok(shifted)
                }
            }
            "scaledtanh" => {
                let scaled = self.floating(input, beta, Binary::Mul)?;
                let tanh = self.tmp(vec![scaled], Op::FloatUnary { op: U::Tanh })?;
                self.floating(tanh, alpha, Binary::Mul)
            }
            "leakyrelu" => {
                let positive = self.cmp(input.clone(), zero, Compare::Gt)?;
                let negative = self.floating(input.clone(), alpha, Binary::Mul)?;
                self.select(positive, input, negative)
            }
            "thresholdedrelu" => {
                let positive = self.cmp(input.clone(), alpha, Compare::Gt)?;
                self.select(positive, input, zero)
            }
            "elu" => {
                let positive = self.cmp(input.clone(), zero.clone(), Compare::Gt)?;
                let negative = self.floating(input.clone(), zero, Binary::Min)?;
                let exp = self.tmp(vec![negative], Op::FloatUnary { op: U::Exp })?;
                let minus = self.floating(exp, one, Binary::Sub)?;
                let scaled = self.floating(minus, alpha, Binary::Mul)?;
                self.select(positive, input, scaled)
            }
            "softsign" => {
                let abs = self.tmp(vec![input.clone()], Op::FloatUnary { op: U::Abs })?;
                let denom = self.floating(abs, one, Binary::Add)?;
                self.floating(input, denom, Binary::Div)
            }
            _ => Err(invalid("unsupported recurrent activation")),
        }
    }
    /// Shape-specialized native ONNX GRU/LSTM. Each recurrent step is
    /// real native graph arithmetic; optional I32 sequence lengths are
    /// guarded metadata and pad masks, never inferred from tensor data.
    pub(super) fn lower_recurrent(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        let lstm = n.op == "LSTM";
        Self::arity(&n, 3, if lstm { 8 } else { 6 })?;
        let gates = if lstm { 4 } else { 3 };
        if !a.dtype.is_float() || a.shape.len() != 3 || a.shape.contains(&0) {
            return Err(invalid("recurrent input shape or dtype"));
        }
        let dt = a.dtype;
        let layout = Self::flag(&mut n, "layout", false)?;
        if layout && self.opset < 14 {
            return Err(invalid("recurrent layout requires opset >=14"));
        }
        let (time, batch, input) = if layout {
            (a.shape[1], a.shape[0], a.shape[2])
        } else {
            (a.shape[0], a.shape[1], a.shape[2])
        };
        let hidden = usize::try_from(Self::take_int(&mut n, "hidden_size", None)?)
            .map_err(|_| invalid("hidden_size"))?;
        if hidden == 0 {
            return Err(invalid("hidden_size must be positive"));
        }
        let width = hidden
            .checked_mul(gates)
            .ok_or_else(|| invalid("recurrent gate width overflow"))?;
        let direction = Self::string(&mut n, "direction", "forward")?;
        let dirs = match direction.as_str() {
            "forward" | "reverse" => 1,
            "bidirectional" => 2,
            _ => return Err(invalid("invalid recurrent direction")),
        };
        let defaults = if lstm {
            vec!["Sigmoid", "Tanh", "Tanh"]
        } else {
            vec!["Sigmoid", "Tanh"]
        };
        let per_direction = defaults.len();
        let activations = match n.attrs.remove("activations") {
            None => (0..dirs)
                .flat_map(|_| defaults.iter().map(|s| s.to_string()))
                .collect::<Vec<_>>(),
            Some(Attr::Strings(v)) if v.len() == dirs * per_direction => v,
            _ => return Err(invalid("recurrent activations count/type")),
        };
        let mut take_params = |name: &str| -> Result<Vec<f32>> {
            match n.attrs.remove(name) {
                None => Ok(vec![]),
                Some(Attr::Floats(v)) if v.iter().all(|x| x.is_finite()) => Ok(v),
                _ => Err(invalid("invalid recurrent activation parameter list")),
            }
        };
        let alphas = take_params("activation_alpha")?;
        let betas = take_params("activation_beta")?;
        let mut alphas = alphas.into_iter();
        let mut betas = betas.into_iter();
        let activations = activations
            .into_iter()
            .map(|name| {
                // ONNX recurrent lists are consumed only by functions that
                // use the corresponding parameter, in activation order across
                // directions. Defaults follow the pinned ORT recurrent profile.
                let name = name.to_ascii_lowercase();
                let (a, b) = match name.as_str() {
                    "affine" | "scaledtanh" => (Some(0.), Some(0.)),
                    "hardsigmoid" => (Some(0.2), Some(0.5)),
                    "leakyrelu" => (Some(0.01), None),
                    "thresholdedrelu" => (Some(0.), None),
                    "elu" => (Some(1.), None),
                    "sigmoid" | "tanh" | "relu" | "softsign" | "softplus" => (None, None),
                    _ => return Err(invalid("unsupported recurrent activation")),
                };
                Ok(RecurrentActivation {
                    name,
                    alpha: a.map_or(0., |d| alphas.next().unwrap_or(d)),
                    beta: b.map_or(0., |d| betas.next().unwrap_or(d)),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if alphas.next().is_some() || betas.next().is_some() {
            return Err(invalid("excess recurrent activation parameters"));
        }
        let clip = if n.attrs.contains_key("clip") {
            let x = Self::real_attr(&mut n, "clip", 0.)?;
            if x < 0. {
                return Err(invalid("negative recurrent clip"));
            }
            Some((self.scalar(dt, -x)?, self.scalar(dt, x)?))
        } else {
            None
        };
        let linear_before_reset = if lstm {
            false
        } else {
            Self::flag(&mut n, "linear_before_reset", false)?
        };
        let input_forget = if lstm {
            Self::flag(&mut n, "input_forget", false)?
        } else {
            false
        };
        Self::no_attrs(&n)?;
        let check = |c: &Self, id: &str, shape: &[usize]| -> Result<()> {
            let v = c.info(id)?;
            if v.dtype != dt || v.shape != shape {
                return Err(invalid("recurrent parameter dtype/shape"));
            }
            Ok(())
        };
        check(self, &n.inputs[1], &[dirs, width, input])?;
        check(self, &n.inputs[2], &[dirs, width, hidden])?;
        let bias_width = width
            .checked_mul(2)
            .ok_or_else(|| invalid("recurrent bias width overflow"))?;
        if let Some(b) = Self::optional(&n, 3) {
            check(self, b, &[dirs, bias_width])?;
        }
        let initial_shape = if layout {
            vec![batch, dirs, hidden]
        } else {
            vec![dirs, batch, hidden]
        };
        for index in [5, 6] {
            if let Some(id) = Self::optional(&n, index) {
                check(self, id, &initial_shape)?;
            }
        }
        let peephole_width = hidden
            .checked_mul(3)
            .ok_or_else(|| invalid("recurrent peephole overflow"))?;
        if let Some(p) = Self::optional(&n, 7) {
            check(self, p, &[dirs, peephole_width])?;
        }
        let lens = if let Some(id) = Self::optional(&n, 4) {
            match self.constants.get(id) {
                Some(tg::Literal {
                    shape,
                    data: Data::I32(v),
                }) if shape == &[batch] && v.len() == batch => {
                    let lengths = v
                        .iter()
                        .map(|&v| {
                            usize::try_from(v).map_err(|_| invalid("negative sequence length"))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if lengths.iter().any(|&v| v > time) {
                        return Err(invalid("recurrent sequence length exceeds time"));
                    }
                    lengths
                }
                _ => {
                    return Err(invalid(
                        "recurrent sequence_lens must be I32 metadata vector",
                    ))
                }
            }
        } else {
            vec![time; batch]
        };
        // Reject huge unroll before constructing many nodes/metadata vectors.
        count(
            time.checked_mul(dirs)
                .and_then(|v| v.checked_mul(20))
                .ok_or_else(|| invalid("recurrent unroll overflow"))?,
            self.l.max_nodes,
            "recurrent minimum unroll nodes",
        )?;
        let x = if layout {
            self.tmp(
                vec![n.inputs[0].clone()],
                Op::Permute {
                    axes: vec![1, 0, 2],
                },
            )?
        } else {
            n.inputs[0].clone()
        };
        let state = |c: &mut Self, port: usize, d: usize| -> Result<String> {
            if let Some(id) = Self::optional(&n, port) {
                let axis = usize::from(layout);
                let sl = c.recurrent_slice(id, axis, d, d + 1)?;
                c.reshape_value(sl, vec![batch, hidden])
            } else {
                let z = c.scalar(dt, 0.)?;
                c.tmp(
                    vec![z],
                    Op::Broadcast {
                        shape: vec![batch, hidden],
                    },
                )
            }
        };
        let weight = |c: &mut Self, port: usize, d: usize, cols: usize| -> Result<String> {
            let slice = c.recurrent_slice(&n.inputs[port], 0, d, d + 1)?;
            let matrix = c.reshape_value(slice, vec![width, cols])?;
            c.tmp(vec![matrix], Op::Permute { axes: vec![1, 0] })
        };
        let mut all_y = Vec::new();
        let mut all_h = Vec::new();
        let mut all_c = Vec::new();
        let one = self.scalar(dt, 1.)?;
        let zero = self.scalar(dt, 0.)?;
        for d in 0..dirs {
            let wi = weight(self, 1, d, input)?;
            let wr = weight(self, 2, d, hidden)?;
            let (bi, br) = if let Some(id) = Self::optional(&n, 3) {
                let row = self.recurrent_slice(id, 0, d, d + 1)?;
                let row = self.reshape_value(row, vec![bias_width])?;
                (
                    Some(self.recurrent_slice(&row, 0, 0, width)?),
                    Some(self.recurrent_slice(&row, 0, width, bias_width)?),
                )
            } else {
                (None, None)
            };
            let peepholes = if let Some(id) = Self::optional(&n, 7) {
                let row = self.recurrent_slice(id, 0, d, d + 1)?;
                let row = self.reshape_value(row, vec![peephole_width])?;
                Some([
                    self.recurrent_slice(&row, 0, 0, hidden)?,
                    self.recurrent_slice(&row, 0, hidden, 2 * hidden)?,
                    self.recurrent_slice(&row, 0, 2 * hidden, 3 * hidden)?,
                ])
            } else {
                None
            };
            let mut h = state(self, 5, d)?;
            let mut cell = if lstm { Some(state(self, 6, d)?) } else { None };
            let activation = &activations[d * per_direction..(d + 1) * per_direction];
            let reverse = direction == "reverse" || (direction == "bidirectional" && d == 1);
            let mut outputs = Vec::with_capacity(time);
            for step in 0..time {
                let t = if reverse { time - 1 - step } else { step };
                let xt = self.recurrent_slice(&x, 0, t, t + 1)?;
                let xt = self.reshape_value(xt, vec![batch, input])?;
                let xi = self.recurrent_affine(&xt, &wi, bi.as_deref())?;
                let hr = self.recurrent_affine(&h, &wr, br.as_deref())?;
                let mask = if lens.iter().all(|&len| t < len) {
                    None
                } else {
                    Some(self.literal(
                        vec![batch, 1],
                        Data::Bool(lens.iter().map(|&len| t < len).collect()),
                    )?)
                };
                let next = if lstm {
                    // ONNX LSTM weight gate order: i, o, f, c.
                    let prev = cell.as_ref().unwrap().clone();
                    let combined = self.floating(xi, hr, Binary::Add)?;
                    let mut i = self.recurrent_gate(&combined, 0, hidden)?;
                    let mut f = self.recurrent_gate(&combined, 2, hidden)?;
                    if let Some(p) = &peepholes {
                        let pi = self.floating(prev.clone(), p[0].clone(), Binary::Mul)?;
                        i = self.floating(i, pi, Binary::Add)?;
                        let pf = self.floating(prev.clone(), p[2].clone(), Binary::Mul)?;
                        f = self.floating(f, pf, Binary::Add)?;
                    }
                    let i = self.recurrent_activation(i, &activation[0], clip.as_ref())?;
                    let f = if input_forget {
                        self.floating(one.clone(), i.clone(), Binary::Sub)?
                    } else {
                        self.recurrent_activation(f, &activation[0], clip.as_ref())?
                    };
                    let z = self.recurrent_gate(&combined, 3, hidden)?;
                    let z = self.recurrent_activation(z, &activation[1], clip.as_ref())?;
                    let kept = self.floating(f, prev.clone(), Binary::Mul)?;
                    let written = self.floating(i, z, Binary::Mul)?;
                    let candidate = self.floating(kept, written, Binary::Add)?;
                    let mut o = self.recurrent_gate(&combined, 1, hidden)?;
                    if let Some(p) = &peepholes {
                        let po = self.floating(candidate.clone(), p[1].clone(), Binary::Mul)?;
                        o = self.floating(o, po, Binary::Add)?;
                    }
                    let o = self.recurrent_activation(o, &activation[0], clip.as_ref())?;
                    let g = self.recurrent_activation(
                        candidate.clone(),
                        &activation[2],
                        clip.as_ref(),
                    )?;
                    cell = Some(if let Some(m) = &mask {
                        self.select(m.clone(), candidate, prev)?
                    } else {
                        candidate
                    });
                    self.floating(o, g, Binary::Mul)?
                } else {
                    // ONNX GRU weight order z,r,h; reset-before and
                    // linear_before_reset=1 use distinct candidate equations.
                    let xz = self.recurrent_gate(&xi, 0, hidden)?;
                    let hz = self.recurrent_gate(&hr, 0, hidden)?;
                    let z = self.floating(xz, hz, Binary::Add)?;
                    let z = self.recurrent_activation(z, &activation[0], clip.as_ref())?;
                    let xr = self.recurrent_gate(&xi, 1, hidden)?;
                    let rr = self.recurrent_gate(&hr, 1, hidden)?;
                    let r = self.floating(xr, rr, Binary::Add)?;
                    let r = self.recurrent_activation(r, &activation[0], clip.as_ref())?;
                    let xn = self.recurrent_gate(&xi, 2, hidden)?;
                    let rn = if linear_before_reset {
                        let hn = self.recurrent_gate(&hr, 2, hidden)?;
                        self.floating(r, hn, Binary::Mul)?
                    } else {
                        let reset = self.floating(r, h.clone(), Binary::Mul)?;
                        let wrn = self.recurrent_slice(&wr, 1, 2 * hidden, 3 * hidden)?;
                        let brn = br
                            .as_ref()
                            .map(|b| self.recurrent_slice(b, 0, 2 * hidden, 3 * hidden))
                            .transpose()?;
                        self.recurrent_affine(&reset, &wrn, brn.as_deref())?
                    };
                    let candidate = self.floating(xn, rn, Binary::Add)?;
                    let candidate =
                        self.recurrent_activation(candidate, &activation[1], clip.as_ref())?;
                    let keep = self.floating(z.clone(), h.clone(), Binary::Mul)?;
                    let remainder = self.floating(one.clone(), z, Binary::Sub)?;
                    let add = self.floating(remainder, candidate, Binary::Mul)?;
                    self.floating(keep, add, Binary::Add)?
                };
                if let Some(m) = mask {
                    h = self.select(m.clone(), next, h)?;
                    let y = self.select(m, h.clone(), zero.clone())?;
                    outputs.push(y);
                } else {
                    h = next;
                    outputs.push(h.clone());
                }
            }
            if reverse {
                outputs.reverse();
            }
            all_y.push(self.tmp(outputs, Op::Stack { axis: 0 })?);
            all_h.push(h);
            if let Some(c) = cell {
                all_c.push(c);
            }
        }
        let y = self.tmp(all_y, Op::Stack { axis: 1 })?;
        let h = self.tmp(all_h, Op::Stack { axis: 0 })?;
        let cell = if lstm {
            Some(self.tmp(all_c, Op::Stack { axis: 0 })?)
        } else {
            None
        };
        for (i, id) in [Some(y), Some(h), cell].into_iter().enumerate() {
            if let (Some(name), Some(id)) = (n.outputs.get(i).filter(|s| !s.is_empty()), id) {
                let op = if layout {
                    Op::Permute {
                        axes: if i == 0 {
                            vec![2, 0, 1, 3]
                        } else {
                            vec![1, 0, 2]
                        },
                    }
                } else {
                    Op::Reshape {
                        shape: self.info(&id)?.shape.clone(),
                    }
                };
                self.emit(name.clone(), vec![id], op)?;
            }
        }
        Ok(())
    }
}

impl Compiler<'_> {
    pub(super) fn lower_gemm(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 2, 3)?;
        let b = self.info(&n.inputs[1])?.clone();
        if !a.dtype.is_float() || a.dtype != b.dtype || a.shape.len() != 2 || b.shape.len() != 2 {
            return Err(invalid("Gemm requires equal floating rank-two operands"));
        }
        let ta = Self::flag(&mut n, "transA", false)?;
        let tb = Self::flag(&mut n, "transB", false)?;
        let alpha = Self::real_attr(&mut n, "alpha", 1.)?;
        let beta = Self::real_attr(&mut n, "beta", 1.)?;
        Self::no_attrs(&n)?;
        let mut x = n.inputs[0].clone();
        let mut y = n.inputs[1].clone();
        if ta {
            x = self.tmp(vec![x], Op::Permute { axes: vec![1, 0] })?;
        }
        if tb {
            y = self.tmp(vec![y], Op::Permute { axes: vec![1, 0] })?;
        }
        let mut out = self.tmp(vec![x, y], Op::FloatMatmul)?;
        let wanted = self.info(&out)?.shape.clone();
        if alpha != 1. {
            let s = self.scalar(a.dtype, alpha)?;
            out = self.floating(out, s, Binary::Mul)?;
        }
        if let Some(c) = Self::optional(&n, 2) {
            let mut c = c.to_owned();
            if self.info(&c)?.dtype != a.dtype {
                return Err(invalid("Gemm bias dtype"));
            }
            if beta != 1. {
                let s = self.scalar(a.dtype, beta)?;
                c = self.floating(c, s, Binary::Mul)?;
            }
            out = self.floating(out, c, Binary::Add)?;
            if self.info(&out)?.shape != wanted {
                return Err(invalid("Gemm bias must broadcast to output"));
            }
        }
        self.emit(n.output, vec![out], Op::Reshape { shape: wanted })?;
        Ok(())
    }
    pub(super) fn lower_normalized_exp(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 1, 1)?;
        if !a.dtype.is_float() || a.shape.is_empty() {
            return Err(invalid("Softmax requires floating non-scalar input"));
        }
        let axis = Self::axis(Self::take_int(&mut n, "axis", Some(-1))?, a.shape.len())?;
        Self::no_attrs(&n)?;
        let source = n.inputs[0].clone();
        let max = self.tmp(
            vec![source.clone()],
            Op::FloatReduceAxes {
                op: tg::FloatReduce::Max,
                axes: vec![axis],
                keepdim: true,
            },
        )?;
        let centered = self.floating(source, max, Binary::Sub)?;
        let exp = self.tmp(
            vec![centered.clone()],
            Op::FloatUnary {
                op: tg::FloatUnary::Exp,
            },
        )?;
        let sum = self.tmp(
            vec![exp.clone()],
            Op::FloatReduceAxes {
                op: tg::FloatReduce::Sum,
                axes: vec![axis],
                keepdim: true,
            },
        )?;
        let result = if n.op == "LogSoftmax" {
            let log = self.tmp(
                vec![sum],
                Op::FloatUnary {
                    op: tg::FloatUnary::Log,
                },
            )?;
            self.floating(centered, log, Binary::Sub)?
        } else {
            self.floating(exp, sum, Binary::Div)?
        };
        self.emit(n.output, vec![result], Op::Reshape { shape: a.shape })?;
        Ok(())
    }
    pub(super) fn lower_layer_normalization(
        &mut self,
        mut n: Node,
        a: tg::ValueInfo,
    ) -> Result<()> {
        Self::arity(&n, 2, 3)?;
        if self.opset < 17 || a.dtype != DType::F32 || a.shape.is_empty() {
            return Err(invalid("LayerNormalization requires opset17+ F32"));
        }
        let axis = Self::axis(Self::take_int(&mut n, "axis", Some(-1))?, a.shape.len())?;
        let epsilon = Self::real_attr(&mut n, "epsilon", 1e-5)?;
        let stash = Self::take_int(&mut n, "stash_type", Some(1))?;
        Self::no_attrs(&n)?;
        if stash != 1 || epsilon < 0. {
            return Err(invalid("LayerNormalization F32 stash or epsilon"));
        }
        let scale = n.inputs[1].clone();
        let bias = Self::optional(&n, 2).map(str::to_owned);
        for id in std::iter::once(&scale).chain(bias.iter()) {
            let s = self.info(id)?;
            if s.dtype != a.dtype
                || s.shape.len() > a.shape.len() - axis
                || !s
                    .shape
                    .iter()
                    .rev()
                    .zip(a.shape.iter().rev())
                    .all(|(a, b)| a == b || *a == 1)
            {
                return Err(invalid(
                    "LayerNormalization scale/bias normalized-axis broadcast",
                ));
            }
        }
        let axes = (axis..a.shape.len()).collect::<Vec<_>>();
        let input = n.inputs[0].clone();
        let mean = self.tmp(
            vec![input.clone()],
            Op::FloatReduceAxes {
                op: tg::FloatReduce::Mean,
                axes: axes.clone(),
                keepdim: true,
            },
        )?;
        let centered = self.floating(input, mean.clone(), Binary::Sub)?;
        let sq = self.floating(centered.clone(), centered.clone(), Binary::Mul)?;
        let variance = self.tmp(
            vec![sq],
            Op::FloatReduceAxes {
                op: tg::FloatReduce::Mean,
                axes,
                keepdim: true,
            },
        )?;
        let eps = self.scalar(a.dtype, epsilon)?;
        let v = self.floating(variance, eps, Binary::Add)?;
        let root = self.tmp(
            vec![v],
            Op::FloatUnary {
                op: tg::FloatUnary::Sqrt,
            },
        )?;
        let one = self.scalar(a.dtype, 1.)?;
        let inv = self.floating(one, root, Binary::Div)?;
        let norm = self.floating(centered, inv.clone(), Binary::Mul)?;
        let mut result = self.floating(norm, scale, Binary::Mul)?;
        if let Some(b) = bias {
            result = self.floating(result, b, Binary::Add)?;
        }
        self.emit(
            n.outputs[0].clone(),
            vec![result],
            Op::Reshape { shape: a.shape },
        )?;
        for (index, name) in n.outputs.iter().enumerate().skip(1) {
            if name.is_empty() {
                continue;
            }
            let id = if index == 1 {
                mean.clone()
            } else {
                inv.clone()
            };
            let shape = self.info(&id)?.shape.clone();
            self.emit(name.clone(), vec![id], Op::Reshape { shape })?;
        }
        Ok(())
    }
    pub(super) fn lower_clip(&mut self, n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 1, 3)?;
        Self::no_attrs(&n)?;
        if !(a.dtype.is_float() || a.dtype.is_integer()) {
            return Err(invalid("Clip numeric input"));
        }
        let mut cur = n.inputs[0].clone();
        for (i, max) in [(1, true), (2, false)] {
            if let Some(bound) = Self::optional(&n, i) {
                let info = self.info(bound)?;
                if info.dtype != a.dtype || !info.shape.is_empty() {
                    return Err(invalid("Clip bound must be scalar of input type"));
                }
                let op = if a.dtype.is_float() {
                    Op::FloatBinary {
                        op: if max { Binary::Max } else { Binary::Min },
                    }
                } else {
                    Op::IntegerBinary {
                        op: if max {
                            tg::IntegerBinary::Max
                        } else {
                            tg::IntegerBinary::Min
                        },
                        overflow: tg::Overflow::Wrapping,
                    }
                };
                cur = self.tmp(vec![cur, bound.to_owned()], op)?;
            }
        }
        self.emit(n.output, vec![cur], Op::Reshape { shape: a.shape })?;
        Ok(())
    }
}

/// Checked N-dimensional forward window geometry, shared by the convolution
/// and pooling lowerings. The concrete index table depends only on the
/// admitted shape and attributes, never on numerical inputs.
struct ForwardWindows {
    input: Vec<usize>,
    kernel: Vec<usize>,
    strides: Vec<usize>,
    dilations: Vec<usize>,
    pads: Vec<usize>,
    output: Vec<usize>,
}
fn spatial_product(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1usize, |p, &d| {
        p.checked_mul(d)
            .ok_or_else(|| invalid("spatial volume overflow"))
    })
}
impl ForwardWindows {
    fn vector(n: &mut Node, name: &str, default: Vec<usize>, rank: usize) -> Result<Vec<usize>> {
        let values = Compiler::axes_attr(n, name)?
            .map(|v| {
                v.into_iter()
                    .map(|v| usize::try_from(v).map_err(|_| invalid("negative window attribute")))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or(default);
        if values.len() != rank {
            return Err(invalid(format!("{name} dimensionality")));
        }
        Ok(values)
    }
    fn parse(
        n: &mut Node,
        input: &[usize],
        kernel: Vec<usize>,
        dilation: bool,
        ceil: bool,
    ) -> Result<Self> {
        let rank = input.len();
        if !(1..=3).contains(&rank)
            || input.contains(&0)
            || kernel.len() != rank
            || kernel.contains(&0)
        {
            return Err(invalid("window rank or empty extent"));
        }
        let strides = Self::vector(n, "strides", vec![1; rank], rank)?;
        let dilations = if dilation {
            Self::vector(n, "dilations", vec![1; rank], rank)?
        } else {
            vec![1; rank]
        };
        if strides.contains(&0) || dilations.contains(&0) {
            return Err(invalid("zero stride/dilation"));
        }
        let explicit = n.attrs.contains_key("pads");
        let mut pads = Self::vector(n, "pads", vec![0; rank * 2], rank * 2)?;
        let auto = Compiler::string(n, "auto_pad", "NOTSET")?;
        if auto != "NOTSET"
            && (explicit || !matches!(auto.as_str(), "VALID" | "SAME_UPPER" | "SAME_LOWER"))
        {
            return Err(invalid("conflicting or unsupported automatic padding"));
        }
        let mut output = Vec::with_capacity(rank);
        for i in 0..rank {
            let effective = (kernel[i] - 1)
                .checked_mul(dilations[i])
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| invalid("effective kernel overflow"))?;
            if auto.starts_with("SAME_") {
                let size = input[i].div_ceil(strides[i]);
                let covered = (size - 1)
                    .checked_mul(strides[i])
                    .and_then(|v| v.checked_add(effective))
                    .ok_or_else(|| invalid("automatic padding overflow"))?;
                let total = covered.saturating_sub(input[i]);
                pads[i] = if auto == "SAME_LOWER" {
                    total - total / 2
                } else {
                    total / 2
                };
                pads[i + rank] = total - pads[i];
                output.push(size);
            } else {
                let padded = add(add(input[i], pads[i])?, pads[i + rank])?;
                let remainder = padded as i128 - effective as i128;
                let stride = strides[i] as i128;
                let steps = if ceil {
                    -(-remainder).div_euclid(stride)
                } else {
                    remainder.div_euclid(stride)
                };
                let mut size = usize::try_from((steps + 1).max(0))
                    .map_err(|_| invalid("window output overflow"))?;
                // Ceil-mode windows starting entirely in the trailing padding
                // are not part of the output (ONNX pooling schema).
                if ceil {
                    size = size.min(add(input[i], pads[i])?.div_ceil(strides[i]));
                }
                if size == 0 {
                    return Err(invalid("empty forward window output unsupported"));
                }
                output.push(size);
            }
        }
        Ok(Self {
            input: input.to_vec(),
            kernel,
            strides,
            dilations,
            pads,
            output,
        })
    }
    /// Returns input spatial offset and whether a position is within explicit
    /// padding. The latter matters for average pooling's divisor in ceil mode.
    fn sample(&self, mut output_index: usize, mut kernel_index: usize) -> (Option<usize>, bool) {
        let mut offset = 0;
        let mut step = 1;
        let mut inside = true;
        let mut padded = true;
        for i in (0..self.input.len()).rev() {
            let o = output_index % self.output[i];
            output_index /= self.output[i];
            let k = kernel_index % self.kernel[i];
            kernel_index /= self.kernel[i];
            let coord = o as i128 * self.strides[i] as i128 + k as i128 * self.dilations[i] as i128
                - self.pads[i] as i128;
            let valid = coord >= 0 && coord < self.input[i] as i128;
            inside &= valid;
            padded &= coord >= -(self.pads[i] as i128)
                && coord < self.input[i] as i128 + self.pads[i + self.input.len()] as i128;
            if valid {
                offset += coord as usize * step;
            }
            step *= self.input[i];
        }
        (inside.then_some(offset), padded)
    }
}
impl Compiler<'_> {
    fn window_index_budget(&self, elements: usize) -> Result<()> {
        // One i64 map and one floating materialization. Additional node
        // outputs are separately charged by emit/record.
        self.checked_vector(elements, DType::I64)?;
        let bytes = elements
            .checked_mul(16)
            .ok_or_else(|| invalid("window allocation overflow"))?;
        count(
            add(self.logical_bytes, bytes)?,
            self.l.max_logical_bytes,
            "window workspace budget",
        )
    }
    fn window_flat(
        &mut self,
        input: &str,
        shape: &[usize],
        dt: DType,
        pad: f64,
    ) -> Result<(String, usize)> {
        let size = spatial_product(shape)?;
        let flat = self.reshape_value(input.to_string(), vec![size])?;
        let pad = self.float(dt, vec![1], vec![pad])?;
        Ok((self.tmp(vec![flat, pad], Op::Concat { axis: 0 })?, size))
    }
    /// Grouped convolution lowered as one im2col gather and GEMM per group.
    /// Windows are shared across all output channels of a group, rather than
    /// materializing a separate product for every output channel.
    pub(super) fn lower_conv(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 2, 3)?;
        let rank = a
            .shape
            .len()
            .checked_sub(2)
            .ok_or_else(|| invalid("Conv rank"))?;
        let w = self.info(&n.inputs[1])?.clone();
        if !a.dtype.is_float()
            || w.dtype != a.dtype
            || w.shape.len() != a.shape.len()
            || !(1..=3).contains(&rank)
        {
            return Err(invalid("Conv rank/type"));
        }
        let groups = usize::try_from(Self::take_int(&mut n, "group", Some(1))?)
            .map_err(|_| invalid("Conv group"))?;
        let (batch, channels, outputs) = (a.shape[0], a.shape[1], w.shape[0]);
        if groups == 0
            || batch == 0
            || channels == 0
            || outputs == 0
            || !channels.is_multiple_of(groups)
            || !outputs.is_multiple_of(groups)
            || w.shape[1] != channels / groups
        {
            return Err(invalid("Conv channel/group geometry"));
        }
        let kernel = ForwardWindows::vector(&mut n, "kernel_shape", w.shape[2..].to_vec(), rank)?;
        if kernel != w.shape[2..] {
            return Err(invalid("Conv kernel_shape mismatch"));
        }
        let g = ForwardWindows::parse(&mut n, &a.shape[2..], kernel, true, false)?;
        Self::no_attrs(&n)?;
        if let Some(bias) = Self::optional(&n, 2) {
            let b = self.info(bias)?;
            if b.dtype != a.dtype || b.shape != [outputs] {
                return Err(invalid("Conv bias shape/type"));
            }
        }
        let (spatial, positions, kernel_size) = (
            spatial_product(&g.input)?,
            spatial_product(&g.output)?,
            spatial_product(&g.kernel)?,
        );
        let (cin, cout) = (channels / groups, outputs / groups);
        let rows = spatial_product(&[batch, positions])?;
        let columns = spatial_product(&[cin, kernel_size])?;
        let samples = spatial_product(&[rows, columns])?;
        self.window_index_budget(spatial_product(&[samples, groups])?)?;
        let (flat, sentinel) = self.window_flat(&n.inputs[0], &a.shape, a.dtype, 0.)?;
        let mut pieces = Vec::new();
        for group in 0..groups {
            let mut indices = Vec::new();
            indices
                .try_reserve_exact(samples)
                .map_err(|_| invalid("Conv index allocation failed"))?;
            for b in 0..batch {
                for o in 0..positions {
                    for c in 0..cin {
                        let base = (b * channels + group * cin + c) * spatial;
                        for k in 0..kernel_size {
                            indices.push(g.sample(o, k).0.map_or(sentinel, |i| base + i) as i64);
                        }
                    }
                }
            }
            let map = self.i64_constant(vec![rows, columns], indices)?;
            let patches = self.tmp(vec![flat.clone(), map], Op::GatherAxis { axis: 0 })?;
            let weight = self.tmp(
                vec![n.inputs[1].clone()],
                Op::Slice {
                    axis: 0,
                    start: group * cout,
                    end: (group + 1) * cout,
                    step: 1,
                },
            )?;
            let weight = self.reshape_value(weight, vec![cout, columns])?;
            let weight = self.tmp(vec![weight], Op::Permute { axes: vec![1, 0] })?;
            let result = self.tmp(vec![patches, weight], Op::FloatMatmul)?;
            let result = self.reshape_value(result, vec![batch, positions, cout])?;
            pieces.push(self.tmp(
                vec![result],
                Op::Permute {
                    axes: vec![0, 2, 1],
                },
            )?);
        }
        let out = if pieces.len() == 1 {
            pieces.remove(0)
        } else {
            self.tmp(pieces, Op::Concat { axis: 1 })?
        };
        let shape = [vec![batch, outputs], g.output].concat();
        let out = self.reshape_value(out, shape.clone())?;
        if let Some(bias) = Self::optional(&n, 2) {
            let mut bshape = vec![1; rank + 2];
            bshape[1] = outputs;
            let bias = self.reshape_value(bias.to_string(), bshape)?;
            self.emit(
                n.output,
                vec![out, bias],
                Op::FloatBinary { op: Binary::Add },
            )?;
        } else {
            self.emit(n.output, vec![out], Op::Reshape { shape })?;
        }
        Ok(())
    }

    /// Native pooling including asymmetric padding, explicit divisors,
    /// and row-major MaxPool argmax indices with stable first-winner ties.
    pub(super) fn lower_pool(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 1, 1)?;
        let rank = a
            .shape
            .len()
            .checked_sub(2)
            .ok_or_else(|| invalid("Pool rank"))?;
        if !a.dtype.is_float() || !(1..=3).contains(&rank) || a.shape.contains(&0) {
            return Err(invalid("Pool rank/type/extent"));
        }
        let average = n.op.contains("Average");
        let argmax = n.op == "MaxPool" && n.outputs.get(1).is_some_and(|id| !id.is_empty());
        let global = n.op.starts_with("Global");
        if global {
            Self::no_attrs(&n)?;
            self.emit(
                n.output,
                n.inputs,
                Op::FloatReduceAxes {
                    op: if average {
                        FloatReduce::Mean
                    } else {
                        FloatReduce::Max
                    },
                    axes: (2..rank + 2).collect(),
                    keepdim: true,
                },
            )?;
            return Ok(());
        }
        let kernel = ForwardWindows::vector(&mut n, "kernel_shape", vec![], rank)?;
        let ceil = Self::flag(&mut n, "ceil_mode", false)?;
        let include_pad = if average {
            Self::flag(&mut n, "count_include_pad", false)?
        } else {
            if Self::take_int(&mut n, "storage_order", Some(0))? != 0 {
                return Err(invalid("MaxPool storage_order unsupported"));
            }
            false
        };
        let g = ForwardWindows::parse(
            &mut n,
            &a.shape[2..],
            kernel,
            !average || self.opset >= 19,
            ceil,
        )?;
        Self::no_attrs(&n)?;
        let (spatial, positions, terms) = (
            spatial_product(&g.input)?,
            spatial_product(&g.output)?,
            spatial_product(&g.kernel)?,
        );
        let outer = spatial_product(&a.shape[..2])?;
        let rows = spatial_product(&[outer, positions])?;
        let samples = spatial_product(&[rows, terms])?;
        self.window_index_budget(samples)?;
        let (flat, sentinel) = self.window_flat(
            &n.inputs[0],
            &a.shape,
            a.dtype,
            if average { 0. } else { f64::NEG_INFINITY },
        )?;
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(samples)
            .map_err(|_| invalid("Pool window allocation failed"))?;
        let mut denominators = Vec::new();
        if average {
            self.checked_vector(positions, a.dtype)?;
            denominators
                .try_reserve_exact(positions)
                .map_err(|_| invalid("Pool divisor allocation failed"))?;
        }
        for f in 0..outer {
            for o in 0..positions {
                let mut denom = 0usize;
                let mut present = false;
                for k in 0..terms {
                    let (idx, padded) = g.sample(o, k);
                    present |= idx.is_some();
                    indices.push(idx.map_or(sentinel, |i| f * spatial + i) as i64);
                    denom += usize::from(if include_pad { padded } else { idx.is_some() });
                }
                if argmax && !present {
                    return Err(invalid("MaxPool argmax window has no valid input"));
                }
                if average && f == 0 {
                    if denom == 0 {
                        return Err(invalid("AveragePool window has no divisor"));
                    }
                    denominators.push(denom as f64);
                }
            }
        }
        let map = self.i64_constant(vec![rows, terms], indices)?;
        let windows = self.tmp(vec![flat, map.clone()], Op::GatherAxis { axis: 0 })?;
        let out = self.tmp(
            vec![windows.clone()],
            Op::FloatReduceAxes {
                op: if average {
                    FloatReduce::Sum
                } else {
                    FloatReduce::Max
                },
                axes: vec![1],
                keepdim: argmax,
            },
        )?;
        let shape = [a.shape[..2].to_vec(), g.output].concat();
        if argmax {
            let end = self.i64_constant(vec![], vec![sentinel as i64])?;
            let valid = self.cmp(map.clone(), end.clone(), Compare::Lt)?;
            let winner = self.cmp(windows, out.clone(), Compare::Eq)?;
            let eligible = self.logic(valid, winner, Logical::And)?;
            let candidates = self.select(eligible, map, end)?;
            let chosen = self.tmp(
                vec![candidates],
                Op::IntegerReduceAxes {
                    op: IntegerReduce::Min,
                    axes: vec![1],
                    keepdim: false,
                    overflow: Overflow::Checked,
                },
            )?;
            self.emit(
                n.outputs[1].clone(),
                vec![chosen],
                Op::Reshape {
                    shape: shape.clone(),
                },
            )?;
        }
        let out = self.reshape_value(out, vec![outer, positions])?;
        let out = if average {
            let denom = self.float(a.dtype, vec![positions], denominators)?;
            self.floating(out, denom, Binary::Div)?
        } else {
            out
        };
        self.emit(n.output, vec![out], Op::Reshape { shape })?;
        Ok(())
    }
}

impl Compiler<'_> {
    /// Pad-13/18/19 with signed cropping, optional axis subset, and a runtime
    /// constant fill. Geometry is specialized; all data movement is a native
    /// gather, including exact I64 and bool values.
    pub(super) fn lower_pad(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 2, if self.opset >= 18 { 4 } else { 3 })?;
        let mode = Self::string(&mut n, "mode", "constant")?;
        if !matches!(mode.as_str(), "constant" | "reflect" | "edge" | "wrap")
            || mode == "wrap" && self.opset < 19
        {
            return Err(invalid("unsupported Pad mode/version"));
        }
        Self::no_attrs(&n)?;
        let rank = a.shape.len();
        if rank == 0 || a.shape.contains(&0) {
            return Err(invalid("Pad requires nonempty non-scalar input"));
        }
        let axes = if let Some(ids) = Self::optional(&n, 3) {
            self.const_ints(ids)?
                .into_iter()
                .map(|axis| Self::axis(axis, rank))
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..rank).collect()
        };
        let specified = self.const_ints(&n.inputs[1])?;
        if specified.len() != 2 * axes.len() {
            return Err(invalid("Pad pads/axes length mismatch"));
        }
        let mut pads = vec![(0i64, 0i64); rank];
        let mut seen = BTreeSet::new();
        for (i, &axis) in axes.iter().enumerate() {
            if !seen.insert(axis) {
                return Err(invalid("duplicate Pad axis"));
            }
            pads[axis] = (specified[i], specified[i + axes.len()]);
        }
        let mut shape = Vec::with_capacity(rank);
        let mut crop = Vec::with_capacity(rank);
        for (axis, &(left, right)) in pads.iter().enumerate() {
            let start = (-(left as i128)).max(0);
            let end = a.shape[axis] as i128 - (-(right as i128)).max(0);
            if end <= start {
                return Err(invalid("Pad would crop away the entire axis"));
            }
            let len = end - start;
            let positive_left = (left as i128).max(0);
            let out = usize::try_from(len + positive_left + (right as i128).max(0))
                .map_err(|_| invalid("Pad output extent overflow"))?;
            count(out, self.l.max_elements, "Pad output axis")?;
            shape.push(out);
            crop.push((start, len, positive_left));
        }
        let elements = spatial_product(&shape)?;
        self.window_index_budget(elements)?;
        let size = spatial_product(&a.shape)?;
        let mut flat = self.reshape_value(n.inputs[0].clone(), vec![size])?;
        if mode == "constant" {
            let fill = if let Some(id) = Self::optional(&n, 2) {
                let info = self.info(id)?;
                if info.dtype != a.dtype || !info.shape.is_empty() {
                    return Err(invalid("Pad constant_value must match scalar data dtype"));
                }
                self.reshape_value(id.to_string(), vec![1])?
            } else {
                let zero = match a.dtype {
                    DType::F32 => Data::F32(vec![FloatScalar::from_value(0.)]),
                    DType::F64 => Data::F64(vec![FloatScalar::from_value(0.)]),
                    DType::I32 => Data::I32(vec![0]),
                    DType::I64 => Data::I64(vec![0]),
                    DType::U8 => Data::U8(vec![0]),
                    DType::Bool => Data::Bool(vec![false]),
                };
                self.literal(vec![1], zero)?
            };
            flat = self.tmp(vec![flat, fill], Op::Concat { axis: 0 })?;
        } else if let Some(id) = Self::optional(&n, 2) {
            // The value is unused outside constant mode, but must still be
            // a well-typed scalar per the schema.
            let info = self.info(id)?;
            if info.dtype != a.dtype || !info.shape.is_empty() {
                return Err(invalid("Pad unused constant_value dtype/shape"));
            }
        }
        let mut map = Vec::new();
        map.try_reserve_exact(elements)
            .map_err(|_| invalid("Pad index allocation failed"))?;
        for mut index in 0..elements {
            let mut source = 0usize;
            let mut step = 1usize;
            let mut outside = false;
            for axis in (0..rank).rev() {
                let (start, len, before) = crop[axis];
                let mut q = (index % shape[axis]) as i128 - before;
                index /= shape[axis];
                if q < 0 || q >= len {
                    q = match mode.as_str() {
                        "constant" => {
                            outside = true;
                            0
                        }
                        "edge" => q.clamp(0, len - 1),
                        "wrap" => q.rem_euclid(len),
                        "reflect" if len == 1 => 0,
                        "reflect" => {
                            let period = 2 * (len - 1);
                            let z = q.rem_euclid(period);
                            z.min(period - z)
                        }
                        _ => unreachable!(),
                    };
                }
                source += (start + q) as usize * step;
                step *= a.shape[axis];
            }
            map.push(if outside { size } else { source } as i64);
        }
        let indices = self.i64_constant(shape.clone(), map)?;
        self.emit(n.output, vec![flat, indices], Op::GatherAxis { axis: 0 })?;
        Ok(())
    }
}

impl Compiler<'_> {
    /// Native channel-wise normalization, using two-pass population moments.
    /// BatchNormalization-15 training outputs use the configured momentum;
    /// inference reads supplied statistics without mutating them.
    pub(super) fn lower_channel_norm(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        let batch = n.op == "BatchNormalization";
        Self::arity(&n, if batch { 5 } else { 3 }, if batch { 5 } else { 3 })?;
        let rank = a.shape.len();
        if !a.dtype.is_float() || rank < 2 || a.shape.contains(&0) || !batch && rank < 3 {
            return Err(invalid("channel normalization rank/type"));
        }
        let epsilon = Self::real_attr(&mut n, "epsilon", 1e-5)?;
        if epsilon < 0. {
            return Err(invalid("negative normalization epsilon"));
        }
        let training = if batch && self.opset >= 14 {
            Self::flag(&mut n, "training_mode", false)?
        } else {
            false
        };
        let momentum = if batch {
            Self::real_attr(&mut n, "momentum", 0.9)?
        } else {
            0.
        };
        if !(0.0..=1.0).contains(&momentum) {
            return Err(invalid("BatchNormalization momentum"));
        }
        if training && (self.opset < 15 || n.outputs.len() != 3)
            || !training && n.outputs.len() != 1
        {
            return Err(invalid("normalization output count or training opset"));
        }
        Self::no_attrs(&n)?;
        let channels = a.shape[1];
        let mut cshape = vec![1; rank];
        cshape[1] = channels;
        for id in &n.inputs[1..] {
            let v = self.info(id)?;
            if v.dtype != a.dtype || v.shape != [channels] {
                return Err(invalid("normalization channel parameter shape/type"));
            }
        }
        let x = n.inputs[0].clone();
        let scale = self.reshape_value(n.inputs[1].clone(), cshape.clone())?;
        let bias = self.reshape_value(n.inputs[2].clone(), cshape.clone())?;
        let (center, var, new_mean) = if batch && !training {
            let mean = self.reshape_value(n.inputs[3].clone(), cshape.clone())?;
            let var = self.reshape_value(n.inputs[4].clone(), cshape.clone())?;
            (self.floating(x, mean, Binary::Sub)?, var, None)
        } else {
            let axes: Vec<_> = if batch {
                (0..rank).filter(|&v| v != 1).collect()
            } else {
                (2..rank).collect()
            };
            let mean = self.tmp(
                vec![x.clone()],
                Op::FloatReduceAxes {
                    op: FloatReduce::Mean,
                    axes: axes.clone(),
                    keepdim: true,
                },
            )?;
            let centered = self.floating(x, mean.clone(), Binary::Sub)?;
            let squared = self.floating(centered.clone(), centered.clone(), Binary::Mul)?;
            let var = self.tmp(
                vec![squared],
                Op::FloatReduceAxes {
                    op: FloatReduce::Mean,
                    axes,
                    keepdim: true,
                },
            )?;
            (centered, var, Some(mean))
        };
        if training {
            let mean = self.reshape_value(
                new_mean.ok_or_else(|| invalid("missing training mean"))?,
                vec![channels],
            )?;
            let variance = self.reshape_value(var.clone(), vec![channels])?;
            let old = self.scalar(a.dtype, momentum)?;
            let new = self.scalar(a.dtype, 1. - momentum)?;
            for (output, current, prior) in [
                (n.outputs[1].clone(), mean, n.inputs[3].clone()),
                (n.outputs[2].clone(), variance, n.inputs[4].clone()),
            ] {
                let previous = self.floating(prior, old.clone(), Binary::Mul)?;
                let current = self.floating(current, new.clone(), Binary::Mul)?;
                self.emit(
                    output,
                    vec![previous, current],
                    Op::FloatBinary { op: Binary::Add },
                )?;
            }
        }
        let eps = self.scalar(a.dtype, epsilon)?;
        let stabilized = self.floating(var, eps, Binary::Add)?;
        let denom = self.tmp(
            vec![stabilized],
            Op::FloatUnary {
                op: tg::FloatUnary::Sqrt,
            },
        )?;
        let norm = self.floating(center, denom, Binary::Div)?;
        let scaled = self.floating(norm, scale, Binary::Mul)?;
        self.emit(
            n.output,
            vec![scaled, bias],
            Op::FloatBinary { op: Binary::Add },
        )?;
        Ok(())
    }
}

impl Compiler<'_> {
    /// ONNX ArgMax/ArgMin-13 via a native masked extremum and exact I64
    /// coordinate reduction. NaN is unordered and excluded if any ordered
    /// value exists; an all-NaN lane selects first/last by the tie policy.
    /// No value is cast to float, including extreme I64 payloads.
    pub(super) fn lower_arg_extremum(&mut self, mut n: Node, a: tg::ValueInfo) -> Result<()> {
        Self::arity(&n, 1, 1)?;
        if n.outputs.len() != 1 || n.outputs[0].is_empty() || a.dtype == DType::Bool {
            return Err(invalid(
                "ArgMax/ArgMin requires numeric input and a named output",
            ));
        }
        let axis = Self::axis(Self::take_int(&mut n, "axis", Some(0))?, a.shape.len())?;
        let keepdim = Self::flag(&mut n, "keepdims", true)?;
        let last = Self::flag(&mut n, "select_last_index", false)?;
        Self::no_attrs(&n)?;
        let width = a.shape[axis];
        if width == 0 {
            return Err(invalid("ArgMax/ArgMin reduced axis is empty"));
        }
        let size = i64::try_from(width).map_err(|_| invalid("ArgMax/ArgMin width overflow"))?;
        self.checked_vector(width, DType::I64)?;
        let mut index_shape = vec![1; a.shape.len()];
        index_shape[axis] = width;
        let indices = self.i64_constant(index_shape, (0..size).collect())?;
        let largest = n.op == "ArgMax";
        let input = n.inputs.remove(0);
        let candidates = if a.dtype.is_float() {
            let ordered = self.cmp(input.clone(), input.clone(), Compare::Eq)?;
            let sentinel = self.scalar(
                a.dtype,
                if largest {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                },
            )?;
            let masked = self.select(ordered.clone(), input.clone(), sentinel)?;
            let best = self.tmp(
                vec![masked],
                Op::FloatReduceAxes {
                    op: if largest {
                        FloatReduce::Max
                    } else {
                        FloatReduce::Min
                    },
                    axes: vec![axis],
                    keepdim: true,
                },
            )?;
            let ties = self.cmp(input, best, Compare::Eq)?;
            let ties = self.logic(ties, ordered.clone(), Logical::And)?;
            let any = self.tmp(
                vec![ordered.clone()],
                Op::BoolReduceAxes {
                    op: tg::BoolReduce::Any,
                    axes: vec![axis],
                    keepdim: true,
                },
            )?;
            let unordered = self.not(ordered)?;
            self.select(any, ties, unordered)?
        } else {
            let best = self.reduce_integer(
                input.clone(),
                axis,
                if largest {
                    IntegerReduce::Max
                } else {
                    IntegerReduce::Min
                },
            )?;
            self.cmp(input, best, Compare::Eq)?
        };
        let excluded = self.i64_constant(vec![], vec![if last { -1 } else { size }])?;
        let choices = self.select(candidates, indices, excluded)?;
        self.emit(
            n.outputs.remove(0),
            vec![choices],
            Op::IntegerReduceAxes {
                op: if last {
                    IntegerReduce::Max
                } else {
                    IntegerReduce::Min
                },
                axes: vec![axis],
                keepdim,
                overflow: Overflow::Checked,
            },
        )?;
        Ok(())
    }

    /// Composite reductions use versioned axis metadata. Integer norms use
    /// checked signed accumulation, not an approximate float conversion.
    /// LogSumExp uses a stable max-shift and explicit infinite-lane identities.
    pub(super) fn lower_composite_reduction(
        &mut self,
        mut n: Node,
        a: tg::ValueInfo,
    ) -> Result<()> {
        let kind = n.op.clone();
        let float = a.dtype.is_float();
        let integer = matches!(a.dtype, DType::I32 | DType::I64);
        if n.outputs.len() != 1
            || n.outputs[0].is_empty()
            || !(float
                || integer && matches!(kind.as_str(), "ReduceL1" | "ReduceL2" | "ReduceSumSquare"))
        {
            return Err(invalid("composite reduction requires a supported F32/F64 or signed integer norm dtype and named output"));
        }
        // Mean/Product provide the existing versioned axis parser; neither
        // operation is emitted, because all composite reducers use sum.
        n.op = if float { "ReduceMean" } else { "ReduceProd" }.into();
        let reduce = self.reduce(&mut n, &a.shape, a.dtype)?;
        Self::no_attrs(&n)?;
        let input = n.inputs.remove(0);
        let output = n.outputs.remove(0);
        let no_axes = matches!(reduce, Op::Reshape { .. });
        if kind == "ReduceLogSumExp" {
            if no_axes {
                self.emit(output, vec![input], reduce)?;
                return Ok(());
            }
            let Op::FloatReduceAxes { axes, keepdim, .. } = reduce else {
                return Err(invalid("unexpected LogSumExp lowering"));
            };
            return self.lower_stable_logsumexp(input, output, a, axes, keepdim);
        }
        let transformed = if kind == "ReduceLogSum" {
            input
        } else if kind == "ReduceL1" || kind == "ReduceL2" && no_axes {
            let op = if float {
                Op::FloatUnary {
                    op: tg::FloatUnary::Abs,
                }
            } else {
                Op::IntegerUnary {
                    op: tg::IntegerUnary::Abs,
                    overflow: Overflow::Checked,
                }
            };
            self.tmp(vec![input], op)?
        } else if float {
            self.floating(input.clone(), input, Binary::Mul)?
        } else {
            self.integer(input.clone(), input, IntegerBinary::Mul)?
        };
        if no_axes {
            if kind == "ReduceLogSum" {
                self.emit(
                    output,
                    vec![transformed],
                    Op::FloatUnary {
                        op: tg::FloatUnary::Log,
                    },
                )?;
            } else {
                self.emit(output, vec![transformed], reduce)?;
            }
            return Ok(());
        }
        let (axes, keepdim) = match reduce {
            Op::FloatReduceAxes { axes, keepdim, .. }
            | Op::IntegerReduceAxes { axes, keepdim, .. } => (axes, keepdim),
            _ => return Err(invalid("unexpected composite reduction lowering")),
        };
        let sum = if float {
            Op::FloatReduceAxes {
                op: FloatReduce::Sum,
                axes,
                keepdim,
            }
        } else {
            Op::IntegerReduceAxes {
                op: IntegerReduce::Sum,
                axes,
                keepdim,
                overflow: Overflow::Checked,
            }
        };
        match kind.as_str() {
            "ReduceLogSum" => {
                let result = self.tmp(vec![transformed], sum)?;
                self.emit(
                    output,
                    vec![result],
                    Op::FloatUnary {
                        op: tg::FloatUnary::Log,
                    },
                )?;
            }
            "ReduceL2" if float => {
                let result = self.tmp(vec![transformed], sum)?;
                self.emit(
                    output,
                    vec![result],
                    Op::FloatUnary {
                        op: tg::FloatUnary::Sqrt,
                    },
                )?;
            }
            "ReduceL2" => {
                let result = self.tmp(vec![transformed], sum)?;
                self.lower_integer_sqrt(result, output, a.dtype)?;
            }
            _ => {
                self.emit(output, vec![transformed], sum)?;
            }
        }
        Ok(())
    }

    /// Exact floor square root of a checked nonnegative signed sum.
    /// Trial bits fit the signed input domain; quotient comparison avoids
    /// squaring an overflowing trial. No integer payload becomes floating.
    fn lower_integer_sqrt(&mut self, value: String, output: String, dt: DType) -> Result<()> {
        let scalar = |s: &mut Self, v: i64| -> Result<String> {
            match dt {
                DType::I32 => s.literal(
                    vec![],
                    Data::I32(vec![
                        i32::try_from(v).map_err(|_| invalid("I32 sqrt scalar overflow"))?
                    ]),
                ),
                DType::I64 => s.i64_constant(vec![], vec![v]),
                _ => Err(invalid("integer sqrt dtype")),
            }
        };
        let mut best = scalar(self, 0)?;
        let bits = if dt == DType::I32 { 16 } else { 32 };
        for bit in (0..bits).rev() {
            let step = scalar(self, 1_i64 << bit)?;
            let trial = self.integer(best.clone(), step, IntegerBinary::Add)?;
            let quotient = self.integer(value.clone(), trial.clone(), IntegerBinary::Div)?;
            let fits = self.cmp(quotient, trial.clone(), Compare::Ge)?;
            best = self.select(fits, trial, best)?;
        }
        let shape = self.info(&value)?.shape.clone();
        self.emit(output, vec![best], Op::Reshape { shape })?;
        Ok(())
    }

    fn lower_stable_logsumexp(
        &mut self,
        input: String,
        output: String,
        a: tg::ValueInfo,
        axes: Vec<usize>,
        keepdim: bool,
    ) -> Result<()> {
        let outshape: Vec<_> = a
            .shape
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| {
                if axes.contains(&i) {
                    keepdim.then_some(1)
                } else {
                    Some(d)
                }
            })
            .collect();
        if axes.iter().any(|&i| a.shape[i] == 0) {
            let minus_inf = self.scalar(a.dtype, f64::NEG_INFINITY)?;
            self.emit(output, vec![minus_inf], Op::Broadcast { shape: outshape })?;
            return Ok(());
        }
        let maximum = self.tmp(
            vec![input.clone()],
            Op::FloatReduceAxes {
                op: FloatReduce::Max,
                axes: axes.clone(),
                keepdim: true,
            },
        )?;
        let shifted = self.floating(input, maximum.clone(), Binary::Sub)?;
        let exps = self.tmp(
            vec![shifted],
            Op::FloatUnary {
                op: tg::FloatUnary::Exp,
            },
        )?;
        let sum = self.tmp(
            vec![exps],
            Op::FloatReduceAxes {
                op: FloatReduce::Sum,
                axes: axes.clone(),
                keepdim: true,
            },
        )?;
        let log = self.tmp(
            vec![sum],
            Op::FloatUnary {
                op: tg::FloatUnary::Log,
            },
        )?;
        let finite_result = self.floating(log, maximum.clone(), Binary::Add)?;
        let abs = self.tmp(
            vec![maximum.clone()],
            Op::FloatUnary {
                op: tg::FloatUnary::Abs,
            },
        )?;
        let infinity = self.scalar(a.dtype, f64::INFINITY)?;
        let infinite = self.cmp(abs, infinity, Compare::Eq)?;
        let selected = self.select(infinite, maximum, finite_result)?;
        self.emit(output, vec![selected], Op::Reshape { shape: outshape })?;
        Ok(())
    }
}
