//! Bounded native transposed convolution: each output gathers only its
//! contributing input / kernel elements, with zero sentinel for absent
//! contributions. The ordinary native reverse tape supplies all adjoints.
use aixr_autograd::{Tape, Var};
use aixr_core::{Error, Layout, Result, Tensor};

#[derive(Clone, Debug)]
pub struct ConvTransposeConfig {
    pub strides: Vec<usize>,
    pub dilations: Vec<usize>,
    /// ONNX order: all start pads followed by all end pads.
    pub pads: Vec<usize>,
    pub output_padding: Vec<usize>,
    pub groups: usize,
    pub max_elements: usize,
}
impl ConvTransposeConfig {
    pub fn new(rank: usize) -> Self {
        Self {
            strides: vec![1; rank],
            dilations: vec![1; rank],
            pads: vec![0; rank * 2],
            output_padding: vec![0; rank],
            groups: 1,
            max_elements: 16 * 1024 * 1024,
        }
    }
}
#[derive(Debug)]
pub struct ConvTransposePlan {
    pub output_shape: Vec<usize>,
    pub terms: usize,
    pub input_indices: Vec<usize>,
    pub weight_indices: Vec<usize>,
    pub input_elements: usize,
    pub weight_elements: usize,
}
fn shape_error(s: &str) -> Error {
    Error::Shape(s.into())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn coords(mut linear: usize, shape: &[usize], out: &mut [usize]) {
    for i in (0..shape.len()).rev() {
        out[i] = linear % shape[i];
        linear /= shape[i];
    }
}
impl ConvTransposePlan {
    pub fn new(x: &[usize], w: &[usize], cfg: &ConvTransposeConfig) -> Result<Self> {
        let rank = x
            .len()
            .checked_sub(2)
            .ok_or_else(|| shape_error("input rank"))?;
        if !(1..=3).contains(&rank)
            || w.len() != x.len()
            || x[1] == 0
            || x[2..].contains(&0)
            || w.contains(&0)
            || w[0] != x[1]
            || cfg.groups == 0
            || !x[1].is_multiple_of(cfg.groups)
            || cfg.strides.len() != rank
            || cfg.dilations.len() != rank
            || cfg.output_padding.len() != rank
            || cfg.pads.len() != 2 * rank
            || cfg.strides.contains(&0)
            || cfg.dilations.contains(&0)
        {
            return Err(shape_error(
                "invalid ConvTranspose rank, channels, groups or window",
            ));
        }
        let channels = mul(w[1], cfg.groups)?;
        let mut shape = vec![x[0], channels];
        for i in 0..rank {
            if cfg.output_padding[i] >= cfg.strides[i].max(cfg.dilations[i]) {
                return Err(shape_error(
                    "output padding must be below stride or dilation",
                ));
            }
            let effective = add(mul(w[2 + i] - 1, cfg.dilations[i])?, 1)?;
            let full = add(
                add(mul(x[2 + i] - 1, cfg.strides[i])?, effective)?,
                cfg.output_padding[i],
            )?;
            let pad = add(cfg.pads[i], cfg.pads[i + rank])?;
            let extent = full
                .checked_sub(pad)
                .ok_or_else(|| shape_error("negative transposed convolution extent"))?;
            if extent == 0 {
                return Err(shape_error("zero spatial output"));
            }
            shape.push(extent);
        }
        let xe = Layout::checked_numel(x)?;
        let we = Layout::checked_numel(w)?;
        let ye = Layout::checked_numel(&shape)?;
        let kernel = Layout::checked_numel(&w[2..])?;
        let in_per_group = x[1] / cfg.groups;
        let terms = mul(in_per_group, kernel)?;
        let size = mul(ye, terms)?;
        if [add(xe, 1)?, add(we, 1)?, ye, size]
            .into_iter()
            .any(|n| n > cfg.max_elements)
        {
            return Err(Error::Bounds("ConvTranspose plan element budget".into()));
        }
        let mut xi = Vec::new();
        let mut wi = Vec::new();
        xi.try_reserve_exact(size)
            .map_err(|_| Error::Bounds("ConvTranspose index allocation".into()))?;
        wi.try_reserve_exact(size)
            .map_err(|_| Error::Bounds("ConvTranspose index allocation".into()))?;
        let spatial = Layout::checked_numel(&shape[2..])?;
        let mut out = [0; 3];
        let mut k = [0; 3];
        for b in 0..x[0] {
            for oc in 0..channels {
                for o in 0..spatial {
                    coords(o, &shape[2..], &mut out[..rank]);
                    for ci in 0..in_per_group {
                        let ic = oc / w[1] * in_per_group + ci;
                        for kk in 0..kernel {
                            coords(kk, &w[2..], &mut k[..rank]);
                            let mut idx = add(mul(b, x[1])?, ic)?;
                            let mut valid = true;
                            for d in 0..rank {
                                let shifted = add(out[d], cfg.pads[d])?;
                                let Some(coord) = shifted.checked_sub(mul(k[d], cfg.dilations[d])?)
                                else {
                                    valid = false;
                                    break;
                                };
                                if coord % cfg.strides[d] != 0 || coord / cfg.strides[d] >= x[d + 2]
                                {
                                    valid = false;
                                    break;
                                }
                                idx = add(mul(idx, x[d + 2])?, coord / cfg.strides[d])?;
                            }
                            xi.push(if valid { idx } else { xe });
                            wi.push(if valid {
                                add(mul(add(mul(ic, w[1])?, oc % w[1])?, kernel)?, kk)?
                            } else {
                                we
                            });
                        }
                    }
                }
            }
        }
        Ok(Self {
            output_shape: shape,
            terms,
            input_indices: xi,
            weight_indices: wi,
            input_elements: xe,
            weight_elements: we,
        })
    }
}

pub fn conv_transpose(
    tape: &mut Tape,
    input: &Var,
    weight: &Var,
    bias: Option<&Var>,
    cfg: &ConvTransposeConfig,
) -> Result<Var> {
    let x = tape.value(input)?;
    let w = tape.value(weight)?;
    let plan = ConvTransposePlan::new(x.shape(), w.shape(), cfg)?;
    let dtype = x.dtype();
    if w.dtype() != dtype {
        return Err(Error::DType("ConvTranspose input / weight dtype".into()));
    }
    let channels = plan.output_shape[1];
    if let Some(b) = bias {
        let b = tape.value(b)?;
        if b.dtype() != dtype || b.shape() != [channels] {
            return Err(shape_error("ConvTranspose bias"));
        }
    }
    let pad = |t: &mut Tape, v: &Var, n: usize| -> Result<Var> {
        let contig = t.contiguous(v)?;
        let flat = t.reshape(&contig, &[n])?;
        let zero = t.constant(Tensor::full(&[1], dtype, 0.)?)?;
        t.concat(&[flat, zero], 0)
    };
    let x = pad(tape, input, plan.input_elements)?;
    let w = pad(tape, weight, plan.weight_elements)?;
    let a = tape.index_select(&x, 0, &plan.input_indices)?;
    let b = tape.index_select(&w, 0, &plan.weight_indices)?;
    let products = tape.mul(&a, &b)?;
    let count = Layout::checked_numel(&plan.output_shape)?;
    let matrix = tape.reshape(&products, &[count, plan.terms])?;
    let summed = tape.sum(&matrix, &[1], false)?;
    let output = tape.reshape(&summed, &plan.output_shape)?;
    if let Some(b) = bias {
        let mut shape = vec![1; plan.output_shape.len()];
        shape[1] = channels;
        let b = tape.reshape(b, &shape)?;
        tape.add(&output, &b)
    } else {
        Ok(output)
    }
}
