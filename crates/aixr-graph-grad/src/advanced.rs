//! Differentiable advanced graph lowering. Uses the existing native
//! spatial and attention Tape composition crates; no inference fallback.
//! Static expanded-volume estimates are deliberately conservative.
use super::*;
use aixr_graph::schema::{AttentionMaskSpec, Attributes, Node};
use aixr_nn::{Mode, SeededRng};
use aixr_spatial_sequence::{
    Conv2dConfig, Pool2dConfig, PoolKind, SpatialLimits, Window2d, conv2d, pool2d,
};
use aixr_transformer::{
    AllMaskedPolicy, AttentionConfig, AttentionInputs, AttentionMask, scaled_dot_product_attention,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Expansion {
    /// Estimated cumulative logical volume of advanced lowering internals
    /// including materialized patches/scores and views. Not allocator RSS.
    pub logical_elements: usize,
    /// Conservative upper bound on native Tape nodes, including graph inputs.
    pub tape_nodes: usize,
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1, |a, &b| mul(a, b))
}
fn weighted(pairs: &[(usize, usize)]) -> Result<usize> {
    pairs.iter().try_fold(0, |n, &(v, k)| add(n, mul(v, k)?))
}
fn unsupported(n: &Node, reason: &'static str) -> Error {
    Error::Unsupported {
        node: n.id.clone(),
        operation: n.op.name(),
        reason,
    }
}
fn padding(attr: &Attributes) -> [usize; 4] {
    let p = attr.padding.unwrap_or([[0, 0], [0, 0]]);
    [p[0][0], p[0][1], p[1][0], p[1][1]]
}
fn pool_window(attr: &Attributes) -> Window2d {
    Window2d {
        kernel: attr.kernel.expect("validated kernel"),
        stride: attr.stride.unwrap_or([2, 2]),
        dilation: attr.dilation.unwrap_or([1, 1]),
        padding: padding(attr),
    }
}
fn spatial_limits(l: &Limits) -> SpatialLimits {
    SpatialLimits {
        max_patch_elements: l.max_advanced_elements,
        max_source_elements: l.max_advanced_elements,
        max_groups: l.max_spatial_groups,
        max_output_elements: l.max_advanced_elements,
    }
}
/// Every output position must admit at least one real coordinate on each
/// axis when a finite maximum or exclude-padding average is required.
fn has_valid_axis(
    input: usize,
    output: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    pad: usize,
) -> Result<bool> {
    let last = add(pad, input - 1)?;
    for o in 0..output {
        let start = mul(o, stride)?;
        if start > last {
            return Ok(false);
        }
        let lo = pad.saturating_sub(start).div_ceil(dilation);
        let hi = (last - start) / dilation;
        if lo >= kernel || lo > hi {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(crate) fn estimate(n: &Node, v: &ValidatedGraph, l: &Limits) -> Result<Option<Expansion>> {
    use Operation::*;
    let inputs: Vec<_> = n.inputs.iter().map(|id| &v.values[id]).collect();
    let out = &v.values[&n.id];
    let e = match n.op {
        Matmul => {
            let a = &inputs[0];
            let b = &inputs[1];
            let av = a.shape.len() == 1;
            let bv = b.shape.len() == 1;
            let k = a.shape[a.shape.len() - 1];
            // An empty output or contraction needs only shaped zeros, not
            // the fully expanded reverse products.
            let logical_elements = if out.elements == 0 || k == 0 {
                weighted(&[(a.elements, 2), (b.elements, 2)])?
            } else {
                let m = if av { 1 } else { a.shape[a.shape.len() - 2] };
                let n = if bv { 1 } else { b.shape[b.shape.len() - 1] };
                let batch_rank = out.shape.len() - usize::from(!av) - usize::from(!bv);
                let batches = product(&out.shape[..batch_rank])?;
                let full_a = product(&[batches, m, k])?;
                let full_b = product(&[batches, k, n])?;
                // Native derivative GEMMs produce expanded logical matrices
                // before reduction. Charge these even when forward output is
                // small due to m=1 or n=1; include logical input/seed reads,
                // views materialization, and accumulation/reduction buffers.
                weighted(&[
                    (a.elements, 3),
                    (b.elements, 3),
                    (out.elements, 4),
                    (full_a, 3),
                    (full_b, 3),
                ])?
            };
            Expansion {
                logical_elements,
                tape_nodes: 1,
            }
        }
        LayerNorm | RmsNorm => {
            // One native Tape node; widened backward row projections and
            // temporary un-affined normalized values are bounded before
            // any allocation. Width also covers empty batches with affine
            // parameters (no lane execution, zero affine gradients).
            let axes = n.attrs.trailing_axes.expect("validated trailing axes");
            let suffix = &out.shape[out.shape.len() - axes..];
            let width = product(suffix)?;
            Expansion {
                logical_elements: weighted(&[(out.elements, 12), (width, 8)])?,
                tape_nodes: 1,
            }
        }
        Maximum | Minimum => Expansion {
            logical_elements: weighted(&[(out.elements, 10)])?,
            tape_nodes: 1,
        },
        Clamp => Expansion {
            logical_elements: weighted(&[(out.elements, 3)])?,
            tape_nodes: 1,
        },
        Conv2d | MaxPool2d | AvgPool2d => {
            // Native graph allows some empty spatial tensors; the training
            // subset is nonempty, to avoid ambiguous zero-width reshapes.
            if inputs.iter().any(|t| t.elements == 0) || out.elements == 0 {
                return Err(unsupported(
                    n,
                    "advanced training requires nonempty tensors and output",
                ));
            }
            let x = &inputs[0].shape;
            let y = &out.shape;
            if n.op == Conv2d {
                let groups = n.attrs.groups.unwrap_or(1);
                if groups > l.max_spatial_groups {
                    return Err(Error::Limit("spatial groups"));
                }
                let w = &inputs[1].shape;
                let patches = product(&[x[0], y[2], y[3], x[1], w[2], w[3]])?;
                let elements = weighted(&[
                    (inputs[0].elements, 8),
                    (inputs[1].elements, 6),
                    (out.elements, 8),
                    (patches, 3),
                    (inputs.get(2).map_or(0, |b| b.elements), 3),
                    (groups, 16),
                ])?;
                Expansion {
                    logical_elements: elements,
                    tape_nodes: add(mul(groups, 16)?, 24)?,
                }
            } else {
                let w = pool_window(&n.attrs);
                if (n.op == MaxPool2d || !n.attrs.count_include_pad.unwrap_or(false))
                    && (!has_valid_axis(
                        x[2],
                        y[2],
                        w.kernel[0],
                        w.stride[0],
                        w.dilation[0],
                        w.padding[0],
                    )? || !has_valid_axis(
                        x[3],
                        y[3],
                        w.kernel[1],
                        w.stride[1],
                        w.dilation[1],
                        w.padding[2],
                    )?)
                {
                    return Err(unsupported(
                        n,
                        "fully padded pooling window has no finite classical output",
                    ));
                }
                let patches = mul(out.elements, product(&w.kernel)?)?;
                Expansion {
                    logical_elements: weighted(&[
                        (inputs[0].elements, 6),
                        (patches, 4),
                        (out.elements, 8),
                        (1, 32),
                    ])?,
                    tape_nodes: 24,
                }
            }
        }
        Attention => {
            if inputs.iter().any(|t| t.elements == 0) || out.elements == 0 {
                return Err(unsupported(
                    n,
                    "attention gradient requires positive query/key/value dimensions",
                ));
            }
            let q = &inputs[0].shape;
            let k = &inputs[1].shape;
            let val = &inputs[2].shape;
            let rows = q[q.len() - 2];
            let cols = k[k.len() - 2];
            let depth = q[q.len() - 1];
            let width = val[val.len() - 1];
            let batch = product(&out.shape[..out.shape.len() - 2])?;
            let scale = n.attrs.scale.unwrap_or_else(|| 1. / (depth as f64).sqrt());
            if scale <= 0.
                || !scale.is_finite()
                || !out.dtype.round(scale).is_finite()
                || out.dtype.round(scale) == 0.
            {
                return Err(unsupported(
                    n,
                    "attention scale must be strictly positive in promoted dtype",
                ));
            }
            if batch > l.max_attention_batches {
                return Err(Error::Limit("attention batches"));
            }
            let scores = product(&[batch, rows, cols])?;
            let expanded_q = product(&[batch, rows, depth])?;
            let expanded_k = product(&[batch, cols, depth])?;
            let expanded_v = product(&[batch, cols, width])?;
            Expansion {
                logical_elements: weighted(&[
                    (expanded_q, 8),
                    (expanded_k, 8),
                    (expanded_v, 8),
                    (scores, 9),
                    (out.elements, 6),
                    (batch, 32),
                ])?,
                tape_nodes: add(mul(batch, 48)?, 40)?,
            }
        }
        _ => return Ok(None),
    };
    Ok(Some(e))
}

/// Complete shape-derived admission before any Tape allocation. Counts
/// advanced volume across every node, not just the largest individual op.
pub(crate) fn plan(graph: &Graph, v: &ValidatedGraph, l: &Limits) -> Result<Expansion> {
    let mut budget = Expansion {
        logical_elements: 0,
        tape_nodes: graph.inputs.len(),
    };
    if budget.tape_nodes > l.max_expanded_tape_nodes {
        return Err(Error::Limit("expanded tape nodes"));
    }
    for n in &graph.nodes {
        if let Some(e) = estimate(n, v, l)? {
            budget.logical_elements = add(budget.logical_elements, e.logical_elements)?;
            budget.tape_nodes = add(budget.tape_nodes, e.tape_nodes)?;
        } else {
            budget.tape_nodes = add(budget.tape_nodes, 1)?;
        }
        if budget.logical_elements > l.max_advanced_elements {
            return Err(Error::Limit("expanded advanced logical volume"));
        }
        if budget.tape_nodes > l.max_expanded_tape_nodes {
            return Err(Error::Limit("expanded tape nodes"));
        }
    }
    Ok(budget)
}

fn cast_all(t: &mut Tape, args: &[Var], dtype: DType) -> Result<Vec<Var>> {
    let mut v = reserve(args.len())?;
    for a in args {
        if t.value(a)?.dtype() == dtype {
            v.push(a.clone());
        } else {
            v.push(t.cast(a, dtype)?);
        }
    }
    Ok(v)
}
fn dense_batch(t: &mut Tape, a: &Var, batch: &[usize], count: usize) -> Result<Var> {
    let shape = t.value(a)?.shape();
    let rows = shape[shape.len() - 2];
    let cols = shape[shape.len() - 1];
    let mut target = batch.to_vec();
    target.extend([rows, cols]);
    let a = t.broadcast_to(a, &target)?;
    let a = t.contiguous(&a)?;
    Ok(t.reshape(&a, &[count, rows, cols])?)
}
fn matrix(t: &mut Tape, a: &Var, index: usize, rows: usize, cols: usize) -> Result<Var> {
    let a = t.slice(a, 0, index, add(index, 1)?, 1)?;
    let a = t.contiguous(&a)?;
    Ok(t.reshape(&a, &[rows, cols])?)
}

/// Broadcasted row-major allow-mask indexing. The original graph mask
/// metadata has already passed exact size and broadcast shape validation.
/// Strides of broadcast singleton dimensions are zero.
struct MaskPlan<'a> {
    spec: &'a AttentionMaskSpec,
    strides: Vec<usize>,
    target: Vec<usize>,
}
impl<'a> MaskPlan<'a> {
    fn new(spec: &'a AttentionMaskSpec, target: &[usize]) -> Result<Self> {
        if spec.shape.len() > target.len() {
            return Err(invalid("attention mask rank"));
        }
        let leading = target.len() - spec.shape.len();
        let mut strides = vec![0; target.len()];
        let mut stride = 1;
        for i in (0..spec.shape.len()).rev() {
            let dim = spec.shape[i];
            let axis = i + leading;
            if dim != 1 && dim != target[axis] {
                return Err(invalid("attention mask broadcast"));
            }
            if dim != 1 {
                strides[axis] = stride;
            }
            stride = mul(stride, dim)?;
        }
        if stride != spec.values.len() {
            return Err(invalid("attention mask length"));
        }
        Ok(Self {
            spec,
            strides,
            target: target.to_vec(),
        })
    }
    fn allows(&self, mut flat: usize) -> Result<bool> {
        let mut off = 0;
        for (&dim, &stride) in self.target.iter().zip(&self.strides).rev() {
            off = add(off, mul(flat % dim, stride)?)?;
            flat /= dim;
        }
        self.spec
            .values
            .get(off)
            .copied()
            .ok_or_else(|| invalid("attention mask offset"))
    }
}
fn attention(t: &mut Tape, n: &Node, args: &[Var], shape: &[usize]) -> Result<Var> {
    let batch = &shape[..shape.len() - 2];
    let count = product(batch)?;
    let q = dense_batch(t, &args[0], batch, count)?;
    let k = dense_batch(t, &args[1], batch, count)?;
    let v = dense_batch(t, &args[2], batch, count)?;
    let rows = t.value(&q)?.shape()[1];
    let depth = t.value(&q)?.shape()[2];
    let cols = t.value(&k)?.shape()[1];
    let width = t.value(&v)?.shape()[2];
    let mut score_shape = batch.to_vec();
    score_shape.extend([rows, cols]);
    let mask = n
        .attrs
        .mask
        .as_ref()
        .map(|spec| MaskPlan::new(spec, &score_shape))
        .transpose()?;
    let causal = n.attrs.causal.unwrap_or(false);
    let score_count = mul(rows, cols)?;
    let mut outputs = reserve(count)?;
    // Dropout is explicitly absent from the static graph schema. Eval mode,
    // no randomness, and the zero all-masked policy match graph semantics.
    let config = AttentionConfig {
        scale: n.attrs.scale,
        dropout: 0.,
        all_masked: AllMaskedPolicy::Zero,
    };
    let mut rng = SeededRng::new(0);
    for i in 0..count {
        let q = matrix(t, &q, i, rows, depth)?;
        let k = matrix(t, &k, i, cols, depth)?;
        let v = matrix(t, &v, i, cols, width)?;
        let local_mask = if mask.is_some() || causal {
            let mut allow = reserve(score_count)?;
            let base = mul(i, score_count)?;
            for r in 0..rows {
                for c in 0..cols {
                    let at = add(base, add(mul(r, cols)?, c)?)?;
                    allow.push(
                        (!causal || c <= r)
                            && match &mask {
                                Some(m) => m.allows(at)?,
                                None => true,
                            },
                    );
                }
            }
            Some(AttentionMask::new(rows, cols, allow)?)
        } else {
            None
        };
        outputs.push(
            scaled_dot_product_attention(
                t,
                AttentionInputs::new(&q, &k, &v),
                local_mask.as_ref(),
                config,
                Mode::Eval,
                &mut rng,
            )?
            .output,
        );
    }
    let stacked = t.stack(&outputs, 0)?;
    Ok(t.reshape(&stacked, shape)?)
}

pub(crate) fn lower(
    t: &mut Tape,
    n: &Node,
    args: &[Var],
    v: &ValidatedGraph,
    l: &Limits,
) -> Result<Var> {
    use Operation::*;
    let o = &v.values[&n.id];
    // All mixed operands are converted to the validated graph's promoted
    // dtype; the native cast adjoint restores original per-input dtype.
    let args = cast_all(t, args, o.dtype.core())?;
    let a = &args[0];
    let value = match n.op {
        Conv2d => conv2d(
            t,
            a,
            &args[1],
            args.get(2),
            Conv2dConfig {
                stride: n.attrs.stride.unwrap_or([1, 1]),
                dilation: n.attrs.dilation.unwrap_or([1, 1]),
                padding: padding(&n.attrs),
                groups: n.attrs.groups.unwrap_or(1),
                limits: spatial_limits(l),
            },
        )?,
        MaxPool2d | AvgPool2d => pool2d(
            t,
            a,
            Pool2dConfig {
                window: pool_window(&n.attrs),
                kind: if n.op == MaxPool2d {
                    PoolKind::Max
                } else {
                    PoolKind::Average {
                        include_padding: n.attrs.count_include_pad.unwrap_or(false),
                    }
                },
                limits: spatial_limits(l),
            },
        )?,
        Attention => attention(t, n, &args, &o.shape)?,
        _ => return Err(unsupported(n, "advanced op not admitted")),
    };
    // Single-group conv without bias may expose an NHWC-permuted view;
    // static graph declares a contiguous NCHW result. Materialize natively
    // with its identity VJP rather than altering the graph's layout contract.
    Ok(t.contiguous(&value)?)
}
