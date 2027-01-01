//! Reverse-mode graph construction uses native operations only. Each VJP
//! evaluates all requested cotangents in one graph, before vectorization.
use super::*;
use tg::{Binary, FloatReduce, FloatUnary, Op};

#[derive(Debug, Clone)]
pub struct VmapVjpSpec {
    pub primal: VmapSpec,
    /// Independent lane-axis mapping for each output cotangent.
    pub cotangent_axes: BTreeMap<String, Option<isize>>,
    /// Requested external-input gradients and their output lane axes.
    /// A shared primal yields separate per-lane contributions.
    pub gradient_axes: BTreeMap<String, isize>,
}
#[derive(Debug)]
pub struct VmapVjpPlan {
    pub vmapped: VmapPlan,
    pub cotangent_inputs: BTreeMap<String, String>,
    pub gradient_outputs: BTreeMap<String, String>,
}

fn binary(b: &mut Builder<'_>, op: Binary, a: &str, c: &str) -> Result<String> {
    b.emit(Op::FloatBinary { op }, vec![a.into(), c.into()])
}
fn unary(b: &mut Builder<'_>, op: FloatUnary, a: &str) -> Result<String> {
    b.emit(Op::FloatUnary { op }, vec![a.into()])
}
fn scalar(
    b: &mut Builder<'_>,
    inputs: &mut Vec<tg::Input>,
    dtype: tg::DType,
    value: f64,
) -> Result<String> {
    let id = b.name()?;
    let values = vec![tg::FloatScalar::Number(value)];
    let constant = match dtype {
        tg::DType::F32 => tg::Data::F32(values),
        tg::DType::F64 => tg::Data::F64(values),
        _ => return Err(bad("reverse mode expects floating scalar")),
    };
    inputs.push(tg::Input {
        id: id.clone(),
        shape: vec![],
        dtype,
        constant: Some(constant),
    });
    b.values.insert(id.clone(), Builder::info(vec![], dtype)?);
    Ok(id)
}
fn unbroadcast(b: &mut Builder<'_>, grad: &str, target: &[usize]) -> Result<String> {
    let from = b.values[grad].shape.clone();
    let delta = from
        .len()
        .checked_sub(target.len())
        .ok_or_else(|| bad("VJP unbroadcast rank"))?;
    let mut axes = (0..delta).collect::<Vec<_>>();
    for (i, &t) in target.iter().enumerate() {
        let d = from[i + delta];
        if t == 1 && d != 1 {
            axes.push(i + delta);
        } else if d != t {
            return Err(bad("VJP unbroadcast extent"));
        }
    }
    let reduced = if axes.is_empty() {
        grad.into()
    } else {
        b.emit(
            Op::FloatReduceAxes {
                op: FloatReduce::Sum,
                axes,
                keepdim: true,
            },
            vec![grad.into()],
        )?
    };
    b.reshape(&reduced, target.to_vec())
}
fn accumulate(
    b: &mut Builder<'_>,
    adjoints: &mut BTreeMap<String, String>,
    target: &str,
    contribution: &str,
) -> Result<()> {
    let meta = b.values[target].clone();
    let g = unbroadcast(b, contribution, &meta.shape)?;
    if b.values[&g].dtype != meta.dtype {
        return Err(bad("VJP adjoint dtype mismatch"));
    }
    let g = if let Some(prev) = adjoints.get(target) {
        binary(b, Binary::Add, prev, &g)?
    } else {
        g
    };
    adjoints.insert(target.into(), g);
    Ok(())
}
fn transpose_matrix(b: &mut Builder<'_>, x: &str) -> Result<String> {
    let rank = b.values[x].shape.len();
    if rank < 2 {
        return Err(bad("VJP transpose matrix rank"));
    }
    let mut axes = (0..rank).collect::<Vec<_>>();
    axes.swap(rank - 2, rank - 1);
    b.permute(x, axes)
}
fn matmul_adjoint(b: &mut Builder<'_>, a: &str, c: &str, g: &str) -> Result<(String, String)> {
    let sa = b.values[a].shape.clone();
    let sc = b.values[c].shape.clone();
    let mut sg = b.values[g].shape.clone();
    let av = sa.len() == 1;
    let cv = sc.len() == 1;
    if cv {
        sg.push(1);
    }
    if av {
        let idx = sg.len() - 1;
        sg.insert(idx, 1);
    }
    let aa = if av {
        b.reshape(a, vec![1, sa[0]])?
    } else {
        a.into()
    };
    let cc = if cv {
        b.reshape(c, vec![sc[0], 1])?
    } else {
        c.into()
    };
    let gg = b.reshape(g, sg)?;
    let ct = transpose_matrix(b, &cc)?;
    let at = transpose_matrix(b, &aa)?;
    let ga = b.emit(Op::FloatMatmul, vec![gg.clone(), ct])?;
    let gc = b.emit(Op::FloatMatmul, vec![at, gg])?;
    let ga = unbroadcast(b, &ga, &b.values[&aa].shape.clone())?;
    let gc = unbroadcast(b, &gc, &b.values[&cc].shape.clone())?;
    Ok((b.reshape(&ga, sa)?, b.reshape(&gc, sc)?))
}
fn reduction_adjoint(
    b: &mut Builder<'_>,
    inputs: &mut Vec<tg::Input>,
    x: &str,
    g: &str,
    op: FloatReduce,
    axes: &[usize],
    keepdim: bool,
) -> Result<String> {
    if !matches!(op, FloatReduce::Sum | FloatReduce::Mean) {
        return Err(bad("VJP min/max subgradient unspecified"));
    }
    let shape = b.values[x].shape.clone();
    let dtype = b.values[x].dtype;
    let mut expanded = shape.clone();
    let mut count = 1usize;
    for &axis in axes {
        count = count
            .checked_mul(shape[axis])
            .ok_or_else(|| bad("VJP reduction count overflow"))?;
        expanded[axis] = 1;
    }
    let gg = if keepdim {
        g.into()
    } else {
        b.reshape(g, expanded)?
    };
    let gg = b.broadcast(&gg, shape)?;
    if op == FloatReduce::Mean && count != 0 {
        let c = scalar(b, inputs, dtype, count as f64)?;
        binary(b, Binary::Div, &gg, &c)
    } else {
        Ok(gg)
    }
}
fn unary_adjoint(
    b: &mut Builder<'_>,
    inputs: &mut Vec<tg::Input>,
    op: FloatUnary,
    x: &str,
    y: &str,
    g: &str,
) -> Result<String> {
    let dt = b.values[x].dtype;
    let factor = match op {
        FloatUnary::Neg => return unary(b, FloatUnary::Neg, g),
        FloatUnary::Exp => y.into(),
        FloatUnary::Log => return binary(b, Binary::Div, g, x),
        FloatUnary::Sqrt => {
            let two = scalar(b, inputs, dt, 2.)?;
            let denom = binary(b, Binary::Mul, &two, y)?;
            return binary(b, Binary::Div, g, &denom);
        }
        FloatUnary::Sin => unary(b, FloatUnary::Cos, x)?,
        FloatUnary::Cos => {
            let sin = unary(b, FloatUnary::Sin, x)?;
            unary(b, FloatUnary::Neg, &sin)?
        }
        FloatUnary::Tanh | FloatUnary::Sigmoid => {
            let one = scalar(b, inputs, dt, 1.)?;
            if op == FloatUnary::Tanh {
                let square = binary(b, Binary::Mul, y, y)?;
                binary(b, Binary::Sub, &one, &square)?
            } else {
                let inv = binary(b, Binary::Sub, &one, y)?;
                binary(b, Binary::Mul, y, &inv)?
            }
        }
        FloatUnary::Softplus => unary(b, FloatUnary::Sigmoid, x)?,
        FloatUnary::Abs | FloatUnary::Relu => {
            let zero = scalar(b, inputs, dt, 0.)?;
            let one = scalar(b, inputs, dt, 1.)?;
            let gt = b.emit(
                Op::Compare {
                    op: tg::Compare::Gt,
                },
                vec![x.into(), zero.clone()],
            )?;
            let nonpositive = if op == FloatUnary::Abs {
                let lt = b.emit(
                    Op::Compare {
                        op: tg::Compare::Lt,
                    },
                    vec![x.into(), zero.clone()],
                )?;
                let minus = scalar(b, inputs, dt, -1.)?;
                b.emit(Op::Select, vec![lt, minus, zero])?
            } else {
                zero
            };
            b.emit(Op::Select, vec![gt, one, nonpositive])?
        }
    };
    binary(b, Binary::Mul, g, &factor)
}
fn pow_adjoint(
    b: &mut Builder<'_>,
    inputs: &mut Vec<tg::Input>,
    x: &str,
    y: &str,
    g: &str,
    exponent: i32,
) -> Result<String> {
    let dtype = b.values[x].dtype;
    if exponent == 0 {
        let z = scalar(b, inputs, dtype, 0.)?;
        return b.broadcast(&z, b.values[x].shape.clone());
    }
    // Avoid overflow of exponent-1 for i32::MIN; the latter is a negative
    // exponent, for which the equivalent y/x identity is defined off zero.
    let factor = if let Some(e) = exponent.checked_sub(1) {
        b.emit(Op::FloatPowI { exponent: e }, vec![x.into()])?
    } else {
        binary(b, Binary::Div, y, x)?
    };
    let c = scalar(b, inputs, dtype, exponent as f64)?;
    let f = binary(b, Binary::Mul, &factor, &c)?;
    binary(b, Binary::Mul, g, &f)
}
fn zero_like(b: &mut Builder<'_>, inputs: &mut Vec<tg::Input>, x: &str) -> Result<String> {
    let meta = b.values[x].clone();
    let zero = scalar(b, inputs, meta.dtype, 0.)?;
    b.broadcast(&zero, meta.shape)
}
fn slice_adjoint(
    b: &mut Builder<'_>,
    inputs: &mut Vec<tg::Input>,
    x: &str,
    g: &str,
    axis: usize,
    start: usize,
    step: usize,
) -> Result<String> {
    let base = zero_like(b, inputs, x)?;
    let shape = b.values[g].shape.clone();
    // Construct one axis index vector then broadcast it instead of
    // materializing an index constant as large as the tensor.
    let mut indices = vec![];
    for i in 0..shape[axis] {
        let v = i
            .checked_mul(step)
            .and_then(|v| v.checked_add(start))
            .ok_or_else(|| bad("VJP slice index overflow"))?;
        indices.push(i64::try_from(v).map_err(ext)?);
    }
    let id = b.name()?;
    let mut index_shape = vec![1; shape.len()];
    index_shape[axis] = shape[axis];
    inputs.push(tg::Input {
        id: id.clone(),
        shape: index_shape.clone(),
        dtype: tg::DType::I64,
        constant: Some(tg::Data::I64(indices)),
    });
    b.values
        .insert(id.clone(), Builder::info(index_shape, tg::DType::I64)?);
    let ids = b.broadcast(&id, shape)?;
    b.emit(Op::FloatScatterAdd { axis }, vec![base, ids, g.into()])
}
fn axis_gather_adjoint(
    b: &mut Builder<'_>,
    inputs: &mut Vec<tg::Input>,
    x: &str,
    ids: &str,
    g: &str,
    axis: usize,
) -> Result<String> {
    let rank = b.values[x].shape.len();
    let index_rank = b.values[ids].shape.len();
    let mut data_order = vec![axis];
    data_order.extend((0..rank).filter(|i| *i != axis));
    let base = zero_like(b, inputs, x)?;
    let base = b.permute(&base, data_order.clone())?;
    let mut index_shape = b.values[ids].shape.clone();
    index_shape.push(1);
    let coordinate = b.reshape(ids, index_shape)?;
    let mut gradient_order = (axis..axis + index_rank).collect::<Vec<_>>();
    gradient_order.extend(0..axis);
    gradient_order.extend(axis + index_rank..rank + index_rank - 1);
    let g = b.permute(g, gradient_order)?;
    let result = b.emit(
        Op::FloatScatterNdAdd { batch_dims: 0 },
        vec![base, coordinate, g],
    )?;
    let mut inverse = vec![0; rank];
    for (i, &a) in data_order.iter().enumerate() {
        inverse[a] = i;
    }
    b.permute(&result, inverse)
}
/// Construct a bounded reverse-mode graph with one external cotangent per
/// primal output and one gradient output per requested floating input.
/// Shared input cotangents remain per-lane; no implicit cross-lane reduction.
pub fn lower_vjp(
    source: &tg::Graph,
    spec: &VmapVjpSpec,
    limits: &tg::Limits,
) -> Result<VmapVjpPlan> {
    let checked = tg::validate(source, limits).map_err(ext)?;
    if spec.cotangent_axes.len() != source.outputs.len() || spec.gradient_axes.is_empty() {
        return Err(bad("VJP seed/gradient arity"));
    }
    let mut b = Builder {
        limits,
        nodes: vec![],
        values: checked.values().clone(),
        names: source
            .inputs
            .iter()
            .map(|i| i.id.clone())
            .chain(source.nodes.iter().map(|n| n.id.clone()))
            .collect(),
        next: 0,
        edges: 0,
    };
    let mut inputs = source.inputs.clone();
    let mut mapping = spec.primal.clone();
    let mut adjoints = BTreeMap::new();
    let mut cotangent_inputs = BTreeMap::new();
    for &idx in checked.order() {
        let n = &source.nodes[idx];
        b.edges = b
            .edges
            .checked_add(n.inputs.len())
            .ok_or_else(|| bad("VJP edge overflow"))?;
        if b.nodes.len() >= limits.max_nodes || b.edges > limits.max_edges {
            return Err(bad("VJP source cap"));
        }
        b.nodes.push(n.clone());
    }
    for output in &source.outputs {
        let meta = &checked.values()[output];
        if !meta.dtype.is_float() {
            return Err(bad("VJP nonfloating output"));
        }
        let axis = *spec
            .cotangent_axes
            .get(output)
            .ok_or_else(|| bad("VJP missing seed axis"))?;
        let id = b.name()?;
        inputs.push(tg::Input {
            id: id.clone(),
            shape: meta.shape.clone(),
            dtype: meta.dtype,
            constant: None,
        });
        b.values.insert(id.clone(), meta.clone());
        mapping.input_axes.insert(id.clone(), axis);
        accumulate(&mut b, &mut adjoints, output, &id)?;
        cotangent_inputs.insert(output.clone(), id);
    }
    for &idx in checked.order().iter().rev() {
        let n = &source.nodes[idx];
        let Some(g) = adjoints.get(&n.id).cloned() else {
            continue;
        };
        let x = &n.inputs[0];
        let grad = match &n.op {
            Op::FloatBinary { op } => {
                let y = &n.inputs[1];
                match op {
                    Binary::Add => vec![g.clone(), g],
                    Binary::Sub => vec![g.clone(), unary(&mut b, FloatUnary::Neg, &g)?],
                    Binary::Mul => vec![
                        binary(&mut b, Binary::Mul, &g, y)?,
                        binary(&mut b, Binary::Mul, &g, x)?,
                    ],
                    Binary::Div => {
                        let left = binary(&mut b, Binary::Div, &g, y)?;
                        let right = binary(&mut b, Binary::Mul, &left, &n.id)?;
                        vec![left, unary(&mut b, FloatUnary::Neg, &right)?]
                    }
                    Binary::Min | Binary::Max => {
                        return Err(bad("VJP min/max subgradient unspecified"))
                    }
                }
            }
            Op::FloatMatmul => {
                let (a, c) = matmul_adjoint(&mut b, x, &n.inputs[1], &g)?;
                vec![a, c]
            }
            Op::FloatUnary { op } => vec![unary_adjoint(&mut b, &mut inputs, *op, x, &n.id, &g)?],
            Op::FloatPowI { exponent } => {
                vec![pow_adjoint(&mut b, &mut inputs, x, &n.id, &g, *exponent)?]
            }
            Op::FloatUnaryChain { steps } => {
                let mut chain = vec![x.clone()];
                for step in steps {
                    let op = match step {
                        tg::FloatUnaryStep::Unary { op } => Op::FloatUnary { op: *op },
                        tg::FloatUnaryStep::PowI { exponent } => Op::FloatPowI {
                            exponent: *exponent,
                        },
                    };
                    let next = b.emit(op, vec![chain.last().unwrap().clone()])?;
                    chain.push(next);
                }
                let mut d = g;
                for (i, step) in steps.iter().enumerate().rev() {
                    d = match step {
                        tg::FloatUnaryStep::Unary { op } => {
                            unary_adjoint(&mut b, &mut inputs, *op, &chain[i], &chain[i + 1], &d)?
                        }
                        tg::FloatUnaryStep::PowI { exponent } => pow_adjoint(
                            &mut b,
                            &mut inputs,
                            &chain[i],
                            &chain[i + 1],
                            &d,
                            *exponent,
                        )?,
                    };
                }
                vec![d]
            }
            Op::FloatReduce { op, axis } => {
                let rank = b.values[x].shape.len();
                let axes = axis.map(|a| vec![a]).unwrap_or_else(|| (0..rank).collect());
                vec![reduction_adjoint(
                    &mut b,
                    &mut inputs,
                    x,
                    &g,
                    *op,
                    &axes,
                    false,
                )?]
            }
            Op::FloatReduceAxes { op, axes, keepdim } => vec![reduction_adjoint(
                &mut b,
                &mut inputs,
                x,
                &g,
                *op,
                axes,
                *keepdim,
            )?],
            Op::Reshape { .. } => vec![b.reshape(&g, b.values[x].shape.clone())?],
            Op::Permute { axes } => {
                let mut inverse = vec![0; axes.len()];
                for (i, &a) in axes.iter().enumerate() {
                    inverse[a] = i;
                }
                vec![b.permute(&g, inverse)?]
            }
            Op::Broadcast { .. } | Op::FloatAssertFinite => vec![g],
            Op::Concat { axis } | Op::Stack { axis } => {
                let stack = matches!(n.op, Op::Stack { .. });
                let mut start = 0usize;
                let mut grads = vec![];
                for input in &n.inputs {
                    let shape = b.values[input].shape.clone();
                    let width = if stack { 1 } else { shape[*axis] };
                    let end = start
                        .checked_add(width)
                        .ok_or_else(|| bad("VJP concat offset overflow"))?;
                    let part = b.emit(
                        Op::Slice {
                            axis: *axis,
                            start,
                            end,
                            step: 1,
                        },
                        vec![g.clone()],
                    )?;
                    grads.push(if stack {
                        b.reshape(&part, shape)?
                    } else {
                        part
                    });
                    start = end;
                }
                grads
            }
            Op::Slice {
                axis, start, step, ..
            } => vec![slice_adjoint(
                &mut b,
                &mut inputs,
                x,
                &g,
                *axis,
                *start,
                *step,
            )?],
            Op::Select => {
                // Boolean control has no cotangent. The zero scalar is
                // broadcast by Select and contributions reduce to each
                // original branch's potentially broadcast geometry.
                let a = &n.inputs[1];
                let c = &n.inputs[2];
                let dtype = b.values[&g].dtype;
                let z = scalar(&mut b, &mut inputs, dtype, 0.)?;
                let ga = b.emit(Op::Select, vec![x.clone(), g.clone(), z.clone()])?;
                let gc = b.emit(Op::Select, vec![x.clone(), z, g])?;
                accumulate(&mut b, &mut adjoints, a, &ga)?;
                accumulate(&mut b, &mut adjoints, c, &gc)?;
                continue;
            }
            Op::Gather { axis } | Op::GatherNd { batch_dims: axis } => {
                let base = zero_like(&mut b, &mut inputs, x)?;
                let op = if matches!(n.op, Op::Gather { .. }) {
                    Op::FloatScatterAdd { axis: *axis }
                } else {
                    Op::FloatScatterNdAdd { batch_dims: *axis }
                };
                let v = b.emit(op, vec![base, n.inputs[1].clone(), g])?;
                accumulate(&mut b, &mut adjoints, x, &v)?;
                continue;
            }
            Op::IndexSelect { axis } | Op::GatherAxis { axis } => {
                let v = axis_gather_adjoint(&mut b, &mut inputs, x, &n.inputs[1], &g, *axis)?;
                accumulate(&mut b, &mut adjoints, x, &v)?;
                continue;
            }
            Op::FloatScatterAdd { axis } | Op::FloatScatterNdAdd { batch_dims: axis } => {
                let op = if matches!(n.op, Op::FloatScatterAdd { .. }) {
                    Op::Gather { axis: *axis }
                } else {
                    Op::GatherNd { batch_dims: *axis }
                };
                let v = b.emit(op, vec![g.clone(), n.inputs[1].clone()])?;
                accumulate(&mut b, &mut adjoints, x, &g)?;
                accumulate(&mut b, &mut adjoints, &n.inputs[2], &v)?;
                continue;
            }
            _ => return Err(bad(format!("VJP unsupported adjoint at {}", n.id))),
        };
        for (target, contribution) in n.inputs.iter().zip(grad) {
            accumulate(&mut b, &mut adjoints, target, &contribution)?;
        }
    }
    let mut outputs = source.outputs.clone();
    let mut gradient_outputs = BTreeMap::new();
    for (input, axis) in &spec.gradient_axes {
        let meta = source
            .inputs
            .iter()
            .find(|i| i.id == *input && i.constant.is_none() && i.dtype.is_float())
            .ok_or_else(|| bad("VJP gradient must target external floating input"))?;
        let g = if let Some(id) = adjoints.get(input) {
            id.clone()
        } else {
            let zero = scalar(&mut b, &mut inputs, meta.dtype, 0.)?;
            b.broadcast(&zero, meta.shape.clone())?
        };
        let id = b.emit(
            Op::Reshape {
                shape: meta.shape.clone(),
            },
            vec![g],
        )?;
        outputs.push(id.clone());
        mapping.output_axes.insert(id.clone(), *axis);
        gradient_outputs.insert(input.clone(), id);
    }
    let derived = tg::Graph {
        version: source.version,
        inputs,
        nodes: b.nodes,
        outputs,
    };
    let vmapped = lower(&derived, &mapping, limits)?;
    for id in gradient_outputs.values_mut() {
        *id = vmapped.outputs[id].clone();
    }
    Ok(VmapVjpPlan {
        vmapped,
        cotangent_inputs,
        gradient_outputs,
    })
}
