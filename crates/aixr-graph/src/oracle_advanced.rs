//! Independent scalar reference paths for convolution, pooling, indexing,
//! normalization and attention. Coordinate loops use dense logical values;
//! neither the CPU optimized kernels nor the Vulkan backend are called.
use super::*;

fn missing(node: &Node, field: &str) -> E {
    E::Validation(format!("oracle missing {field} in {}", node.id))
}
fn product(shape: &[usize]) -> usize {
    if shape.contains(&0) {
        0
    } else {
        shape.iter().product()
    }
}

fn concat(args: &[&Dense], axis: usize, out: &ValueInfo, stack: bool) -> Vec<f64> {
    let mut values = Vec::with_capacity(out.elements);
    for index in 0..out.elements {
        let mut c = coord(index, &out.shape);
        if stack {
            let tensor_idx = c.remove(axis);
            values.push(read_at(args[tensor_idx], &c));
        } else {
            let mut local = c[axis];
            for tensor in args {
                let width = tensor.shape[axis];
                if local < width {
                    c[axis] = local;
                    values.push(read_at(tensor, &c));
                    break;
                }
                local -= width;
            }
        }
    }
    values
}
fn indexed(node: &Node, args: &[&Dense], out: &ValueInfo) -> Result<Vec<f64>> {
    let a = args[0];
    let axis = node.attrs.axis.ok_or_else(|| missing(node, "axis"))?;
    let indices = node
        .attrs
        .indices
        .as_deref()
        .ok_or_else(|| missing(node, "indices"))?;
    match node.op {
        Operation::IndexSelect | Operation::Gather => {
            let mut values = Vec::with_capacity(out.elements);
            for index in 0..out.elements {
                let mut c = coord(index, &out.shape);
                c[axis] = if node.op == Operation::Gather {
                    indices[index]
                } else {
                    indices[c[axis]]
                };
                values.push(read_at(a, &c));
            }
            Ok(values)
        }
        Operation::ScatterAdd => {
            let mut values = a.values.clone();
            let updates = args[1];
            for (index, &value) in updates.values.iter().enumerate() {
                let mut c = coord(index, &updates.shape);
                c[axis] = indices[index];
                values[offset(&a.shape, &c)] += value;
            }
            Ok(values)
        }
        _ => Err(E::Unsupported("invalid oracle indexing op".into())),
    }
}
fn source_coordinate(
    out: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    padding: usize,
    input: usize,
) -> Option<usize> {
    // Signed coordinate arithmetic is an independent equivalent of the core
    // implementation's checked unsigned offsets.
    let pos = out as i128 * stride as i128 + kernel as i128 * dilation as i128 - padding as i128;
    if pos >= 0 && pos < input as i128 {
        Some(pos as usize)
    } else {
        None
    }
}

fn convolution(node: &Node, args: &[&Dense], out: &ValueInfo) -> Vec<f64> {
    let a = args[0];
    let w = args[1];
    let bias = args.get(2);
    let stride = node.attrs.stride.unwrap_or([1, 1]);
    let dilation = node.attrs.dilation.unwrap_or([1, 1]);
    let pad = node.attrs.padding.unwrap_or([[0, 0], [0, 0]]);
    let groups = node.attrs.groups.unwrap_or(1);
    let group_inputs = w.shape[1];
    let group_outputs = w.shape[0] / groups;
    let mut result = Vec::with_capacity(out.elements);
    for index in 0..out.elements {
        let c = coord(index, &out.shape);
        let (batch, ch, oy, ox) = (c[0], c[1], c[2], c[3]);
        let group = ch / group_outputs;
        let mut sum = 0.0;
        for channel in 0..group_inputs {
            for ky in 0..w.shape[2] {
                for kx in 0..w.shape[3] {
                    let Some(y) =
                        source_coordinate(oy, ky, stride[0], dilation[0], pad[0][0], a.shape[2])
                    else {
                        continue;
                    };
                    let Some(x) =
                        source_coordinate(ox, kx, stride[1], dilation[1], pad[1][0], a.shape[3])
                    else {
                        continue;
                    };
                    sum += read_at(a, &[batch, group * group_inputs + channel, y, x])
                        * read_at(w, &[ch, channel, ky, kx]);
                }
            }
        }
        if let Some(bias) = bias {
            sum += read_at(bias, &[ch]);
        }
        result.push(sum);
    }
    result
}
fn pooling(node: &Node, a: &Dense, out: &ValueInfo) -> Result<Vec<f64>> {
    let kernel = node.attrs.kernel.ok_or_else(|| missing(node, "kernel"))?;
    let stride = node.attrs.stride.unwrap_or([2, 2]);
    let dilation = node.attrs.dilation.unwrap_or([1, 1]);
    let pad = node.attrs.padding.unwrap_or([[0, 0], [0, 0]]);
    let average = node.op == Operation::AvgPool2d;
    let mut result = Vec::with_capacity(out.elements);
    for index in 0..out.elements {
        let c = coord(index, &out.shape);
        let mut sum = 0.0;
        let mut max = f64::NEG_INFINITY;
        let mut count = 0usize;
        for ky in 0..kernel[0] {
            for kx in 0..kernel[1] {
                let Some(y) =
                    source_coordinate(c[2], ky, stride[0], dilation[0], pad[0][0], a.shape[2])
                else {
                    continue;
                };
                let Some(x) =
                    source_coordinate(c[3], kx, stride[1], dilation[1], pad[1][0], a.shape[3])
                else {
                    continue;
                };
                let value = read_at(a, &[c[0], c[1], y, x]);
                sum += value;
                max = max_ieee(max, value);
                count += 1;
            }
        }
        let divisor = if node.attrs.count_include_pad.unwrap_or(false) {
            kernel[0] * kernel[1]
        } else {
            count
        };
        result.push(if average {
            if divisor == 0 {
                f64::NAN
            } else {
                sum / divisor as f64
            }
        } else {
            max
        });
    }
    Ok(result)
}

/// Independent two-pass variance reference. Scale inputs before squaring to
/// avoid overflow; use a stable hypot denominator rather than the optimized
/// CPU kernel's online variance calculation.
fn norm(node: &Node, args: &[&Dense]) -> Result<Vec<f64>> {
    let a = args[0];
    let axes = node
        .attrs
        .trailing_axes
        .ok_or_else(|| missing(node, "trailing_axes"))?;
    let epsilon = node.attrs.epsilon.ok_or_else(|| missing(node, "epsilon"))?;
    if a.values.is_empty() {
        return Ok(Vec::new());
    }
    let width = product(&a.shape[a.shape.len() - axes..]);
    let centered = node.op == Operation::LayerNorm;
    let mut out = Vec::with_capacity(a.values.len());
    for row in a.values.chunks(width) {
        let root_epsilon = epsilon.sqrt();
        let magnitude = row.iter().map(|x| x.abs()).fold(root_epsilon, max_ieee);
        if !magnitude.is_finite() {
            out.extend(std::iter::repeat_n(f64::NAN, width));
            continue;
        }
        let anchor = if centered { row[0] } else { 0.0 };
        let scaled: Vec<f64> = row
            .iter()
            .map(|&x| {
                let diff = x - anchor;
                if diff.is_finite() {
                    diff / magnitude
                } else {
                    x / magnitude - anchor / magnitude
                }
            })
            .collect();
        let mean = if centered {
            scaled.iter().sum::<f64>() / width as f64
        } else {
            0.0
        };
        let variance = scaled.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / width as f64;
        let denominator = variance.sqrt().hypot(root_epsilon / magnitude);
        for (i, &x) in scaled.iter().enumerate() {
            let numerator = x - mean;
            let mut value = if denominator == 0.0 && numerator == 0.0 {
                0.0
            } else {
                numerator / denominator
            };
            if let Some(scale) = args.get(1) {
                value *= scale.values[i];
            }
            if let Some(bias) = args.get(2) {
                value += bias.values[i];
            }
            out.push(value);
        }
    }
    Ok(out)
}

/// Explicit row score vector + normalized weighted value sum. Unlike the
/// streaming native production kernel, this reference materializes one score
/// row (not the entire score matrix), giving an independently structured
/// algorithm suitable for bounded validation.
fn attention(node: &Node, args: &[&Dense], out: &ValueInfo) -> Vec<f64> {
    if out.elements == 0 {
        return Vec::new();
    }
    let q = args[0];
    let k = args[1];
    let v = args[2];
    let batch = &out.shape[..out.shape.len() - 2];
    let q_batch = &q.shape[..q.shape.len() - 2];
    let k_batch = &k.shape[..k.shape.len() - 2];
    let v_batch = &v.shape[..v.shape.len() - 2];
    let q_rows = q.shape[q.shape.len() - 2];
    let k_rows = k.shape[k.shape.len() - 2];
    let depth = q.shape[q.shape.len() - 1];
    let width = v.shape[v.shape.len() - 1];
    let scale = node.attrs.scale.unwrap_or(1.0 / (depth as f64).sqrt());
    let causal = node.attrs.causal.unwrap_or(false);
    let mut result = Vec::with_capacity(out.elements);
    for batch_index in 0..product(batch) {
        let b = coord(batch_index, batch);
        let mut qc = broadcast_indices(q_batch, &b);
        let qr = qc.len();
        qc.extend([0, 0]);
        let mut kc = broadcast_indices(k_batch, &b);
        let kr = kc.len();
        kc.extend([0, 0]);
        let mut vc = broadcast_indices(v_batch, &b);
        let vr = vc.len();
        vc.extend([0, 0]);
        for qi in 0..q_rows {
            qc[qr] = qi;
            let mut scores = Vec::new();
            for ki in 0..k_rows {
                if causal && ki > qi {
                    continue;
                }
                if let Some(mask) = &node.attrs.mask {
                    let mut coords = b.clone();
                    coords.extend([qi, ki]);
                    let mask_index = broadcast_indices(&mask.shape, &coords);
                    if !mask.values[offset(&mask.shape, &mask_index)] {
                        continue;
                    }
                }
                kc[kr] = ki;
                let mut dot = 0.0;
                for d in 0..depth {
                    qc[qr + 1] = d;
                    kc[kr + 1] = d;
                    dot += read_at(q, &qc) * read_at(k, &kc);
                }
                scores.push((ki, dot * scale));
            }
            if scores.is_empty() {
                result.extend(std::iter::repeat_n(0.0, width));
                continue;
            }
            let maximum = scores
                .iter()
                .map(|&(_, s)| s)
                .fold(f64::NEG_INFINITY, max_ieee);
            if maximum.is_nan() || maximum == f64::NEG_INFINITY {
                result.extend(std::iter::repeat_n(f64::NAN, width));
                continue;
            }
            let weights: Vec<(usize, f64)> = if maximum == f64::INFINITY {
                let count = scores.iter().filter(|&&(_, s)| s == f64::INFINITY).count() as f64;
                scores
                    .into_iter()
                    .filter_map(|(key, s)| (s == f64::INFINITY).then_some((key, 1.0 / count)))
                    .collect()
            } else {
                let normalizer = scores
                    .iter()
                    .map(|&(_, s)| (s - maximum).exp())
                    .sum::<f64>();
                scores
                    .into_iter()
                    .filter_map(|(key, s)| {
                        let weight = (s - maximum).exp() / normalizer;
                        (weight != 0.0).then_some((key, weight))
                    })
                    .collect()
            };
            for j in 0..width {
                vc[vr + 1] = j;
                // Do not introduce a signed zero by adding an artificial zero
                // to the first actual contribution.
                let mut sum = None;
                for &(key, weight) in &weights {
                    vc[vr] = key;
                    let term = read_at(v, &vc) * weight;
                    sum = Some(sum.map_or(term, |s: f64| s + term));
                }
                result.push(sum.unwrap_or(0.0));
            }
        }
    }
    result
}

pub(super) fn evaluate(node: &Node, args: &[&Dense], out: &ValueInfo) -> Result<Vec<f64>> {
    use Operation::*;
    let a = args[0];
    Ok(match node.op {
        Clamp => {
            let lo = out
                .dtype
                .round(node.attrs.lo.ok_or_else(|| missing(node, "lo"))?.value());
            let hi = out
                .dtype
                .round(node.attrs.hi.ok_or_else(|| missing(node, "hi"))?.value());
            a.values
                .iter()
                .map(|&x| min_ieee(max_ieee(x, lo), hi))
                .collect()
        }
        Concat | Stack => concat(
            args,
            node.attrs.axis.ok_or_else(|| missing(node, "axis"))?,
            out,
            node.op == Stack,
        ),
        IndexSelect | Gather | ScatterAdd => indexed(node, args, out)?,
        LayerNorm | RmsNorm => norm(node, args)?,
        Conv2d => convolution(node, args, out),
        AvgPool2d | MaxPool2d => pooling(node, a, out)?,
        Attention => attention(node, args, out),
        _ => {
            return Err(E::Unsupported(format!(
                "advanced oracle operation {}",
                node.op.name()
            )))
        }
    })
}
