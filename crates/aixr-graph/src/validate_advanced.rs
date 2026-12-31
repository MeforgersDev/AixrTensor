use super::*;

pub(super) fn checked_product(values: &[usize], label: &str) -> Result<usize> {
    if values.contains(&0) {
        return Ok(0);
    }
    values
        .iter()
        .try_fold(1usize, |p, &v| p.checked_mul(v))
        .ok_or_else(|| limit(format!("{label} size overflow")))
}
fn work_product(values: &[usize], label: &str) -> Result<u64> {
    u64::try_from(checked_product(values, label)?).map_err(|_| limit("work conversion overflow"))
}
fn work_sum(values: &[usize], label: &str) -> Result<usize> {
    values
        .iter()
        .try_fold(0usize, |a, &b| a.checked_add(b))
        .ok_or_else(|| limit(format!("{label} size overflow")))
}
fn promoted(args: &[&ValueInfo]) -> FloatType {
    args.iter()
        .fold(FloatType::F32, |d, x| FloatType::promote(d, x.dtype))
}
fn axis_for(node: &Node, rank: usize) -> Result<usize> {
    let axis = node.attrs.axis.ok_or_else(|| bad("missing axis"))?;
    if axis >= rank {
        return Err(bad(format!("axis {axis} out of rank {rank}")));
    }
    Ok(axis)
}
fn check_indices(
    source: &[usize],
    axis: usize,
    indices: &[usize],
    index_shape: Option<&[usize]>,
    limits: &Limits,
) -> Result<()> {
    if indices.len() > limits.max_elements {
        return Err(limit("host index count exceeds limit"));
    }
    if let Some(shape) = index_shape {
        let count = shape_elements(shape, limits)?;
        if count != indices.len() {
            return Err(bad("index shape/count mismatch"));
        }
        if shape.len() != source.len()
            || shape
                .iter()
                .zip(source)
                .enumerate()
                .any(|(i, (&a, &b))| i != axis && a != b)
        {
            return Err(bad("index shape must match every non-indexed axis"));
        }
    }
    if indices.iter().any(|&i| i >= source[axis]) {
        return Err(bad("index out of range"));
    }
    Ok(())
}
fn spatial_extent(
    input: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    pad: [usize; 2],
    limits: &Limits,
) -> Result<usize> {
    if kernel == 0 || stride == 0 || dilation == 0 {
        return Err(bad("kernel, stride, dilation must be positive"));
    }
    if [kernel, stride, dilation, pad[0], pad[1]]
        .iter()
        .any(|&n| n > limits.max_dim)
    {
        return Err(limit("spatial attribute exceeds dimension limit"));
    }
    let effective = (kernel - 1)
        .checked_mul(dilation)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| limit("effective spatial kernel overflow"))?;
    let padded = input
        .checked_add(pad[0])
        .and_then(|n| n.checked_add(pad[1]))
        .ok_or_else(|| limit("padded spatial dimension overflow"))?;
    if padded < effective {
        Ok(0)
    } else {
        (1usize)
            .checked_add((padded - effective) / stride)
            .ok_or_else(|| limit("spatial output overflow"))
    }
}
fn validate_norm(
    node: &Node,
    args: &[&ValueInfo],
    limits: &Limits,
) -> Result<(Vec<usize>, FloatType, u64)> {
    field_rules(node, &["trailing_axes", "epsilon"], &[])?;
    let a = args[0];
    let axes = node
        .attrs
        .trailing_axes
        .ok_or_else(|| bad("missing trailing_axes"))?;
    let epsilon = node.attrs.epsilon.ok_or_else(|| bad("missing epsilon"))?;
    if axes == 0 || axes > a.shape.len() {
        return Err(bad("normalization requires nonempty trailing axes"));
    }
    if epsilon <= 0.0 || !epsilon.is_finite() {
        return Err(bad("normalization epsilon must be finite and positive"));
    }
    let cut = a.shape.len() - axes;
    let suffix = &a.shape[cut..];
    let width = checked_product(suffix, "normalization lane")?;
    let rows = checked_product(&a.shape[..cut], "normalization row")?;
    if width == 0 && rows != 0 {
        return Err(bad("cannot normalize an empty lane"));
    }
    for arg in args.iter().skip(1) {
        if arg.shape != suffix {
            return Err(bad("scale/bias must match normalized trailing shape"));
        }
    }
    let dtype = promoted(args);
    if dtype == FloatType::F32 && ((epsilon as f32) == 0.0 || !(epsilon as f32).is_finite()) {
        return Err(bad("epsilon outside native F32 range"));
    }
    shape_elements(&a.shape, limits)?;
    let work = work_product(&[a.elements, 12], "normalization work")?;
    Ok((a.shape.clone(), dtype, work))
}
fn conv(node: &Node, args: &[&ValueInfo], limits: &Limits) -> Result<(Vec<usize>, FloatType, u64)> {
    field_rules(node, &[], &["stride", "dilation", "padding", "groups"])?;
    let a = args[0];
    let w = args[1];
    let [batch, channels, h, width]: [usize; 4] = a
        .shape
        .as_slice()
        .try_into()
        .map_err(|_| bad("conv2d requires rank-4 NCHW input"))?;
    let [output_channels, group_inputs, kh, kw]: [usize; 4] = w
        .shape
        .as_slice()
        .try_into()
        .map_err(|_| bad("conv2d requires rank-4 OIHW weights"))?;
    let groups = node.attrs.groups.unwrap_or(1);
    if groups == 0
        || groups > limits.max_dim
        || channels == 0
        || output_channels == 0
        || channels % groups != 0
        || output_channels % groups != 0
        || group_inputs != channels / groups
    {
        return Err(bad("invalid convolution channel/group counts"));
    }
    if let Some(bias) = args.get(2) {
        if bias.shape != [output_channels] {
            return Err(bad("convolution bias must have shape [out_channels]"));
        }
    }
    let stride = node.attrs.stride.unwrap_or([1, 1]);
    let dilation = node.attrs.dilation.unwrap_or([1, 1]);
    let pad = node.attrs.padding.unwrap_or([[0, 0], [0, 0]]);
    let oh = spatial_extent(h, kh, stride[0], dilation[0], pad[0], limits)?;
    let ow = spatial_extent(width, kw, stride[1], dilation[1], pad[1], limits)?;
    let shape = vec![batch, output_channels, oh, ow];
    let elements = shape_elements(&shape, limits)?;
    let work = work_product(&[elements, group_inputs, kh, kw, 2], "conv2d work")?
        .checked_add(elements as u64)
        .ok_or_else(|| limit("conv2d work overflow"))?;
    Ok((shape, promoted(args), work))
}
fn pool(node: &Node, args: &[&ValueInfo], limits: &Limits) -> Result<(Vec<usize>, FloatType, u64)> {
    let optional = if node.op == Operation::AvgPool2d {
        &["stride", "dilation", "padding", "count_include_pad"][..]
    } else {
        &["stride", "dilation", "padding"][..]
    };
    field_rules(node, &["kernel"], optional)?;
    let a = args[0];
    let [batch, channels, h, w]: [usize; 4] = a
        .shape
        .as_slice()
        .try_into()
        .map_err(|_| bad("pool requires rank-4 NCHW input"))?;
    let kernel = node.attrs.kernel.ok_or_else(|| bad("missing kernel"))?;
    let stride = node.attrs.stride.unwrap_or([2, 2]);
    let dilation = node.attrs.dilation.unwrap_or([1, 1]);
    let pad = node.attrs.padding.unwrap_or([[0, 0], [0, 0]]);
    let oh = spatial_extent(h, kernel[0], stride[0], dilation[0], pad[0], limits)?;
    let ow = spatial_extent(w, kernel[1], stride[1], dilation[1], pad[1], limits)?;
    let shape = vec![batch, channels, oh, ow];
    let elements = shape_elements(&shape, limits)?;
    let work = work_product(&[elements, kernel[0], kernel[1], 2], "pool work")?;
    Ok((shape, a.dtype, work))
}
fn attention(
    node: &Node,
    args: &[&ValueInfo],
    limits: &Limits,
) -> Result<(Vec<usize>, FloatType, u64)> {
    field_rules(node, &[], &["causal", "scale", "mask"])?;
    let [q, k, v] = [&args[0].shape, &args[1].shape, &args[2].shape];
    if [q, k, v].iter().any(|s| s.len() < 2) {
        return Err(bad("attention requires rank >= 2"));
    }
    let qrows = q[q.len() - 2];
    let krows = k[k.len() - 2];
    let depth = q[q.len() - 1];
    let width = v[v.len() - 1];
    if depth == 0 || k[k.len() - 1] != depth || v[v.len() - 2] != krows {
        return Err(bad(
            "attention query/key depth or key/value sequence mismatch",
        ));
    }
    let dtype = promoted(args);
    let scale = node.attrs.scale.unwrap_or(1.0 / (depth as f64).sqrt());
    if !scale.is_finite() || scale < 0.0 {
        return Err(bad("attention scale must be finite and nonnegative"));
    }
    if dtype == FloatType::F32
        && (!(scale as f32).is_finite() || (scale > 0.0 && (scale as f32) == 0.0))
    {
        return Err(bad("attention scale outside native F32 range"));
    }
    let batch = broadcast_shape(
        &broadcast_shape(&q[..q.len() - 2], &k[..k.len() - 2])?,
        &v[..v.len() - 2],
    )?;
    if let Some(mask) = &node.attrs.mask {
        let count = shape_elements(&mask.shape, limits)?;
        if count != mask.values.len() {
            return Err(bad("attention mask size mismatch"));
        }
        let mut score_shape = batch.clone();
        score_shape.extend([qrows, krows]);
        if broadcast_shape(&mask.shape, &score_shape)? != score_shape {
            return Err(bad("attention mask not broadcastable to score shape"));
        }
    }
    let mut shape = batch.clone();
    shape.extend([qrows, width]);
    let elements = shape_elements(&shape, limits)?;
    let per_key = work_sum(
        &[depth, depth, width, width, width, 16],
        "attention per-key work",
    )?;
    let work = if elements == 0 {
        0
    } else {
        work_product(
            &[
                checked_product(&batch, "attention batch")?,
                qrows,
                krows,
                per_key,
            ],
            "attention work",
        )?
    };
    Ok((shape, dtype, work))
}

pub(super) fn infer(
    node: &Node,
    args: &[&ValueInfo],
    limits: &Limits,
) -> Result<(Vec<usize>, FloatType, u64)> {
    use Operation::*;
    let a = args[0];
    let attrs = &node.attrs;
    let (shape, dtype, work) = match node.op {
        Clamp => {
            field_rules(node, &["lo", "hi"], &[])?;
            let lo = attrs.lo.ok_or_else(|| bad("missing lo"))?.value();
            let hi = attrs.hi.ok_or_else(|| bad("missing hi"))?.value();
            if lo.is_nan() || hi.is_nan() || lo > hi {
                return Err(bad("invalid clamp bounds"));
            }
            (a.shape.clone(), a.dtype, a.elements as u64)
        }
        Concat => {
            field_rules(node, &["axis"], &[])?;
            let axis = axis_for(node, a.shape.len())?;
            let mut shape = a.shape.clone();
            shape[axis] = 0;
            for arg in args {
                if arg.shape.len() != shape.len()
                    || arg
                        .shape
                        .iter()
                        .zip(&shape)
                        .enumerate()
                        .any(|(i, (&x, &y))| i != axis && x != y)
                {
                    return Err(bad("concat dimensions mismatch outside concat axis"));
                }
                shape[axis] = shape[axis]
                    .checked_add(arg.shape[axis])
                    .ok_or_else(|| limit("concat dimension overflow"))?;
            }
            let count = shape_elements(&shape, limits)?;
            (shape, promoted(args), count as u64)
        }
        Stack => {
            field_rules(node, &["axis"], &[])?;
            let axis = attrs.axis.ok_or_else(|| bad("missing stack axis"))?;
            if axis > a.shape.len() {
                return Err(bad("stack axis exceeds output rank"));
            }
            if args.iter().any(|arg| arg.shape != a.shape) {
                return Err(bad("stack requires equal shapes"));
            }
            let mut shape = a.shape.clone();
            shape.insert(axis, args.len());
            let count = shape_elements(&shape, limits)?;
            (shape, promoted(args), count as u64)
        }
        IndexSelect => {
            field_rules(node, &["axis", "indices"], &[])?;
            let axis = axis_for(node, a.shape.len())?;
            let indices = attrs
                .indices
                .as_deref()
                .ok_or_else(|| bad("missing indices"))?;
            check_indices(&a.shape, axis, indices, None, limits)?;
            let mut shape = a.shape.clone();
            shape[axis] = indices.len();
            let count = shape_elements(&shape, limits)?;
            (shape, a.dtype, count.max(a.elements) as u64)
        }
        Gather => {
            field_rules(node, &["axis", "indices", "index_shape"], &[])?;
            let axis = axis_for(node, a.shape.len())?;
            let indices = attrs
                .indices
                .as_deref()
                .ok_or_else(|| bad("missing indices"))?;
            let shape = attrs
                .index_shape
                .clone()
                .ok_or_else(|| bad("missing index_shape"))?;
            check_indices(&a.shape, axis, indices, Some(&shape), limits)?;
            (shape, a.dtype, indices.len().max(a.elements) as u64)
        }
        ScatterAdd => {
            field_rules(node, &["axis", "indices"], &[])?;
            let axis = axis_for(node, a.shape.len())?;
            let indices = attrs
                .indices
                .as_deref()
                .ok_or_else(|| bad("missing indices"))?;
            check_indices(&a.shape, axis, indices, Some(&args[1].shape), limits)?;
            let count = work_sum(&[a.elements, indices.len()], "scatter work")?;
            (a.shape.clone(), promoted(args), count as u64)
        }
        LayerNorm | RmsNorm => return validate_norm(node, args, limits),
        Conv2d => return conv(node, args, limits),
        MaxPool2d | AvgPool2d => return pool(node, args, limits),
        Attention => return attention(node, args, limits),
        _ => {
            return Err(E::Unsupported(format!(
                "advanced inference for {}",
                node.op.name()
            )))
        }
    };
    Ok((shape, dtype, work))
}
