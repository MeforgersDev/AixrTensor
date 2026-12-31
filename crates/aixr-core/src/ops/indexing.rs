use super::*;

fn concat_typed<T: Float>(tensors: &[&Tensor], axis: usize, shape: &[usize]) -> Result<Tensor> {
    let n = checked_numel(shape)?;
    if n == 0 {
        return T::tensor(Vec::new(), shape);
    }
    let buffers: Vec<Vec<T>> = tensors.iter().map(|t| T::read(t)).collect::<Result<_>>()?;
    let inner = checked_numel(&shape[axis + 1..])?;
    let outer = checked_numel(&shape[..axis])?;
    let mut output = reserve(n)?;
    for i in 0..outer {
        for (t, values) in tensors.iter().zip(&buffers) {
            let count = checked_product(t.shape()[axis], inner)?;
            let start = checked_product(i, count)?;
            let end = checked_add(start, count)?;
            output.extend_from_slice(&values[start..end]);
        }
    }
    T::tensor(output, shape)
}

/// Concatenate equally ranked tensors along one existing axis. Mixed inputs
/// promote to F64. All non-concatenated dimensions must be exactly equal.
pub fn concat(tensors: &[&Tensor], axis: usize) -> Result<Tensor> {
    let first = tensors
        .first()
        .ok_or_else(|| Error::InvalidArgument("concat requires at least one tensor".into()))?;
    ensure_axis(first.shape(), axis)?;
    let mut shape = first.shape().to_vec();
    shape[axis] = 0;
    for t in tensors {
        if t.shape().len() != shape.len() {
            return Err(Error::Shape("concat ranks differ".into()));
        }
        for (i, &d) in t.shape().iter().enumerate() {
            if i != axis && d != shape[i] {
                return Err(Error::Shape(format!("concat dimension {i} differs")));
            }
        }
        shape[axis] = checked_add(shape[axis], t.shape()[axis])?;
    }
    if tensors.iter().any(|t| t.dtype() == DType::F64) {
        concat_typed::<f64>(tensors, axis, &shape)
    } else {
        concat_typed::<f32>(tensors, axis, &shape)
    }
}

/// Stack equal-shaped tensors by inserting a new axis.
pub fn stack(tensors: &[&Tensor], axis: usize) -> Result<Tensor> {
    let first = tensors
        .first()
        .ok_or_else(|| Error::InvalidArgument("stack requires at least one tensor".into()))?;
    if axis > first.shape().len() {
        return Err(Error::Bounds("stack axis exceeds output rank".into()));
    }
    let mut shape = first.shape().to_vec();
    shape.insert(axis, 1);
    let views = tensors
        .iter()
        .map(|t| {
            if t.shape() != first.shape() {
                return Err(Error::Shape("stack requires equal shapes".into()));
            }
            t.contiguous()?.reshape(&shape)
        })
        .collect::<Result<Vec<_>>>()?;
    let refs = views.iter().collect::<Vec<_>>();
    concat(&refs, axis)
}

fn index_select_typed<T: Float>(
    a: &Tensor,
    axis: usize,
    indices: &[usize],
    shape: &[usize],
) -> Result<Tensor> {
    let n = checked_numel(shape)?;
    let mut output = reserve(n)?;
    if n == 0 {
        return T::tensor(output, shape);
    }
    let input = T::read(a)?;
    let outer = checked_numel(&a.shape()[..axis])?;
    let inner = checked_numel(&a.shape()[axis + 1..])?;
    let width = a.shape()[axis];
    for o in 0..outer {
        for &index in indices {
            let start = (o * width + index) * inner;
            output.extend_from_slice(&input[start..start + inner]);
        }
    }
    T::tensor(output, shape)
}

/// Select slices along one axis by exact integer host indices. Duplicate
/// indices repeat values; out-of-range indices are rejected even if the
/// remaining axes make the output empty.
pub fn index_select(a: &Tensor, axis: usize, indices: &[usize]) -> Result<Tensor> {
    ensure_axis(a.shape(), axis)?;
    if let Some(&index) = indices.iter().find(|&&i| i >= a.shape()[axis]) {
        return Err(Error::Bounds(format!(
            "index {index} exceeds extent {}",
            a.shape()[axis]
        )));
    }
    let mut shape = a.shape().to_vec();
    shape[axis] = indices.len();
    match a.dtype() {
        DType::F32 => index_select_typed::<f32>(a, axis, indices, &shape),
        DType::F64 => index_select_typed::<f64>(a, axis, indices, &shape),
    }
}

/// Gather individual elements by a row-major index array. Its shape must
/// equal the source shape outside the gather axis; the indices are integers
/// supplied on the host, never rounded from floating-point tensor data.
pub fn gather(a: &Tensor, axis: usize, indices: &[usize], index_shape: &[usize]) -> Result<Tensor> {
    ensure_axis(a.shape(), axis)?;
    validate_index_shape(a.shape(), axis, indices, index_shape)?;
    match a.dtype() {
        DType::F32 => gather_typed::<f32>(a, axis, indices, index_shape),
        DType::F64 => gather_typed::<f64>(a, axis, indices, index_shape),
    }
}
fn validate_index_shape(
    destination: &[usize],
    axis: usize,
    indices: &[usize],
    index_shape: &[usize],
) -> Result<()> {
    if index_shape.len() != destination.len() {
        return Err(Error::Shape(
            "index rank must equal source/destination rank".into(),
        ));
    }
    for (i, (&d, &s)) in destination.iter().zip(index_shape).enumerate() {
        if i != axis && d != s {
            return Err(Error::Shape(format!("index dimension {i} differs")));
        }
    }
    if checked_numel(index_shape)? != indices.len() {
        return Err(Error::Shape(
            "index count does not match index shape".into(),
        ));
    }
    if indices.iter().any(|&i| i >= destination[axis]) {
        return Err(Error::Bounds(
            "gather/scatter index exceeds axis extent".into(),
        ));
    }
    Ok(())
}
fn gather_typed<T: Float>(
    a: &Tensor,
    axis: usize,
    indices: &[usize],
    shape: &[usize],
) -> Result<Tensor> {
    let n = indices.len();
    let mut data = reserve(n)?;
    if n == 0 {
        return T::tensor(data, shape);
    }
    let src = T::read(a)?;
    let inner = checked_numel(&shape[axis + 1..])?;
    let width = shape[axis];
    let source_width = a.shape()[axis];
    for (flat, &index) in indices.iter().enumerate() {
        let outer_idx = flat / (width * inner);
        let inner_idx = flat % inner;
        data.push(src[(outer_idx * source_width + index) * inner + inner_idx]);
    }
    T::tensor(data, shape)
}

/// Nonmutating scatter-add into a copy of base. Duplicate destination
/// indices are accumulated in stable input order. All orthogonal dimensions
/// must match; indices and updates share the same logical shape.
pub fn scatter_add(
    base: &Tensor,
    axis: usize,
    indices: &[usize],
    updates: &Tensor,
) -> Result<Tensor> {
    ensure_axis(base.shape(), axis)?;
    validate_index_shape(base.shape(), axis, indices, updates.shape())?;
    match promoted(base, updates) {
        DType::F32 => scatter_add_typed::<f32>(base, axis, indices, updates),
        DType::F64 => scatter_add_typed::<f64>(base, axis, indices, updates),
    }
}
fn scatter_add_typed<T: Float>(
    base: &Tensor,
    axis: usize,
    indices: &[usize],
    updates: &Tensor,
) -> Result<Tensor> {
    let mut output = T::read(base)?;
    if indices.is_empty() {
        return T::tensor(output, base.shape());
    }
    let values = T::read(updates)?;
    let inner = checked_numel(&updates.shape()[axis + 1..])?;
    let width = updates.shape()[axis];
    let dest_width = base.shape()[axis];
    for (flat, (&index, &value)) in indices.iter().zip(&values).enumerate() {
        let outer = flat / (width * inner);
        let inner_idx = flat % inner;
        let dest = (outer * dest_width + index) * inner + inner_idx;
        output[dest] = output[dest] + value;
    }
    T::tensor(output, base.shape())
}
