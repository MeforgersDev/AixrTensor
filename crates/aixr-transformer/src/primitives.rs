use aixr_autograd::{Tape, Var};
use aixr_core::{DType, Error, Layout, Result, Tensor};

#[derive(Clone, Copy, Debug)]
pub struct LinearParams<'a> {
    pub weight: &'a Var,
    pub bias: Option<&'a Var>,
}

pub(crate) fn finite(value: &Tensor) -> Result<bool> {
    Ok(match value.dtype() {
        DType::F32 => value.to_vec_f32()?.iter().all(|x| x.is_finite()),
        DType::F64 => value.to_vec_f64()?.iter().all(|x| x.is_finite()),
    })
}

pub(crate) fn ensure_finite(value: &Tensor, what: &str) -> Result<()> {
    if finite(value)? {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!("non-finite {what}")))
    }
}

pub(crate) fn typed_values(values: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Tensor> {
    Tensor::from_f64(values, shape)?.cast(dtype)
}

pub(crate) fn constant(tape: &mut Tape, value: f64, dtype: DType) -> Result<Var> {
    tape.constant(Tensor::full(&[], dtype, value)?)
}

pub(crate) fn allocated<T>(n: usize, what: &str) -> Result<Vec<T>> {
    let mut x = Vec::new();
    x.try_reserve_exact(n)
        .map_err(|_| Error::Allocation(what.into()))?;
    Ok(x)
}

/// Learned embedding lookup with exact integer IDs and arbitrary nonempty
/// token-rank shape. Duplicate IDs accumulate in the native index-select VJP.
/// Weight must be a rank-two [vocabulary, width] tensor.
pub fn embedding(
    tape: &mut Tape,
    weight: &Var,
    ids: &[usize],
    token_shape: &[usize],
) -> Result<Var> {
    let w = tape.value(weight)?;
    if w.rank() != 2 || w.shape()[0] == 0 || w.shape()[1] == 0 {
        return Err(Error::Shape(
            "embedding weights require nonempty [vocabulary,width]".into(),
        ));
    }
    if token_shape.is_empty() || Layout::checked_numel(token_shape)? != ids.len() {
        return Err(Error::Shape(
            "embedding token shape/ID count mismatch".into(),
        ));
    }
    if ids.iter().any(|&i| i >= w.shape()[0]) {
        return Err(Error::Bounds(
            "embedding token ID outside vocabulary".into(),
        ));
    }
    let mut shape = token_shape.to_vec();
    shape.push(w.shape()[1]);
    Layout::checked_numel(&shape)?;
    let selected = tape.index_select(weight, 0, ids)?;
    tape.reshape(&selected, &shape)
}

/// Apply rank-two [input_width, output_width] weights independently to
/// every last-dimension input row. Any leading dimensions are preserved.
pub fn linear_last_dim(tape: &mut Tape, input: &Var, params: LinearParams<'_>) -> Result<Var> {
    let x = tape.value(input)?;
    let w = tape.value(params.weight)?;
    if x.rank() < 2
        || w.rank() != 2
        || x.shape()[x.rank() - 1] == 0
        || w.shape()[0] != x.shape()[x.rank() - 1]
        || w.shape()[1] == 0
    {
        return Err(Error::Shape("linear width or rank mismatch".into()));
    }
    if x.dtype() != w.dtype() {
        return Err(Error::DType("linear input/weight dtype mismatch".into()));
    }
    let in_width = w.shape()[0];
    let out_width = w.shape()[1];
    if let Some(bias) = params.bias {
        let b = tape.value(bias)?;
        if b.shape() != [out_width] || b.dtype() != x.dtype() {
            return Err(Error::Shape(
                "linear bias must match output width and dtype".into(),
            ));
        }
    }
    let rows = Layout::checked_numel(&x.shape()[..x.rank() - 1])?;
    let mut shape = x.shape().to_vec();
    *shape
        .last_mut()
        .ok_or_else(|| Error::Shape("missing linear feature axis".into()))? = out_width;
    Layout::checked_numel(&shape)?;
    let contiguous = tape.contiguous(input)?;
    let flat = tape.reshape(&contiguous, &[rows, in_width])?;
    let linear = tape.matmul(&flat, params.weight)?;
    let linear = if let Some(bias) = params.bias {
        tape.add(&linear, bias)?
    } else {
        linear
    };
    tape.reshape(&linear, &shape)
}
