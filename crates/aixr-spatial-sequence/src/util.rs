use aixr_autograd::{Tape, Var};
use aixr_core::{DType, Error, Result, Tensor};

pub(crate) fn reserve<T>(n: usize, what: &str) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(n)
        .map_err(|_| Error::Allocation(what.into()))?;
    Ok(data)
}
pub(crate) fn finite(value: &Tensor, what: &str) -> Result<()> {
    let good = match value.dtype() {
        DType::F32 => value.to_vec_f32()?.iter().all(|x| x.is_finite()),
        DType::F64 => value.to_vec_f64()?.iter().all(|x| x.is_finite()),
    };
    if good {
        Ok(())
    } else {
        Err(Error::InvalidArgument(format!("non-finite {what}")))
    }
}
pub(crate) fn scalar(tape: &mut Tape, v: f64, dtype: DType) -> Result<Var> {
    tape.constant(Tensor::full(&[], dtype, v)?)
}
pub(crate) fn native_vec(data: Vec<f64>, shape: &[usize], dtype: DType) -> Result<Tensor> {
    Tensor::from_f64(data, shape)?.cast(dtype)
}
