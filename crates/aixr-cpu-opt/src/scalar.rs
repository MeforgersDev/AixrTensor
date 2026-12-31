use std::borrow::Cow;
use std::ops::{Add, Mul};

use crate::{GemmConfig, Result};
use aixr_core::{DType, Tensor};

pub(crate) trait Float:
    Copy + Send + Sync + PartialOrd + Add<Output = Self> + Mul<Output = Self>
{
    const ZERO: Self;
    fn read(t: &Tensor) -> Result<Cow<'_, [Self]>>;
    fn tensor(data: Vec<Self>, shape: &[usize]) -> Result<Tensor>;
    fn relu(self) -> Self;
}
macro_rules! ftype {
    ($t:ty,$dtype:ident,$as_slice:ident,$to_vec:ident,$new:ident) => {
        impl Float for $t {
            const ZERO: Self = 0.0;
            fn read(t: &Tensor) -> Result<Cow<'_, [Self]>> {
                if t.dtype() != DType::$dtype {
                    return Ok(Cow::Owned(t.$to_vec()?));
                }
                Ok(match t.$as_slice()? {
                    Some(values) => Cow::Borrowed(values),
                    None => Cow::Owned(t.$to_vec()?),
                })
            }
            fn tensor(data: Vec<Self>, shape: &[usize]) -> Result<Tensor> {
                Ok(Tensor::$new(data, shape)?)
            }
            fn relu(self) -> Self {
                if self.is_nan() || self > 0.0 {
                    self
                } else {
                    0.0
                }
            }
        }
    };
}
ftype!(f32, F32, as_f32_slice, to_vec_f32, from_f32);
ftype!(f64, F64, as_f64_slice, to_vec_f64, from_f64);

/// Reference portable cache-blocked row update. Every element is accumulated
/// in K order, and disjoint output rows can be executed independently.
pub(crate) fn matrix<T: Float>(
    a: &[T],
    b: &[T],
    c: &mut [T],
    m: usize,
    n: usize,
    k: usize,
    config: &GemmConfig,
) {
    for ii in (0..m).step_by(config.block_m) {
        let i_end = ii.saturating_add(config.block_m).min(m);
        for jj in (0..n).step_by(config.block_n) {
            let j_end = jj.saturating_add(config.block_n).min(n);
            for kk in (0..k).step_by(config.block_k) {
                let k_end = kk.saturating_add(config.block_k).min(k);
                for i in ii..i_end {
                    let a_row = &a[i * k + kk..i * k + k_end];
                    let c_row = &mut c[i * n + jj..i * n + j_end];
                    for (local_k, &x) in a_row.iter().enumerate() {
                        let p = kk + local_k;
                        let b_row = &b[p * n + jj..p * n + j_end];
                        for (acc, &v) in c_row.iter_mut().zip(b_row) {
                            *acc = *acc + x * v;
                        }
                    }
                }
            }
        }
    }
}
