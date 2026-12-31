use crate::{
    checked_area, filled, finite, reserved, Csr, DType, Error, Float, Result, Tensor, Values,
};
use std::collections::BTreeMap;

fn dense_product<T: Float>(a: &Csr, av: &[T], b: &[T], n: usize, vector: bool) -> Result<Tensor> {
    // Validate even unused dense entries: 0 * infinity cannot be elided.
    for &x in b {
        finite(x)?;
    }
    let mut out = filled(checked_area(a.rows, n)?, T::ZERO)?;
    for r in 0..a.rows {
        let target = &mut out[r * n..(r + 1) * n];
        for i in a.row_ptr[r]..a.row_ptr[r + 1] {
            let k = a.col_indices[i];
            let source = &b[k * n..(k + 1) * n];
            for (dst, &rhs) in target.iter_mut().zip(source) {
                *dst = finite(*dst + finite(av[i] * rhs)?)?;
            }
        }
    }
    if vector {
        T::tensor(out, &[a.rows])
    } else {
        T::tensor(out, &[a.rows, n])
    }
}

fn sparse_product<T: Float>(
    a: &Csr,
    av: &[T],
    b: &Csr,
    bv: &[T],
) -> Result<(Vec<usize>, Vec<usize>, Vec<T>)> {
    checked_area(a.rows, b.cols)?;
    let mut ptr = reserved(a.rows.checked_add(1).ok_or(Error::Overflow)?)?;
    let (mut ci, mut v) = (Vec::new(), Vec::new());
    ptr.push(0);
    for r in 0..a.rows {
        // Sparse accumulator keyed by touched output columns only. Iterate
        // input columns in canonical order, preserving deterministic K order.
        let mut acc: BTreeMap<usize, T> = BTreeMap::new();
        for i in a.row_ptr[r]..a.row_ptr[r + 1] {
            let k = a.col_indices[i];
            for j in b.row_ptr[k]..b.row_ptr[k + 1] {
                let c = b.col_indices[j];
                let entry = acc.entry(c).or_insert(T::ZERO);
                *entry = finite(*entry + finite(av[i] * bv[j])?)?;
            }
        }
        for (c, x) in acc {
            if x != T::ZERO {
                ci.try_reserve(1)
                    .map_err(|e| Error::Allocation(e.to_string()))?;
                v.try_reserve(1)
                    .map_err(|e| Error::Allocation(e.to_string()))?;
                ci.push(c);
                v.push(x);
            }
        }
        ptr.push(ci.len());
    }
    Ok((ptr, ci, v))
}
impl Csr {
    /// [M,K] × [K,N] or [K]. Missing entries need no multiplication.
    /// Mixed dtype promotes to F64. Products and running sums must stay finite.
    pub fn matmul(&self, b: &Tensor) -> Result<Tensor> {
        let (k, n, vector) = match *b.shape() {
            [k] => (k, 1, true),
            [k, n] => (k, n, false),
            _ => return Err(Error::Shape("CSR RHS must be vector or matrix".into())),
        };
        if k != self.cols {
            return Err(Error::Shape("CSR contraction dimensions differ".into()));
        }
        checked_area(self.rows, n)?;
        match (&self.values, b.dtype()) {
            (Values::F32(v), DType::F32) => dense_product(self, v, &b.to_vec_f32()?, n, vector),
            (Values::F64(v), _) => dense_product(self, v, &b.to_vec_f64()?, n, vector),
            (Values::F32(_), DType::F64) => {
                dense_product(self, &self.values.to_f64()?, &b.to_vec_f64()?, n, vector)
            }
        }
    }
    /// Sparse × sparse, returning canonical CSR. Workspace scales with touched
    /// output coordinates per row, not the full output matrix.
    pub fn matmul_sparse(&self, b: &Self) -> Result<Self> {
        if self.cols != b.rows {
            return Err(Error::Shape("CSR contraction dimensions differ".into()));
        }
        match (&self.values, &b.values) {
            (Values::F32(a), Values::F32(bv)) => {
                let (p, c, v) = sparse_product(self, a, b, bv)?;
                Self::from_f32(self.rows, b.cols, p, c, v)
            }
            _ => {
                let (p, c, v) =
                    sparse_product(self, &self.values.to_f64()?, b, &b.values.to_f64()?)?;
                Self::from_f64(self.rows, b.cols, p, c, v)
            }
        }
    }
}
