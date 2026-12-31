use crate::{
    area, finite, invalid, matrix, output, rhs, scale, zeros, Error, Result, Tensor, Tolerance,
};

/// Packed Doolittle factors of P A = L U; P maps factor rows to original rows.
#[derive(Debug, Clone)]
pub struct Lu {
    n: usize,
    packed: Vec<f64>,
    permutation: Vec<usize>,
    parity: i8,
    cutoff: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogDet {
    pub sign: i8,
    pub ln_abs: f64,
}
impl LogDet {
    /// Returns error for an overflowing magnitude, signed zero on underflow.
    pub fn value(self) -> Result<f64> {
        finite(self.sign as f64 * self.ln_abs.exp())
    }
}
impl Lu {
    /// Factorization rejects singular or below-tolerance pivots; no partial
    /// factor is returned. Tolerance::EXACT rejects computed zero pivots only.
    pub fn factor(a: &Tensor, tolerance: Tolerance) -> Result<Self> {
        let (m, n, mut packed) = matrix(a)?;
        if m != n {
            return Err(Error::Shape("LU requires square matrix".into()));
        }
        let cutoff = tolerance.threshold(scale(&packed))?;
        let mut permutation: Vec<_> = (0..n).collect();
        let mut parity = 1;
        for k in 0..n {
            let mut pivot = k;
            for i in k + 1..n {
                if packed[i * n + k].abs() > packed[pivot * n + k].abs() {
                    pivot = i;
                }
            }
            if packed[pivot * n + k].abs() <= cutoff {
                return Err(invalid("singular or below-tolerance LU pivot"));
            }
            if pivot != k {
                for j in 0..n {
                    packed.swap(k * n + j, pivot * n + j);
                }
                permutation.swap(k, pivot);
                parity = -parity;
            }
            let diagonal = packed[k * n + k];
            for i in k + 1..n {
                let multiplier = finite(packed[i * n + k] / diagonal)?;
                packed[i * n + k] = multiplier;
                for j in k + 1..n {
                    packed[i * n + j] =
                        finite(packed[i * n + j] - finite(multiplier * packed[k * n + j])?)?;
                }
            }
        }
        Ok(Self {
            n,
            packed,
            permutation,
            parity,
            cutoff,
        })
    }
    pub fn order(&self) -> usize {
        self.n
    }
    pub fn permutation(&self) -> &[usize] {
        &self.permutation
    }
    pub fn pivot_cutoff(&self) -> f64 {
        self.cutoff
    }
    pub fn lower(&self) -> Result<Tensor> {
        let n = self.n;
        let mut v = zeros(area(n, n)?)?;
        for i in 0..n {
            v[i * n + i] = 1.;
            for j in 0..i {
                v[i * n + j] = self.packed[i * n + j];
            }
        }
        Tensor::from_f64(v, &[n, n])
    }
    pub fn upper(&self) -> Result<Tensor> {
        let n = self.n;
        let mut v = zeros(area(n, n)?)?;
        for i in 0..n {
            for j in i..n {
                v[i * n + j] = self.packed[i * n + j];
            }
        }
        Tensor::from_f64(v, &[n, n])
    }
    pub fn log_determinant(&self) -> LogDet {
        let mut sign = self.parity;
        let mut ln_abs = 0.;
        for i in 0..self.n {
            let d = self.packed[i * self.n + i];
            if d < 0. {
                sign = -sign;
            }
            ln_abs += d.abs().ln();
        }
        LogDet { sign, ln_abs }
    }
    pub fn solve(&self, b: &Tensor) -> Result<Tensor> {
        let n = self.n;
        let (nrhs, vector, b) = rhs(b, n)?;
        let mut x = zeros(area(n, nrhs)?)?;
        for i in 0..n {
            let pi = self.permutation[i];
            x[i * nrhs..(i + 1) * nrhs].copy_from_slice(&b[pi * nrhs..(pi + 1) * nrhs]);
            for j in 0..i {
                let l = self.packed[i * n + j];
                for r in 0..nrhs {
                    x[i * nrhs + r] = finite(x[i * nrhs + r] - finite(l * x[j * nrhs + r])?)?;
                }
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                let u = self.packed[i * n + j];
                for r in 0..nrhs {
                    x[i * nrhs + r] = finite(x[i * nrhs + r] - finite(u * x[j * nrhs + r])?)?;
                }
            }
            for r in 0..nrhs {
                x[i * nrhs + r] = finite(x[i * nrhs + r] / self.packed[i * n + i])?;
            }
        }
        output(x, n, nrhs, vector)
    }
}
