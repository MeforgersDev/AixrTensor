use crate::triangular::{solve_in_place, Triangle};
use crate::{
    area, finite, invalid, matrix, output, rhs, scale, zeros, Error, Result, Tensor, Tolerance,
};

/// Lower triangular Cholesky factor A = L L^T.
#[derive(Debug, Clone)]
pub struct Cholesky {
    n: usize,
    l: Vec<f64>,
    cutoff: f64,
}
impl Cholesky {
    /// Requires symmetry within an explicit absolute+relative tolerance.
    /// The lower triangle is authoritative if input differs within tolerance.
    /// The pivot tolerance applies to the unsquared Schur-complement diagonal.
    pub fn factor(
        a: &Tensor,
        pivot_tolerance: Tolerance,
        symmetry_tolerance: Tolerance,
    ) -> Result<Self> {
        let (m, n, a) = matrix(a)?;
        if m != n {
            return Err(Error::Shape("Cholesky requires square matrix".into()));
        }
        let magnitude = scale(&a);
        let cutoff = pivot_tolerance.threshold(magnitude)?;
        let symmetry = symmetry_tolerance.threshold(magnitude)?;
        for i in 0..n {
            for j in 0..i {
                if (a[i * n + j] - a[j * n + i]).abs() > symmetry {
                    return Err(invalid("Cholesky input is not symmetric"));
                }
            }
        }
        let mut l = zeros(area(n, n)?)?;
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for k in 0..j {
                    sum = finite(sum - finite(l[i * n + k] * l[j * n + k])?)?;
                }
                l[i * n + j] = if i == j {
                    if sum <= cutoff {
                        return Err(invalid(
                            "Cholesky input is not positive definite at tolerance",
                        ));
                    }
                    finite(sum.sqrt())?
                } else {
                    finite(sum / l[j * n + j])?
                };
            }
        }
        Ok(Self { n, l, cutoff })
    }
    pub fn order(&self) -> usize {
        self.n
    }
    pub fn pivot_cutoff(&self) -> f64 {
        self.cutoff
    }
    pub fn lower(&self) -> Result<Tensor> {
        Tensor::from_f64(self.l.clone(), &[self.n, self.n])
    }
    pub fn log_determinant(&self) -> f64 {
        2. * (0..self.n)
            .map(|i| self.l[i * self.n + i].ln())
            .sum::<f64>()
    }
    pub fn solve(&self, b: &Tensor) -> Result<Tensor> {
        let (nrhs, vector, mut x) = rhs(b, self.n)?;
        // The factor has already passed the Schur-complement tolerance.
        solve_in_place(
            &self.l,
            self.n,
            &mut x,
            nrhs,
            Triangle::Lower,
            false,
            0.,
            false,
        )?;
        solve_in_place(
            &self.l,
            self.n,
            &mut x,
            nrhs,
            Triangle::Lower,
            false,
            0.,
            true,
        )?;
        output(x, self.n, nrhs, vector)
    }
}
