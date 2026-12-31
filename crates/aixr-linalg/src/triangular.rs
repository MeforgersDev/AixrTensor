use crate::{finite, invalid, matrix, output, rhs, scale, Error, Result, Tensor, Tolerance};
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Triangle {
    Lower,
    Upper,
}
/// Solves triangular systems; ignored triangle must be exactly zero.
/// Unit diagonal mode ignores the stored diagonal after validating finiteness.
pub fn triangular_solve(
    a: &Tensor,
    b: &Tensor,
    triangle: Triangle,
    unit_diagonal: bool,
    tolerance: Tolerance,
) -> Result<Tensor> {
    let (m, n, a) = matrix(a)?;
    if m != n {
        return Err(Error::Shape(
            "triangular solve requires square matrix".into(),
        ));
    }
    for i in 0..n {
        for j in 0..n {
            if ((triangle == Triangle::Lower && j > i) || (triangle == Triangle::Upper && j < i))
                && a[i * n + j] != 0.
            {
                return Err(invalid("matrix is not triangular"));
            }
        }
    }
    let cutoff = tolerance.threshold(scale(&a))?;
    let (nrhs, vector, mut x) = rhs(b, n)?;
    solve_in_place(&a, n, &mut x, nrhs, triangle, unit_diagonal, cutoff, false)?;
    output(x, n, nrhs, vector)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_in_place(
    a: &[f64],
    n: usize,
    x: &mut [f64],
    nrhs: usize,
    triangle: Triangle,
    unit: bool,
    cutoff: f64,
    transpose: bool,
) -> Result<()> {
    let effective_lower = (triangle == Triangle::Lower) != transpose;
    for step in 0..n {
        let i = if effective_lower { step } else { n - 1 - step };
        let (start, end) = if effective_lower { (0, i) } else { (i + 1, n) };
        let diagonal = a[i * n + i];
        if !unit && diagonal.abs() <= cutoff {
            return Err(invalid("singular or below-tolerance triangular pivot"));
        }
        for j in start..end {
            let v = if transpose {
                a[j * n + i]
            } else {
                a[i * n + j]
            };
            for r in 0..nrhs {
                x[i * nrhs + r] = finite(x[i * nrhs + r] - finite(v * x[j * nrhs + r])?)?;
            }
        }
        if !unit {
            for r in 0..nrhs {
                x[i * nrhs + r] = finite(x[i * nrhs + r] / diagonal)?;
            }
        }
    }
    Ok(())
}
