use crate::{dot, err, finite, norm, values, zeros, DType, Error, Result, Tensor};
use aixr_sparse::Csr;
/// Matrix-free F64 operator. Implementations must overwrite all output entries.
pub trait LinearOperator {
    fn dimension(&self) -> Result<usize>;
    fn apply(&self, x: &[f64], out: &mut [f64]) -> Result<()>;
    fn diagonal(&self) -> Result<Vec<f64>>;
}
impl LinearOperator for Tensor {
    fn dimension(&self) -> Result<usize> {
        if self.dtype() != DType::F64 {
            return Err(Error::DType("operator must be F64".into()));
        }
        match *self.shape() {
            [m, n] if m == n => Ok(n),
            _ => Err(Error::Shape("operator must be square".into())),
        }
    }
    fn apply(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.dimension()?;
        if x.len() != n || out.len() != n {
            return Err(Error::Shape("operator vector size".into()));
        }
        for (r, y) in out.iter_mut().enumerate() {
            let mut sum = 0.;
            for (c, &xc) in x.iter().enumerate() {
                sum = finite(sum + finite(self.get_f64(&[r, c])? * xc)?)?;
            }
            *y = sum;
        }
        Ok(())
    }
    fn diagonal(&self) -> Result<Vec<f64>> {
        (0..self.dimension()?)
            .map(|i| finite(self.get_f64(&[i, i])?))
            .collect()
    }
}
impl LinearOperator for Csr {
    fn dimension(&self) -> Result<usize> {
        if self.dtype() != DType::F64 {
            return Err(Error::DType("operator must be F64".into()));
        }
        let [m, n] = self.shape();
        if m != n {
            return Err(Error::Shape("operator must be square".into()));
        }
        Ok(n)
    }
    fn apply(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.dimension()?;
        if x.len() != n || out.len() != n {
            return Err(Error::Shape("operator vector size".into()));
        }
        let v = self
            .values_f64()
            .ok_or_else(|| Error::DType("operator must be F64".into()))?;
        for (r, y) in out.iter_mut().enumerate() {
            let mut sum = 0.;
            for i in self.row_ptr()[r]..self.row_ptr()[r + 1] {
                sum = finite(sum + finite(v[i] * x[self.col_indices()[i]])?)?;
            }
            *y = sum;
        }
        Ok(())
    }
    fn diagonal(&self) -> Result<Vec<f64>> {
        (0..self.dimension()?).map(|i| self.get_f64(i, i)).collect()
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preconditioner {
    None,
    Jacobi,
}
#[derive(Debug, Clone, Copy)]
pub struct CgConfig {
    pub relative_tolerance: f64,
    pub absolute_tolerance: f64,
    pub max_iterations: usize,
    pub preconditioner: Preconditioner,
}
impl Default for CgConfig {
    fn default() -> Self {
        Self {
            relative_tolerance: 1e-10,
            absolute_tolerance: 0.,
            max_iterations: 1000,
            preconditioner: Preconditioner::None,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CgStatus {
    Converged,
    IterationLimit,
    NonPositiveCurvature,
}
#[derive(Debug, Clone)]
pub struct CgResult {
    pub solution: Tensor,
    pub iterations: usize,
    pub residual_norm: f64,
    pub status: CgStatus,
}
fn apply(a: &dyn LinearOperator, x: &[f64], out: &mut [f64]) -> Result<()> {
    // Poison output so a malformed custom operator cannot silently leave entries.
    out.fill(f64::NAN);
    a.apply(x, out)?;
    if out.iter().any(|x| !x.is_finite()) {
        return Err(err("operator produced nonfinite or unwritten output"));
    }
    Ok(())
}
fn precondition(r: &[f64], z: &mut [f64], diag: Option<&[f64]>) -> Result<()> {
    for (i, (&r, z)) in r.iter().zip(z.iter_mut()).enumerate() {
        *z = finite(if let Some(d) = diag { r / d[i] } else { r })?;
    }
    Ok(())
}
/// Preconditioned CG. Caller must supply an SPD operator; nonpositive curvature
/// is detected along searched directions, but this is NOT a global SPD test.
/// Recomputes the true residual before reporting convergence or termination.
pub fn conjugate_gradient(
    a: &dyn LinearOperator,
    b: &Tensor,
    initial: Option<&Tensor>,
    cfg: CgConfig,
) -> Result<CgResult> {
    if !cfg.relative_tolerance.is_finite()
        || cfg.relative_tolerance < 0.
        || !cfg.absolute_tolerance.is_finite()
        || cfg.absolute_tolerance < 0.
    {
        return Err(err("invalid CG tolerance"));
    }
    let n = a.dimension()?;
    if b.shape() != [n] {
        return Err(Error::Shape(
            "CG RHS must be vector of operator dimension".into(),
        ));
    }
    let b = values(b)?;
    let mut x = if let Some(t) = initial {
        if t.shape() != [n] {
            return Err(Error::Shape("CG initial shape differs".into()));
        }
        values(t)?
    } else {
        zeros(n)?
    };
    let diag = if cfg.preconditioner == Preconditioner::Jacobi {
        let d = a.diagonal()?;
        if d.len() != n || d.iter().any(|&d| !d.is_finite() || d <= 0.) {
            return Err(err("Jacobi diagonal must be finite and positive"));
        }
        Some(d)
    } else {
        None
    };
    let target = finite(cfg.absolute_tolerance + cfg.relative_tolerance * norm(&b)?)?;
    let mut work = zeros(n)?;
    let mut r = zeros(n)?;
    apply(a, &x, &mut work)?;
    for i in 0..n {
        r[i] = finite(b[i] - work[i])?;
    }
    let mut residual = norm(&r)?;
    let mut z = zeros(n)?;
    precondition(&r, &mut z, diag.as_deref())?;
    let mut p = z.clone();
    let mut rho = dot(&r, &z)?;
    let mut iterations = 0;
    let mut status = CgStatus::IterationLimit;
    while residual > target && iterations < cfg.max_iterations {
        apply(a, &p, &mut work)?;
        let curvature = dot(&p, &work)?;
        if curvature <= 0. || rho <= 0. {
            status = CgStatus::NonPositiveCurvature;
            break;
        }
        let alpha = finite(rho / curvature)?;
        for i in 0..n {
            x[i] = finite(x[i] + finite(alpha * p[i])?)?;
            r[i] = finite(r[i] - finite(alpha * work[i])?)?;
        }
        iterations += 1;
        residual = norm(&r)?;
        let restart = if residual <= target {
            // Recursive residual can drift. Verify and restart if necessary.
            apply(a, &x, &mut work)?;
            for i in 0..n {
                r[i] = finite(b[i] - work[i])?;
            }
            residual = norm(&r)?;
            if residual <= target {
                break;
            }
            true
        } else {
            false
        };
        precondition(&r, &mut z, diag.as_deref())?;
        let new_rho = dot(&r, &z)?;
        if restart {
            p.copy_from_slice(&z);
        } else {
            let beta = finite(new_rho / rho)?;
            for i in 0..n {
                p[i] = finite(z[i] + finite(beta * p[i])?)?;
            }
        }
        rho = new_rho;
    }
    apply(a, &x, &mut work)?;
    for i in 0..n {
        r[i] = finite(b[i] - work[i])?;
    }
    residual = norm(&r)?;
    if residual <= target {
        status = CgStatus::Converged;
    }
    Ok(CgResult {
        solution: Tensor::from_f64(x, &[n])?,
        iterations,
        residual_norm: residual,
        status,
    })
}
