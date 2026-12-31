use crate::{err, finite, norm, values, zeros, Error, Result, Tensor};
/// Convergence threshold is relative to the scaled matrix Frobenius norm.
/// Symmetry threshold is relative to max(abs(A)); accepted approximate
/// symmetry uses the average of the two triangles.
#[derive(Debug, Clone, Copy)]
pub struct EigenConfig {
    pub relative_tolerance: f64,
    pub symmetry_tolerance: f64,
    pub max_sweeps: usize,
}
impl Default for EigenConfig {
    fn default() -> Self {
        Self {
            relative_tolerance: 64. * f64::EPSILON,
            symmetry_tolerance: 64. * f64::EPSILON,
            max_sweeps: 80,
        }
    }
}
#[derive(Debug, Clone)]
pub struct EigenResult {
    pub eigenvalues: Tensor,
    pub eigenvectors: Tensor,
    pub sweeps: usize,
    pub rotations: usize,
    /// Off-diagonal Frobenius norm divided by original Frobenius norm.
    pub relative_off_diagonal: f64,
}
fn off_norm(a: &[f64], n: usize) -> f64 {
    let mut s = 0_f64;
    for i in 0..n {
        for j in i + 1..n {
            s = s.hypot(a[i * n + j]);
        }
    }
    s * 2_f64.sqrt()
}
/// Cyclic Jacobi rotations on a normalized symmetric matrix. Returns ascending
/// eigenvalues and orthonormal eigenvector columns. Nonconvergence is an error.
pub fn symmetric_eigen(a: &Tensor, config: EigenConfig) -> Result<EigenResult> {
    let &[m, n] = a.shape() else {
        return Err(Error::Shape("expected square matrix".into()));
    };
    if m != n {
        return Err(Error::Shape("expected square matrix".into()));
    }
    for t in [config.relative_tolerance, config.symmetry_tolerance] {
        if !t.is_finite() || !(0. ..1.).contains(&t) {
            return Err(err("tolerance must be finite in [0,1)"));
        }
    }
    let mut a = values(a)?;
    let scale = a.iter().map(|x| x.abs()).fold(0., f64::max);
    if scale != 0. {
        for x in &mut a {
            *x /= scale;
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            let (x, y) = (a[i * n + j], a[j * n + i]);
            if (x - y).abs() > config.symmetry_tolerance {
                return Err(err("input is not symmetric"));
            }
            let z = 0.5 * x + 0.5 * y;
            a[i * n + j] = z;
            a[j * n + i] = z;
        }
    }
    let initial = norm(&a)?;
    let mut v = zeros(n.checked_mul(n).ok_or(Error::Overflow)?)?;
    for i in 0..n {
        v[i * n + i] = 1.;
    }
    let mut sweeps = 0;
    let mut rotations = 0usize;
    let mut off = off_norm(&a, n);
    let target = initial * config.relative_tolerance;
    while off > target && sweeps < config.max_sweeps {
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0. {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                // tan(theta) from stable scaled difference, avoiding tau division
                // by a tiny off-diagonal entry. Sign depends on difference/apq.
                let delta = 0.5 * (aqq - app);
                let t = if delta == 0. {
                    1.
                } else {
                    let sign = if delta.is_sign_negative() == apq.is_sign_negative() {
                        1.
                    } else {
                        -1.
                    };
                    sign * apq.abs() / (delta.abs() + delta.hypot(apq))
                };
                let c = 1. / 1_f64.hypot(t);
                let s = t * c;
                a[p * n + p] = finite(app - t * apq)?;
                a[q * n + q] = finite(aqq + t * apq)?;
                a[p * n + q] = 0.;
                a[q * n + p] = 0.;
                for k in 0..n {
                    if k != p && k != q {
                        let (x, y) = (a[k * n + p], a[k * n + q]);
                        let xp = finite(c * x - s * y)?;
                        let yq = finite(s * x + c * y)?;
                        a[k * n + p] = xp;
                        a[p * n + k] = xp;
                        a[k * n + q] = yq;
                        a[q * n + k] = yq;
                    }
                    let (x, y) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = finite(c * x - s * y)?;
                    v[k * n + q] = finite(s * x + c * y)?;
                }
                rotations = rotations.checked_add(1).ok_or(Error::Overflow)?;
            }
        }
        sweeps += 1;
        off = off_norm(&a, n);
    }
    if off > target {
        return Err(err(
            "Jacobi eigensolver did not converge within sweep budget",
        ));
    }
    let mut order: Vec<_> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]).then(i.cmp(&j)));
    let mut ev = zeros(n)?;
    let mut vectors = zeros(n.checked_mul(n).ok_or(Error::Overflow)?)?;
    for (j, &old) in order.iter().enumerate() {
        ev[j] = finite(a[old * n + old] * scale)?;
        for i in 0..n {
            vectors[i * n + j] = v[i * n + old];
        }
    }
    Ok(EigenResult {
        eigenvalues: Tensor::from_f64(ev, &[n])?,
        eigenvectors: Tensor::from_f64(vectors, &[n, n])?,
        sweeps,
        rotations,
        relative_off_diagonal: if initial == 0. { 0. } else { off / initial },
    })
}
