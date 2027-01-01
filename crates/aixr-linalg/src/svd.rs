//! One-sided Jacobi SVD: no normal equations and no external compute library.
//! Internal columns are scaled by the largest absolute input element. The
//! tall problem (or transpose for wide input) uses a deterministic cyclic
//! sweep; rotation angles are derived from normalized column correlations.
use crate::{area, finite, invalid, matrix, output, rhs, scale, zeros, Result, Tensor, Tolerance};

#[derive(Debug, Clone, Copy)]
pub struct SvdOptions {
    /// Hard bound on cyclic sweeps, including the final convergence scan.
    pub max_sweeps: usize,
    /// Numerical rank cutoff, evaluated against the largest singular value.
    pub rank_tolerance: Tolerance,
    /// Relative correlation tolerance for column orthogonality.
    pub correlation_tolerance: f64,
}
impl Default for SvdOptions {
    fn default() -> Self {
        Self {
            max_sweeps: 100,
            rank_tolerance: Tolerance::default(),
            correlation_tolerance: 8. * f64::EPSILON,
        }
    }
}
#[derive(Debug, Clone)]
pub struct Svd {
    m: usize,
    n: usize,
    p: usize,
    u: Vec<f64>,
    singular: Vec<f64>,
    vt: Vec<f64>,
    cutoff: f64,
    sweeps: usize,
}

fn column_norm(b: &[f64], rows: usize, cols: usize, j: usize) -> f64 {
    (0..rows).fold(0.0_f64, |norm, i| norm.hypot(b[i * cols + j]))
}
fn normalized_dot(
    b: &[f64],
    rows: usize,
    cols: usize,
    j: usize,
    k: usize,
    nj: f64,
    nk: f64,
) -> f64 {
    // Neumaier correction: opposite-sign products near orthogonality can
    // cancel; all summands and the resulting correlation are bounded.
    let (mut sum, mut correction) = (0.0_f64, 0.);
    for i in 0..rows {
        let term = (b[i * cols + j] / nj) * (b[i * cols + k] / nk);
        let next = sum + term;
        correction += if sum.abs() >= term.abs() {
            (sum - next) + term
        } else {
            (term - next) + sum
        };
        sum = next;
    }
    (sum + correction).clamp(-1., 1.)
}
fn rotation(nj: f64, nk: f64, corr: f64) -> (f64, f64) {
    // Solve tan(2 theta)=2*b/(d-a) in scaled coordinates. In
    // contrast to a^2+b^2 directly this does not overflow and avoids
    // dividing by a near-zero diagonal difference.
    let max = nj.max(nk);
    let a = nj / max;
    let b = nk / max;
    let delta = (b - a) * (b + a);
    let off = a * b * corr;
    let t = if delta == 0. {
        if off < 0. {
            -1.
        } else {
            1.
        }
    } else {
        (2. * off) / (delta + delta.signum() * delta.hypot(2. * off))
    };
    let c = 1. / 1.0_f64.hypot(t);
    (c, c * t)
}
fn rotate_columns(b: &mut [f64], rows: usize, cols: usize, j: usize, k: usize, c: f64, s: f64) {
    for i in 0..rows {
        let (x, y) = (b[i * cols + j], b[i * cols + k]);
        b[i * cols + j] = c * x - s * y;
        b[i * cols + k] = s * x + c * y;
    }
}
// Decompose a positive finite binary64 into a normalized significand and
// unbiased exponent, including subnormal input.
fn parts(x: f64) -> (f64, i32) {
    debug_assert!(x > 0. && x.is_finite());
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32;
    if e == 0 {
        let (m, e) = parts(x * 18014398509481984.);
        return (m, e - 54);
    }
    (
        f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52)),
        e - 1023,
    )
}
// Compute (a*b)/c without overflowing or underflowing an intermediate
// product/quotient when the final value is representable.
fn scaled_ratio(a: f64, b: f64, c: f64) -> Result<f64> {
    if a == 0. {
        return Ok(a);
    }
    let (am, ae) = parts(a.abs());
    let (bm, be) = parts(b);
    let (cm, ce) = parts(c);
    let mut m = am * bm / cm;
    let mut e = ae + be - ce;
    if m < 1. {
        m *= 2.;
        e -= 1;
    }
    if m >= 2. {
        m *= 0.5;
        e += 1;
    }
    if e > 1023 {
        return Err(invalid("minimum-norm projection overflow"));
    }
    let v = if e < -1075 {
        0.
    } else if e < -1022 {
        (m * f64::from_bits(((e + 1022 + 1023) as u64) << 52)) * f64::MIN_POSITIVE
    } else {
        m * f64::from_bits(((e + 1023) as u64) << 52)
    };
    finite(v.copysign(a))
}

fn transpose(a: &[f64], m: usize, n: usize) -> Result<Vec<f64>> {
    let mut t = zeros(area(m, n)?)?;
    for i in 0..m {
        for j in 0..n {
            t[j * m + i] = a[i * n + j];
        }
    }
    Ok(t)
}
/// Complete zero singular directions with deterministic, reorthogonalized
/// canonical vectors. Their corresponding singular values are exactly zero,
/// so completion does not change reconstruction.
fn complete_column(u: &mut [f64], m: usize, n: usize, j: usize) -> Result<()> {
    let mut candidate = zeros(m)?;
    for pivot in 0..m {
        candidate.fill(0.);
        candidate[pivot] = 1.;
        for _ in 0..2 {
            for prev in 0..j {
                let dot = (0..m).map(|i| candidate[i] * u[i * n + prev]).sum::<f64>();
                for i in 0..m {
                    candidate[i] -= dot * u[i * n + prev];
                }
            }
        }
        let norm = candidate.iter().fold(0.0_f64, |n, &x| n.hypot(x));
        if norm > 0.25 {
            for i in 0..m {
                u[i * n + j] = candidate[i] / norm;
            }
            return Ok(());
        }
    }
    Err(invalid("unable to complete orthogonal singular vectors"))
}
struct Tall {
    u: Vec<f64>,
    singular: Vec<f64>,
    v: Vec<f64>,
    sweeps: usize,
}
fn tall_svd(mut b: Vec<f64>, m: usize, n: usize, options: SvdOptions) -> Result<Tall> {
    let magnitude = scale(&b);
    // Reject a lost nonzero entry rather than silently dropping dynamic
    // range. The scaled Jacobi problem is bounded by sqrt(m) per column.
    if magnitude != 0. {
        for v in &mut b {
            let old = *v;
            *v /= magnitude;
            if old != 0. && *v == 0. {
                return Err(invalid("SVD input dynamic range underflows scaling"));
            }
        }
    }
    let mut v = zeros(area(n, n)?)?;
    for j in 0..n {
        v[j * n + j] = 1.;
    }
    let mut used = 0;
    let mut converged = n < 2;
    while !converged && used < options.max_sweeps {
        used += 1;
        converged = true;
        for j in 0..n {
            for k in j + 1..n {
                let nj = column_norm(&b, m, n, j);
                let nk = column_norm(&b, m, n, k);
                if nj == 0. || nk == 0. {
                    continue;
                }
                let corr = normalized_dot(&b, m, n, j, k, nj, nk);
                if corr.abs() <= options.correlation_tolerance {
                    continue;
                }
                let (c, s) = rotation(nj, nk, corr);
                if s == 0. {
                    return Err(invalid("SVD Jacobi angle underflow before convergence"));
                }
                rotate_columns(&mut b, m, n, j, k, c, s);
                rotate_columns(&mut v, n, n, j, k, c, s);
                converged = false;
            }
        }
    }
    if !converged {
        return Err(invalid("SVD Jacobi sweep limit reached"));
    }
    let norms: Vec<_> = (0..n).map(|j| column_norm(&b, m, n, j)).collect();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&j, &k| norms[k].total_cmp(&norms[j]).then(j.cmp(&k)));
    let mut singular = zeros(n)?;
    let mut u = zeros(area(m, n)?)?;
    let mut sorted_v = zeros(area(n, n)?)?;
    for (j, &old) in order.iter().enumerate() {
        let norm = norms[old];
        singular[j] = finite(magnitude * norm)?;
        for i in 0..n {
            sorted_v[i * n + j] = v[i * n + old];
        }
        if norm == 0. {
            complete_column(&mut u, m, n, j)?;
        } else {
            for i in 0..m {
                u[i * n + j] = finite(b[i * n + old] / norm)?;
            }
        }
        // Canonicalize sign: the largest-magnitude left direction entry
        // is positive, with first index on ties.
        let pivot = (0..m).max_by(|&i, &k| {
            u[i * n + j]
                .abs()
                .total_cmp(&u[k * n + j].abs())
                .then(k.cmp(&i))
        });
        if pivot.is_some_and(|i| u[i * n + j].is_sign_negative()) {
            for i in 0..m {
                u[i * n + j] = -u[i * n + j];
            }
            for i in 0..n {
                sorted_v[i * n + j] = -sorted_v[i * n + j];
            }
        }
    }
    Ok(Tall {
        u,
        singular,
        v: sorted_v,
        sweeps: used,
    })
}
impl Svd {
    /// Thin decomposition A = U diag(s) V^T. U [M,P], V^T [P,N],
    /// P=min(M,N); singular values are descending and nonnegative.
    /// Options do not truncate the returned singular spectrum.
    pub fn factor(a: &Tensor, options: SvdOptions) -> Result<Self> {
        let (m, n, a) = matrix(a)?;
        let p = m.min(n);
        if options.max_sweeps == 0
            || !options.correlation_tolerance.is_finite()
            || options.correlation_tolerance < f64::EPSILON
            || options.correlation_tolerance >= 1.
        {
            return Err(invalid("invalid SVD convergence options"));
        }
        options.rank_tolerance.threshold(0.)?;
        let (u, singular, vt, sweeps) = if m >= n {
            let t = tall_svd(a, m, n, options)?;
            (t.u, t.singular, transpose(&t.v, p, p)?, t.sweeps)
        } else {
            let t = tall_svd(transpose(&a, m, n)?, n, m, options)?;
            (t.v, t.singular, transpose(&t.u, n, p)?, t.sweeps)
        };
        let cutoff = options
            .rank_tolerance
            .threshold(singular.first().copied().unwrap_or(0.))?;
        Ok(Self {
            m,
            n,
            p,
            u,
            singular,
            vt,
            cutoff,
            sweeps,
        })
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.m, self.n]
    }
    pub fn left_vectors(&self) -> Result<Tensor> {
        Tensor::from_f64(self.u.clone(), &[self.m, self.p])
    }
    pub fn right_vectors_transposed(&self) -> Result<Tensor> {
        Tensor::from_f64(self.vt.clone(), &[self.p, self.n])
    }
    pub fn singular_values(&self) -> &[f64] {
        &self.singular
    }
    pub fn rank_threshold(&self) -> f64 {
        self.cutoff
    }
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }
    pub fn rank(&self) -> usize {
        self.singular.iter().filter(|&&s| s > self.cutoff).count()
    }

    /// Materialize the tolerance-truncated Moore-Penrose pseudoinverse
    /// V diag(1/sigma) U^T, shape [N,M]. No dense identity or normal
    /// equations are formed. The explicit budget bounds reconstruction work.
    pub fn pseudo_inverse(&self, max_work: usize) -> Result<Tensor> {
        let rank = self.rank();
        let cells = area(self.n, self.m)?;
        let terms = cells.checked_mul(rank).ok_or(aixr_core::Error::Overflow)?;
        let projections = area(self.m, rank)?;
        let work = cells
            .checked_add(terms)
            .and_then(|v| v.checked_add(projections))
            .ok_or(aixr_core::Error::Overflow)?;
        if work > max_work {
            return Err(invalid("pseudoinverse work budget exhausted"));
        }
        let mut result = zeros(cells)?;
        let mut projected = zeros(rank)?;
        for j in 0..self.m {
            for (k, coefficient) in projected.iter_mut().enumerate() {
                *coefficient = scaled_ratio(self.u[j * self.p + k], 1., self.singular[k])?;
            }
            let peak = scale(&projected);
            if peak == 0. {
                continue;
            }
            for i in 0..self.n {
                let sum = (0..rank)
                    .map(|k| self.vt[k * self.n + i] * (projected[k] / peak))
                    .sum::<f64>();
                result[i * self.m + j] = finite(sum * peak)?;
            }
        }
        Tensor::from_f64(result, &[self.n, self.m])
    }

    /// Minimum Euclidean norm member of the least-squares solution family
    /// under the explicit rank tolerance. Supports vector or matrix RHS
    /// for both underdetermined and rank-deficient systems.
    pub fn least_squares_min_norm(&self, b: &Tensor) -> Result<Tensor> {
        let (c, vector, b) = rhs(b, self.m)?;
        let mut x = zeros(area(self.n, c)?)?;
        let rank = self.rank();
        let mut projected = zeros(rank)?;
        for j in 0..c {
            let magnitude = (0..self.m).map(|i| b[i * c + j].abs()).fold(0., f64::max);
            if magnitude == 0. {
                continue;
            }
            for (k, coefficient) in projected.iter_mut().enumerate() {
                let dot = (0..self.m)
                    .map(|i| self.u[i * self.p + k] * (b[i * c + j] / magnitude))
                    .sum::<f64>();
                let sigma = self.singular[k];
                *coefficient = scaled_ratio(dot, magnitude, sigma)?;
            }
            let peak = scale(&projected);
            if peak == 0. {
                continue;
            }
            for i in 0..self.n {
                let sum = (0..rank)
                    .map(|k| self.vt[k * self.n + i] * (projected[k] / peak))
                    .sum::<f64>();
                x[i * c + j] = finite(sum * peak)?;
            }
        }
        output(x, self.n, c, vector)
    }
}
pub fn least_squares_min_norm(a: &Tensor, b: &Tensor, options: SvdOptions) -> Result<Tensor> {
    Svd::factor(a, options)?.least_squares_min_norm(b)
}

/// Materialize the tolerance-truncated Moore-Penrose pseudoinverse.
pub fn pseudo_inverse(a: &Tensor, options: SvdOptions, max_work: usize) -> Result<Tensor> {
    Svd::factor(a, options)?.pseudo_inverse(max_work)
}

#[cfg(test)]
mod tests {
    use super::scaled_ratio;
    #[test]
    fn scaled_projection_ratio_mixed_exponents() {
        let cases = [
            (1e200, 1e200, 1e300, 1e100),
            (1e-200, 1e-200, 1e-300, 1e-100),
            (-1e-200, 1e300, 1e300, -1e-200),
            (1e200, 1e-300, 1e-300, 1e200),
        ];
        for (a, b, c, reference) in cases {
            assert!((scaled_ratio(a, b, c).unwrap() / reference - 1.).abs() < 4e-15);
        }
        let sub = f64::from_bits(1);
        assert_eq!(scaled_ratio(1., sub, 1.).unwrap(), sub);
        assert_eq!(scaled_ratio(0.5, sub, 1.).unwrap(), 0.);
        assert_eq!(scaled_ratio(1.5, sub, 1.).unwrap(), f64::from_bits(2));
        assert!(scaled_ratio(f64::MAX, 2., 1.).is_err());
    }
}
