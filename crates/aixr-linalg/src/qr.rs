use crate::{area, finite, invalid, matrix, output, rhs, scale, zeros, Result, Tensor, Tolerance};

/// Unpivoted Householder factorization A = Q R with thin Q [M,P],
/// R [P,N], P=min(M,N). Reflectors are stored below the diagonal.
#[derive(Debug, Clone)]
pub struct Qr {
    m: usize,
    n: usize,
    p: usize,
    packed: Vec<f64>,
    tau: Vec<f64>,
    cutoff: f64,
}
impl Qr {
    pub fn factor(a: &Tensor, tolerance: Tolerance) -> Result<Self> {
        let (m, n, mut packed) = matrix(a)?;
        let p = m.min(n);
        let cutoff = tolerance.threshold(scale(&packed))?;
        let mut tau = zeros(p)?;
        for k in 0..p {
            // Normalize by the largest component before accumulating squares.
            // This handles a mixture of subnormal and large finite values.
            let magnitude = (k..m).map(|i| packed[i * n + k].abs()).fold(0., f64::max);
            if magnitude == 0. {
                continue;
            }
            let norm_scaled = (k..m)
                .map(|i| {
                    let v = packed[i * n + k] / magnitude;
                    v * v
                })
                .sum::<f64>()
                .sqrt();
            let norm = finite(magnitude * norm_scaled)?;
            let x0 = packed[k * n + k] / magnitude / norm_scaled;
            let sign = if x0.is_sign_negative() { -1. } else { 1. };
            let beta = -sign * norm;
            // v[0]=1, tail=(x/norm)/(x0/norm+sign), avoiding x0-beta overflow.
            let divisor = x0 + sign;
            for i in k + 1..m {
                packed[i * n + k] =
                    finite((packed[i * n + k] / magnitude / norm_scaled) / divisor)?;
            }
            tau[k] = 1. + x0.abs();
            packed[k * n + k] = beta;
            for j in k + 1..n {
                let mut dot = packed[k * n + j];
                for i in k + 1..m {
                    dot = finite(dot + finite(packed[i * n + k] * packed[i * n + j])?)?;
                }
                let weight = finite(tau[k] * dot)?;
                packed[k * n + j] = finite(packed[k * n + j] - weight)?;
                for i in k + 1..m {
                    packed[i * n + j] =
                        finite(packed[i * n + j] - finite(packed[i * n + k] * weight)?)?;
                }
            }
        }
        Ok(Self {
            m,
            n,
            p,
            packed,
            tau,
            cutoff,
        })
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.m, self.n]
    }
    pub fn pivot_cutoff(&self) -> f64 {
        self.cutoff
    }
    /// Count of accepted diagonal pivots, not a rank-revealing decomposition.
    /// In rank-deficient unpivoted QR, this can underestimate matrix rank.
    pub fn accepted_diagonal_pivots(&self) -> usize {
        (0..self.p)
            .filter(|&i| self.packed[i * self.n + i].abs() > self.cutoff)
            .count()
    }
    pub fn has_full_column_rank_at_tolerance(&self) -> bool {
        self.m >= self.n && self.accepted_diagonal_pivots() == self.n
    }
    fn apply_reflector(&self, k: usize, x: &mut [f64], columns: usize) -> Result<()> {
        let tau = self.tau[k];
        if tau == 0. {
            return Ok(());
        }
        for j in 0..columns {
            let mut dot = x[k * columns + j];
            for i in k + 1..self.m {
                dot = finite(dot + finite(self.packed[i * self.n + k] * x[i * columns + j])?)?;
            }
            let weight = finite(tau * dot)?;
            x[k * columns + j] = finite(x[k * columns + j] - weight)?;
            for i in k + 1..self.m {
                x[i * columns + j] =
                    finite(x[i * columns + j] - finite(self.packed[i * self.n + k] * weight)?)?;
            }
        }
        Ok(())
    }
    pub fn thin_q(&self) -> Result<Tensor> {
        let mut q = zeros(area(self.m, self.p)?)?;
        for i in 0..self.p {
            q[i * self.p + i] = 1.;
        }
        // Q = H0 H1 ... H(p-1); apply rightmost reflector first.
        for k in (0..self.p).rev() {
            self.apply_reflector(k, &mut q, self.p)?;
        }
        Tensor::from_f64(q, &[self.m, self.p])
    }
    pub fn r(&self) -> Result<Tensor> {
        let mut r = zeros(area(self.p, self.n)?)?;
        for i in 0..self.p {
            for j in i..self.n {
                r[i * self.n + j] = self.packed[i * self.n + j];
            }
        }
        Tensor::from_f64(r, &[self.p, self.n])
    }
    /// Solves min ||Ax-b||₂ for M>=N and accepted nonzero diagonal pivots.
    /// Does not form normal equations and rejects rank-deficient inputs.
    pub fn least_squares(&self, b: &Tensor) -> Result<Tensor> {
        if !self.has_full_column_rank_at_tolerance() {
            return Err(invalid("least squares requires full column rank and M>=N"));
        }
        let (nrhs, vector, mut x) = rhs(b, self.m)?;
        for k in 0..self.p {
            self.apply_reflector(k, &mut x, nrhs)?;
        }
        x.truncate(area(self.n, nrhs)?);
        for i in (0..self.n).rev() {
            for j in i + 1..self.n {
                for r in 0..nrhs {
                    x[i * nrhs + r] = finite(
                        x[i * nrhs + r] - finite(self.packed[i * self.n + j] * x[j * nrhs + r])?,
                    )?;
                }
            }
            for r in 0..nrhs {
                x[i * nrhs + r] = finite(x[i * nrhs + r] / self.packed[i * self.n + i])?;
            }
        }
        output(x, self.n, nrhs, vector)
    }
}
