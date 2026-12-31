//! Deterministic column-pivoted Householder QR with exact tail norm
//! recomputation instead of unstable norm downdates.
use crate::{area, finite, invalid, matrix, scale, zeros, Result, Tensor, Tolerance};

#[derive(Debug, Clone)]
pub struct PivotedQr {
    m: usize,
    n: usize,
    p: usize,
    packed: Vec<f64>,
    tau: Vec<f64>,
    permutation: Vec<usize>,
    magnitude: f64,
    cutoff: f64,
}
fn tail_norm(a: &[f64], m: usize, n: usize, k: usize, j: usize) -> f64 {
    (k..m).fold(0.0_f64, |norm, i| norm.hypot(a[i * n + j]))
}
impl PivotedQr {
    /// A[:, permutation] = Q R. Pivoting chooses the largest remaining
    /// residual column norm; ties choose the earliest original column.
    /// The rank estimate counts the leading diagonal above the threshold,
    /// not an exact SVD rank certificate for adversarial matrices.
    pub fn factor(a: &Tensor, tolerance: Tolerance) -> Result<Self> {
        let (m, n, mut packed) = matrix(a)?;
        let p = m.min(n);
        let magnitude = scale(&packed);
        let cutoff = tolerance.threshold(magnitude)?;
        let mut tau = zeros(p)?;
        let mut permutation: Vec<_> = (0..n).collect();
        if magnitude != 0. {
            for x in &mut packed {
                let original = *x;
                *x /= magnitude;
                if *x == 0. && original != 0. {
                    return Err(invalid("QR input dynamic range underflows scaling"));
                }
            }
        }
        for k in 0..p {
            let mut pivot = k;
            let mut norm = tail_norm(&packed, m, n, k, k);
            for j in k + 1..n {
                let candidate = tail_norm(&packed, m, n, k, j);
                if candidate > norm || (candidate == norm && permutation[j] < permutation[pivot]) {
                    pivot = j;
                    norm = candidate;
                }
            }
            if pivot != k {
                for i in 0..m {
                    packed.swap(i * n + pivot, i * n + k);
                }
                permutation.swap(pivot, k);
            }
            if norm == 0. {
                continue;
            }
            let x0 = packed[k * n + k] / norm;
            let sign = if x0.is_sign_negative() { -1. } else { 1. };
            let divisor = x0 + sign;
            for i in k + 1..m {
                packed[i * n + k] = finite((packed[i * n + k] / norm) / divisor)?;
            }
            tau[k] = 1. + x0.abs();
            packed[k * n + k] = -sign * norm;
            for j in k + 1..n {
                let mut dot = packed[k * n + j];
                for i in k + 1..m {
                    dot += packed[i * n + k] * packed[i * n + j];
                }
                let weight = tau[k] * dot;
                packed[k * n + j] = finite(packed[k * n + j] - weight)?;
                for i in k + 1..m {
                    packed[i * n + j] = finite(packed[i * n + j] - packed[i * n + k] * weight)?;
                }
            }
        }
        // Verify representability of every R entry before returning factor.
        for i in 0..p {
            for j in i..n {
                finite(packed[i * n + j] * magnitude)?;
            }
        }
        Ok(Self {
            m,
            n,
            p,
            packed,
            tau,
            permutation,
            magnitude,
            cutoff,
        })
    }
    pub fn shape(&self) -> [usize; 2] {
        [self.m, self.n]
    }
    pub fn permutation(&self) -> &[usize] {
        &self.permutation
    }
    pub fn rank_threshold(&self) -> f64 {
        self.cutoff
    }
    pub fn rank(&self) -> usize {
        (0..self.p)
            .take_while(|&i| self.packed[i * self.n + i].abs() * self.magnitude > self.cutoff)
            .count()
    }
    pub fn r(&self) -> Result<Tensor> {
        let mut r = zeros(area(self.p, self.n)?)?;
        for i in 0..self.p {
            for j in i..self.n {
                r[i * self.n + j] = finite(self.packed[i * self.n + j] * self.magnitude)?;
            }
        }
        Tensor::from_f64(r, &[self.p, self.n])
    }
    pub fn thin_q(&self) -> Result<Tensor> {
        let mut q = zeros(area(self.m, self.p)?)?;
        for i in 0..self.p {
            q[i * self.p + i] = 1.;
        }
        for k in (0..self.p).rev() {
            for j in 0..self.p {
                let mut dot = q[k * self.p + j];
                for i in k + 1..self.m {
                    dot += self.packed[i * self.n + k] * q[i * self.p + j];
                }
                let w = self.tau[k] * dot;
                q[k * self.p + j] -= w;
                for i in k + 1..self.m {
                    q[i * self.p + j] -= self.packed[i * self.n + k] * w;
                }
            }
        }
        Tensor::from_f64(q, &[self.m, self.p])
    }
}
