//! Bounded cyclic Jacobi eigensolver for real symmetric F64 matrices.
//! Similarity rotations preserve symmetry explicitly and accumulate Q.
use crate::{area, finite, invalid, matrix, scale, zeros, Error, Result, Tensor, Tolerance};

#[derive(Debug, Clone, Copy)]
pub struct SymmetricEigenOptions {
    /// Lower triangle is authoritative when asymmetry is within tolerance.
    pub symmetry_tolerance: Tolerance,
    /// Stop when every scaled off-diagonal entry is at most this value.
    pub relative_tolerance: f64,
    /// Maximum number of full cyclic sweeps.
    pub max_sweeps: usize,
    /// Maximum admitted matrix order.
    pub max_order: usize,
    /// Maximum scalar-work estimate for scans and rotations.
    pub max_work: usize,
}

impl Default for SymmetricEigenOptions {
    fn default() -> Self {
        Self {
            symmetry_tolerance: Tolerance::default(),
            relative_tolerance: 8. * f64::EPSILON,
            max_sweeps: 100,
            max_order: 1024,
            max_work: 250_000_000,
        }
    }
}

/// A = Q diag(lambda) Q^T for real symmetric A.
/// Eigenvalues are ascending; matching eigenvectors are columns of Q.
/// Repeated eigenvalues identify a subspace, not unique basis vectors.
#[derive(Debug, Clone)]
pub struct SymmetricEigen {
    n: usize,
    values: Vec<f64>,
    vectors: Vec<f64>,
    sweeps: usize,
    rotations: usize,
    work: usize,
}

fn peak_off_diagonal(a: &[f64], n: usize) -> f64 {
    let mut peak = 0.0_f64;
    for i in 0..n {
        for j in 0..i {
            peak = peak.max(a[i * n + j].abs());
        }
    }
    peak
}

fn charge(work: &mut usize, amount: usize, limit: usize) -> Result<()> {
    *work = work.checked_add(amount).ok_or(Error::Overflow)?;
    if *work > limit {
        return Err(invalid("symmetric eigen work budget exhausted"));
    }
    Ok(())
}

fn rotate(a: &mut [f64], q: &mut [f64], n: usize, p: usize, r: usize) -> Result<()> {
    let app = a[p * n + p];
    let arr = a[r * n + r];
    let apr = a[p * n + r];
    // Compute the smaller-magnitude root of the Jacobi rotation without
    // dividing by the off-diagonal entry or squaring large quotients.
    let delta = finite(arr - app)?;
    let twice_off = finite(2. * apr)?;
    let t = if delta == 0. {
        1.
    } else {
        twice_off / (delta + delta.signum() * delta.hypot(twice_off))
    };
    let c = 1. / 1.0_f64.hypot(t);
    let s = c * t;
    a[p * n + p] = finite(app - t * apr)?;
    a[r * n + r] = finite(arr + t * apr)?;
    a[p * n + r] = 0.;
    a[r * n + p] = 0.;
    for k in 0..n {
        if k != p && k != r {
            let x = a[k * n + p];
            let y = a[k * n + r];
            let new_p = finite(c * x - s * y)?;
            let new_r = finite(s * x + c * y)?;
            a[k * n + p] = new_p;
            a[p * n + k] = new_p;
            a[k * n + r] = new_r;
            a[r * n + k] = new_r;
        }
        let x = q[k * n + p];
        let y = q[k * n + r];
        q[k * n + p] = finite(c * x - s * y)?;
        q[k * n + r] = finite(s * x + c * y)?;
    }
    Ok(())
}

impl SymmetricEigen {
    pub fn factor(input: &Tensor, options: SymmetricEigenOptions) -> Result<Self> {
        let &[rows, cols] = input.shape() else {
            return Err(Error::Shape("symmetric eigen requires a matrix".into()));
        };
        if rows != cols {
            return Err(Error::Shape(
                "symmetric eigen requires a square matrix".into(),
            ));
        }
        if rows > options.max_order
            || options.max_sweeps == 0
            || !(f64::EPSILON..1.).contains(&options.relative_tolerance)
        {
            return Err(invalid("invalid symmetric eigen options or order"));
        }
        let cells = area(rows, cols)?;
        let mut work = 0;
        charge(&mut work, cells, options.max_work)?;
        let (_, n, mut a) = matrix(input)?;
        let symmetry = options.symmetry_tolerance.threshold(scale(&a))?;
        for i in 0..n {
            for j in 0..i {
                if (a[i * n + j] - a[j * n + i]).abs() > symmetry {
                    return Err(invalid("symmetric eigen input is not symmetric"));
                }
                a[j * n + i] = a[i * n + j];
            }
        }
        let magnitude = scale(&a);
        if magnitude > 0. {
            for x in &mut a {
                *x /= magnitude;
            }
        }
        let mut q = zeros(cells)?;
        for i in 0..n {
            q[i * n + i] = 1.;
        }
        let mut sweeps = 0;
        let mut rotations = 0usize;
        let rotation_work = n
            .checked_mul(32)
            .and_then(|v| v.checked_add(32))
            .ok_or(Error::Overflow)?;
        loop {
            charge(&mut work, cells, options.max_work)?;
            if peak_off_diagonal(&a, n) <= options.relative_tolerance {
                break;
            }
            if sweeps >= options.max_sweeps {
                return Err(invalid("symmetric eigen sweep limit reached"));
            }
            charge(&mut work, cells, options.max_work)?;
            for p in 0..n {
                for r in p + 1..n {
                    if a[p * n + r].abs() > options.relative_tolerance {
                        charge(&mut work, rotation_work, options.max_work)?;
                        rotate(&mut a, &mut q, n, p, r)?;
                        rotations = rotations.checked_add(1).ok_or(Error::Overflow)?;
                    }
                }
            }
            sweeps += 1;
        }
        charge(&mut work, cells, options.max_work)?;
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&p, &r| a[p * n + p].total_cmp(&a[r * n + r]));
        let mut values = zeros(n)?;
        let mut vectors = zeros(cells)?;
        for (column, &old) in order.iter().enumerate() {
            values[column] = finite(a[old * n + old] * magnitude)?;
            // Deterministic sign: the largest-magnitude component is positive.
            let pivot = (0..n)
                .max_by(|&i, &j| q[i * n + old].abs().total_cmp(&q[j * n + old].abs()))
                .unwrap_or(0);
            let sign = if q[pivot * n + old].is_sign_negative() {
                -1.
            } else {
                1.
            };
            for row in 0..n {
                vectors[row * n + column] = sign * q[row * n + old];
            }
        }
        Ok(Self {
            n,
            values,
            vectors,
            sweeps,
            rotations,
            work,
        })
    }

    pub fn order(&self) -> usize {
        self.n
    }
    pub fn eigenvalues(&self) -> &[f64] {
        &self.values
    }
    pub fn eigenvectors(&self) -> Result<Tensor> {
        Tensor::from_f64(self.vectors.clone(), &[self.n, self.n])
    }
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }
    pub fn rotations(&self) -> usize {
        self.rotations
    }
    /// Admission-work estimate charged by the factorization.
    pub fn estimated_work(&self) -> usize {
        self.work
    }

    /// Project through Q diag(weights) Q^T. A caller-supplied work budget
    /// bounds the cubic reconstruction, including zero-valued components.
    pub fn spectral_matrix(&self, weights: &[f64], max_work: usize) -> Result<Tensor> {
        if weights.len() != self.n || weights.iter().any(|v| !v.is_finite()) {
            return Err(invalid("invalid spectral weights"));
        }
        let cells = area(self.n, self.n)?;
        let work = cells.checked_mul(self.n).ok_or(Error::Overflow)?;
        if work > max_work {
            return Err(invalid("spectral matrix work budget exhausted"));
        }
        let magnitude = scale(weights);
        let mut out = zeros(cells)?;
        if magnitude > 0. {
            for i in 0..self.n {
                for j in 0..=i {
                    let value: f64 = (0..self.n)
                        .map(|k| {
                            self.vectors[i * self.n + k]
                                * (weights[k] / magnitude)
                                * self.vectors[j * self.n + k]
                        })
                        .sum();
                    let value = finite(value * magnitude)?;
                    out[i * self.n + j] = value;
                    out[j * self.n + i] = value;
                }
            }
        }
        Tensor::from_f64(out, &[self.n, self.n])
    }

    /// The principal square root for positive semidefinite matrices. Tiny
    /// negative eigenvalues within the explicit tolerance are clipped to zero.
    pub fn psd_sqrt(&self, tolerance: Tolerance, max_work: usize) -> Result<Tensor> {
        let cutoff = tolerance.threshold(scale(&self.values))?;
        let weights: Vec<_> = self
            .values
            .iter()
            .map(|&v| {
                if v < -cutoff {
                    Err(invalid("matrix is not positive semidefinite"))
                } else {
                    Ok(v.max(0.).sqrt())
                }
            })
            .collect::<Result<_>>()?;
        self.spectral_matrix(&weights, max_work)
    }

    /// Principal inverse square root, rejecting nonpositive or near-singular
    /// eigenvalues rather than returning an implicit regularized result.
    pub fn spd_inverse_sqrt(&self, tolerance: Tolerance, max_work: usize) -> Result<Tensor> {
        let cutoff = tolerance.threshold(scale(&self.values))?;
        let weights: Vec<_> = self
            .values
            .iter()
            .map(|&v| {
                if v <= cutoff {
                    Err(invalid("matrix is not positive definite at tolerance"))
                } else {
                    finite(1. / v.sqrt())
                }
            })
            .collect::<Result<_>>()?;
        self.spectral_matrix(&weights, max_work)
    }
}

/// Resource admission for leading-dimension batches. The per-matrix options
/// retain their convergence/order bounds; max_total_work bounds the entire
/// batch, and max_total_elements bounds logical input/output element counts.
#[derive(Debug, Clone, Copy)]
pub struct BatchedEigenOptions {
    pub matrix: SymmetricEigenOptions,
    pub max_matrices: usize,
    pub max_total_elements: usize,
    pub max_total_work: usize,
}

impl Default for BatchedEigenOptions {
    fn default() -> Self {
        Self {
            matrix: SymmetricEigenOptions::default(),
            max_matrices: 4096,
            max_total_elements: 16_777_216,
            max_total_work: 250_000_000,
        }
    }
}

/// Eigenvalues have shape [..., N]; column eigenvectors have shape
/// [..., N, N]. All results are committed together or an error is returned.
#[derive(Debug, Clone)]
pub struct BatchedSymmetricEigen {
    pub values: Tensor,
    pub vectors: Tensor,
    pub total_sweeps: usize,
    pub total_rotations: usize,
    pub estimated_work: usize,
}

/// Factor each real symmetric F64 matrix independently in logical order.
/// Noncontiguous views are read through their tensor layout. No cross-batch
/// information or shared numerical convergence criterion is imposed.
pub fn batched_symmetric_eigen(
    input: &Tensor,
    options: BatchedEigenOptions,
) -> Result<BatchedSymmetricEigen> {
    let shape = input.shape();
    if shape.len() < 2 {
        return Err(Error::Shape(
            "batched eigen requires rank at least two".into(),
        ));
    }
    let n = shape[shape.len() - 1];
    if shape[shape.len() - 2] != n {
        return Err(Error::Shape(
            "batched eigen requires square trailing matrices".into(),
        ));
    }
    if n > options.matrix.max_order
        || options.matrix.max_sweeps == 0
        || !(f64::EPSILON..1.).contains(&options.matrix.relative_tolerance)
    {
        return Err(invalid("invalid batched symmetric eigen options or order"));
    }
    options.matrix.symmetry_tolerance.threshold(0.)?;
    let batch_shape = &shape[..shape.len() - 2];
    let matrices = batch_shape
        .iter()
        .try_fold(1_usize, |acc, &v| acc.checked_mul(v).ok_or(Error::Overflow))?;
    let cells = area(n, n)?;
    let input_cells = area(matrices, cells)?;
    let total_values = area(matrices, n)?;
    let total_elements = input_cells
        .checked_mul(2)
        .and_then(|v| v.checked_add(total_values))
        .ok_or(Error::Overflow)?;
    if matrices > options.max_matrices || total_elements > options.max_total_elements {
        return Err(invalid(
            "batched symmetric eigen element or matrix budget exhausted",
        ));
    }
    let mut work = 0;
    charge(&mut work, total_elements, options.max_total_work)?;
    let data = crate::data(input)?;
    let mut values = zeros(total_values)?;
    let mut vectors = zeros(input_cells)?;
    let mut total_sweeps = 0_usize;
    let mut total_rotations = 0_usize;
    for index in 0..matrices {
        let offset = index * cells;
        let local = Tensor::from_f64(data[offset..offset + cells].to_vec(), &[n, n])?;
        let matrix_options = SymmetricEigenOptions {
            max_work: options.matrix.max_work.min(options.max_total_work - work),
            ..options.matrix
        };
        let result = SymmetricEigen::factor(&local, matrix_options)?;
        charge(&mut work, result.estimated_work(), options.max_total_work)?;
        total_sweeps = total_sweeps
            .checked_add(result.sweeps)
            .ok_or(Error::Overflow)?;
        total_rotations = total_rotations
            .checked_add(result.rotations)
            .ok_or(Error::Overflow)?;
        values[index * n..(index + 1) * n].copy_from_slice(&result.values);
        vectors[offset..offset + cells].copy_from_slice(&result.vectors);
    }
    let mut value_shape = batch_shape.to_vec();
    value_shape.push(n);
    Ok(BatchedSymmetricEigen {
        values: Tensor::from_f64(values, &value_shape)?,
        vectors: Tensor::from_f64(vectors, shape)?,
        total_sweeps,
        total_rotations,
        estimated_work: work,
    })
}
