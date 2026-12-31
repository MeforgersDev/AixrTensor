use crate::{
    checked_add, checked_mul, compare, elementwise_chain_f64, matmul_f64, reserve, row_sum_f64,
    BenchError, Comparison, MemoryEstimate, Result,
};
use aixr_core::{ops, DType, Tensor};
use serde::Serialize;

const MAX_DIM: usize = 1_000_000;
const MAX_TOTAL_ELEMENTS: usize = 4_000_000;
const MAX_WORK_UNITS_PER_SAMPLE: usize = 100_000_000;
const MAX_TOTAL_WORK_UNITS: usize = 2_000_000_000;
const MAX_SAMPLES: usize = 1_000;
const MAX_WARMUP: usize = 100;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Workload {
    Matmul { m: usize, n: usize, k: usize },
    ReduceRows { rows: usize, cols: usize },
    Elementwise { elements: usize },
}

impl Workload {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Matmul { .. } => "matmul",
            Self::ReduceRows { .. } => "reduce_rows",
            Self::Elementwise { .. } => "elementwise_add_mul_relu",
        }
    }

    pub fn dimensions(&self) -> String {
        match self {
            Self::Matmul { m, n, k } => format!("{m}x{n}x{k}"),
            Self::ReduceRows { rows, cols } => format!("{rows}x{cols}"),
            Self::Elementwise { elements } => elements.to_string(),
        }
    }

    pub fn input_shapes(&self) -> Vec<Vec<usize>> {
        match *self {
            Self::Matmul { m, n, k } => vec![vec![m, k], vec![k, n]],
            Self::ReduceRows { rows, cols } => vec![vec![rows, cols]],
            Self::Elementwise { elements } => vec![vec![elements]; 3],
        }
    }

    pub fn output_shape(&self) -> Vec<usize> {
        match *self {
            Self::Matmul { m, n, .. } => vec![m, n],
            Self::ReduceRows { rows, .. } => vec![rows],
            Self::Elementwise { elements } => vec![elements],
        }
    }

    pub fn input_elements(&self) -> Result<usize> {
        self.input_shapes()
            .iter()
            .try_fold(0, |acc, shape| checked_add(acc, checked_numel(shape)?))
    }

    pub fn output_elements(&self) -> Result<usize> {
        checked_numel(&self.output_shape())
    }

    /// Arithmetic work units used solely to bound the runner's workload;
    /// these are not measured instruction counts or hardware FLOP counts.
    pub fn work_units(&self) -> Result<usize> {
        match *self {
            Self::Matmul { m, n, k } => {
                let out = checked_mul(m, n)?;
                checked_add(checked_mul(checked_mul(out, k)?, 2)?, out)
            }
            Self::ReduceRows { rows, cols } => checked_add(checked_mul(rows, cols)?, rows),
            Self::Elementwise { elements } => checked_mul(elements, 3),
        }
    }

    fn operation_count_for_tolerance(&self) -> Result<usize> {
        match *self {
            Self::Matmul { k, .. } => checked_mul(k, 2),
            Self::ReduceRows { cols, .. } => Ok(cols),
            Self::Elementwise { .. } => Ok(3),
        }
    }
}

fn checked_numel(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1, |acc, &dim| checked_mul(acc, dim))
}

/// Reproducible benchmark configuration. Defaults are suitable for a quick
/// CPU smoke check. Every run validates resource bounds before allocation.
#[derive(Debug, Clone)]
pub struct Config {
    pub workload: Workload,
    pub dtype: DType,
    pub seed: u64,
    pub warmup: usize,
    pub samples: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            workload: Workload::Matmul {
                m: 32,
                n: 32,
                k: 32,
            },
            dtype: DType::F32,
            seed: 42,
            warmup: 3,
            samples: 31,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if self.samples == 0 || self.samples > MAX_SAMPLES {
            return Err(BenchError::InvalidConfig(format!(
                "samples must be in 1..={MAX_SAMPLES}"
            )));
        }
        if self.warmup > MAX_WARMUP {
            return Err(BenchError::InvalidConfig(format!(
                "warmup may not exceed {MAX_WARMUP}"
            )));
        }
        if self
            .workload
            .input_shapes()
            .iter()
            .flatten()
            .any(|&dim| dim > MAX_DIM)
        {
            return Err(BenchError::InvalidConfig(format!(
                "dimensions may not exceed {MAX_DIM}"
            )));
        }
        let total_elements = checked_add(
            self.workload.input_elements()?,
            self.workload.output_elements()?,
        )?;
        if total_elements > MAX_TOTAL_ELEMENTS {
            return Err(BenchError::InvalidConfig(format!(
                "combined input/output element budget exceeded ({total_elements} > {MAX_TOTAL_ELEMENTS})"
            )));
        }
        let work = self.workload.work_units()?;
        if work > MAX_WORK_UNITS_PER_SAMPLE {
            return Err(BenchError::InvalidConfig(format!(
                "work per sample exceeds {MAX_WORK_UNITS_PER_SAMPLE} estimated units"
            )));
        }
        // Warmup, candidate/reference timing and a conservative allowance for
        // conformance reference, candidate and error-bound calculations.
        let invocations = checked_add(checked_mul(checked_add(self.warmup, self.samples)?, 2)?, 4)?;
        if checked_mul(work.max(1), invocations)? > MAX_TOTAL_WORK_UNITS {
            return Err(BenchError::InvalidConfig(format!(
                "total work exceeds {MAX_TOTAL_WORK_UNITS} estimated units; reduce dimensions or samples"
            )));
        }
        Ok(())
    }
}

/// SplitMix64, specified here rather than relying on an implementation-defined
/// RNG or a platform random seed.
struct SeedRng(u64);
impl SeedRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    /// Finite uniform-ish samples in [-1,1) from 53 deterministic bits.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (2.0 / 9_007_199_254_740_992.0) - 1.0
    }
}

struct Input {
    /// Oracle operates on exact candidate input values converted to F64;
    /// F32 rounding is performed before constructing this vector.
    oracle_data: Vec<f64>,
    tensor: Tensor,
}

/// Prepared inputs remain immutable across conformance and timing.
pub struct PreparedCase {
    config: Config,
    inputs: Vec<Input>,
    fingerprint: String,
    memory: MemoryEstimate,
}

impl PreparedCase {
    pub fn new(config: Config) -> Result<Self> {
        config.validate()?;
        let mut rng = SeedRng(config.seed);
        let mut inputs = Vec::new();
        for shape in config.workload.input_shapes() {
            let len = checked_numel(&shape)?;
            let input = match config.dtype {
                DType::F32 => {
                    let mut typed = reserve(len)?;
                    let mut reference = reserve(len)?;
                    for _ in 0..len {
                        let val = rng.next_f64() as f32;
                        typed.push(val);
                        reference.push(f64::from(val));
                    }
                    Input {
                        oracle_data: reference,
                        tensor: Tensor::from_f32(typed, &shape)?,
                    }
                }
                DType::F64 => {
                    let mut reference = reserve(len)?;
                    let mut typed = reserve(len)?;
                    for _ in 0..len {
                        let val = rng.next_f64();
                        typed.push(val);
                        reference.push(val);
                    }
                    Input {
                        oracle_data: reference,
                        tensor: Tensor::from_f64(typed, &shape)?,
                    }
                }
            };
            inputs.push(input);
        }
        let fingerprint = fingerprint(&config, &inputs);
        let memory = MemoryEstimate::for_workload(&config.workload, config.dtype)?;
        Ok(Self {
            config,
            inputs,
            fingerprint,
            memory,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Cross-process, cross-platform FNV-1a-64 reproducibility checksum
    /// over dtype, workload shape metadata and original typed input bytes.
    /// This is not a cryptographic hash.
    pub fn input_fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn memory_estimate(&self) -> &MemoryEstimate {
        &self.memory
    }

    /// Return deterministic input tensors for external baseline adapters.
    /// Clones are read-only storage handles.
    pub fn input_tensors(&self) -> impl ExactSizeIterator<Item = Tensor> + '_ {
        self.inputs.iter().map(|input| input.tensor.clone())
    }

    pub fn execute_reference(&self) -> Result<Vec<f64>> {
        match self.config.workload {
            Workload::Matmul { m, n, k } => matmul_f64(
                &self.inputs[0].oracle_data,
                &self.inputs[1].oracle_data,
                m,
                n,
                k,
            ),
            Workload::ReduceRows { rows, cols } => {
                row_sum_f64(&self.inputs[0].oracle_data, rows, cols)
            }
            Workload::Elementwise { .. } => elementwise_chain_f64(
                &self.inputs[0].oracle_data,
                &self.inputs[1].oracle_data,
                &self.inputs[2].oracle_data,
            ),
        }
    }

    pub fn execute_candidate(&self) -> Result<Tensor> {
        let output = match self.config.workload {
            Workload::Matmul { .. } => ops::matmul(&self.inputs[0].tensor, &self.inputs[1].tensor)?,
            Workload::ReduceRows { .. } => ops::sum(&self.inputs[0].tensor, &[1], false)?,
            Workload::Elementwise { .. } => {
                let a = ops::add(&self.inputs[0].tensor, &self.inputs[1].tensor)?;
                let b = ops::mul(&a, &self.inputs[2].tensor)?;
                ops::relu(&b)?
            }
        };
        Ok(output)
    }

    /// Numerical tolerance is computed from the operation count, precision
    /// and absolute input contribution, never from the candidate error.
    ///
    /// For sequential floating arithmetic gamma(q,u)=q*u/(1-q*u), where u
    /// is unit roundoff. Use both reference/candidate gamma values times the
    /// sum of absolute terms, plus a small near-zero floor and a documented
    /// conservative 2x margin. F32 inputs are already rounded exactly.
    /// This is a per-output comparison criterion, not a general model-level
    /// precision guarantee. Seeded finite data avoids overflow/underflow.
    pub fn tolerances(&self) -> Result<Vec<f64>> {
        let q = self.config.workload.operation_count_for_tolerance()?;
        let unit = match self.config.dtype {
            DType::F32 => f64::from(f32::EPSILON) / 2.0,
            DType::F64 => f64::EPSILON / 2.0,
        };
        let ref_unit = f64::EPSILON / 2.0;
        let gamma = |u: f64| -> Result<f64> {
            let qu = q as f64 * u;
            if qu >= 1.0 {
                return Err(BenchError::InvalidConfig(
                    "roundoff bound is not finite".into(),
                ));
            }
            Ok(qu / (1.0 - qu))
        };
        let coefficient = 2.0 * (gamma(unit)? + gamma(ref_unit)?);
        let floor = 8.0 * (unit + ref_unit);
        let bound = |scale: f64| coefficient * scale + floor;
        let mut tolerances = reserve(self.config.workload.output_elements()?)?;
        match self.config.workload {
            Workload::Matmul { m, n, k } => {
                let a = &self.inputs[0].oracle_data;
                let b = &self.inputs[1].oracle_data;
                if m != 0 && n != 0 {
                    for row in 0..m {
                        for col in 0..n {
                            let mut scale = 0.0;
                            for p in 0..k {
                                scale += (a[row * k + p] * b[p * n + col]).abs();
                            }
                            tolerances.push(bound(scale));
                        }
                    }
                }
            }
            Workload::ReduceRows { rows, cols } => {
                let a = &self.inputs[0].oracle_data;
                for row in 0..rows {
                    let start = row * cols;
                    let scale = a[start..start + cols].iter().map(|v| v.abs()).sum();
                    tolerances.push(bound(scale));
                }
            }
            Workload::Elementwise { elements } => {
                let a = &self.inputs[0].oracle_data;
                let b = &self.inputs[1].oracle_data;
                let c = &self.inputs[2].oracle_data;
                for i in 0..elements {
                    // ReLU is 1-Lipschitz; bound add/mul using absolute
                    // input contributions, even when a+b cancels.
                    tolerances.push(bound((a[i].abs() + b[i].abs()) * c[i].abs()));
                }
            }
        }
        Ok(tolerances)
    }

    pub fn compare_output(&self, candidate: &Tensor) -> Result<Comparison> {
        let expected_shape = self.config.workload.output_shape();
        if candidate.shape() != expected_shape || candidate.dtype() != self.config.dtype {
            return Err(BenchError::InvalidConfig(format!(
                "candidate output {:?}/{} != expected {:?}/{}",
                candidate.shape(),
                candidate.dtype(),
                expected_shape,
                self.config.dtype
            )));
        }
        let tolerance = self.tolerances()?;
        let reference = self.execute_reference()?;
        let output = candidate.to_vec_f64()?;
        compare(&reference, &output, &tolerance)
    }

    pub fn conformance(&self) -> Result<Comparison> {
        // Compute all tolerances before executing the candidate, so the
        // numerical acceptance rule cannot be tuned to observed deviations.
        let tolerance = self.tolerances()?;
        let reference = self.execute_reference()?;
        let candidate = self.execute_candidate()?;
        if candidate.shape() != self.config.workload.output_shape()
            || candidate.dtype() != self.config.dtype
        {
            return Err(BenchError::InvalidConfig(
                "candidate returned an incorrect output shape or dtype".into(),
            ));
        }
        compare(&reference, &candidate.to_vec_f64()?, &tolerance)
    }
}

fn fingerprint(config: &Config, inputs: &[Input]) -> String {
    // Portable little-endian encoding with shape and dtype metadata.
    let mut hash = 0xcbf29ce484222325_u64;
    let mut update = |bytes: &[u8]| {
        for &byte in bytes {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    };
    update(config.workload.name().as_bytes());
    update(config.dtype.to_string().as_bytes());
    for input in inputs {
        update(&(input.tensor.rank() as u64).to_le_bytes());
        for &dim in input.tensor.shape() {
            update(&(dim as u64).to_le_bytes());
        }
        for &v in &input.oracle_data {
            match config.dtype {
                DType::F32 => update(&(v as f32).to_bits().to_le_bytes()),
                DType::F64 => update(&v.to_bits().to_le_bytes()),
            }
        }
    }
    format!("fnv1a64:{hash:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix_matches_known_seed_zero_words() {
        let mut rng = SeedRng(0);
        assert_eq!(rng.next_u64(), 0xe220a8397b1dcdaf);
        assert_eq!(rng.next_u64(), 0x6e789e6aa1b965f4);
        assert_eq!(rng.next_u64(), 0x06c45d188009454f);
    }
}
