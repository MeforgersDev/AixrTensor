//! Native column/row parallel two-projection training with sequence-sharded
//! activations. Only a hidden channel's owning rank retains its parameters.
use crate::{Error, LoopbackRank, Reduction, Result};
use std::{ops::Range, time::Duration};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelGeometry {
    pub input: usize,
    pub hidden: usize,
    pub output: usize,
    pub rows: usize,
    pub world: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct ParallelLimits {
    pub max_parameters: usize,
    pub max_workspace_elements: usize,
    pub max_work: usize,
}
impl Default for ParallelLimits {
    fn default() -> Self {
        Self {
            max_parameters: 4_000_000,
            max_workspace_elements: 16_000_000,
            max_work: 128_000_000,
        }
    }
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn range(n: usize, world: usize, rank: usize) -> Range<usize> {
    let q = n / world;
    let r = n % world;
    let start = q * rank + rank.min(r);
    start..start + q + usize::from(rank < r)
}
fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}
impl ParallelGeometry {
    pub fn hidden_range(self, rank: usize) -> Result<Range<usize>> {
        if self.world == 0 || rank >= self.world {
            return Err(Error::Invalid("parallel rank"));
        }
        Ok(range(self.hidden, self.world, rank))
    }
    pub fn row_range(self, rank: usize) -> Result<Range<usize>> {
        if self.world == 0 || rank >= self.world {
            return Err(Error::Invalid("parallel rank"));
        }
        Ok(range(self.rows, self.world, rank))
    }
    fn row_chunk(self) -> usize {
        self.rows.div_ceil(self.world)
    }
    fn sizes(self, rank: usize, limits: ParallelLimits) -> Result<(usize, usize, usize)> {
        if self.world == 0
            || self.world > 64
            || rank >= self.world
            || self.input == 0
            || self.output == 0
            || self.hidden == 0
        {
            return Err(Error::Invalid("parallel geometry"));
        }
        // f64 wire metadata must be exact.
        if [self.input, self.output, self.hidden, self.rows]
            .iter()
            .any(|&n| n as u128 > (1u128 << 53))
        {
            return Err(Error::Limit("parallel metadata"));
        }
        let p = self.hidden_range(rank)?.len();
        let padded = mul(self.row_chunk(), self.world)?;
        let params = mul(p, add(self.input, self.output)?)?;
        let work = mul(mul(self.rows, p)?, mul(add(self.input, self.output)?, 8)?)?;
        let workspace = add(
            mul(padded, add(mul(self.input, 3)?, mul(self.output, 4)?)?)?,
            add(mul(mul(self.rows, p)?, 3)?, mul(params, 3)?)?,
        )?;
        if params > limits.max_parameters
            || workspace > limits.max_workspace_elements
            || work > limits.max_work
        {
            return Err(Error::Limit("parallel workspace or work"));
        }
        Ok((p, padded, params))
    }
}
#[derive(Clone, Debug)]
pub struct TensorParallelMlp {
    geometry: ParallelGeometry,
    rank: usize,
    // W1 is hidden-major (channel,input); W2 is hidden-major (channel,output).
    w1: Vec<f64>,
    w2: Vec<f64>,
    step: u64,
    limits: ParallelLimits,
}
#[derive(Clone, Debug)]
pub struct ParallelStep {
    pub loss: f64,
    pub local_predictions: Vec<f64>,
    pub local_input_gradients: Vec<f64>,
    pub applied_step: u64,
}
fn pad_rows(local: &[f64], chunk: usize, width: usize) -> Vec<f64> {
    let mut v = vec![0.; chunk * width];
    v[..local.len()].copy_from_slice(local);
    v
}
// Row ownership is contiguous, but equal-size wire chunks can contain padding.
fn dense_rows(wire: &[f64], g: ParallelGeometry, width: usize) -> Vec<f64> {
    let chunk = g.row_chunk() * width;
    let mut out = Vec::with_capacity(g.rows * width);
    for rank in 0..g.world {
        let n = range(g.rows, g.world, rank).len() * width;
        out.extend_from_slice(&wire[rank * chunk..rank * chunk + n]);
    }
    out
}
fn wire_rows(dense: &[f64], g: ParallelGeometry, width: usize) -> Vec<f64> {
    let chunk = g.row_chunk() * width;
    let mut out = vec![0.; g.world * chunk];
    for rank in 0..g.world {
        let r = range(g.rows, g.world, rank);
        out[rank * chunk..rank * chunk + r.len() * width]
            .copy_from_slice(&dense[r.start * width..r.end * width]);
    }
    out
}
impl TensorParallelMlp {
    pub fn new(
        geometry: ParallelGeometry,
        rank: usize,
        w1: Vec<f64>,
        w2: Vec<f64>,
        limits: ParallelLimits,
    ) -> Result<Self> {
        let (h, _, _) = geometry.sizes(rank, limits)?;
        if w1.len() != h * geometry.input
            || w2.len() != h * geometry.output
            || !finite(&w1)
            || !finite(&w2)
        {
            return Err(Error::Invalid("parallel local weights"));
        }
        Ok(Self {
            geometry,
            rank,
            w1,
            w2,
            step: 0,
            limits,
        })
    }
    pub fn weights(&self) -> (&[f64], &[f64]) {
        (&self.w1, &self.w2)
    }
    pub fn step_count(&self) -> u64 {
        self.step
    }
    /// Sequence-sharded input/target and output/input adjoint. Allgather X,
    /// compute the local hidden columns, reduce-scatter projected outputs,
    /// allgather output adjoints, then reduce-scatter input adjoints.
    /// A global objective is sum squared error / (rows * output).
    pub fn train_step(
        &mut self,
        rank: &mut LoopbackRank,
        local_x: &[f64],
        local_target: &[f64],
        lr: f64,
        timeout: Duration,
    ) -> Result<ParallelStep> {
        let result = self.train_inner(rank, local_x, local_target, lr, timeout);
        if result.is_err() {
            let _ = rank.cancel_group();
        }
        result
    }
    fn train_inner(
        &mut self,
        rank: &mut LoopbackRank,
        x: &[f64],
        target: &[f64],
        lr: f64,
        timeout: Duration,
    ) -> Result<ParallelStep> {
        let g = self.geometry;
        let (h, _, _) = g.sizes(self.rank, self.limits)?;
        if rank.id() != self.rank
            || rank.world_size() != g.world
            || g.rows == 0
            || !lr.is_finite()
            || lr <= 0.
        {
            return Err(Error::Invalid("parallel training metadata"));
        }
        let local_rows = g.row_range(self.rank)?.len();
        if x.len() != local_rows * g.input
            || target.len() != local_rows * g.output
            || !finite(x)
            || !finite(target)
        {
            return Err(Error::Invalid("parallel sequence shard"));
        }
        let step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        let bits = lr.to_bits();
        let meta = [
            g.input as f64,
            g.hidden as f64,
            g.output as f64,
            g.rows as f64,
            f64::from(bits as u32),
            f64::from((bits >> 32) as u32),
            f64::from(step as u32),
            f64::from((step >> 32) as u32),
        ];
        let remote = rank.all_gather(&meta, timeout)?;
        if !remote.chunks_exact(meta.len()).all(|r| r == meta) {
            return Err(Error::Mismatch);
        }
        let chunk = g.row_chunk();
        let gathered = rank.all_gather(&pad_rows(x, chunk, g.input), timeout)?;
        let dense = dense_rows(&gathered, g, g.input);
        let mut hidden = vec![0.; g.rows * h];
        let mut partial = vec![0.; g.rows * g.output];
        for s in 0..g.rows {
            for j in 0..h {
                let z = (0..g.input)
                    .map(|k| dense[s * g.input + k] * self.w1[j * g.input + k])
                    .sum::<f64>()
                    .tanh();
                hidden[s * h + j] = z;
                for o in 0..g.output {
                    partial[s * g.output + o] += z * self.w2[j * g.output + o];
                }
            }
        }
        let mut predicted =
            rank.reduce_scatter(Reduction::Sum, &wire_rows(&partial, g, g.output), timeout)?;
        predicted.truncate(local_rows * g.output);
        let denominator = (g.rows * g.output) as f64;
        let mut dy = Vec::with_capacity(predicted.len());
        let mut loss = 0.;
        for (&p, &t) in predicted.iter().zip(target) {
            let e = p - t;
            loss += e * e / denominator;
            dy.push(2. * e / denominator);
        }
        let gathered = rank.all_gather(&pad_rows(&dy, chunk, g.output), timeout)?;
        let dy = dense_rows(&gathered, g, g.output);
        let global_loss = rank.all_reduce(Reduction::Sum, &[loss], timeout)?[0];
        let mut grad1 = vec![0.; self.w1.len()];
        let mut grad2 = vec![0.; self.w2.len()];
        let mut dx = vec![0.; g.rows * g.input];
        for s in 0..g.rows {
            for j in 0..h {
                let z = hidden[s * h + j];
                let mut dz = 0.;
                for o in 0..g.output {
                    let d = dy[s * g.output + o];
                    grad2[j * g.output + o] += z * d;
                    dz += self.w2[j * g.output + o] * d;
                }
                dz *= 1. - z * z;
                for k in 0..g.input {
                    grad1[j * g.input + k] += dense[s * g.input + k] * dz;
                    dx[s * g.input + k] += self.w1[j * g.input + k] * dz;
                }
            }
        }
        let mut local_dx =
            rank.reduce_scatter(Reduction::Sum, &wire_rows(&dx, g, g.input), timeout)?;
        local_dx.truncate(local_rows * g.input);
        let next1: Vec<_> = self
            .w1
            .iter()
            .zip(grad1)
            .map(|(&w, d)| w - lr * d)
            .collect();
        let next2: Vec<_> = self
            .w2
            .iter()
            .zip(grad2)
            .map(|(&w, d)| w - lr * d)
            .collect();
        let ok = finite(&next1) && finite(&next2);
        if rank.all_reduce(Reduction::Minimum, &[if ok { 1. } else { 0. }], timeout)? != [1.] {
            return Err(Error::NonFinite);
        }
        self.w1 = next1;
        self.w2 = next2;
        self.step = step;
        Ok(ParallelStep {
            loss: global_loss,
            local_predictions: predicted,
            local_input_gradients: local_dx,
            applied_step: step,
        })
    }
}

/// Compiler bridge for equal-row/equal-hidden mesh partitions. The SPMD
/// forward lowering is executable; the process training backend recognizes
/// this bounded two-projection pattern and fuses output allreduce/slice into
/// reduce-scatter. The general ragged backend remains independently usable.
pub struct CompiledParallelMlp {
    geometry: ParallelGeometry,
    program: crate::spmd::Program,
    limits: ParallelLimits,
}
impl CompiledParallelMlp {
    pub fn compile(
        geometry: ParallelGeometry,
        compile_limits: crate::spmd::CompileLimits,
        limits: ParallelLimits,
    ) -> Result<Self> {
        use crate::spmd::{Compiler, Mesh, Placement, Spec};
        use aixr_core::DType;
        geometry.sizes(0, limits)?;
        if geometry.rows == 0
            || !geometry.rows.is_multiple_of(geometry.world)
            || !geometry.hidden.is_multiple_of(geometry.world)
        {
            return Err(Error::Invalid("equal SPMD MLP tiles"));
        }
        let mesh = Mesh::new(&[geometry.world])?;
        let spec = |shape: Vec<usize>, axis| Spec {
            global_shape: shape,
            dtype: DType::F64,
            placement: Placement(vec![Some(axis)]),
        };
        // Conventional W1 [input, hidden] column shard; W2 [hidden, output]
        // row shard; input and final output are sequence (row) sharded.
        let mut compiler = Compiler::new(
            mesh,
            vec![
                spec(vec![geometry.rows, geometry.input], 0),
                spec(vec![geometry.input, geometry.hidden], 1),
                spec(vec![geometry.hidden, geometry.output], 0),
            ],
            compile_limits,
        )?;
        let hidden = compiler.matmul(
            compiler.input(0)?,
            compiler.input(1)?,
            Placement(vec![Some(1)]),
        )?;
        let hidden = compiler.tanh(hidden)?;
        let projected = compiler.matmul(hidden, compiler.input(2)?, Placement(vec![None]))?;
        let output = compiler.reshard(projected, Placement(vec![Some(0)]))?;
        let program = compiler.finish(vec![output])?;
        Ok(Self {
            geometry,
            program,
            limits,
        })
    }
    pub fn program(&self) -> &crate::spmd::Program {
        &self.program
    }
    /// Bind exactly rank-local compiler-owned weights, never a global copy.
    pub fn bind_rank(
        &self,
        rank: usize,
        w1: &aixr_core::Tensor,
        w2: &aixr_core::Tensor,
    ) -> Result<TensorParallelMlp> {
        use aixr_core::DType;
        let specs = self.program.specs();
        let mesh = self.program.mesh();
        if rank >= mesh.world_size()
            || w1.dtype() != DType::F64
            || w2.dtype() != DType::F64
            || w1.shape() != specs[1].local_shape(mesh)?
            || w2.shape() != specs[2].local_shape(mesh)?
        {
            return Err(Error::Mismatch);
        }
        let columns = w1.to_vec_f64()?;
        let h = w1.shape()[1];
        let mut channel_major = vec![0.; columns.len()];
        for i in 0..self.geometry.input {
            for j in 0..h {
                channel_major[j * self.geometry.input + i] = columns[i * h + j];
            }
        }
        TensorParallelMlp::new(
            self.geometry,
            rank,
            channel_major,
            w2.to_vec_f64()?,
            self.limits,
        )
    }
}
