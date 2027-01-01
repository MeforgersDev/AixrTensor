//! Static native CPU SPMD compilation on rectangular meshes.
//! A mesh axis is either replicated or partitions one tensor axis evenly.
//! Resharding inserts real subgroup all-gathers followed by local slices;
//! a contraction of K partitions inserts subgroup sum reductions. Compiled
//! instructions have rank-invariant order, so independent rank workers
//! execute the same collective sequence without a host gather of operands.
use crate::{CpuGroup, Error, Limits, Rank, Reduction, Result};
use aixr_core::{ops, DType, Tensor};
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};
static NEXT_COMPILER: AtomicU64 = AtomicU64::new(1);

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1, |n, &d| mul(n, d))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mesh {
    shape: Vec<usize>,
    world: usize,
}
impl Mesh {
    pub fn new(shape: &[usize]) -> Result<Self> {
        if shape.is_empty() || shape.len() > 8 || shape.contains(&0) {
            return Err(Error::Invalid("mesh shape"));
        }
        let world = product(shape)?;
        if world > 64 {
            return Err(Error::Limit("mesh rank count"));
        }
        Ok(Self {
            shape: shape.to_vec(),
            world,
        })
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn world_size(&self) -> usize {
        self.world
    }
    pub fn coordinates(&self, rank: usize) -> Result<Vec<usize>> {
        if rank >= self.world {
            return Err(Error::Invalid("mesh rank"));
        }
        let mut n = rank;
        let mut out = vec![0; self.shape.len()];
        for axis in (0..out.len()).rev() {
            out[axis] = n % self.shape[axis];
            n /= self.shape[axis];
        }
        Ok(out)
    }
    pub fn rank(&self, coord: &[usize]) -> Result<usize> {
        if coord.len() != self.shape.len() {
            return Err(Error::Invalid("mesh coordinate"));
        }
        let mut n = 0;
        for (&c, &d) in coord.iter().zip(&self.shape) {
            if c >= d {
                return Err(Error::Invalid("mesh coordinate"));
            }
            n = add(mul(n, d)?, c)?;
        }
        Ok(n)
    }
}

/// Per mesh axis, the global tensor axis to shard, or None to replicate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement(pub Vec<Option<usize>>);
impl Placement {
    pub fn replicated(mesh: &Mesh) -> Self {
        Self(vec![None; mesh.shape.len()])
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub global_shape: Vec<usize>,
    pub dtype: DType,
    pub placement: Placement,
}
impl Spec {
    pub fn local_shape(&self, mesh: &Mesh) -> Result<Vec<usize>> {
        if self.global_shape.len() > 16 || self.placement.0.len() != mesh.shape.len() {
            return Err(Error::Invalid("tensor/placement rank"));
        }
        product(&self.global_shape)?;
        let mut seen = vec![false; self.global_shape.len()];
        let mut shape = self.global_shape.clone();
        for (m, p) in self.placement.0.iter().enumerate() {
            if let Some(a) = p {
                if *a >= shape.len() || seen[*a] || !shape[*a].is_multiple_of(mesh.shape[m]) {
                    return Err(Error::Invalid(
                        "non-divisible or repeated tensor shard axis",
                    ));
                }
                seen[*a] = true;
                shape[*a] /= mesh.shape[m];
            }
        }
        Ok(shape)
    }
    fn with_placement(&self, p: Placement) -> Self {
        Self {
            global_shape: self.global_shape.clone(),
            dtype: self.dtype,
            placement: p,
        }
    }
    pub fn local_bytes(&self, mesh: &Mesh) -> Result<usize> {
        mul(product(&self.local_shape(mesh)?)?, self.dtype.size_bytes())
    }
    /// Explicit host ingress; independent rank-local buffers are copied.
    pub fn shard(&self, mesh: &Mesh, global: &Tensor, rank: usize) -> Result<Tensor> {
        self.local_shape(mesh)?;
        if global.shape() != self.global_shape || global.dtype() != self.dtype {
            return Err(Error::Mismatch);
        }
        let coord = mesh.coordinates(rank)?;
        let mut t = global.clone();
        for (m, p) in self.placement.0.iter().enumerate() {
            if let Some(a) = p {
                let n = self.global_shape[*a] / mesh.shape[m];
                t = t.slice(*a, mul(coord[m], n)?, mul(coord[m] + 1, n)?, 1)?;
            }
        }
        // from_vec forces an independent backing storage even for replication.
        Ok(match self.dtype {
            DType::F32 => Tensor::from_f32(t.to_vec_f32()?, t.shape())?,
            DType::F64 => Tensor::from_f64(t.to_vec_f64()?, t.shape())?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Value(usize, u64);
impl Value {
    pub fn index(self) -> usize {
        self.0
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Mul,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Instruction {
    Gather {
        input: Value,
        mesh_axis: usize,
        tensor_axis: usize,
    },
    Slice {
        input: Value,
        mesh_axis: usize,
        tensor_axis: usize,
    },
    Binary {
        op: Binary,
        left: Value,
        right: Value,
    },
    Tanh {
        input: Value,
    },
    Matmul {
        left: Value,
        right: Value,
    },
    SumReduce {
        input: Value,
        mesh_axis: usize,
    },
}
#[derive(Clone, Copy, Debug)]
pub struct CompileLimits {
    pub max_values: usize,
    pub max_rank_bytes: usize,
    pub max_rank_work: usize,
}
impl Default for CompileLimits {
    fn default() -> Self {
        Self {
            max_values: 1024,
            max_rank_bytes: 64 * 1024 * 1024,
            max_rank_work: 128 * 1024 * 1024,
        }
    }
}
#[derive(Debug)]
pub struct Compiler {
    id: u64,
    mesh: Mesh,
    specs: Vec<Spec>,
    inputs: usize,
    instructions: Vec<Instruction>,
    limits: CompileLimits,
    bytes: usize,
    work: usize,
}
impl Compiler {
    pub fn new(mesh: Mesh, inputs: Vec<Spec>, limits: CompileLimits) -> Result<Self> {
        if inputs.len() > limits.max_values || limits.max_values > 65536 {
            return Err(Error::Limit("SPMD values"));
        }
        let bytes = inputs
            .iter()
            .try_fold(0, |n, s| add(n, s.local_bytes(&mesh)?))?;
        if bytes > limits.max_rank_bytes {
            return Err(Error::Limit("SPMD retained bytes"));
        }
        let len = inputs.len();
        Ok(Self {
            id: NEXT_COMPILER
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
                .map_err(|_| Error::Overflow)?,
            mesh,
            specs: inputs,
            inputs: len,
            instructions: vec![],
            limits,
            bytes,
            work: 0,
        })
    }
    pub fn input(&self, index: usize) -> Result<Value> {
        if index >= self.inputs {
            return Err(Error::Invalid("SPMD input index"));
        }
        Ok(Value(index, self.id))
    }
    pub fn spec(&self, v: Value) -> Result<&Spec> {
        if v.1 != self.id {
            return Err(Error::Invalid("foreign SPMD SSA value"));
        }
        self.specs.get(v.0).ok_or(Error::Invalid("SPMD SSA value"))
    }
    fn emit(&mut self, s: Spec, op: Instruction, work: usize) -> Result<Value> {
        let bytes = add(self.bytes, s.local_bytes(&self.mesh)?)?;
        let total_work = add(self.work, work)?;
        if self.specs.len() >= self.limits.max_values
            || bytes > self.limits.max_rank_bytes
            || total_work > self.limits.max_rank_work
        {
            return Err(Error::Limit("SPMD plan resources"));
        }
        let v = Value(self.specs.len(), self.id);
        self.specs.push(s);
        self.instructions.push(op);
        self.bytes = bytes;
        self.work = total_work;
        Ok(v)
    }
    /// Atomic lowering: if any operation cannot compile, no SSA values or
    /// resource charges from that attempted lowering remain in the builder.
    fn transaction(&mut self, f: impl FnOnce(&mut Self) -> Result<Value>) -> Result<Value> {
        let (n, i, b, w) = (
            self.specs.len(),
            self.instructions.len(),
            self.bytes,
            self.work,
        );
        match f(self) {
            Ok(v) => Ok(v),
            Err(e) => {
                self.specs.truncate(n);
                self.instructions.truncate(i);
                self.bytes = b;
                self.work = w;
                Err(e)
            }
        }
    }
    pub fn reshard(&mut self, v: Value, target: Placement) -> Result<Value> {
        self.transaction(|c| c.reshard_impl(v, target))
    }
    fn reshard_impl(&mut self, mut v: Value, target: Placement) -> Result<Value> {
        let mut s = self.spec(v)?.clone();
        s.with_placement(target.clone()).local_shape(&self.mesh)?;
        // Gather all changing shard axes first. Otherwise a layout swap
        // could try to shard an axis still partitioned by another mesh axis.
        for m in 0..self.mesh.shape.len() {
            if s.placement.0[m] != target.0[m] {
                if let Some(a) = s.placement.0[m] {
                    s.placement.0[m] = None;
                    let work = product(&s.local_shape(&self.mesh)?)?;
                    v = self.emit(
                        s.clone(),
                        Instruction::Gather {
                            input: v,
                            mesh_axis: m,
                            tensor_axis: a,
                        },
                        work,
                    )?;
                }
            }
        }
        for m in 0..self.mesh.shape.len() {
            if s.placement.0[m] != target.0[m] {
                let a = target.0[m].ok_or(Error::Mismatch)?;
                s.placement.0[m] = Some(a);
                let work = product(&s.local_shape(&self.mesh)?)?;
                v = self.emit(
                    s.clone(),
                    Instruction::Slice {
                        input: v,
                        mesh_axis: m,
                        tensor_axis: a,
                    },
                    work,
                )?;
            }
        }
        Ok(v)
    }
    pub fn binary(&mut self, op: Binary, l: Value, r: Value, target: Placement) -> Result<Value> {
        self.transaction(|c| {
            let ls = c.spec(l)?.clone();
            let rs = c.spec(r)?.clone();
            if ls.global_shape != rs.global_shape {
                return Err(Error::Mismatch);
            }
            let a = c.reshard_impl(l, target.clone())?;
            let b = c.reshard_impl(r, target.clone())?;
            let s = Spec {
                dtype: ls.dtype.promote(rs.dtype),
                placement: target,
                global_shape: ls.global_shape,
            };
            let work = product(&s.local_shape(&c.mesh)?)?;
            c.emit(
                s,
                Instruction::Binary {
                    op,
                    left: a,
                    right: b,
                },
                work,
            )
        })
    }
    /// Placement-preserving local nonlinear operation.
    pub fn tanh(&mut self, input: Value) -> Result<Value> {
        self.transaction(|c| {
            let spec = c.spec(input)?.clone();
            let work = product(&spec.local_shape(&c.mesh)?)?;
            c.emit(spec, Instruction::Tanh { input }, work)
        })
    }
    /// Rank-2 contraction. Requested output M/N placement determines
    /// operand ownership; at most one otherwise-replicated mesh axis may
    /// partition K. Prefer a preexisting K partition to avoid gathering it.
    pub fn matmul(&mut self, l: Value, r: Value, out: Placement) -> Result<Value> {
        self.transaction(|c| {
            let a = c.spec(l)?.clone();
            let b = c.spec(r)?.clone();
            if a.global_shape.len() != 2
                || b.global_shape.len() != 2
                || a.global_shape[1] != b.global_shape[0]
            {
                return Err(Error::Mismatch);
            }
            let s = Spec {
                global_shape: vec![a.global_shape[0], b.global_shape[1]],
                dtype: a.dtype.promote(b.dtype),
                placement: out.clone(),
            };
            s.local_shape(&c.mesh)?;
            let mut ap = Placement::replicated(&c.mesh);
            let mut bp = ap.clone();
            let mut contract = None;
            for (m, p) in out.0.iter().enumerate() {
                match p {
                    Some(0) => ap.0[m] = Some(0),
                    Some(1) => bp.0[m] = Some(1),
                    None => {
                        if contract.is_none()
                            && c.mesh.shape[m] > 1
                            && a.global_shape[1] % c.mesh.shape[m] == 0
                            && (a.placement.0[m] == Some(1) || b.placement.0[m] == Some(0))
                        {
                            contract = Some(m);
                        }
                    }
                    _ => return Err(Error::Invalid("matmul placement")),
                }
            }
            if let Some(m) = contract {
                ap.0[m] = Some(1);
                bp.0[m] = Some(0);
            }
            let av = c.reshard_impl(l, ap)?;
            let bv = c.reshard_impl(r, bp)?;
            let shape = c.spec(av)?.local_shape(&c.mesh)?;
            let result_shape = s.local_shape(&c.mesh)?;
            let work = mul(product(&result_shape)?, shape[1])?;
            let mut v = c.emit(
                s.clone(),
                Instruction::Matmul {
                    left: av,
                    right: bv,
                },
                work,
            )?;
            if let Some(m) = contract {
                v = c.emit(
                    s,
                    Instruction::SumReduce {
                        input: v,
                        mesh_axis: m,
                    },
                    product(&result_shape)?,
                )?;
            }
            Ok(v)
        })
    }
    pub fn finish(self, outputs: Vec<Value>) -> Result<Program> {
        if outputs.is_empty() {
            return Err(Error::Invalid("no SPMD outputs"));
        }
        for &v in &outputs {
            self.spec(v)?;
        }
        Ok(Program {
            mesh: self.mesh,
            specs: self.specs,
            inputs: self.inputs,
            instructions: self.instructions,
            outputs,
            rank_bytes: self.bytes,
            rank_work: self.work,
        })
    }
}

#[derive(Debug)]
pub struct Program {
    mesh: Mesh,
    specs: Vec<Spec>,
    inputs: usize,
    instructions: Vec<Instruction>,
    outputs: Vec<Value>,
    rank_bytes: usize,
    rank_work: usize,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RankMetrics {
    /// Rank-local submitted/received logical bytes (not network traffic).
    pub submitted_bytes: usize,
    pub received_bytes: usize,
    pub collectives: usize,
    pub gathers: usize,
    pub reductions: usize,
}
#[derive(Debug)]
pub struct RankOutput {
    pub tensors: Vec<Tensor>,
    pub metrics: RankMetrics,
}
impl Program {
    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }
    pub fn specs(&self) -> &[Spec] {
        &self.specs
    }
    pub fn rank_bytes(&self) -> usize {
        self.rank_bytes
    }
    pub fn rank_work(&self) -> usize {
        self.rank_work
    }
    pub fn outputs(&self) -> &[Value] {
        &self.outputs
    }
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }
    /// Allocate only one native rank-group for each line of each mesh axis.
    /// Actual communication is confined to those groups.
    fn groups(&self, limits: Limits) -> Result<(Vec<CpuGroup>, Vec<Vec<Rank>>)> {
        let mut ctrl = vec![];
        let mut ranks: Vec<Vec<Option<Rank>>> = (0..self.mesh.world)
            .map(|_| (0..self.mesh.shape.len()).map(|_| None).collect())
            .collect();
        for m in 0..self.mesh.shape.len() {
            for root in 0..self.mesh.world {
                let mut coord = self.mesh.coordinates(root)?;
                if coord[m] != 0 {
                    continue;
                }
                let (g, rs) = CpuGroup::new(self.mesh.shape[m], limits)?;
                ctrl.push(g);
                for (i, r) in rs.into_iter().enumerate() {
                    coord[m] = i;
                    let rank = self.mesh.rank(&coord)?;
                    ranks[rank][m] = Some(r);
                }
            }
        }
        let ranks = ranks
            .into_iter()
            .map(|r| {
                r.into_iter()
                    .collect::<Option<Vec<_>>>()
                    .ok_or(Error::Mismatch)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((ctrl, ranks))
    }
    /// Caller supplies rank-local buffers. No global tensor is constructed in
    /// execution. All geometry is preflighted before any workers launch.
    /// Replica consistency is a caller contract; use shard_inputs for explicit
    /// consistent host ingress.
    pub fn execute(
        &self,
        local: Vec<Vec<Tensor>>,
        limits: Limits,
        timeout: Duration,
    ) -> Result<Vec<RankOutput>> {
        if local.len() != self.mesh.world || timeout.is_zero() {
            return Err(Error::Invalid("SPMD rank inputs/timeout"));
        }
        for rank in &local {
            if rank.len() != self.inputs {
                return Err(Error::Mismatch);
            }
            for (t, s) in rank.iter().zip(&self.specs[..self.inputs]) {
                if t.storage_bytes() > t.logical_bytes()? {
                    return Err(Error::Limit("rank input backing exceeds logical charge"));
                }
                if t.shape() != s.local_shape(&self.mesh)? || t.dtype() != s.dtype {
                    return Err(Error::Mismatch);
                }
            }
        }
        let (controls, groups) = self.groups(limits)?;
        std::thread::scope(|scope| {
            let mut handles = vec![];
            for (id, (inputs, ranks)) in local.into_iter().zip(groups).enumerate() {
                let controls = &controls;
                handles.push(scope.spawn(move || {
                    let result = self.run_rank(id, inputs, ranks, timeout);
                    if result.is_err() {
                        for g in controls {
                            let _ = g.cancel();
                        }
                    }
                    result
                }));
            }
            let mut results = vec![];
            let mut failure = None;
            for handle in handles {
                match handle.join() {
                    Ok(Ok(r)) => results.push(r),
                    Ok(Err(e)) => {
                        if failure.is_none() {
                            failure = Some(e);
                        }
                    }
                    Err(_) => {
                        for g in &controls {
                            let _ = g.cancel();
                        }
                        failure = Some(Error::Poisoned);
                    }
                }
            }
            failure.map_or(Ok(results), Err)
        })
    }
    pub fn shard_inputs(&self, globals: &[Tensor]) -> Result<Vec<Vec<Tensor>>> {
        if globals.len() != self.inputs {
            return Err(Error::Mismatch);
        }
        (0..self.mesh.world)
            .map(|r| {
                globals
                    .iter()
                    .zip(&self.specs)
                    .map(|(t, s)| s.shard(&self.mesh, t, r))
                    .collect()
            })
            .collect()
    }
    fn run_rank(
        &self,
        id: usize,
        mut values: Vec<Tensor>,
        mut ranks: Vec<Rank>,
        timeout: Duration,
    ) -> Result<RankOutput> {
        let coords = self.mesh.coordinates(id)?;
        let mut metrics = RankMetrics::default();
        for ins in &self.instructions {
            let t = match *ins {
                Instruction::Gather {
                    input,
                    mesh_axis,
                    tensor_axis,
                } => {
                    let src = values[input.0].clone();
                    metrics.submitted_bytes = add(
                        metrics.submitted_bytes,
                        mul(src.numel(), src.dtype().size_bytes())?,
                    )?;
                    let out = ranks[mesh_axis]
                        .all_gather(tensor_axis, src, timeout)?
                        .tensor;
                    metrics.received_bytes = add(
                        metrics.received_bytes,
                        mul(out.numel(), out.dtype().size_bytes())?,
                    )?;
                    metrics.collectives += 1;
                    metrics.gathers += 1;
                    out
                }
                Instruction::Slice {
                    input,
                    mesh_axis,
                    tensor_axis,
                } => {
                    let src = &values[input.0];
                    let n = src.shape()[tensor_axis] / self.mesh.shape[mesh_axis];
                    let start = mul(coords[mesh_axis], n)?;
                    src.slice(tensor_axis, start, add(start, n)?, 1)?
                        .contiguous()?
                }
                Instruction::Binary { op, left, right } => match op {
                    Binary::Add => ops::add(&values[left.0], &values[right.0])?,
                    Binary::Mul => ops::mul(&values[left.0], &values[right.0])?,
                },
                Instruction::Tanh { input } => ops::tanh(&values[input.0])?,
                Instruction::Matmul { left, right } => {
                    ops::matmul(&values[left.0], &values[right.0])?
                }
                Instruction::SumReduce { input, mesh_axis } => {
                    let src = values[input.0].clone();
                    let bytes = mul(src.numel(), src.dtype().size_bytes())?;
                    let out = ranks[mesh_axis]
                        .all_reduce(Reduction::Sum, src, timeout)?
                        .tensor;
                    metrics.submitted_bytes = add(metrics.submitted_bytes, bytes)?;
                    metrics.received_bytes = add(metrics.received_bytes, bytes)?;
                    metrics.collectives += 1;
                    metrics.reductions += 1;
                    out
                }
            };
            let spec = &self.specs[values.len()];
            if t.shape() != spec.local_shape(&self.mesh)? || t.dtype() != spec.dtype {
                return Err(Error::Mismatch);
            }
            values.push(t);
        }
        Ok(RankOutput {
            tensors: self.outputs.iter().map(|v| values[v.0].clone()).collect(),
            metrics,
        })
    }
}
