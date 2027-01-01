//! Native ZeRO-1/2 style optimizer sharding over independent trusted local
//! CPU rank processes. The caller provides local summed dense gradients
//! from its own examples. Parameters are replicated; Adam moments are
//! physically allocated only for each rank's contiguous parameter shard.
//! ZeRO-1 allreduces the global mean gradient; ZeRO-2 reduces/scatters so
//! each rank receives only the gradient corresponding to its own shard.
use crate::{
    global_gradient_clip, ClipConsensus, Error, GradientClip, GradientConsensus, LoopbackRank,
    Reduction, Result,
};
use std::{ops::Range, time::Duration};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroStage {
    One,
    Two,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZeroAdamConfig {
    pub stage: ZeroStage,
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
    pub clip_global_norm: Option<f64>,
}
impl ZeroAdamConfig {
    fn valid(self) -> bool {
        self.learning_rate.is_finite()
            && self.learning_rate > 0.
            && (0.0..1.0).contains(&self.beta1)
            && (0.0..1.0).contains(&self.beta2)
            && self.epsilon.is_finite()
            && self.epsilon > 0.
            && self.weight_decay.is_finite()
            && self.weight_decay >= 0.
            && self.learning_rate * self.weight_decay <= 1.
            && self
                .clip_global_norm
                .is_none_or(|x| x.is_finite() && x > 0.)
    }
}

/// Equal wire partitions with a checked zero-filled tail; allocated moments
/// use only the real elements, even if a rank's entire partition is empty.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Partition {
    elements: usize,
    world: usize,
    chunk: usize,
    padded: usize,
}
impl Partition {
    pub fn new(elements: usize, world: usize, max_padded_elements: usize) -> Result<Self> {
        if elements == 0 || world == 0 {
            return Err(Error::Invalid("ZeRO partition geometry"));
        }
        let chunk = elements.div_ceil(world);
        let padded = chunk.checked_mul(world).ok_or(Error::Overflow)?;
        if padded > max_padded_elements {
            return Err(Error::Limit("ZeRO padded parameters"));
        }
        Ok(Self {
            elements,
            world,
            chunk,
            padded,
        })
    }
    pub fn elements(self) -> usize {
        self.elements
    }
    pub fn world_size(self) -> usize {
        self.world
    }
    pub fn wire_chunk_elements(self) -> usize {
        self.chunk
    }
    pub fn padded_elements(self) -> usize {
        self.padded
    }
    pub fn actual_range(self, rank: usize) -> Result<Range<usize>> {
        if rank >= self.world {
            return Err(Error::Invalid("ZeRO rank id"));
        }
        let start = rank
            .checked_mul(self.chunk)
            .ok_or(Error::Overflow)?
            .min(self.elements);
        let end = rank
            .checked_add(1)
            .ok_or(Error::Overflow)?
            .checked_mul(self.chunk)
            .ok_or(Error::Overflow)?
            .min(self.elements);
        Ok(start..end)
    }
}
#[derive(Debug, Clone, Copy)]
pub struct ZeroLimits {
    pub max_parameters: usize,
    pub max_padded_elements: usize,
    /// Conservative local scalar payload bound across replicated weights,
    /// owned moments and gradient/updated-parameter wire scratch.
    pub max_workspace_elements: usize,
    pub max_steps: u64,
}
impl Default for ZeroLimits {
    fn default() -> Self {
        Self {
            max_parameters: 4_000_000,
            max_padded_elements: 4_000_064,
            max_workspace_elements: 64_000_000,
            max_steps: u64::MAX,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroMemory {
    pub replicated_parameter_elements: usize,
    pub owned_first_moment_elements: usize,
    pub owned_second_moment_elements: usize,
    pub owned_reduced_gradient_elements: usize,
    /// Actual Vec capacities, excluding allocator and OS metadata.
    pub replicated_parameter_capacity_elements: usize,
    pub owned_moment_capacity_elements: usize,
    pub persistent_capacity_bytes: usize,
    /// Actual wire receive counts prior to removing padded tail.
    pub reduced_gradient_wire_elements: usize,
    pub parameter_allgather_wire_elements: usize,
    pub workspace_bound_elements: usize,
}
#[derive(Debug, Clone, PartialEq)]
pub struct ZeroStepMetrics {
    pub step: u64,
    pub global_samples: u64,
    pub clip: ClipConsensus,
    pub memory: ZeroMemory,
    pub owned_range: Range<usize>,
    /// Retained reduced gradient only for this rank's actual parameter shard,
    /// before clipping and the AdamW update.
    pub owned_reduced_gradient: Vec<f64>,
}
#[derive(Debug, Clone, PartialEq)]
pub enum ZeroStep {
    Applied(ZeroStepMetrics),
    /// All ranks contributed zero samples; no update/step count advance.
    EmptyBatch,
    /// Any nonfinite local gradient or optimizer candidate causes a global
    /// skip before the updated parameter allgather.
    SkippedOverflow,
}

#[derive(Debug)]
pub struct ZeroAdam {
    partition: Partition,
    rank: usize,
    config: ZeroAdamConfig,
    limits: ZeroLimits,
    parameters: Vec<f64>,
    first: Vec<f64>,
    second: Vec<f64>,
    step: u64,
}
fn zero(n: usize) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::Limit("ZeRO allocation"))?;
    v.resize(n, 0.);
    Ok(v)
}
fn try_copy(values: &[f64]) -> Result<Vec<f64>> {
    let mut v = Vec::new();
    v.try_reserve_exact(values.len())
        .map_err(|_| Error::Limit("ZeRO allocation"))?;
    v.extend_from_slice(values);
    Ok(v)
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
// Independent pair of 32-bit words, serialized exactly into F64. Detects
// accidental divergent replicas without sharing the entire initial model;
// this is a checksum, not a cryptographic identity or authentication.
fn hash_parameters(parameters: &[f64]) -> u64 {
    parameters.iter().fold(0xcbf29ce484222325u64, |mut h, x| {
        for b in x.to_bits().to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        h
    })
}
fn split64(x: u64) -> [f64; 2] {
    [f64::from(x as u32), f64::from((x >> 32) as u32)]
}
const MAX_EXACT_U64: u64 = 1u64 << 53;
impl ZeroAdam {
    pub fn new(
        parameters: Vec<f64>,
        rank: usize,
        world: usize,
        config: ZeroAdamConfig,
        limits: ZeroLimits,
    ) -> Result<Self> {
        if !config.valid() {
            return Err(Error::Invalid("ZeRO AdamW configuration"));
        }
        if parameters.len() > limits.max_parameters {
            return Err(Error::Limit("ZeRO parameters"));
        }
        if !parameters.iter().all(|x| x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let partition = Partition::new(parameters.len(), world, limits.max_padded_elements)?;
        let range = partition.actual_range(rank)?;
        let n = range.len();
        let memory = Self::memory_for(partition, n, config.stage)?;
        if memory.workspace_bound_elements > limits.max_workspace_elements {
            return Err(Error::Limit("ZeRO workspace"));
        }
        let parameters = try_copy(&parameters)?;
        Ok(Self {
            partition,
            rank,
            config,
            limits,
            parameters,
            first: zero(n)?,
            second: zero(n)?,
            step: 0,
        })
    }
    fn memory_for(p: Partition, owned: usize, stage: ZeroStage) -> Result<ZeroMemory> {
        let reduce = match stage {
            ZeroStage::One => p.padded,
            ZeroStage::Two => p.chunk,
        };
        // Replicated params, padded local input, collective output, owned
        // gradient, original/candidate moments, candidate padded shard,
        // gathered parameter replica. Counts scalar payload, not allocations
        // within TCP transport or OS, and excludes caller gradient storage.
        let workspace = add(
            add(
                add(add(p.padded, p.padded)?, reduce)?,
                add(mul(5, owned)?, add(p.chunk, p.padded)?)?,
            )?,
            128, // fixed scalar metadata/vote scratch bound
        )?;
        Ok(ZeroMemory {
            replicated_parameter_elements: p.elements,
            owned_first_moment_elements: owned,
            owned_second_moment_elements: owned,
            owned_reduced_gradient_elements: owned,
            replicated_parameter_capacity_elements: p.elements,
            owned_moment_capacity_elements: mul(2, owned)?,
            persistent_capacity_bytes: mul(8, add(p.elements, mul(2, owned)?)?)?,
            reduced_gradient_wire_elements: reduce,
            parameter_allgather_wire_elements: p.padded,
            workspace_bound_elements: workspace,
        })
    }
    pub fn partition(&self) -> Partition {
        self.partition
    }
    pub fn owned_range(&self) -> Range<usize> {
        self.partition
            .actual_range(self.rank)
            .expect("validated rank")
    }
    pub fn parameters(&self) -> &[f64] {
        &self.parameters
    }
    pub fn moments(&self) -> (&[f64], &[f64]) {
        (&self.first, &self.second)
    }
    pub fn config(&self) -> ZeroAdamConfig {
        self.config
    }
    pub fn step_count(&self) -> u64 {
        self.step
    }
    pub fn memory(&self) -> ZeroMemory {
        let mut memory = Self::memory_for(self.partition, self.first.len(), self.config.stage)
            .expect("validated capacity");
        memory.replicated_parameter_capacity_elements = self.parameters.capacity();
        memory.owned_moment_capacity_elements = self.first.capacity() + self.second.capacity();
        memory.persistent_capacity_bytes = 8
            * (memory.replicated_parameter_capacity_elements
                + memory.owned_moment_capacity_elements);
        memory
    }
    /// Validates equivalent optimizer configuration, generation, parameter
    /// count, and replica checksum on every call. All failure flags are
    /// reduced before rank-specific data traffic. Uses exact 32-bit halves
    /// for 64-bit counter/size/hash values.
    fn preflight(
        &self,
        rank: &mut LoopbackRank,
        gradient: &[f64],
        local_samples: u64,
        timeout: Duration,
    ) -> Result<(u64, bool)> {
        let count = rank.world_size();
        let n = self.partition.elements;
        let correct_shape = gradient.len() == n || (local_samples == 0 && gradient.is_empty());
        let zeros_if_empty = local_samples != 0 || gradient.iter().all(|x| *x == 0.);
        let nonfinite = !gradient.iter().all(|x| x.is_finite());
        let valid = rank.id() == self.rank
            && count == self.partition.world
            && correct_shape
            && zeros_if_empty
            && local_samples <= MAX_EXACT_U64 / (count as u64);
        let overflow = self
            .step
            .checked_add(1)
            .is_none_or(|s| s > self.limits.max_steps);
        let stage = match self.config.stage {
            ZeroStage::One => 1.,
            ZeroStage::Two => 2.,
        };
        let mut fields = vec![
            stage,
            self.config.learning_rate,
            self.config.beta1,
            self.config.beta2,
            self.config.epsilon,
            self.config.weight_decay,
            self.config.clip_global_norm.unwrap_or(0.),
        ];
        fields.extend(split64(self.step));
        fields.extend(split64(n as u64));
        fields.extend(split64(self.partition.padded as u64));
        fields.extend(split64(hash_parameters(&self.parameters)));
        let mut votes = vec![f64::from(!valid), f64::from(nonfinite), f64::from(overflow)];
        for x in fields {
            votes.extend([x, -x]);
        }
        let agreed = rank.all_reduce(Reduction::Maximum, &votes, timeout)?;
        if agreed.len() != votes.len() {
            return Err(Error::Mismatch);
        }
        if agreed[0] != 0. {
            return Err(Error::Invalid("ZeRO local gradient/rank/count"));
        }
        if agreed[3..]
            .as_chunks::<2>()
            .0
            .iter()
            .any(|pair| pair[0] != -pair[1])
        {
            return Err(Error::Mismatch);
        }
        if agreed[2] != 0. {
            return Err(Error::Limit("ZeRO step count"));
        }
        if agreed[1] != 0. {
            return Ok((0, true));
        }
        let samples = rank.all_reduce(Reduction::Sum, &[local_samples as f64], timeout)?;
        if samples.len() != 1
            || samples[0] < 0.
            || samples[0] > MAX_EXACT_U64 as f64
            || samples[0].fract() != 0.
        {
            return Err(Error::Mismatch);
        }
        Ok((samples[0] as u64, false))
    }
    /// Performs the next averaged AdamW update. Each nonempty rank supplies
    /// the sum of local gradients (not a mean), and its actual sample count.
    /// The reduction first divides by the agreed global sample count. A
    /// zero-work rank may pass an empty slice or an exact all-zero vector.
    /// No state changes before the updated parameter allgather succeeds.
    pub fn train_step(
        &mut self,
        rank: &mut LoopbackRank,
        local_gradient_sum: &[f64],
        local_samples: u64,
        timeout: Duration,
    ) -> Result<ZeroStep> {
        let (samples, nonfinite) =
            self.preflight(rank, local_gradient_sum, local_samples, timeout)?;
        if nonfinite {
            return Ok(ZeroStep::SkippedOverflow);
        }
        if samples == 0 {
            return Ok(ZeroStep::EmptyBatch);
        }
        let step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        // Preallocate all step buffers before gradient communication. Vote
        // allocation failures collectively; never strand other ranks.
        let allocated = (|| {
            Ok::<_, Error>((
                zero(self.partition.padded)?,
                zero(self.first.len())?,
                try_copy(&self.first)?,
                try_copy(&self.second)?,
                zero(self.partition.chunk)?,
            ))
        })();
        let ready = rank.all_reduce(
            Reduction::Maximum,
            &[f64::from(allocated.is_err())],
            timeout,
        )?;
        if ready.as_slice() != [0.] {
            return Err(Error::Limit("ZeRO step allocation"));
        }
        let (mut padded, mut local, mut first, mut second, mut shard) = allocated?;
        let inv = (samples as f64).recip();
        for (dst, &src) in padded.iter_mut().zip(local_gradient_sum) {
            *dst = src * inv;
        }
        let reduced = match self.config.stage {
            ZeroStage::One => rank.all_reduce(Reduction::Sum, &padded, timeout)?,
            ZeroStage::Two => rank.reduce_scatter(Reduction::Sum, &padded, timeout)?,
        };
        let range = self.owned_range();
        let owned = range.len();
        match self.config.stage {
            ZeroStage::One => {
                if reduced.len() != self.partition.padded
                    || reduced[self.partition.elements..].iter().any(|&x| x != 0.)
                {
                    return Err(Error::Mismatch);
                }
                local.copy_from_slice(&reduced[range.clone()]);
            }
            ZeroStage::Two => {
                if reduced.len() != self.partition.chunk
                    || reduced[owned..].iter().any(|&x| x != 0.)
                {
                    return Err(Error::Mismatch);
                }
                local.copy_from_slice(&reduced[..owned]);
            }
        }
        drop(reduced);
        drop(padded);
        let decision = global_gradient_clip(
            rank,
            &local,
            GradientClip {
                loss_scale: 1.,
                max_norm: self.config.clip_global_norm,
            },
            timeout,
        )?;
        let GradientConsensus::Ready(clip) = decision else {
            return Ok(ZeroStep::SkippedOverflow);
        };
        let c = self.config;
        let corr1 = 1. - c.beta1.powf(step as f64);
        let corr2 = 1. - c.beta2.powf(step as f64);
        let mut overflow = false;
        for (j, &g) in local.iter().enumerate() {
            let g = g * clip.clip_factor;
            first[j] = c.beta1 * first[j] + (1. - c.beta1) * g;
            second[j] = c.beta2 * second[j] + (1. - c.beta2) * (g * g);
            let m = first[j] / corr1;
            let v = second[j] / corr2;
            let p = self.parameters[range.start + j];
            shard[j] = p * (1. - c.learning_rate * c.weight_decay)
                - c.learning_rate * m / (v.sqrt() + c.epsilon);
            overflow |= !first[j].is_finite()
                || !second[j].is_finite()
                || !m.is_finite()
                || !v.is_finite()
                || v < 0.
                || !shard[j].is_finite();
        }
        // Candidate AdamW state is local; all ranks must vote finite before
        // any successful parameter publication.
        let vote = rank.all_reduce(Reduction::Maximum, &[f64::from(overflow)], timeout)?;
        if vote.as_slice() == [1.] {
            return Ok(ZeroStep::SkippedOverflow);
        }
        if vote.as_slice() != [0.] {
            return Err(Error::Mismatch);
        }
        let mut gathered = rank.all_gather(&shard, timeout)?;
        if gathered.len() != self.partition.padded
            || gathered[self.partition.elements..].iter().any(|&x| x != 0.)
            || gathered.iter().any(|x| !x.is_finite())
        {
            return Err(Error::Mismatch);
        }
        gathered.truncate(self.partition.elements);
        self.parameters = gathered;
        self.first = first;
        self.second = second;
        self.step = step;
        Ok(ZeroStep::Applied(ZeroStepMetrics {
            step,
            global_samples: samples,
            clip,
            memory: self.memory(),
            owned_range: range,
            owned_reduced_gradient: local,
        }))
    }
}
