//! General compiled-plan whole-model parameter/gradient sharding. Persistent
//! parameters and Adam moments belong to one contiguous rank shard. Actual
//! native GPU forward and backward execute on a temporary unsharded model;
//! temporary full gradients are explicitly staged to the trusted loopback
//! collective and reduce-scattered. This is not per-layer FSDP or GPU P2P.
use super::*;
mod layered;
use aixr_collective::{
    GradientClip, GradientConsensus, LoopbackRank, Partition, Reduction, global_gradient_clip,
};
pub use layered::{
    DeviceLayerProgram, LayeredDeviceLimits, LayeredDeviceReport, LayeredDeviceStep,
    LayeredShardedDeviceTrainer,
};
use std::{ops::Range, time::Duration};

#[derive(Clone, Copy, Debug)]
pub struct DeviceShardLimits {
    pub max_parameters: usize,
    pub max_padded_elements: usize,
    pub max_host_workspace_elements: usize,
    pub max_steps: u64,
    pub max_norm: Option<f64>,
}
impl Default for DeviceShardLimits {
    fn default() -> Self {
        Self {
            max_parameters: 4_000_000,
            max_padded_elements: 4_000_064,
            max_host_workspace_elements: 32_000_000,
            max_steps: 1_000_000_000,
            max_norm: None,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DeviceShardStep {
    Applied {
        step: u64,
        global_samples: u64,
        mean_loss: f64,
        owned_parameters: usize,
        gradient_wire_elements: usize,
        parameter_wire_elements: usize,
    },
    EmptyBatch,
    SkippedInvalid,
}
struct Parameter {
    name: String,
    range: Range<usize>,
}
pub struct ShardedDeviceTrainer {
    gpu: VulkanBackend,
    plan: Plan,
    config: AdamW,
    limits: DeviceShardLimits,
    partition: Partition,
    rank: usize,
    parameters: Vec<Parameter>,
    frozen: BTreeMap<String, Vec<f32>>,
    identity: [u8; 32],
    weights: Vec<f32>,
    first: Vec<f64>,
    second: Vec<f64>,
    step: u64,
}
fn collective<T>(r: aixr_collective::Result<T>) -> Result<T> {
    r.map_err(|_| Error::Invalid("rank collective failed"))
}
fn finite_f32(x: f64) -> Result<f32> {
    let y = x as f32;
    if !y.is_finite() {
        Err(Error::NonFinite("rank shard"))
    } else {
        Ok(y)
    }
}

impl ShardedDeviceTrainer {
    pub fn new(
        gpu: VulkanBackend,
        plan: Plan,
        initial: &BTreeMap<String, Vec<f32>>,
        config: AdamW,
        rank: usize,
        world: usize,
        limits: DeviceShardLimits,
    ) -> Result<Self> {
        config.validate()?;
        gpu.check_health()?;
        if world == 0
            || rank >= world
            || limits.max_steps == 0
            || limits.max_steps > 1_000_000_000
            || limits.max_norm.is_some_and(|v| !v.is_finite() || v <= 0.)
            || initial.len() != plan.parameter_nodes.len()
        {
            return Err(Error::Invalid("sharded device trainer geometry"));
        }
        let mut parameters = Vec::new();
        let mut frozen = BTreeMap::new();
        let mut total = 0usize;
        let mut hash = Sha256::new();
        hash.update(b"AIXR_SHARDED_DEVICE_V1");
        hash.update(config.fingerprint(plan.signature()));
        hash.update(limits.max_steps.to_le_bytes());
        hash.update(limits.max_norm.unwrap_or(0.).to_bits().to_le_bytes());
        for (name, &id) in &plan.parameter_nodes {
            let v = initial
                .get(name)
                .ok_or(Error::Invalid("sharded initial name"))?;
            if v.len() != plan.shapes[id].elements()? || v.iter().any(|x| !x.is_finite()) {
                return Err(Error::Invalid("sharded initial parameter payload"));
            }
            digest_usize(&mut hash, name.len());
            hash.update(name.as_bytes());
            for x in v {
                hash.update(x.to_bits().to_le_bytes());
            }
            if matches!(
                plan.nodes[id],
                Node::Parameter {
                    trainable: true,
                    ..
                }
            ) {
                let end = add(total, v.len())?;
                parameters.push(Parameter {
                    name: name.clone(),
                    range: total..end,
                });
                total = end;
            } else {
                frozen.insert(name.clone(), v.clone());
            }
        }
        if total == 0 || total > limits.max_parameters {
            return Err(Error::Limit("sharded parameter count"));
        }
        let partition = collective(Partition::new(total, world, limits.max_padded_elements))?;
        if mul(partition.padded_elements(), 6)? > limits.max_host_workspace_elements {
            return Err(Error::Limit("sharded host workspace"));
        }
        let owned = collective(partition.actual_range(rank))?;
        let mut weights = reserve(owned.len())?;
        for p in &parameters {
            let first = p.range.start.max(owned.start);
            let end = p.range.end.min(owned.end);
            if first < end {
                weights.extend_from_slice(
                    &initial[&p.name][first - p.range.start..end - p.range.start],
                );
            }
        }
        if weights.len() != owned.len() {
            return Err(Error::Invalid("sharded parameter coverage"));
        }
        Ok(Self {
            gpu,
            plan,
            config,
            limits,
            partition,
            rank,
            parameters,
            frozen,
            identity: hash.finalize().into(),
            weights,
            first: vec![0.; owned.len()],
            second: vec![0.; owned.len()],
            step: 0,
        })
    }
    pub fn owned_range(&self) -> Range<usize> {
        self.partition
            .actual_range(self.rank)
            .expect("validated rank")
    }
    pub fn owned_weights(&self) -> &[f32] {
        &self.weights
    }
    pub fn owned_moments(&self) -> (&[f64], &[f64]) {
        (&self.first, &self.second)
    }
    pub fn step_count(&self) -> u64 {
        self.step
    }
    fn vote(rank: &mut LoopbackRank, failed: bool, timeout: Duration) -> Result<bool> {
        let r = collective(rank.all_reduce(Reduction::Maximum, &[f64::from(failed)], timeout))?;
        if r.len() != 1 {
            return Err(Error::Invalid("sharded vote result"));
        }
        Ok(r[0] != 0.)
    }
    pub fn train_step(
        &mut self,
        rank: &mut LoopbackRank,
        inputs: &[Vec<f32>],
        local_samples: u64,
        timeout: Duration,
    ) -> Result<DeviceShardStep> {
        if rank.id() != self.rank
            || rank.world_size() != self.partition.world_size()
            || timeout.is_zero()
        {
            let _ = rank.cancel_group();
            return Err(Error::Invalid("sharded transport identity"));
        }
        let r = self.inner(rank, inputs, local_samples, timeout);
        if r.is_err() {
            let _ = rank.cancel_group();
        }
        r
    }
    fn inner(
        &mut self,
        rank: &mut LoopbackRank,
        inputs: &[Vec<f32>],
        local_samples: u64,
        timeout: Duration,
    ) -> Result<DeviceShardStep> {
        let mut metadata: Vec<f64> = self.identity.iter().map(|&b| f64::from(b)).collect();
        metadata.extend([
            self.step as f64,
            self.partition.elements() as f64,
            self.partition.world_size() as f64,
        ]);
        let check: Vec<_> = metadata.iter().flat_map(|&x| [x, -x]).collect();
        let agreed = collective(rank.all_reduce(Reduction::Maximum, &check, timeout))?;
        if agreed.len() != check.len() || agreed.as_chunks::<2>().0.iter().any(|p| p[0] != -p[1]) {
            return Err(Error::Invalid("sharded plan/config mismatch"));
        }
        let bad = local_samples > 1 << 40
            || self.step >= self.limits.max_steps
            || (local_samples == 0 && !inputs.is_empty());
        if Self::vote(rank, bad, timeout)? {
            return Ok(DeviceShardStep::SkippedInvalid);
        }
        let count = collective(rank.all_reduce(Reduction::Sum, &[local_samples as f64], timeout))?;
        let total = count[0];
        if total == 0. {
            return Ok(DeviceShardStep::EmptyBatch);
        }
        if total > (1u64 << 53) as f64 || total.fract() != 0. || total < 0. {
            return Err(Error::Invalid("sharded sample count"));
        }
        let chunk = self.partition.wire_chunk_elements();
        let mut wire = vec![0.; chunk];
        for (dst, &src) in wire.iter_mut().zip(&self.weights) {
            *dst = f64::from(src);
        }
        let gathered = collective(rank.all_gather(&wire, timeout))?;
        if gathered.len() != self.partition.padded_elements()
            || gathered[self.partition.elements()..]
                .iter()
                .any(|&x| x != 0.)
        {
            return Err(Error::Invalid("sharded padded parameter exchange"));
        }
        // Every rank temporarily reconstructs a complete model solely for its
        // local GPU forward/backward. Zero-work ranks skip native compute.
        let local = (|| -> Result<(Vec<f64>, f64)> {
            let mut gradients = vec![0.; self.partition.padded_elements()];
            if local_samples == 0 {
                return Ok((gradients, 0.));
            }
            let mut initial = self.frozen.clone();
            for p in &self.parameters {
                initial.insert(
                    p.name.clone(),
                    gathered[p.range.clone()]
                        .iter()
                        .map(|&x| finite_f32(x))
                        .collect::<Result<Vec<_>>>()?,
                );
            }
            let trainer = Trainer::new_internal(
                self.gpu.clone(),
                self.plan.clone(),
                &initial,
                self.config,
                true,
            )?;
            let input = trainer.upload_inputs(inputs)?;
            let grads = trainer.gradients_device(&input)?;
            let loss = self.gpu.download(&grads.loss)?;
            if loss.len() != 1 || !loss[0].is_finite() {
                return Err(Error::NonFinite("sharded loss"));
            }
            for p in &self.parameters {
                let g = grads
                    .trainable
                    .get(&p.name)
                    .ok_or(Error::Invalid("sharded native gradient"))?;
                let values = self.gpu.download(g)?;
                if values.len() != p.range.len() {
                    return Err(Error::Invalid("sharded gradient shape"));
                }
                for (dst, &v) in gradients[p.range.clone()].iter_mut().zip(&values) {
                    *dst = f64::from(v) * (local_samples as f64) / total;
                }
            }
            Ok((
                gradients,
                f64::from(loss[0]) * (local_samples as f64) / total,
            ))
        })();
        if Self::vote(rank, local.is_err(), timeout)? {
            return Ok(DeviceShardStep::SkippedInvalid);
        }
        let (gradients, loss) = local?;
        let grad = collective(rank.reduce_scatter(Reduction::Sum, &gradients, timeout))?;
        drop(gradients);
        drop(gathered);
        if grad.len() != chunk || grad[self.weights.len()..].iter().any(|&x| x != 0.) {
            return Err(Error::Invalid("sharded gradient tail"));
        }
        let local_grad = &grad[..self.weights.len()];
        let decision = collective(global_gradient_clip(
            rank,
            local_grad,
            GradientClip {
                loss_scale: 1.,
                max_norm: self.limits.max_norm,
            },
            timeout,
        ))?;
        let GradientConsensus::Ready(clip) = decision else {
            return Ok(DeviceShardStep::SkippedInvalid);
        };
        let step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        let c = self.config;
        let corr1 = 1. - f64::from(c.beta1).powf(step as f64);
        let corr2 = 1. - f64::from(c.beta2).powf(step as f64);
        let candidate = (|| -> Result<_> {
            let mut w = reserve(self.weights.len())?;
            let mut first = reserve(self.weights.len())?;
            let mut second = reserve(self.weights.len())?;
            for (i, &g) in local_grad.iter().enumerate() {
                let g = g * clip.clip_factor;
                let m = f64::from(c.beta1) * self.first[i] + (1. - f64::from(c.beta1)) * g;
                let v = f64::from(c.beta2) * self.second[i] + (1. - f64::from(c.beta2)) * g * g;
                let update = (m / corr1) / ((v / corr2).sqrt() + f64::from(c.epsilon))
                    + f64::from(c.weight_decay) * f64::from(self.weights[i]);
                if !m.is_finite() || !v.is_finite() || v < 0. {
                    return Err(Error::NonFinite("sharded moment"));
                }
                w.push(finite_f32(
                    f64::from(self.weights[i]) - f64::from(c.learning_rate) * update,
                )?);
                first.push(m);
                second.push(v);
            }
            Ok((w, first, second))
        })();
        if Self::vote(rank, candidate.is_err(), timeout)? {
            return Ok(DeviceShardStep::SkippedInvalid);
        }
        let metric = collective(rank.all_reduce(Reduction::Sum, &[loss], timeout))?;
        if metric.len() != 1 || !metric[0].is_finite() {
            return Err(Error::NonFinite("sharded loss consensus"));
        }
        let (w, first, second) = candidate?;
        self.weights = w;
        self.first = first;
        self.second = second;
        self.step = step;
        Ok(DeviceShardStep::Applied {
            step,
            global_samples: total as u64,
            mean_loss: metric[0],
            owned_parameters: self.weights.len(),
            gradient_wire_elements: chunk,
            parameter_wire_elements: self.partition.padded_elements(),
        })
    }
}
