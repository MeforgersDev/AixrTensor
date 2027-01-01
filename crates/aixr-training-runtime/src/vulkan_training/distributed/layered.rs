//! Layer-granular native compiled-plan FSDP: immutable rank parameter shards,
//! gather one layer for forward, release, gather it again for seeded VJP,
//! reduce-scatter immediately. Activations remain GPU-resident across layers;
//! inter-rank communication is explicitly host staged.
use super::*;

pub struct DeviceLayerProgram {
    pub plan: Plan,
    pub output: NodeId,
    pub initial: BTreeMap<String, Vec<f32>>,
}
#[derive(Clone, Copy, Debug)]
pub struct LayeredDeviceLimits {
    pub shard: DeviceShardLimits,
    pub max_layers: usize,
    pub max_retained_activation_elements: usize,
}
impl Default for LayeredDeviceLimits {
    fn default() -> Self {
        Self {
            shard: DeviceShardLimits::default(),
            max_layers: 128,
            max_retained_activation_elements: 16_000_000,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayeredDeviceReport {
    pub step: u64,
    pub global_samples: u64,
    pub mean_loss: f64,
    pub layer_gathers: usize,
    pub layer_reductions: usize,
    pub peak_full_parameter_elements: usize,
    pub local_parameters: usize,
    pub retained_activation_elements: usize,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LayeredDeviceStep {
    Applied(LayeredDeviceReport),
    EmptyBatch,
    SkippedInvalid,
}
struct Layer {
    shard: ShardedDeviceTrainer,
    output: NodeId,
}
pub struct LayeredShardedDeviceTrainer {
    gpu: VulkanBackend,
    layers: Vec<Layer>,
    identity: [u8; 32],
    config: AdamW,
    limits: LayeredDeviceLimits,
    rank: usize,
    world: usize,
    input: Shape,
    output: Shape,
    activations: usize,
    local_parameters: usize,
    step: u64,
}
impl Layer {
    fn gather(
        &self,
        rank: &mut LoopbackRank,
        active: bool,
        timeout: Duration,
    ) -> Result<Option<Trainer>> {
        let sh = &self.shard;
        let chunk = sh.partition.wire_chunk_elements();
        let mut wire = vec![0.; chunk];
        for (x, &w) in wire.iter_mut().zip(&sh.weights) {
            *x = f64::from(w);
        }
        let all = collective(rank.all_gather(&wire, timeout))?;
        if all.len() != sh.partition.padded_elements()
            || all[sh.partition.elements()..].iter().any(|x| *x != 0.)
        {
            return Err(Error::Invalid("layer gather padded geometry"));
        }
        if !active {
            return Ok(None);
        }
        let mut initial = sh.frozen.clone();
        for p in &sh.parameters {
            initial.insert(
                p.name.clone(),
                all[p.range.clone()]
                    .iter()
                    .map(|&x| finite_f32(x))
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        Ok(Some(Trainer::new_internal(
            sh.gpu.clone(),
            sh.plan.clone(),
            &initial,
            sh.config,
            true,
        )?))
    }
    fn reduce(&self, rank: &mut LoopbackRank, full: &[f64], timeout: Duration) -> Result<Vec<f64>> {
        let sh = &self.shard;
        let r = collective(rank.reduce_scatter(Reduction::Sum, full, timeout))?;
        if r.len() != sh.partition.wire_chunk_elements()
            || r[sh.weights.len()..].iter().any(|x| *x != 0.)
        {
            return Err(Error::Invalid("layer reduce scatter geometry"));
        }
        Ok(r[..sh.weights.len()].to_vec())
    }
}
impl LayeredShardedDeviceTrainer {
    pub fn new(
        gpu: VulkanBackend,
        programs: Vec<DeviceLayerProgram>,
        config: AdamW,
        rank: usize,
        world: usize,
        limits: LayeredDeviceLimits,
    ) -> Result<Self> {
        if programs.is_empty() || programs.len() > limits.max_layers || limits.max_layers > 4096 {
            return Err(Error::Invalid("layered graph count"));
        }
        let mut layers = Vec::new();
        let mut expected = None;
        let mut input = None;
        let mut activations = 0;
        let mut local_parameters = 0;
        let mut sig = Sha256::new();
        sig.update(b"AIXR_LAYERED_DEVICE_V1");
        for p in programs {
            if p.plan.inputs.len() != 1 || p.output >= p.plan.nodes.len() {
                return Err(Error::Invalid(
                    "layer program must have one input and valid output",
                ));
            }
            let shape = p.plan.shapes[p.plan.inputs[0]];
            let output = p.plan.shapes[p.output];
            if expected.is_some_and(|x| x != shape) {
                return Err(Error::Invalid("layer boundary shape"));
            }
            input.get_or_insert(shape);
            expected = Some(output);
            activations = add(activations, shape.elements()?)?;
            let shard = ShardedDeviceTrainer::new(
                gpu.clone(),
                p.plan,
                &p.initial,
                config,
                rank,
                world,
                limits.shard,
            )?;
            local_parameters = add(local_parameters, shard.weights.len())?;
            sig.update(shard.identity);
            digest_usize(&mut sig, p.output);
            layers.push(Layer {
                shard,
                output: p.output,
            });
        }
        let input = input.unwrap();
        let output = expected.unwrap();
        activations = add(activations, output.elements()?)?;
        if activations > limits.max_retained_activation_elements
            || mul(local_parameters, 6)? > limits.shard.max_host_workspace_elements
        {
            return Err(Error::Limit("layered activation or local shard workspace"));
        }
        Ok(Self {
            gpu,
            layers,
            identity: sig.finalize().into(),
            config,
            limits,
            rank,
            world,
            input,
            output,
            activations,
            local_parameters,
            step: 0,
        })
    }
    pub fn layer_shard(&self, index: usize) -> Option<&ShardedDeviceTrainer> {
        self.layers.get(index).map(|l| &l.shard)
    }
    pub fn step_count(&self) -> u64 {
        self.step
    }
    pub fn train_step(
        &mut self,
        rank: &mut LoopbackRank,
        local: Option<(&[f32], &[f32])>,
        timeout: Duration,
    ) -> Result<LayeredDeviceStep> {
        let r = self.inner(rank, local, timeout);
        if r.is_err() {
            let _ = rank.cancel_group();
        }
        r
    }
    fn inner(
        &mut self,
        rank: &mut LoopbackRank,
        local: Option<(&[f32], &[f32])>,
        timeout: Duration,
    ) -> Result<LayeredDeviceStep> {
        if rank.id() != self.rank || rank.world_size() != self.world || timeout.is_zero() {
            return Err(Error::Invalid("layered rank identity"));
        }
        let mut metadata = self
            .identity
            .iter()
            .map(|x| f64::from(*x))
            .collect::<Vec<_>>();
        metadata.extend([self.step as f64, self.layers.len() as f64]);
        let check = metadata.iter().flat_map(|&x| [x, -x]).collect::<Vec<_>>();
        let agreed = collective(rank.all_reduce(Reduction::Maximum, &check, timeout))?;
        if agreed.len() != check.len() || agreed.as_chunks::<2>().0.iter().any(|x| x[0] != -x[1]) {
            return Err(Error::Invalid("layered program signature mismatch"));
        }
        let expected_input = self.input.elements()?;
        let expected_output = self.output.elements()?;
        let invalid = self.step >= self.limits.shard.max_steps
            || local.is_some_and(|(x, y)| {
                x.len() != expected_input
                    || y.len() != expected_output
                    || x.iter().chain(y).any(|v| !v.is_finite())
            });
        if ShardedDeviceTrainer::vote(rank, invalid, timeout)? {
            return Ok(LayeredDeviceStep::SkippedInvalid);
        }
        let samples = if local.is_some() {
            self.input.rows as u64
        } else {
            0
        };
        let count = collective(rank.all_reduce(Reduction::Sum, &[samples as f64], timeout))?[0];
        if count == 0. {
            return Ok(LayeredDeviceStep::EmptyBatch);
        }
        if count < 0. || count.fract() != 0. || count > (1u64 << 53) as f64 {
            return Err(Error::Invalid("layered sample count"));
        }
        let weight = samples as f64 / count;
        let active = local.is_some();
        let math = DeviceMath {
            gpu: &self.gpu,
            validation: 0,
        };
        let inputs = local
            .map(|(x, y)| -> Result<_> { Ok((self.gpu.upload(x)?, self.gpu.upload(y)?)) })
            .transpose();
        if ShardedDeviceTrainer::vote(rank, inputs.is_err(), timeout)? {
            return Ok(LayeredDeviceStep::SkippedInvalid);
        }
        let (mut x, target) = match inputs? {
            Some((x, y)) => (Some(x), Some(y)),
            None => (None, None),
        };
        let mut activations = Vec::new();
        let mut peak = 0;
        let mut gathers = 0;
        for l in &self.layers {
            peak = peak.max(l.shard.partition.padded_elements());
            let r =
                l.gather(rank, active, timeout)
                    .and_then(|trainer| match (trainer, x.as_ref()) {
                        (Some(t), Some(v)) => t
                            .evaluate_device(std::slice::from_ref(v), l.output)
                            .map(Some),
                        (None, None) => Ok(None),
                        _ => Err(Error::Invalid("layered forward activation")),
                    });
            gathers += 1;
            if ShardedDeviceTrainer::vote(rank, r.is_err(), timeout)? {
                return Ok(LayeredDeviceStep::SkippedInvalid);
            }
            activations.push(x);
            x = r?;
        }
        let metric = (|| -> Result<(Option<GpuBuffer>, f64)> {
            match (x, target) {
                (Some(x), Some(target)) => {
                    let diff = math.binary(BinaryOp::Sub, &x, &target)?;
                    let squared = math.binary(BinaryOp::Mul, &diff, &diff)?;
                    let mse =
                        self.gpu
                            .reduce_rows_buffer(&squared, 1, diff.len(), RowReduction::Mean)?;
                    let loss = self.gpu.download(&mse)?[0];
                    if !loss.is_finite() {
                        return Err(Error::NonFinite("layered loss"));
                    }
                    let seed = math.scale(&diff, 2. / diff.len() as f32)?;
                    Ok((Some(seed), weight * f64::from(loss)))
                }
                (None, None) => Ok((None, 0.)),
                _ => Err(Error::Invalid("layered loss activation")),
            }
        })();
        if ShardedDeviceTrainer::vote(rank, metric.is_err(), timeout)? {
            return Ok(LayeredDeviceStep::SkippedInvalid);
        }
        let (mut seed, loss) = metric?;
        let mut grad_shards = Vec::new();
        for (l, input) in self.layers.iter().zip(activations).rev() {
            let r = l
                .gather(rank, active, timeout)
                .and_then(|trainer| -> Result<_> {
                    let mut full = vec![0.; l.shard.partition.padded_elements()];
                    match (trainer, input, seed.take()) {
                        (Some(t), Some(x), Some(d)) => {
                            let mut v = t.vjp_device(&[x], l.output, &d)?;
                            for p in &l.shard.parameters {
                                let a = self.gpu.download(&v.trainable[&p.name])?;
                                if a.len() != p.range.len() {
                                    return Err(Error::Invalid("layer gradient shape"));
                                }
                                for (out, &value) in full[p.range.clone()].iter_mut().zip(&a) {
                                    *out = f64::from(value) * weight;
                                }
                            }
                            let next = v
                                .input_gradients
                                .pop()
                                .ok_or(Error::Invalid("layer input adjoint"))?;
                            Ok((full, Some(next)))
                        }
                        (None, None, None) => Ok((full, None)),
                        _ => Err(Error::Invalid("layered backward activation")),
                    }
                });
            gathers += 1;
            if ShardedDeviceTrainer::vote(rank, r.is_err(), timeout)? {
                return Ok(LayeredDeviceStep::SkippedInvalid);
            }
            let (full, next) = r?;
            seed = next;
            grad_shards.push(l.reduce(rank, &full, timeout)?);
        }
        grad_shards.reverse();
        let flattened = grad_shards.iter().flatten().copied().collect::<Vec<_>>();
        let decision = collective(global_gradient_clip(
            rank,
            &flattened,
            GradientClip {
                loss_scale: 1.,
                max_norm: self.limits.shard.max_norm,
            },
            timeout,
        ))?;
        let GradientConsensus::Ready(clip) = decision else {
            return Ok(LayeredDeviceStep::SkippedInvalid);
        };
        let step = self.step.checked_add(1).ok_or(Error::Overflow)?;
        let c = self.config;
        let corr1 = 1. - f64::from(c.beta1).powf(step as f64);
        let corr2 = 1. - f64::from(c.beta2).powf(step as f64);
        let candidate = (|| -> Result<_> {
            let mut all = Vec::new();
            for (l, g) in self.layers.iter().zip(&grad_shards) {
                let sh = &l.shard;
                let (mut weights, mut first, mut second) =
                    (reserve(g.len())?, reserve(g.len())?, reserve(g.len())?);
                for (i, &g) in g.iter().enumerate() {
                    let g = g * clip.clip_factor;
                    let m = f64::from(c.beta1) * sh.first[i] + (1. - f64::from(c.beta1)) * g;
                    let v = f64::from(c.beta2) * sh.second[i] + (1. - f64::from(c.beta2)) * g * g;
                    if !m.is_finite() || !v.is_finite() || v < 0. {
                        return Err(Error::NonFinite("layer optimizer moment"));
                    }
                    let update = (m / corr1) / ((v / corr2).sqrt() + f64::from(c.epsilon))
                        + f64::from(c.weight_decay) * f64::from(sh.weights[i]);
                    weights.push(finite_f32(
                        f64::from(sh.weights[i]) - f64::from(c.learning_rate) * update,
                    )?);
                    first.push(m);
                    second.push(v);
                }
                all.push((weights, first, second));
            }
            Ok(all)
        })();
        if ShardedDeviceTrainer::vote(rank, candidate.is_err(), timeout)? {
            return Ok(LayeredDeviceStep::SkippedInvalid);
        }
        let metric = collective(rank.all_reduce(Reduction::Sum, &[loss], timeout))?;
        if metric.len() != 1 || !metric[0].is_finite() {
            return Err(Error::NonFinite("layer metric"));
        }
        for (layer, (w, m, v)) in self.layers.iter_mut().zip(candidate?) {
            layer.shard.weights = w;
            layer.shard.first = m;
            layer.shard.second = v;
            layer.shard.step = step;
        }
        self.step = step;
        Ok(LayeredDeviceStep::Applied(LayeredDeviceReport {
            step,
            global_samples: count as u64,
            mean_loss: metric[0],
            layer_gathers: gathers,
            layer_reductions: self.layers.len(),
            peak_full_parameter_elements: peak,
            local_parameters: self.local_parameters,
            retained_activation_elements: self.activations,
        }))
    }
}
