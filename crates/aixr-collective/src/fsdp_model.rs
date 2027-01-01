//! Native layered fully sharded MLP. Only the local owned optimizer shards
//! persist. Forward and backward independently gather parameters; a scoped
//! worker prefetches the next layer while CPU arithmetic uses the current
//! lease. Gradient-ready reduction overlaps the next layer's backward.
use crate::{Error, FsdpLayer, FsdpLimits, FsdpShard, FsdpStep, LoopbackRank, Reduction, Result};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseShape {
    pub input: usize,
    pub output: usize,
}
impl DenseShape {
    pub fn elements(self) -> Result<usize> {
        self.input
            .checked_mul(self.output)
            .and_then(|n| n.checked_add(self.output))
            .ok_or(Error::Overflow)
    }
}
#[derive(Clone, Copy, Debug)]
pub struct ModelLimits {
    pub max_layers: usize,
    pub max_samples: usize,
    pub max_activation_elements: usize,
    pub max_live_parameter_elements: usize,
    pub max_local_shard_elements: usize,
}
impl Default for ModelLimits {
    fn default() -> Self {
        Self {
            max_layers: 64,
            max_samples: 1024,
            max_activation_elements: 2_000_000,
            max_live_parameter_elements: 8_000_000,
            max_local_shard_elements: 8_000_000,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelStep {
    pub outcome: FsdpStep,
    pub local_loss_sum: f64,
    pub parameter_gathers: usize,
    pub worker_prefetches: usize,
    pub gradient_ready_workers: usize,
    pub peak_full_parameter_elements: usize,
    pub retained_activation_elements: usize,
    pub staged_offload_shards: usize,
    pub staged_offload_bytes: u64,
    pub persistent_shard_bytes: usize,
}
pub struct ShardedMlp {
    shapes: Vec<DenseShape>,
    layers: Vec<FsdpLayer>,
    limits: ModelLimits,
}
fn gather(l: &FsdpLayer, r: &mut LoopbackRank, timeout: Duration) -> Result<Vec<f64>> {
    l.with_parameters(r, timeout, |w| Ok(w.to_vec()))
}
fn work<T>(task: std::thread::Result<Result<T>>) -> Result<T> {
    task.map_err(|_| Error::Invalid("FSDP worker panic"))?
}
fn dense(s: DenseShape, x: &[f64], w: &[f64], activated: bool) -> Vec<f64> {
    let mut y = vec![0.; x.len() / s.input * s.output];
    for (a, b) in x.chunks_exact(s.input).zip(y.chunks_exact_mut(s.output)) {
        for j in 0..s.output {
            let mut z = w[s.input * s.output + j];
            for k in 0..s.input {
                z += a[k] * w[k * s.output + j];
            }
            b[j] = if activated { z.tanh() } else { z };
        }
    }
    y
}
fn backward(
    s: DenseShape,
    x: &[f64],
    y: &[f64],
    w: &[f64],
    dy: &[f64],
    activated: bool,
    scale: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut dx = vec![0.; x.len()];
    let mut dw = vec![0.; w.len()];
    for n in 0..x.len() / s.input {
        for j in 0..s.output {
            let k = n * s.output + j;
            let d = dy[k] * if activated { 1. - y[k] * y[k] } else { 1. };
            dw[s.input * s.output + j] += d;
            for i in 0..s.input {
                dw[i * s.output + j] += x[n * s.input + i] * d;
                dx[n * s.input + i] += w[i * s.output + j] * d;
            }
        }
    }
    for d in &mut dw {
        *d /= scale;
    }
    (dx, dw)
}
impl ShardedMlp {
    pub fn restore(
        shapes: Vec<DenseShape>,
        shards: Vec<FsdpShard>,
        layer_limits: FsdpLimits,
        limits: ModelLimits,
    ) -> Result<Self> {
        if shapes.is_empty() || shapes.len() != shards.len() || shapes.len() > limits.max_layers {
            return Err(Error::Invalid("FSDP model layers"));
        }
        let first = &shards[0];
        let (rank, world, step) = (first.rank, first.world, first.step);
        let mut local = 0usize;
        let mut peak = 0usize;
        let mut prev = 0usize;
        let mut prev2 = 0usize;
        let mut ids = std::collections::BTreeSet::new();
        for (i, (shape, shard)) in shapes.iter().zip(&shards).enumerate() {
            if shape.input == 0
                || shape.output == 0
                || (i > 0 && shapes[i - 1].output != shape.input)
                || shard.elements != shape.elements()?
                || shard.rank != rank
                || shard.world != world
                || shard.step != step
                || !ids.insert(shard.layer)
            {
                return Err(Error::Invalid("FSDP model topology or shard"));
            }
            local = local
                .checked_add(shard.parameters.len())
                .ok_or(Error::Overflow)?;
            peak = peak.max(
                prev.checked_add(shard.elements)
                    .and_then(|x| x.checked_add(prev2))
                    .ok_or(Error::Overflow)?,
            );
            prev2 = prev;
            prev = shard.elements;
        }
        if local > limits.max_local_shard_elements || peak > limits.max_live_parameter_elements {
            return Err(Error::Limit("FSDP model local or lease cap"));
        }
        let layers = shards
            .into_iter()
            .map(|s| FsdpLayer::restore(s, layer_limits))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            shapes,
            layers,
            limits,
        })
    }
    pub fn shards(&self) -> impl Iterator<Item = &FsdpShard> {
        self.layers.iter().map(FsdpLayer::shard)
    }
    /// Squared-error loss /2 per sample. Gradients are scaled during actual
    /// reverse execution, unscaled before reduce-scatter. Parameters and
    /// Adam moments publish atomically across all layers on success.
    pub fn train(
        &mut self,
        rank: &mut LoopbackRank,
        input: &[f64],
        target: &[f64],
        scale: f64,
        timeout: Duration,
    ) -> Result<ModelStep> {
        self.train_impl(rank, input, target, scale, timeout, None)
    }
    /// Stage candidate optimizer shards to a caller-owned asynchronous file worker,
    /// then publish only after every rank validates readback and all outcomes.
    /// Provide a new exclusive worker per attempt. Old model remains authoritative.
    pub fn train_offloaded(
        &mut self,
        rank: &mut LoopbackRank,
        input: &[f64],
        target: &[f64],
        scale: f64,
        timeout: Duration,
        offload: &crate::OptimizerOffload,
    ) -> Result<ModelStep> {
        self.train_impl(rank, input, target, scale, timeout, Some(offload))
    }
    fn train_impl(
        &mut self,
        rank: &mut LoopbackRank,
        input: &[f64],
        target: &[f64],
        scale: f64,
        timeout: Duration,
        offload: Option<&crate::OptimizerOffload>,
    ) -> Result<ModelStep> {
        let samples = input.len() / self.shapes[0].input;
        let last = self.shapes.len() - 1;
        let activation_count = self
            .shapes
            .iter()
            .try_fold(self.shapes[0].input, |n, s| n.checked_add(s.output))
            .and_then(|n| n.checked_mul(samples));
        let invalid = !input.len().is_multiple_of(self.shapes[0].input)
            || target.len() != samples.saturating_mul(self.shapes[last].output)
            || samples > self.limits.max_samples
            || activation_count.is_none_or(|n| n > self.limits.max_activation_elements)
            || !scale.is_finite()
            || scale <= 0.
            || rank.id() != self.layers[0].shard().rank
            || rank.world_size() != self.layers[0].shard().world;
        // Match topology, order and scaler bits before entering different
        // collective sequences. Fixed length header regardless of layer count.
        let mut hash = 0xcbf29ce484222325u64;
        for (s, l) in self.shapes.iter().zip(&self.layers) {
            for x in [s.input as u64, s.output as u64, l.shard().layer] {
                hash = (hash ^ x).wrapping_mul(0x100000001b3);
            }
        }
        let mut metadata = vec![
            f64::from(invalid),
            f64::from(input.iter().chain(target).any(|x| !x.is_finite())),
        ];
        for x in [
            hash,
            scale.to_bits(),
            self.layers.len() as u64,
            u64::from(offload.is_some()),
        ] {
            for a in [x as u32, (x >> 32) as u32] {
                metadata.extend([a as f64, -(a as f64)]);
            }
        }
        let vote = rank.all_reduce(Reduction::Maximum, &metadata, timeout)?;
        if vote[0] != 0. || vote[2..].as_chunks::<2>().0.iter().any(|a| a[0] != -a[1]) {
            return Err(Error::Mismatch);
        }
        let total = rank.all_reduce(Reduction::Sum, &[samples as f64], timeout)?[0];
        let mut result = ModelStep {
            outcome: FsdpStep::EmptyBatch,
            local_loss_sum: 0.,
            parameter_gathers: 0,
            worker_prefetches: 0,
            gradient_ready_workers: 0,
            peak_full_parameter_elements: 0,
            retained_activation_elements: activation_count.unwrap(),
            staged_offload_shards: 0,
            staged_offload_bytes: 0,
            persistent_shard_bytes: self
                .layers
                .iter()
                .map(|l| l.memory().persistent_capacity_bytes)
                .sum(),
        };
        let mut topology = Vec::new();
        for (shape, layer) in self.shapes.iter().zip(&self.layers) {
            for x in [
                shape.input as u64,
                shape.output as u64,
                layer.shard().layer,
                layer.shard().step,
            ] {
                for a in [x as u32, (x >> 32) as u32] {
                    topology.extend([a as f64, -(a as f64)]);
                }
            }
        }
        if rank
            .all_reduce(Reduction::Maximum, &topology, timeout)?
            .as_chunks::<2>()
            .0
            .iter()
            .any(|x| x[0] != -x[1])
        {
            return Err(Error::Mismatch);
        }
        if vote[1] != 0. {
            result.outcome = FsdpStep::SkippedOverflow;
            return Ok(result);
        }
        if total == 0. {
            return Ok(result);
        }
        let mut acts = vec![input.to_vec()];
        let mut w = gather(&self.layers[0], rank, timeout)?;
        result.parameter_gathers += 1;
        for i in 0..=last {
            let (y, next) = std::thread::scope(|scope| {
                let next =
                    (i < last).then(|| scope.spawn(|| gather(&self.layers[i + 1], rank, timeout)));
                let y = dense(self.shapes[i], &acts[i], &w, i < last);
                let next = next.map(|h| work(h.join())).transpose()?;
                Ok::<_, Error>((y, next))
            })?;
            result.peak_full_parameter_elements = result
                .peak_full_parameter_elements
                .max(w.len() + next.as_ref().map_or(0, Vec::len));
            acts.push(y);
            if let Some(next) = next {
                w = next;
                result.parameter_gathers += 1;
                result.worker_prefetches += 1;
            }
        }
        drop(w);
        let pred = &acts[last + 1];
        let mut dy = pred
            .iter()
            .zip(target)
            .map(|(p, t)| (p - t) * scale)
            .collect::<Vec<_>>();
        result.local_loss_sum = pred
            .iter()
            .zip(target)
            .map(|(p, t)| 0.5 * (p - t) * (p - t))
            .sum();
        let mut candidates = self
            .layers
            .iter()
            .map(|l| FsdpLayer::restore(l.shard().clone(), l.limits()).map(Some))
            .collect::<Result<Vec<_>>>()?;
        let mut tickets = Vec::new();
        let mut offload_failed = false;
        let mut current = gather(&self.layers[last], rank, timeout)?;
        result.parameter_gathers += 1;
        let mut lower = if last > 0 {
            result.parameter_gathers += 1;
            Some(gather(&self.layers[last - 1], rank, timeout)?)
        } else {
            None
        };
        let mut ready: Option<(usize, Vec<f64>)> = None;
        let mut overflow = false;
        for i in (0..=last).rev() {
            // Reduce/scatter the prior layer's ready gradient while the
            // current layer executes its reverse computation. The same
            // worker then fetches the following lower layer, preserving
            // native TCP generation order on every rank.
            let (dx, dw, fetch, status) = std::thread::scope(|scope| {
                let prior = ready.take();
                let candidate = prior.as_ref().and_then(|(j, _)| candidates[*j].as_mut());
                let layers = &self.layers;
                let rank = &mut *rank;
                let task = scope.spawn(move || {
                    let status = match (prior, candidate) {
                        (Some((_, g)), Some(c)) => {
                            Some(c.train_step(rank, &g, samples as u64, timeout)?)
                        }
                        _ => None,
                    };
                    let fetch = if i >= 2 {
                        Some(gather(&layers[i - 2], rank, timeout)?)
                    } else {
                        None
                    };
                    Ok::<_, Error>((fetch, status))
                });
                let (dx, dw) = backward(
                    self.shapes[i],
                    &acts[i],
                    &acts[i + 1],
                    &current,
                    &dy,
                    i < last,
                    scale,
                );
                let (fetch, status) = work(task.join())?;
                Ok::<_, Error>((dx, dw, fetch, status))
            })?;
            result.peak_full_parameter_elements = result.peak_full_parameter_elements.max(
                current.len()
                    + lower.as_ref().map_or(0, Vec::len)
                    + fetch.as_ref().map_or(0, Vec::len),
            );
            if let Some(s) = status {
                result.gradient_ready_workers += 1;
                overflow |= s == FsdpStep::SkippedOverflow;
                if let Some(worker) = offload {
                    let c = candidates[i + 1].take().expect("candidate exists");
                    if matches!(s, FsdpStep::Applied(_)) {
                        match worker.register(c.shard().clone(), crate::OptimizerTier::File) {
                            Ok(t) => tickets.push(t),
                            Err(_) => offload_failed = true,
                        }
                    }
                }
            }
            if fetch.is_some() {
                result.parameter_gathers += 1;
                result.worker_prefetches += 1;
            }
            ready = Some((i, dw));
            dy = dx;
            current = lower.take().unwrap_or_default();
            lower = fetch;
        }
        let (i, g) = ready.expect("nonempty model");
        let status = candidates[i]
            .as_mut()
            .expect("candidate exists")
            .train_step(rank, &g, samples as u64, timeout)?;
        if let Some(worker) = offload {
            let c = candidates[i].take().expect("candidate exists");
            if matches!(status, FsdpStep::Applied(_)) {
                match worker.register(c.shard().clone(), crate::OptimizerTier::File) {
                    Ok(t) => tickets.push(t),
                    Err(_) => offload_failed = true,
                }
            }
            for t in tickets {
                if t.wait().is_err() {
                    offload_failed = true;
                } else {
                    result.staged_offload_shards += 1;
                }
            }
        }
        overflow |= status == FsdpStep::SkippedOverflow;
        let local_bad = !result.local_loss_sum.is_finite() || dy.iter().any(|x| !x.is_finite());
        overflow |= rank.all_reduce(Reduction::Maximum, &[f64::from(local_bad)], timeout)?[0] != 0.;
        if let Some(worker) = offload {
            if !overflow && !offload_failed {
                for (i, l) in self.layers.iter().enumerate() {
                    match worker
                        .read(l.shard().layer)
                        .and_then(|t| t.wait())
                        .and_then(|s| FsdpLayer::restore(s, l.limits()))
                    {
                        Ok(c) if c.shard().step == l.shard().step + 1 => candidates[i] = Some(c),
                        _ => {
                            offload_failed = true;
                            break;
                        }
                    }
                }
            }
            match worker.stats().and_then(|t| t.wait()) {
                Ok(s) => result.staged_offload_bytes = s.written_bytes,
                Err(_) => offload_failed = true,
            }
            if rank.all_reduce(Reduction::Maximum, &[f64::from(offload_failed)], timeout)?[0] != 0.
            {
                return Err(Error::Invalid("model candidate offload failed"));
            }
        }
        if overflow {
            result.outcome = FsdpStep::SkippedOverflow;
        } else {
            result.outcome = status;
            self.layers = candidates
                .into_iter()
                .collect::<Option<Vec<_>>>()
                .ok_or(Error::Mismatch)?;
        }
        Ok(result)
    }
}

#[path = "fsdp_model_checkpoint.rs"]
pub mod checkpoint;
impl ShardedMlp {
    pub fn train_scaled(
        &mut self,
        rank: &mut LoopbackRank,
        input: &[f64],
        target: &[f64],
        scaler: &mut crate::DynamicLossScaler,
        timeout: Duration,
    ) -> Result<ModelStep> {
        let fields = scaler.checkpoint_words();
        let mut v = Vec::new();
        for field in fields {
            for part in [field as u32, (field >> 32) as u32] {
                v.extend([part as f64, -(part as f64)]);
            }
        }
        let reduced = rank.all_reduce(Reduction::Maximum, &v, timeout)?;
        if reduced.as_chunks::<2>().0.iter().any(|x| x[0] != -x[1]) {
            return Err(Error::Mismatch);
        }
        let report = self.train(rank, input, target, scaler.scale(), timeout)?;
        scaler.observe_fsdp(report.outcome)?;
        Ok(report)
    }
}

/// Bounded tied-owner network: apply one square affine layer twice (tanh,
/// then linear). Both uses borrow the same gathered parameter lease. Gradients
/// of both occurrences accumulate before one reduce-scatter/AdamW update.
/// No duplicate optimizer state or accidental double decay.
#[allow(clippy::too_many_arguments)]
pub fn train_tied_dense(
    layer: &mut FsdpLayer,
    rank: &mut LoopbackRank,
    width: usize,
    input: &[f64],
    target: &[f64],
    scale: f64,
    limits: ModelLimits,
    timeout: Duration,
) -> Result<FsdpStep> {
    let shape = DenseShape {
        input: width,
        output: width,
    };
    let samples = input.len().checked_div(width).unwrap_or(0);
    let invalid = width == 0
        || shape.elements().ok() != Some(layer.shard().elements)
        || input.len() != target.len()
        || !input.len().is_multiple_of(width.max(1))
        || samples > limits.max_samples
        || input
            .len()
            .checked_mul(3)
            .is_none_or(|n| n > limits.max_activation_elements)
        || layer.shard().elements > limits.max_live_parameter_elements
        || !scale.is_finite()
        || scale <= 0.;
    let mut fields = vec![
        f64::from(invalid),
        f64::from(input.iter().chain(target).any(|x| !x.is_finite())),
    ];
    for x in [width as u64, scale.to_bits()] {
        for a in [x as u32, (x >> 32) as u32] {
            fields.extend([a as f64, -(a as f64)]);
        }
    }
    let v = rank.all_reduce(Reduction::Maximum, &fields, timeout)?;
    if v[0] != 0. || v[2..].as_chunks::<2>().0.iter().any(|x| x[0] != -x[1]) {
        return Err(Error::Mismatch);
    }
    if v[1] != 0. {
        return Ok(FsdpStep::SkippedOverflow);
    }
    let gradient = layer.with_parameters(rank, timeout, |w| {
        let h = dense(shape, input, w, true);
        let y = dense(shape, &h, w, false);
        let dy = y
            .iter()
            .zip(target)
            .map(|(a, b)| (a - b) * scale)
            .collect::<Vec<_>>();
        let (dh, mut g) = backward(shape, &h, &y, w, &dy, false, scale);
        let (_, first) = backward(shape, input, &h, w, &dh, true, scale);
        for (a, b) in g.iter_mut().zip(first) {
            *a += b;
        }
        Ok(g)
    })?;
    layer.train_step(rank, &gradient, samples as u64, timeout)
}
