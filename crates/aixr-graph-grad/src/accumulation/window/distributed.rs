//! Actual local CPU rank synchronized gradient bucket reduction. Every
//! rank must contribute a nonempty window from byte-identical committed
//! state. Candidate updates are built transactionally; the final native
//! all-reduce is the irrevocable commit vote. Rank/process crash recovery
//! is not claimed. Same-process and explicit TCP-loopback rank transports
//! use the same algorithm. No physical GPU or remote network claim.
use super::*;
use aixr_collective::{LoopbackRank, Rank, Reduction};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DistributedConfig {
    pub max_bucket_elements: usize,
    pub max_snapshot_bytes: usize,
    pub max_collective_calls: usize,
    /// Total wall-clock deadline across collectives and local preparation.
    pub timeout: Duration,
}
impl Default for DistributedConfig {
    fn default() -> Self {
        Self {
            max_bucket_elements: 8192,
            max_snapshot_bytes: 64 * 1024 * 1024,
            max_collective_calls: 16384,
            timeout: Duration::from_secs(60),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DistributedStatistics {
    pub rank: usize,
    pub world_size: usize,
    pub snapshot_verified_bytes: usize,
    pub gradient_elements: usize,
    pub gradient_buckets: usize,
    pub collective_calls: usize,
}
#[derive(Debug)]
pub struct DistributedStep {
    pub update: AccumulatedStep,
    pub distributed: DistributedStatistics,
}

trait VectorRank {
    fn id(&self) -> usize;
    fn world_size(&self) -> usize;
    fn gather(&mut self, values: Vec<f64>, timeout: Duration) -> Result<Vec<f64>>;
    fn reduce(&mut self, op: Reduction, values: Vec<f64>, timeout: Duration) -> Result<Vec<f64>>;
}
impl VectorRank for Rank {
    fn id(&self) -> usize {
        Rank::id(self)
    }
    fn world_size(&self) -> usize {
        Rank::world_size(self)
    }
    fn gather(&mut self, values: Vec<f64>, timeout: Duration) -> Result<Vec<f64>> {
        let len = values.len();
        Ok(self
            .all_gather(0, Tensor::from_f64(values, &[len])?, timeout)?
            .tensor
            .to_vec_f64()?)
    }
    fn reduce(&mut self, op: Reduction, values: Vec<f64>, timeout: Duration) -> Result<Vec<f64>> {
        let len = values.len();
        Ok(self
            .all_reduce(op, Tensor::from_f64(values, &[len])?, timeout)?
            .tensor
            .to_vec_f64()?)
    }
}
impl VectorRank for LoopbackRank {
    fn id(&self) -> usize {
        LoopbackRank::id(self)
    }
    fn world_size(&self) -> usize {
        LoopbackRank::world_size(self)
    }
    fn gather(&mut self, values: Vec<f64>, timeout: Duration) -> Result<Vec<f64>> {
        Ok(self.all_gather(&values, timeout)?)
    }
    fn reduce(&mut self, op: Reduction, values: Vec<f64>, timeout: Duration) -> Result<Vec<f64>> {
        Ok(self.all_reduce(op, &values, timeout)?)
    }
}
struct Context<'a> {
    rank: &'a mut dyn VectorRank,
    cancellation: &'a TrainingCancellation,
    deadline: Instant,
    config: DistributedConfig,
    calls: usize,
}
impl Context<'_> {
    fn time(&mut self) -> Result<Duration> {
        self.cancellation.check()?;
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(Error::Collective(aixr_collective::Error::Timeout));
        }
        self.calls = checked_add(self.calls, 1)?;
        if self.calls > self.config.max_collective_calls {
            return Err(Error::Limit("distributed collective calls"));
        }
        Ok(remaining)
    }
    fn gather(&mut self, x: Vec<f64>) -> Result<Vec<f64>> {
        let time = self.time()?;
        self.rank.gather(x, time)
    }
    fn reduce(&mut self, x: Vec<f64>, op: Reduction) -> Result<Vec<f64>> {
        let time = self.time()?;
        self.rank.reduce(op, x, time)
    }
    fn vote_commit(&mut self) -> Result<()> {
        // Cancellation checked before dispatch, not afterward. Once every
        // rank votes and the collective publishes its result, rollback can
        // no longer be requested locally without diverging replicated state.
        let total = self.reduce(vec![1.], Reduction::Sum)?;
        if total != vec![self.rank.world_size() as f64] {
            return Err(invalid("distributed commit vote mismatch"));
        }
        Ok(())
    }
}
fn u64_words(value: u64) -> [f64; 2] {
    [f64::from(value as u32), f64::from((value >> 32) as u32)]
}
fn words_u64(words: &[f64]) -> Result<u64> {
    if words.len() != 2
        || words
            .iter()
            .any(|v| !v.is_finite() || *v < 0. || *v > f64::from(u32::MAX) || v.fract() != 0.)
    {
        return Err(invalid("distributed integer metadata"));
    }
    Ok((words[0] as u64) | ((words[1] as u64) << 32))
}
fn words_usize(words: &[f64]) -> Result<usize> {
    usize::try_from(words_u64(words)?).map_err(|_| Error::Overflow)
}
fn verify_snapshot(context: &mut Context<'_>, snapshot: &[u8]) -> Result<()> {
    let elements = checked_mul(context.config.max_bucket_elements, 4)?;
    if snapshot.len() > context.config.max_snapshot_bytes {
        return Err(Error::Limit("distributed snapshot bytes"));
    }
    for chunk in snapshot.chunks(elements) {
        let mut packed = reserve(chunk.len().div_ceil(4))?;
        for value in chunk.chunks(4) {
            let mut bytes = [0_u8; 4];
            bytes[..value.len()].copy_from_slice(value);
            packed.push(f64::from(u32::from_le_bytes(bytes)));
        }
        let gathered = context.gather(packed.clone())?;
        if gathered.chunks_exact(packed.len()).any(|v| v != packed) {
            return Err(invalid(
                "replicated parameters, optimizer slots or configuration differ",
            ));
        }
    }
    Ok(())
}
impl WindowTrainer {
    /// Real native CPU rank all-gather/all-reduce, not simulated rank math.
    /// Each local window may have unequal microbatch weights/counts. The
    /// global sample-weighted gradient is reconstructed through bounded
    /// F64 buckets; undefined gradients are reduced separately from zeros.
    /// On failure the rank group is terminally cancelled and the local
    /// open window remains available for serialization/explicit retry in a
    /// new group. Rank transport is same-process only.
    pub fn commit_distributed(
        &mut self,
        rank: &mut Rank,
        config: DistributedConfig,
        cancellation: &TrainingCancellation,
    ) -> Result<DistributedStep> {
        let result = self.distributed_impl(rank, config, cancellation);
        if result.is_err() {
            let _ = rank.cancel_group();
        }
        result
    }
    /// Separate native OS-process CPU ranks connected to an explicitly
    /// bound loopback coordinator. Failure before the final vote leaves
    /// the local trainer intact and closes the group. A connection/process
    /// failure while publishing a final vote is an ambiguous distributed
    /// outcome; recover from the last common checkpoint, not blind retry.
    pub fn commit_distributed_loopback(
        &mut self,
        rank: &mut LoopbackRank,
        config: DistributedConfig,
        cancellation: &TrainingCancellation,
    ) -> Result<DistributedStep> {
        let result = self.distributed_impl(rank, config, cancellation);
        if result.is_err() {
            let _ = rank.cancel_group();
        }
        result
    }
    fn distributed_impl(
        &mut self,
        rank: &mut dyn VectorRank,
        config: DistributedConfig,
        cancellation: &TrainingCancellation,
    ) -> Result<DistributedStep> {
        cancellation.check()?;
        if config.max_bucket_elements < 2
            || config.max_collective_calls == 0
            || config.max_snapshot_bytes == 0
        {
            return Err(invalid("invalid distributed reduction limits"));
        }
        let deadline = Instant::now()
            .checked_add(config.timeout)
            .ok_or_else(|| invalid("distributed timeout range"))?;
        let local = self
            .window
            .clone()
            .ok_or_else(|| invalid("no active window"))?;
        if local.count == 0 {
            return Err(invalid("distributed ranks require nonempty local window"));
        }
        let snapshot = self.snapshot_bytes(false)?;
        let world = rank.world_size();
        let rank_id = rank.id();
        let loss_index = self
            .plan
            .graph
            .outputs
            .iter()
            .position(|v| v == &local.loss)
            .ok_or_else(|| invalid("missing loss"))?;
        let mut meta = Vec::new();
        for value in [
            snapshot.len(),
            loss_index,
            local.count,
            local.reverse_passes,
            local.peak_tape_nodes,
            config.max_bucket_elements,
        ] {
            meta.extend(u64_words(
                u64::try_from(value).map_err(|_| Error::Overflow)?,
            ));
        }
        meta.extend([local.max_weight, local.scaled_weight_sum]);
        meta.extend(u64_words(local.extra_work));
        let mut context = Context {
            rank,
            cancellation,
            deadline,
            config,
            calls: 0,
        };
        let gathered = context.gather(meta.clone())?;
        let mut total_count = 0;
        let mut total_reverse = 0;
        let mut peak = 0;
        let mut extra_work = 0_u64;
        let mut direction = Vec::new();
        for record in gathered.chunks_exact(meta.len()) {
            if record[..4] != meta[..4] || record[10..12] != meta[10..12] {
                return Err(invalid(
                    "distributed state bytes/loss/bucket configuration mismatch",
                ));
            }
            let count = words_usize(&record[4..6])?;
            let reverse = words_usize(&record[6..8])?;
            let tape = words_usize(&record[8..10])?;
            if count == 0
                || reverse > count
                || tape > self.plan.expansion.tape_nodes
                || record[12] <= 0.
                || record[13] < 1.
                || record[13] > count as f64
            {
                return Err(invalid("distributed window metadata"));
            }
            total_count = checked_add(total_count, count)?;
            total_reverse = checked_add(total_reverse, reverse)?;
            peak = peak.max(tape);
            let work = words_u64(&record[14..16])?;
            extra_work = extra_work.checked_add(work).ok_or(Error::Overflow)?;
            direction.push((record[12], record[13]));
        }
        if self
            .estimate_work(total_count)?
            .checked_add(extra_work)
            .ok_or(Error::Overflow)?
            > self.config.limits.max_step_work
        {
            return Err(Error::Limit(
                "distributed training work including rematerialization",
            ));
        }
        let max = direction.iter().map(|(m, _)| *m).fold(0_f64, f64::max);
        let weights = direction
            .iter()
            .map(|(m, n)| (m / max) * n)
            .collect::<Vec<_>>();
        if weights.iter().any(|v| !v.is_finite() || *v <= 0.) {
            return Err(invalid("distributed weight ratio underflow"));
        }
        let sum = finite_scalar(weights.iter().sum(), "distributed weight sum")?;
        let coefficient = weights[rank_id] / sum;
        if coefficient == 0. {
            return Err(invalid("distributed normalized weight underflow"));
        }
        verify_snapshot(&mut context, &snapshot)?;
        let mean_loss = context.reduce(vec![coefficient * local.mean_loss], Reduction::Sum)?[0];
        let mut gradients = BTreeMap::new();
        let mut gradient_elements = 0;
        let mut gradient_buckets = 0;
        // Group order is already fixed by exact snapshot bytes. Presence
        // follows parameter identity (not shape). Work is bounded per bucket.
        let ids = self.plan.trainable_ids().collect::<Vec<_>>();
        let presence: Vec<f64> = ids
            .iter()
            .map(|id| f64::from(u8::from(local.gradients[*id].is_some())))
            .collect();
        let mut global_presence = Vec::new();
        for chunk in presence.chunks(config.max_bucket_elements) {
            global_presence.extend(context.reduce(chunk.to_vec(), Reduction::Sum)?);
        }
        let mut pending = Vec::<(&str, usize, usize)>::new(); // id, offset, length
        let mut bucket = Vec::<f64>::new();
        let mut arrays = BTreeMap::<String, Vec<f64>>::new();
        let flush = |context: &mut Context<'_>,
                     bucket: &mut Vec<f64>,
                     pending: &mut Vec<(&str, usize, usize)>,
                     arrays: &mut BTreeMap<String, Vec<f64>>|
         -> Result<()> {
            if bucket.is_empty() {
                return Ok(());
            }
            let reduced = context.reduce(std::mem::take(bucket), Reduction::Sum)?;
            let mut cursor = 0;
            for (id, offset, len) in pending.drain(..) {
                let values = arrays.get_mut(id).expect("scheduled gradient");
                values[offset..offset + len].copy_from_slice(&reduced[cursor..cursor + len]);
                cursor += len;
            }
            Ok(())
        };
        for (i, id) in ids.iter().enumerate() {
            let present = global_presence[i];
            if present < 0. || present > world as f64 || present.fract() != 0. {
                return Err(invalid("distributed gradient presence count"));
            }
            if present == 0. {
                gradients.insert((*id).to_owned(), None);
                continue;
            }
            if self.frozen.contains(*id) {
                return Err(invalid("frozen parameter contributed gradient"));
            }
            let n = self.plan.validated.values[*id].elements;
            gradient_elements = checked_add(gradient_elements, n)?;
            let mut out = reserve(n)?;
            out.resize(n, 0.);
            arrays.insert((*id).to_owned(), out);
            let value = local.gradients[*id]
                .as_ref()
                .map(Tensor::to_vec_f64)
                .transpose()?;
            let mut offset = 0;
            while offset < n {
                let take = (n - offset).min(config.max_bucket_elements - bucket.len());
                for k in offset..offset + take {
                    bucket.push(value.as_ref().map_or(0., |v| v[k] * coefficient));
                }
                pending.push((*id, offset, take));
                offset += take;
                if bucket.len() == config.max_bucket_elements {
                    flush(&mut context, &mut bucket, &mut pending, &mut arrays)?;
                    gradient_buckets = checked_add(gradient_buckets, 1)?;
                }
            }
        }
        if !bucket.is_empty() {
            flush(&mut context, &mut bucket, &mut pending, &mut arrays)?;
            gradient_buckets = checked_add(gradient_buckets, 1)?;
        }
        for (id, values) in arrays {
            let shape = &self.plan.validated.values[&id].shape;
            let value = Tensor::from_f64(values, shape)?;
            finite(&value, &id)?;
            gradients.insert(id, Some(value));
        }
        let global = Window {
            loss: local.loss,
            count: total_count,
            max_weight: max,
            scaled_weight_sum: sum,
            mean_loss,
            reverse_passes: total_reverse,
            peak_tape_nodes: peak,
            extra_work,
            gradients,
        };
        let (parameters, slots, report) = self.candidate_commit(&global, cancellation)?;
        context.vote_commit()?;
        let calls = context.calls;
        self.parameters = parameters;
        self.slots = slots;
        self.step = report.step;
        self.window = None;
        Ok(DistributedStep {
            update: report,
            distributed: DistributedStatistics {
                rank: rank_id,
                world_size: world,
                snapshot_verified_bytes: snapshot.len(),
                gradient_elements,
                gradient_buckets,
                collective_calls: calls,
            },
        })
    }
}
