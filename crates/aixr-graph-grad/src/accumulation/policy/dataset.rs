//! Bounded deterministic streaming graph-batch adapter. Sources provide
//! immutable, indexed static-shape microbatches, so a window can actually
//! be prefetched from an on-demand reader and replayed after overflow or
//! checkpoint restore. The adapter introduces no background reader thread.
use super::*;
use std::collections::VecDeque;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchSample {
    pub feed: TensorSet,
    pub weight: f64,
}
/// The source must return identical samples for the same index and
/// fingerprint throughout its lifetime. Reader failures propagate; the
/// trainer does not advance its cursor. External source implementers are
/// responsible for bounding their own parsing/allocation before returning.
pub trait BatchSource {
    fn sample_count(&self) -> usize;
    fn fingerprint(&self) -> u64;
    fn read(&mut self, index: usize) -> Result<BatchSample>;
}
fn hash_more(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
    }
    hash
}
const BASIS: u64 = 0xcbf29ce484222325;
#[derive(Debug)]
pub struct InMemorySource {
    samples: Vec<BatchSample>,
    fingerprint: u64,
}
impl InMemorySource {
    pub fn new(samples: Vec<BatchSample>) -> Result<Self> {
        let mut fingerprint = BASIS;
        fingerprint = hash_more(fingerprint, &(samples.len() as u64).to_le_bytes());
        for sample in &samples {
            fingerprint = hash_more(fingerprint, &sample.weight.to_bits().to_le_bytes());
            // Canonical BTreeMap/serde field order; raw numeric values and
            // shape metadata are included, not inferred from sample count.
            let bytes = serde_json::to_vec(&sample.feed)?;
            fingerprint = hash_more(fingerprint, &(bytes.len() as u64).to_le_bytes());
            fingerprint = hash_more(fingerprint, &bytes);
        }
        Ok(Self {
            samples,
            fingerprint,
        })
    }
}
impl BatchSource for InMemorySource {
    fn sample_count(&self) -> usize {
        self.samples.len()
    }
    fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
    fn read(&mut self, index: usize) -> Result<BatchSample> {
        self.samples
            .get(index)
            .cloned()
            .ok_or_else(|| invalid("sample index out of range"))
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailPolicy {
    Keep,
    Drop,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatasetConfig {
    pub microbatches_per_update: usize,
    pub shuffle_seed: Option<u64>,
    pub tail: TailPolicy,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DatasetLimits {
    pub max_samples: usize,
    pub max_prefetch_windows: usize,
    /// Retained logical tensor data bytes (scalar encoding as graph dtype),
    /// not Vec capacity or process RSS. Includes all prefetched windows.
    pub max_prefetch_payload_bytes: usize,
}
impl Default for DatasetLimits {
    fn default() -> Self {
        Self {
            max_samples: 1_048_576,
            max_prefetch_windows: 2,
            max_prefetch_payload_bytes: 64 * 1024 * 1024,
        }
    }
}
#[derive(Debug)]
struct Window {
    end: usize,
    indices: Vec<usize>,
    samples: Vec<BatchSample>,
    payload_bytes: usize,
}
#[derive(Debug)]
pub struct DatasetStep {
    pub epoch: u64,
    pub start: usize,
    pub end: usize,
    pub sample_indices: Vec<usize>,
    pub cursor_advanced: bool,
    pub outcome: ManagedStep,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DatasetMetrics {
    pub samples: usize,
    pub weighted_mean_loss: f64,
}
#[derive(Debug)]
pub struct DatasetTrainer<S> {
    trainer: ManagedTrainer,
    source: S,
    config: DatasetConfig,
    limits: DatasetLimits,
    identity: u64,
    sample_count: usize,
    initial_steps: u64,
    epoch: u64,
    cursor: usize,
    order: Vec<usize>,
    prefetched: VecDeque<Window>,
    prefetch_bytes: usize,
}
fn validate_config(
    config: DatasetConfig,
    limits: DatasetLimits,
    count: usize,
    training: AccumulationLimits,
) -> Result<()> {
    if count == 0 || count > limits.max_samples {
        return Err(Error::Limit("dataset sample count"));
    }
    if config.microbatches_per_update == 0
        || config.microbatches_per_update > training.max_microbatches
    {
        return Err(Error::Limit("dataset microbatch window"));
    }
    if limits.max_prefetch_windows == 0 {
        return Err(Error::Limit("dataset prefetch windows"));
    }
    if config.tail == TailPolicy::Drop && count < config.microbatches_per_update {
        return Err(invalid("dropped tail would leave no training window"));
    }
    Ok(())
}
pub(crate) fn epoch_end(count: usize, config: DatasetConfig) -> usize {
    match config.tail {
        TailPolicy::Keep => count,
        TailPolicy::Drop => count - count % config.microbatches_per_update,
    }
}
// SplitMix64 is explicit and stable across platform/Rust releases.
fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
pub(crate) fn order(n: usize, config: DatasetConfig, epoch: u64) -> Result<Vec<usize>> {
    let mut v = reserve(n)?;
    v.extend(0..n);
    if let Some(seed) = config.shuffle_seed {
        let mut state = seed ^ epoch.wrapping_mul(0xd1342543de82ef95);
        for i in (1..n).rev() {
            let bound = (i + 1) as u64;
            // Rejection threshold removes modulo bias.
            let threshold = bound.wrapping_neg() % bound;
            let index = loop {
                let r = random(&mut state);
                if r >= threshold {
                    break (r % bound) as usize;
                }
            };
            v.swap(i, index);
        }
    }
    Ok(v)
}
fn validate_sample(trainer: &ManagedTrainer, sample: &BatchSample) -> Result<usize> {
    if !sample.weight.is_finite() || sample.weight <= 0. {
        return Err(invalid("dataset sample weight must be finite and positive"));
    }
    trainer.inner.plan.validate_feed(&sample.feed)?;
    let expected = trainer
        .inner
        .plan
        .graph
        .inputs
        .iter()
        .filter(|i| i.data.is_none() && !trainer.inner.plan.trainable.contains(&i.id))
        .count();
    if sample.feed.len() != expected
        || sample
            .feed
            .keys()
            .any(|id| trainer.inner.plan.trainable.contains(id))
    {
        return Err(invalid("dataset sample requires exact external feeds"));
    }
    sample.feed.values().try_fold(0usize, |sum, t| {
        checked_add(sum, checked_mul(t.data.len(), t.dtype.byte_size())?)
    })
}
impl<S: BatchSource> DatasetTrainer<S> {
    pub fn new(
        trainer: ManagedTrainer,
        source: S,
        config: DatasetConfig,
        limits: DatasetLimits,
    ) -> Result<Self> {
        let sample_count = source.sample_count();
        validate_config(config, limits, sample_count, trainer.inner.limits)?;
        let identity = source.fingerprint();
        let order = order(sample_count, config, 0)?;
        let initial_steps = trainer.steps();
        Ok(Self {
            trainer,
            source,
            config,
            limits,
            identity,
            sample_count,
            initial_steps,
            epoch: 0,
            cursor: 0,
            order,
            prefetched: VecDeque::new(),
            prefetch_bytes: 0,
        })
    }
    pub fn trainer(&self) -> &ManagedTrainer {
        &self.trainer
    }
    pub fn position(&self) -> (u64, usize) {
        (self.epoch, self.cursor)
    }
    pub fn prefetched_windows(&self) -> usize {
        self.prefetched.len()
    }
    pub fn prefetched_payload_bytes(&self) -> usize {
        self.prefetch_bytes
    }
    fn verify_source(&self) -> Result<()> {
        if self.source.fingerprint() != self.identity
            || self.source.sample_count() != self.sample_count
        {
            return Err(invalid("dataset source changed"));
        }
        Ok(())
    }
    fn next_epoch_if_needed(&mut self) -> Result<Option<Vec<usize>>> {
        if self.cursor == epoch_end(self.sample_count, self.config) {
            let epoch = self.epoch.checked_add(1).ok_or(Error::Overflow)?;
            let order = order(self.sample_count, self.config, epoch)?;
            self.epoch = epoch;
            self.cursor = 0;
            let previous = std::mem::replace(&mut self.order, order);
            self.prefetched.clear();
            self.prefetch_bytes = 0;
            return Ok(Some(previous));
        }
        Ok(None)
    }
    /// Load actual samples, not just indices; stop at the byte/window cap.
    /// If one window itself cannot fit, fail rather than silently use fewer
    /// microbatches and alter the logical loss objective.
    fn fill(&mut self, cancellation: &TrainingCancellation) -> Result<()> {
        let mut start = self.prefetched.back().map_or(self.cursor, |w| w.end);
        let end = epoch_end(self.sample_count, self.config);
        while start < end && self.prefetched.len() < self.limits.max_prefetch_windows {
            cancellation.check()?;
            let stop = start
                .saturating_add(self.config.microbatches_per_update)
                .min(end);
            let indices = self.order[start..stop].to_vec();
            let mut samples = reserve(indices.len())?;
            let mut bytes = 0;
            for &index in &indices {
                cancellation.check()?;
                let sample = self.source.read(index)?;
                bytes = checked_add(bytes, validate_sample(&self.trainer, &sample)?)?;
                if bytes > self.limits.max_prefetch_payload_bytes {
                    if !self.prefetched.is_empty() {
                        return Ok(());
                    }
                    return Err(Error::Limit("single dataset window bytes"));
                }
                if checked_add(bytes, self.prefetch_bytes)? > self.limits.max_prefetch_payload_bytes
                {
                    // Previously prefetched windows remain usable. The next
                    // window is loaded again after they have been consumed.
                    return Ok(());
                }
                samples.push(sample);
            }
            self.prefetch_bytes = checked_add(self.prefetch_bytes, bytes)?;
            self.prefetched.push_back(Window {
                end: stop,
                indices,
                samples,
                payload_bytes: bytes,
            });
            start = stop;
        }
        Ok(())
    }
    pub fn step(&mut self, loss: &str, cancellation: &TrainingCancellation) -> Result<DatasetStep> {
        cancellation.check()?;
        self.verify_source()?;
        let previous = self.next_epoch_if_needed()?;
        let result = self.step_current(loss, cancellation);
        // An error or overflow at an epoch boundary leaves the serialized
        // cursor at the preceding completed epoch. An overflow may update
        // the scaler, but never consumes a data window.
        if let Some(previous) = previous
            && !result.as_ref().is_ok_and(|s| s.cursor_advanced)
        {
            self.epoch -= 1;
            self.cursor = epoch_end(self.sample_count, self.config);
            self.order = previous;
            self.prefetched.clear();
            self.prefetch_bytes = 0;
        }
        result
    }
    fn step_current(
        &mut self,
        loss: &str,
        cancellation: &TrainingCancellation,
    ) -> Result<DatasetStep> {
        self.fill(cancellation)?;
        self.verify_source()?;
        let w = self
            .prefetched
            .front()
            .ok_or_else(|| invalid("no prefetched dataset window"))?;
        let batches: Vec<_> = w
            .samples
            .iter()
            .map(|s| Microbatch {
                feed: &s.feed,
                weight: s.weight,
            })
            .collect();
        let start = self.cursor;
        let end = w.end;
        let sample_indices = w.indices.clone();
        let outcome = self.trainer.step(&batches, loss, cancellation)?;
        let cursor_advanced = matches!(outcome, ManagedStep::Committed { .. });
        if cursor_advanced {
            let consumed = self.prefetched.pop_front().expect("front window");
            self.prefetch_bytes -= consumed.payload_bytes;
            self.cursor = end;
        }
        Ok(DatasetStep {
            epoch: self.epoch,
            start,
            end,
            sample_indices,
            cursor_advanced,
            outcome,
        })
    }
    /// Actual weighted validation over another bounded source, without
    /// optimizer updates or training cursor changes.
    pub fn validate<V: BatchSource>(
        &self,
        source: &mut V,
        loss: &str,
        max_samples: usize,
        cancellation: &TrainingCancellation,
    ) -> Result<DatasetMetrics> {
        let count = source.sample_count();
        if count == 0 || count > max_samples || count > self.limits.max_samples {
            return Err(Error::Limit("validation sample count"));
        }
        let identity = source.fingerprint();
        let mut mean = 0.;
        let mut peak = 0.0_f64;
        let mut scaled_sum = 0.;
        for i in 0..count {
            cancellation.check()?;
            let sample = source.read(i)?;
            if validate_sample(&self.trainer, &sample)? > self.limits.max_prefetch_payload_bytes {
                return Err(Error::Limit("validation sample bytes"));
            }
            let run = self.trainer.forward(&sample.feed)?;
            let loss = run.output(loss)?;
            if !loss.shape().is_empty() {
                return Err(invalid("validation loss must be scalar"));
            }
            let value = finite_scalar(loss.to_vec_f64()?[0], "validation loss")?;
            let w = sample.weight;
            if w > peak {
                scaled_sum *= peak / w;
                peak = w;
            }
            let weight = w / peak;
            if weight == 0. {
                return Err(invalid("validation weight ratio underflow"));
            }
            let total = scaled_sum + weight;
            mean = finite_scalar(
                mean * (scaled_sum / total) + value * (weight / total),
                "validation weighted mean",
            )?;
            scaled_sum = total;
        }
        if source.fingerprint() != identity || source.sample_count() != count {
            return Err(invalid("validation source changed"));
        }
        Ok(DatasetMetrics {
            samples: count,
            weighted_mean_loss: mean,
        })
    }
    /// The source itself/prefetched feeds are not serialized. Stable source
    /// identity, sampler version/seed, epoch and next cursor are sufficient
    /// to reconstruct the same ordered window lazily.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.verify_source()?;
        let nested = self.trainer.to_bytes()?;
        let length = checked_add(checked_add(DATASET_HEADER, 8)?, nested.len())?;
        if length > self.trainer.inner.plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("dataset checkpoint bytes"));
        }
        let mut bytes = reserve(length)?;
        bytes.extend_from_slice(b"AXDATA01");
        for field in [
            self.identity,
            self.sample_count as u64,
            self.epoch,
            self.cursor as u64,
            self.config.microbatches_per_update as u64,
            u64::from(self.config.shuffle_seed.is_some()),
            self.config.shuffle_seed.unwrap_or(0),
            u64::from(self.config.tail == TailPolicy::Drop),
            nested.len() as u64,
            self.initial_steps,
        ] {
            bytes.extend_from_slice(&field.to_le_bytes());
        }
        bytes.extend_from_slice(&nested);
        let checksum = hash_more(BASIS, &bytes);
        bytes.extend_from_slice(&checksum.to_le_bytes());
        Ok(bytes)
    }
    pub fn from_bytes(
        plan: GraphGrad,
        source: S,
        bytes: &[u8],
        training_limits: AccumulationLimits,
        dataset_limits: DatasetLimits,
        max_compact_bytes: usize,
    ) -> Result<Self> {
        if bytes.len() > plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("dataset checkpoint bytes"));
        }
        if bytes.len() < DATASET_HEADER + 8 || &bytes[..8] != b"AXDATA01" {
            return Err(Error::Corrupt("dataset checkpoint header"));
        }
        let end = bytes.len() - 8;
        if u64::from_le_bytes(bytes[end..].try_into().expect("checksum bytes"))
            != hash_more(BASIS, &bytes[..end])
        {
            return Err(Error::Corrupt("dataset checkpoint checksum"));
        }
        let field = |i: usize| {
            u64::from_le_bytes(
                bytes[8 + i * 8..16 + i * 8]
                    .try_into()
                    .expect("header field"),
            )
        };
        let usize_field = |i| usize::try_from(field(i)).map_err(|_| Error::Overflow);
        let count = usize_field(1)?;
        if source.fingerprint() != field(0) || source.sample_count() != count {
            return Err(Error::Corrupt("dataset source identity"));
        }
        let epoch = field(2);
        let cursor = usize_field(3)?;
        let config = DatasetConfig {
            microbatches_per_update: usize_field(4)?,
            shuffle_seed: match field(5) {
                0 if field(6) == 0 => None,
                1 => Some(field(6)),
                _ => return Err(Error::Corrupt("dataset shuffle mode")),
            },
            tail: match field(7) {
                0 => TailPolicy::Keep,
                1 => TailPolicy::Drop,
                _ => return Err(Error::Corrupt("dataset tail policy")),
            },
        };
        validate_config(config, dataset_limits, count, training_limits)?;
        let epoch_end = epoch_end(count, config);
        if cursor > epoch_end
            || (cursor != epoch_end && cursor % config.microbatches_per_update != 0)
        {
            return Err(Error::Corrupt("dataset cursor alignment"));
        }
        if checked_add(DATASET_HEADER, usize_field(8)?)? != end {
            return Err(Error::Corrupt("dataset payload length"));
        }
        let trainer = ManagedTrainer::from_bytes(
            plan,
            &bytes[DATASET_HEADER..end],
            training_limits,
            max_compact_bytes,
        )?;
        // Each committed logical update consumes exactly one window.
        // Validate cursor/epoch jointly against the nested optimizer step
        // counter even if a corrupted header has a recomputed checksum.
        let batch = config.microbatches_per_update;
        let windows_per_epoch =
            u64::try_from(epoch_end.div_ceil(batch)).map_err(|_| Error::Overflow)?;
        let windows_in_epoch =
            u64::try_from(cursor.div_ceil(batch)).map_err(|_| Error::Overflow)?;
        let committed = epoch
            .checked_mul(windows_per_epoch)
            .and_then(|n| n.checked_add(windows_in_epoch))
            .and_then(|n| n.checked_add(field(9)))
            .ok_or(Error::Overflow)?;
        if committed != trainer.steps() {
            return Err(Error::Corrupt("dataset cursor and optimizer steps differ"));
        }
        let mut result = Self::new(trainer, source, config, dataset_limits)?;
        result.initial_steps = field(9);
        result.epoch = epoch;
        result.cursor = cursor;
        result.order = order(count, config, epoch)?;
        Ok(result)
    }
}
const DATASET_HEADER: usize = 8 + 10 * 8;

mod file;
pub use file::{JsonLinesLimits, JsonLinesSource};
