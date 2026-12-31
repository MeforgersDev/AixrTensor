//! Indexed streaming for resumable incremental training. The cursor tracks
//! committed samples; the pending window's count identifies already consumed
//! samples. No raw feeds are serialized or retained. Shuffle order is rebuilt
//! from a deterministic epoch/seed and immutable source fingerprint.
use super::*;
use crate::accumulation::policy::dataset::{epoch_end, order};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowDatasetProgress {
    pub epoch: u64,
    pub committed_cursor: usize,
    pub pending_samples: usize,
    pub window_target: usize,
    pub epoch_end: usize,
}
#[derive(Debug)]
pub struct WindowDatasetUpdate {
    pub epoch: u64,
    pub start: usize,
    pub end: usize,
    pub sample_indices: Vec<usize>,
    pub update: AccumulatedStep,
}
#[derive(Debug)]
pub struct WindowDatasetTrainer<S> {
    trainer: WindowTrainer,
    source: S,
    config: DatasetConfig,
    limits: DatasetLimits,
    fingerprint: u64,
    count: usize,
    initial_steps: u64,
    loss: String,
    epoch: u64,
    cursor: usize,
    order: Vec<usize>,
}
fn validate(
    config: DatasetConfig,
    limits: DatasetLimits,
    count: usize,
    train: AccumulationLimits,
) -> Result<()> {
    if count == 0 || count > limits.max_samples {
        return Err(Error::Limit("window dataset samples"));
    }
    if config.microbatches_per_update == 0
        || config.microbatches_per_update > train.max_microbatches
    {
        return Err(Error::Limit("window dataset batch width"));
    }
    if limits.max_prefetch_windows == 0 || limits.max_prefetch_payload_bytes == 0 {
        return Err(Error::Limit("window dataset sample bytes"));
    }
    if epoch_end(count, config) == 0 {
        return Err(invalid("no dataset window after tail policy"));
    }
    Ok(())
}
fn config_words(config: DatasetConfig) -> Result<[u64; 4]> {
    Ok([
        u64::try_from(config.microbatches_per_update).map_err(|_| Error::Overflow)?,
        u64::from(config.shuffle_seed.is_some()),
        config.shuffle_seed.unwrap_or(0),
        if config.tail == TailPolicy::Keep {
            0
        } else {
            1
        },
    ])
}
fn sample_payload(sample: &BatchSample) -> Result<usize> {
    if !sample.weight.is_finite() || sample.weight <= 0. {
        return Err(invalid("positive sample loss weight required"));
    }
    sample.feed.values().try_fold(0usize, |n, v| {
        checked_add(n, checked_mul(v.data.len(), v.dtype.byte_size())?)
    })
}
impl<S: BatchSource> WindowDatasetTrainer<S> {
    pub fn new(
        trainer: WindowTrainer,
        source: S,
        loss: &str,
        config: DatasetConfig,
        limits: DatasetLimits,
    ) -> Result<Self> {
        if trainer.progress().is_some() {
            return Err(invalid("new dataset requires idle window trainer"));
        }
        trainer.check_loss(loss)?;
        let (count, fingerprint) = (source.sample_count(), source.fingerprint());
        validate(config, limits, count, trainer.config.limits)?;
        let order = order(count, config, 0)?;
        let initial_steps = trainer.steps();
        Ok(Self {
            trainer,
            source,
            config,
            limits,
            count,
            fingerprint,
            initial_steps,
            loss: loss.to_owned(),
            epoch: 0,
            cursor: 0,
            order,
        })
    }
    pub fn trainer(&self) -> &WindowTrainer {
        &self.trainer
    }
    pub fn into_parts(self) -> (WindowTrainer, S) {
        (self.trainer, self.source)
    }
    fn check_source(&self) -> Result<()> {
        if self.source.sample_count() != self.count || self.source.fingerprint() != self.fingerprint
        {
            return Err(invalid("window dataset source changed"));
        }
        Ok(())
    }
    pub fn progress(&self) -> WindowDatasetProgress {
        let end = epoch_end(self.count, self.config);
        WindowDatasetProgress {
            epoch: self.epoch,
            committed_cursor: self.cursor,
            pending_samples: self.trainer.progress().map_or(0, |p| p.microbatches),
            window_target: (end - self.cursor).min(self.config.microbatches_per_update),
            epoch_end: end,
        }
    }
    /// Read at most one real indexed sample. Failure does not move either
    /// cursor or pending count; the caller can resume after fixing the
    /// source or cancellation without re-reading earlier microbatches.
    pub fn append_next(
        &mut self,
        cancellation: &TrainingCancellation,
    ) -> Result<Option<WindowProgress>> {
        cancellation.check()?;
        self.check_source()?;
        let progress = self.progress();
        if progress.pending_samples == progress.window_target {
            return Ok(None);
        }
        let index = self.order[checked_add(self.cursor, progress.pending_samples)?];
        let sample = self.source.read(index)?;
        self.check_source()?;
        if sample_payload(&sample)? > self.limits.max_prefetch_payload_bytes {
            return Err(Error::Limit("dataset sample payload"));
        }
        let started = self.trainer.progress().is_none();
        if started {
            self.trainer.begin(&self.loss)?;
        }
        let result = self
            .trainer
            .append(&sample.feed, sample.weight, cancellation);
        if result.is_err() && started {
            self.trainer.abort();
        }
        result.map(Some)
    }
    pub fn commit_window(
        &mut self,
        cancellation: &TrainingCancellation,
    ) -> Result<WindowDatasetUpdate> {
        cancellation.check()?;
        self.check_source()?;
        let progress = self.progress();
        if progress.window_target == 0 || progress.pending_samples != progress.window_target {
            return Err(invalid("dataset window not ready to commit"));
        }
        let end = checked_add(self.cursor, progress.window_target)?;
        let indices = self.order[self.cursor..end].to_vec();
        let start = self.cursor;
        let update = self.trainer.commit(cancellation)?;
        self.cursor = end;
        Ok(WindowDatasetUpdate {
            epoch: self.epoch,
            start,
            end,
            sample_indices: indices,
            update,
        })
    }
    /// Complete the remaining portion of a pending window, then commit.
    /// Returns None only at the current epoch end. Caller explicitly starts
    /// the next epoch; a Drop tail is never silently sampled.
    pub fn step_window(
        &mut self,
        cancellation: &TrainingCancellation,
    ) -> Result<Option<WindowDatasetUpdate>> {
        if self.progress().window_target == 0 {
            return Ok(None);
        }
        while self.append_next(cancellation)?.is_some() {}
        self.commit_window(cancellation).map(Some)
    }
    pub fn advance_epoch(&mut self) -> Result<()> {
        self.check_source()?;
        if self.cursor != epoch_end(self.count, self.config) || self.trainer.progress().is_some() {
            return Err(invalid("dataset epoch not drained"));
        }
        let next = self.epoch.checked_add(1).ok_or(Error::Overflow)?;
        let order = order(self.count, self.config, next)?;
        self.epoch = next;
        self.cursor = 0;
        self.order = order;
        Ok(())
    }
}
const MAGIC: &[u8; 8] = b"AXWDATA1";
const HEADER: usize = 8 + 8 * 11;
fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}
impl<S: BatchSource> WindowDatasetTrainer<S> {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.check_source()?;
        let inner = self.trainer.to_bytes()?;
        let length = checked_add(HEADER, checked_add(inner.len(), 8)?)?;
        if length > self.trainer.plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("window dataset checkpoint bytes"));
        }
        let loss = self
            .trainer
            .plan
            .graph
            .outputs
            .iter()
            .position(|id| id == &self.loss)
            .ok_or_else(|| invalid("dataset loss output"))?;
        let mut out = reserve(length)?;
        out.extend_from_slice(MAGIC);
        for value in config_words(self.config)? {
            out.extend_from_slice(&value.to_le_bytes());
        }
        for value in [
            self.fingerprint,
            u64::try_from(self.count).map_err(|_| Error::Overflow)?,
            self.initial_steps,
            self.epoch,
            u64::try_from(self.cursor).map_err(|_| Error::Overflow)?,
            u64::try_from(loss).map_err(|_| Error::Overflow)?,
            u64::try_from(inner.len()).map_err(|_| Error::Overflow)?,
        ] {
            out.extend_from_slice(&value.to_le_bytes());
        }
        debug_assert_eq!(out.len(), HEADER);
        out.extend_from_slice(&inner);
        let check = checksum(&out);
        out.extend_from_slice(&check.to_le_bytes());
        Ok(out)
    }
    /// Validate source identity, exact replay order, group state, committed
    /// step/cursor consistency and pending sample count before resuming.
    pub fn from_bytes(
        plan: GraphGrad,
        config: WindowConfig,
        source: S,
        dataset: DatasetConfig,
        limits: DatasetLimits,
        bytes: &[u8],
    ) -> Result<Self> {
        validate(dataset, limits, source.sample_count(), config.limits)?;
        if bytes.len() > plan.limits.max_checkpoint_bytes {
            return Err(Error::Limit("window dataset checkpoint bytes"));
        }
        if bytes.len() < HEADER + 8 || &bytes[..8] != MAGIC {
            return Err(Error::Corrupt("window dataset header"));
        }
        let end = bytes.len() - 8;
        let check = u64::from_le_bytes(bytes[end..].try_into().expect("eight bytes"));
        if check != checksum(&bytes[..end]) {
            return Err(Error::Corrupt("window dataset checksum"));
        }
        let word = |i: usize| {
            u64::from_le_bytes(
                bytes[8 + i * 8..16 + i * 8]
                    .try_into()
                    .expect("checked header word"),
            )
        };
        if config_words(dataset)?
            .iter()
            .enumerate()
            .any(|(i, w)| word(i) != *w)
        {
            return Err(Error::Corrupt("window dataset configuration"));
        }
        let count = usize::try_from(word(5)).map_err(|_| Error::Overflow)?;
        let fingerprint = word(4);
        if source.sample_count() != count || source.fingerprint() != fingerprint {
            return Err(Error::Corrupt("window dataset source"));
        }
        let initial_steps = word(6);
        let epoch = word(7);
        let cursor = usize::try_from(word(8)).map_err(|_| Error::Overflow)?;
        let loss_index = usize::try_from(word(9)).map_err(|_| Error::Overflow)?;
        let loss = plan
            .graph
            .outputs
            .get(loss_index)
            .ok_or(Error::Corrupt("window dataset loss index"))?
            .clone();
        let len = usize::try_from(word(10)).map_err(|_| Error::Overflow)?;
        if checked_add(HEADER, len)? != end {
            return Err(Error::Corrupt("window dataset payload length"));
        }
        let trainer = WindowTrainer::from_bytes(plan, config, &bytes[HEADER..end])?;
        trainer.check_loss(&loss)?;
        let epoch_end = epoch_end(count, dataset);
        let width = dataset.microbatches_per_update;
        if cursor > epoch_end || (cursor != epoch_end && !cursor.is_multiple_of(width)) {
            return Err(Error::Corrupt("window dataset cursor"));
        }
        let per_epoch = u64::try_from(epoch_end.div_ceil(width)).map_err(|_| Error::Overflow)?;
        let current = u64::try_from(cursor.div_ceil(width)).map_err(|_| Error::Overflow)?;
        let expected = initial_steps
            .checked_add(epoch.checked_mul(per_epoch).ok_or(Error::Overflow)?)
            .and_then(|v| v.checked_add(current))
            .ok_or(Error::Overflow)?;
        if trainer.steps() != expected {
            return Err(Error::Corrupt("window dataset committed step mismatch"));
        }
        if let Some(w) = &trainer.window
            && (cursor == epoch_end || w.loss != loss || w.count > (epoch_end - cursor).min(width))
        {
            return Err(Error::Corrupt("window dataset pending count/loss mismatch"));
        }
        let order = order(count, dataset, epoch)?;
        Ok(Self {
            trainer,
            source,
            config: dataset,
            limits,
            count,
            fingerprint,
            initial_steps,
            loss,
            epoch,
            cursor,
            order,
        })
    }
}
