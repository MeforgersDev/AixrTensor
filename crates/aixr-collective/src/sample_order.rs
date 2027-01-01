//! Deterministic global sample ordering for data-parallel training, with no
//! duplicated padding examples. Every rank can reconstruct the same bounded
//! epoch/cursor plan without exchanging the data itself. A batch can have
//! zero work on one or more ranks; its global count always remains exact.
use crate::{Error, Result};
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplerConfig {
    pub rows: usize,
    pub global_batch_size: usize,
    pub seed: u64,
    pub shuffle: bool,
}
#[derive(Debug, Clone, Copy)]
pub struct SamplerLimits {
    pub max_rows: usize,
    pub max_world_size: usize,
    pub max_batch_size: usize,
    pub max_steps: u64,
}
impl Default for SamplerLimits {
    fn default() -> Self {
        Self {
            max_rows: 10_000_000,
            max_world_size: 128,
            max_batch_size: 1_000_000,
            max_steps: u64::MAX,
        }
    }
}
impl SamplerConfig {
    fn validate(self, limits: SamplerLimits) -> Result<()> {
        if self.rows == 0 || self.global_batch_size == 0 {
            return Err(Error::Invalid("sampler nonzero dataset/batch"));
        }
        if self.rows > limits.max_rows || self.global_batch_size > limits.max_batch_size {
            return Err(Error::Limit("sampler dataset/batch"));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SamplerCheckpoint {
    pub config: SamplerConfig,
    pub epoch: u64,
    pub cursor: usize,
    /// Number of committed batches, not the count of prepare attempts.
    pub committed_steps: u64,
    /// Noncryptographic checksum of exact epoch order, for mismatch detection.
    pub order_checksum: u64,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalBatch {
    config: SamplerConfig,
    epoch: u64,
    cursor: usize,
    committed_steps: u64,
    order_checksum: u64,
    world: usize,
    ids: Vec<usize>,
}
impl GlobalBatch {
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn offset(&self) -> usize {
        self.cursor
    }
    pub fn world_size(&self) -> usize {
        self.world
    }
    pub fn step(&self) -> u64 {
        self.committed_steps
    }
    pub fn ids(&self) -> &[usize] {
        &self.ids
    }
    pub fn global_samples(&self) -> usize {
        self.ids.len()
    }
    pub fn rank_range(&self, rank: usize) -> Result<Range<usize>> {
        if rank >= self.world {
            return Err(Error::Invalid("sampler rank id"));
        }
        // Equal contiguous lengths, earlier ranks own at most one extra.
        let q = self.ids.len() / self.world;
        let r = self.ids.len() % self.world;
        let start = rank
            .checked_mul(q)
            .and_then(|x| x.checked_add(rank.min(r)))
            .ok_or(Error::Overflow)?;
        let end = start
            .checked_add(q + usize::from(rank < r))
            .ok_or(Error::Overflow)?;
        Ok(start..end)
    }
    pub fn rank_ids(&self, rank: usize) -> Result<&[usize]> {
        Ok(&self.ids[self.rank_range(rank)?])
    }
    pub fn rank_sample_count(&self, rank: usize) -> Result<usize> {
        Ok(self.rank_range(rank)?.len())
    }
    /// A local mean contributes this fraction to the exact global batch mean.
    /// More robust distributed optimizers should transmit sum and count
    /// instead of rounded pre-weighted local means.
    pub fn rank_weight(&self, rank: usize) -> Result<f64> {
        Ok(self.rank_sample_count(rank)? as f64 / self.global_samples() as f64)
    }
}
#[derive(Debug)]
pub struct GlobalSampler {
    config: SamplerConfig,
    limits: SamplerLimits,
    epoch: u64,
    cursor: usize,
    committed_steps: u64,
    order: Vec<usize>,
    order_checksum: u64,
}
struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, upper: u64) -> u64 {
        // Rejection sampling removes modulo bias.
        let threshold = upper.wrapping_neg() % upper;
        loop {
            let v = self.next();
            if v >= threshold {
                return v % upper;
            }
        }
    }
}
fn epoch_order(config: SamplerConfig, epoch: u64) -> Result<Vec<usize>> {
    let mut order = Vec::new();
    order
        .try_reserve_exact(config.rows)
        .map_err(|_| Error::Limit("sampler epoch order allocation"))?;
    order.extend(0..config.rows);
    if config.shuffle {
        let mut rng = SplitMix(config.seed ^ epoch.wrapping_mul(0xd2b74407b1ce6e93));
        for i in (1..order.len()).rev() {
            let upper = u64::try_from(i)
                .map_err(|_| Error::Overflow)?
                .checked_add(1)
                .ok_or(Error::Overflow)?;
            let j = usize::try_from(rng.below(upper)).map_err(|_| Error::Overflow)?;
            order.swap(i, j);
        }
    }
    Ok(order)
}
fn order_checksum(order: &[usize]) -> u64 {
    order.iter().fold(0xcbf29ce484222325u64, |mut h, &x| {
        // Stable across 32-bit/64-bit hosts.
        for b in (x as u64).to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        h
    })
}
impl GlobalSampler {
    pub fn new(config: SamplerConfig, limits: SamplerLimits) -> Result<Self> {
        config.validate(limits)?;
        let order = epoch_order(config, 0)?;
        let order_checksum = order_checksum(&order);
        Ok(Self {
            config,
            limits,
            epoch: 0,
            cursor: 0,
            committed_steps: 0,
            order,
            order_checksum,
        })
    }
    pub fn checkpoint(&self) -> SamplerCheckpoint {
        SamplerCheckpoint {
            config: self.config,
            epoch: self.epoch,
            cursor: self.cursor,
            committed_steps: self.committed_steps,
            order_checksum: self.order_checksum,
        }
    }
    pub fn restore(checkpoint: SamplerCheckpoint, limits: SamplerLimits) -> Result<Self> {
        let c = checkpoint.config;
        c.validate(limits)?;
        if checkpoint.cursor >= c.rows
            || !checkpoint.cursor.is_multiple_of(c.global_batch_size)
            || checkpoint.committed_steps > limits.max_steps
        {
            return Err(Error::Invalid("sampler checkpoint cursor/steps"));
        }
        let steps_per_epoch =
            u64::try_from(c.rows.div_ceil(c.global_batch_size)).map_err(|_| Error::Overflow)?;
        let expected = checkpoint
            .epoch
            .checked_mul(steps_per_epoch)
            .and_then(|x| x.checked_add((checkpoint.cursor / c.global_batch_size) as u64))
            .ok_or(Error::Overflow)?;
        if expected != checkpoint.committed_steps {
            return Err(Error::Mismatch);
        }
        let order = epoch_order(c, checkpoint.epoch)?;
        let checksum = order_checksum(&order);
        if checksum != checkpoint.order_checksum {
            return Err(Error::Mismatch);
        }
        Ok(Self {
            config: c,
            limits,
            epoch: checkpoint.epoch,
            cursor: checkpoint.cursor,
            committed_steps: expected,
            order,
            order_checksum: checksum,
        })
    }
    /// Prepare without advancing the dataset cursor. The world size can
    /// change between committed batches (including after restore).
    pub fn prepare(&self, world: usize) -> Result<GlobalBatch> {
        if world == 0 || world > self.limits.max_world_size {
            return Err(Error::Limit("sampler world size"));
        }
        if self.committed_steps >= self.limits.max_steps {
            return Err(Error::Limit("sampler steps"));
        }
        let end = self
            .cursor
            .saturating_add(self.config.global_batch_size)
            .min(self.config.rows);
        let n = end - self.cursor;
        let mut ids = Vec::new();
        ids.try_reserve_exact(n)
            .map_err(|_| Error::Limit("sampler batch allocation"))?;
        ids.extend_from_slice(&self.order[self.cursor..end]);
        Ok(GlobalBatch {
            config: self.config,
            epoch: self.epoch,
            cursor: self.cursor,
            committed_steps: self.committed_steps,
            order_checksum: self.order_checksum,
            world,
            ids,
        })
    }
    /// Commit only after the caller's globally successful optimizer update
    /// (or an explicitly accepted no-op batch). Stale/replayed plans reject
    /// without cursor changes. Epoch reshuffle is constructed before commit.
    pub fn commit(&mut self, batch: &GlobalBatch) -> Result<SamplerCheckpoint> {
        if batch.config != self.config
            || batch.epoch != self.epoch
            || batch.cursor != self.cursor
            || batch.committed_steps != self.committed_steps
            || batch.order_checksum != self.order_checksum
            || batch.world == 0
            || batch.world > self.limits.max_world_size
        {
            return Err(Error::Mismatch);
        }
        let end = self
            .cursor
            .saturating_add(self.config.global_batch_size)
            .min(self.config.rows);
        if batch.ids != self.order[self.cursor..end] {
            return Err(Error::Mismatch);
        }
        let step = self.committed_steps.checked_add(1).ok_or(Error::Overflow)?;
        if step > self.limits.max_steps {
            return Err(Error::Limit("sampler steps"));
        }
        if end == self.config.rows {
            let epoch = self.epoch.checked_add(1).ok_or(Error::Overflow)?;
            let order = epoch_order(self.config, epoch)?;
            let checksum = order_checksum(&order);
            self.order = order;
            self.order_checksum = checksum;
            self.epoch = epoch;
            self.cursor = 0;
        } else {
            self.cursor = end;
        }
        self.committed_steps = step;
        Ok(self.checkpoint())
    }
}
