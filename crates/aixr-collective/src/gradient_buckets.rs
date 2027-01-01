//! Fixed-order gradient-ready reductions on a background CPU transport
//! thread. Tied contributors sum locally; unused contributions are explicit
//! zeros. Results are held privately until a final all-rank overflow vote.
use crate::{Error, LoopbackRank, Reduction, Result};
use std::{
    sync::{
        mpsc::{self, Receiver, SyncSender},
        Arc, Condvar, Mutex,
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GradientSlot {
    pub elements: usize,
    pub contributors: usize,
}
#[derive(Clone, Copy, Debug)]
pub struct BucketLimits {
    pub max_slots: usize,
    pub max_elements: usize,
    pub max_contributors: usize,
    pub max_bucket_elements: usize,
    pub queue_depth: usize,
}
impl Default for BucketLimits {
    fn default() -> Self {
        Self {
            max_slots: 4096,
            max_elements: 4_000_000,
            max_contributors: 4096,
            max_bucket_elements: 64_000,
            queue_depth: 2,
        }
    }
}
#[derive(Clone, Debug)]
pub struct BucketPlan {
    slots: Vec<GradientSlot>,
    bucket_ranges: Vec<std::ops::Range<usize>>,
    offsets: Vec<usize>,
    total: usize,
    signature: u64,
}
impl BucketPlan {
    /// A parameter never spans buckets; reject a too-large slot instead of
    /// silently exceeding the requested memory/traffic bound.
    pub fn new(slots: Vec<GradientSlot>, limits: BucketLimits) -> Result<Self> {
        if slots.is_empty()
            || slots.len() > limits.max_slots
            || limits.queue_depth == 0
            || limits.max_bucket_elements == 0
        {
            return Err(Error::Invalid("gradient bucket limits"));
        }
        let mut ranges = Vec::new();
        let mut offsets = Vec::with_capacity(slots.len() + 1);
        offsets.push(0usize);
        let mut total = 0usize;
        let mut contributors = 0usize;
        let mut previous = 0usize;
        let mut current = 0usize;
        let mut signature = 0xcbf29ce484222325u64;
        let mut word = |x: usize| {
            for b in (x as u64).to_le_bytes() {
                signature = (signature ^ u64::from(b)).wrapping_mul(0x100000001b3);
            }
        };
        word(slots.len());
        word(limits.max_bucket_elements);
        for (i, s) in slots.iter().enumerate() {
            if s.elements == 0 || s.contributors == 0 || s.elements > limits.max_bucket_elements {
                return Err(Error::Invalid("gradient slot geometry"));
            }
            contributors = contributors
                .checked_add(s.contributors)
                .ok_or(Error::Overflow)?;
            total = total.checked_add(s.elements).ok_or(Error::Overflow)?;
            if total > limits.max_elements || contributors > limits.max_contributors {
                return Err(Error::Limit("gradient bucket plan"));
            }
            if current.checked_add(s.elements).ok_or(Error::Overflow)? > limits.max_bucket_elements
            {
                ranges.push(previous..i);
                previous = i;
                current = 0;
            }
            current += s.elements;
            offsets.push(total);
            word(s.elements);
            word(s.contributors);
        }
        ranges.push(previous..slots.len());
        Ok(Self {
            slots,
            bucket_ranges: ranges,
            offsets,
            total,
            signature,
        })
    }
    pub fn bucket_count(&self) -> usize {
        self.bucket_ranges.len()
    }
    pub fn slots(&self) -> &[GradientSlot] {
        &self.slots
    }
    fn elements(&self, b: usize) -> std::ops::Range<usize> {
        let r = &self.bucket_ranges[b];
        self.offsets[r.start]..self.offsets[r.end]
    }
}
#[derive(Clone, Debug, PartialEq)]
pub enum BucketOutcome {
    Ready {
        global_samples: u64,
        mean_gradients: Vec<Vec<f64>>,
    },
    EmptyBatch,
    SkippedOverflow,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BucketStats {
    pub completed: usize,
    pub sent_elements: usize,
    pub received_elements: usize,
}
#[derive(Default)]
struct Progress {
    stats: BucketStats,
    terminal: bool,
}
type Shared = Arc<(Mutex<Progress>, Condvar)>;
enum Command {
    Begin(u64),
    Bucket(usize, Vec<f64>),
    Finish,
}
pub struct ReadyBuckets {
    plan: BucketPlan,
    tx: Option<SyncSender<Command>>,
    worker: Option<JoinHandle<Result<(LoopbackRank, BucketOutcome)>>>,
    progress: Shared,
    sums: Vec<f64>,
    seen: Vec<Vec<bool>>,
    next: usize,
    accumulated_samples: u64,
    started: bool,
    sync_samples: u64,
}
fn worker_loop(
    mut rank: LoopbackRank,
    plan: BucketPlan,
    rx: Receiver<Command>,
    shared: &Shared,
    timeout: Duration,
) -> Result<(LoopbackRank, BucketOutcome)> {
    let run = (|| -> Result<BucketOutcome> {
        let Command::Begin(local_samples) = rx.recv().map_err(|_| Error::Cancelled)? else {
            return Err(Error::Mismatch);
        };
        let world = rank.world_size() as u64;
        // Exact words and signed max consensus detect mismatched per-rank plans.
        let mut fields = vec![f64::from(local_samples > (1u64 << 53) / world)];
        for word in [
            plan.signature & 0xffffffff,
            plan.signature >> 32,
            plan.total as u64,
            plan.bucket_count() as u64,
        ] {
            let x = word as f64;
            fields.extend([x, -x]);
        }
        let agreement = rank.all_reduce(Reduction::Maximum, &fields, timeout)?;
        if agreement.len() != fields.len()
            || agreement[0] != 0.
            || agreement[1..]
                .as_chunks::<2>()
                .0
                .iter()
                .any(|p| p[0] != -p[1])
        {
            return Err(Error::Mismatch);
        }
        let samples = rank.all_reduce(Reduction::Sum, &[local_samples as f64], timeout)?;
        if samples.len() != 1
            || samples[0] < 0.
            || samples[0] > (1u64 << 53) as f64
            || samples[0].fract() != 0.
        {
            return Err(Error::Mismatch);
        }
        let total = samples[0] as u64;
        let mut overflow = false;
        let mut gradients = Vec::with_capacity(plan.slots.len());
        for index in 0..plan.bucket_count() {
            let Command::Bucket(i, mut values) = rx.recv().map_err(|_| Error::Cancelled)? else {
                return Err(Error::Mismatch);
            };
            if i != index || values.len() != plan.elements(index).len() {
                return Err(Error::Mismatch);
            }
            let bad = values.iter().any(|x| !x.is_finite());
            let vote = rank.all_reduce(Reduction::Maximum, &[f64::from(bad)], timeout)?;
            if vote.as_slice() != [0.] && vote.as_slice() != [1.] {
                return Err(Error::Mismatch);
            }
            overflow |= vote[0] != 0.;
            if overflow || total == 0 {
                values.fill(0.);
            } else {
                for x in &mut values {
                    *x /= total as f64;
                }
            }
            let reduced = rank.all_reduce(Reduction::Sum, &values, timeout)?;
            if reduced.len() != values.len() {
                return Err(Error::Mismatch);
            }
            overflow |= reduced.iter().any(|x| !x.is_finite());
            let mut cursor = 0;
            for slot in &plan.slots[plan.bucket_ranges[index].clone()] {
                gradients.push(reduced[cursor..cursor + slot.elements].to_vec());
                cursor += slot.elements;
            }
            let mut progress = shared.0.lock().map_err(|_| Error::Poisoned)?;
            progress.stats.completed += 1;
            progress.stats.sent_elements += values.len();
            progress.stats.received_elements += reduced.len();
            shared.1.notify_all();
        }
        if !matches!(rx.recv().map_err(|_| Error::Cancelled)?, Command::Finish) {
            return Err(Error::Mismatch);
        }
        let vote = rank.all_reduce(Reduction::Maximum, &[f64::from(overflow)], timeout)?;
        if vote.as_slice() == [1.] {
            Ok(BucketOutcome::SkippedOverflow)
        } else if vote.as_slice() != [0.] {
            Err(Error::Mismatch)
        } else if total == 0 {
            Ok(BucketOutcome::EmptyBatch)
        } else {
            Ok(BucketOutcome::Ready {
                global_samples: total,
                mean_gradients: gradients,
            })
        }
    })();
    if run.is_err() {
        let _ = rank.cancel_group();
    }
    run.map(|out| (rank, out))
}
impl ReadyBuckets {
    pub fn new(
        rank: LoopbackRank,
        plan: BucketPlan,
        limits: BucketLimits,
        timeout: Duration,
    ) -> Result<Self> {
        if limits.queue_depth == 0
            || plan.total > limits.max_elements
            || plan.slots.len() > limits.max_slots
            || plan
                .bucket_ranges
                .iter()
                .any(|r| plan.offsets[r.end] - plan.offsets[r.start] > limits.max_bucket_elements)
            || plan
                .slots
                .iter()
                .try_fold(0usize, |a, s| a.checked_add(s.contributors))
                .ok_or(Error::Overflow)?
                > limits.max_contributors
        {
            return Err(Error::Limit("bucket session limits"));
        }
        let (tx, rx) = mpsc::sync_channel(limits.queue_depth);
        let progress = Arc::new((Mutex::new(Progress::default()), Condvar::new()));
        let shared = progress.clone();
        let p = plan.clone();
        let worker = std::thread::spawn(move || {
            let r = worker_loop(rank, p, rx, &shared, timeout);
            if let Ok(mut s) = shared.0.lock() {
                s.terminal = true;
                shared.1.notify_all();
            }
            r
        });
        let sums = vec![0.; plan.total];
        let seen = plan
            .slots
            .iter()
            .map(|s| vec![false; s.contributors])
            .collect();
        Ok(Self {
            plan,
            tx: Some(tx),
            worker: Some(worker),
            progress,
            sums,
            seen,
            next: 0,
            accumulated_samples: 0,
            started: false,
            sync_samples: 0,
        })
    }
    fn send(&self, c: Command) -> Result<()> {
        self.tx
            .as_ref()
            .ok_or(Error::Cancelled)?
            .send(c)
            .map_err(|_| Error::Cancelled)
    }
    /// No-sync microbatch: accumulate complete local parameter-gradient sums.
    /// No network operation happens until synchronized backward starts.
    pub fn accumulate_no_sync(&mut self, gradients: &[Vec<f64>], samples: u64) -> Result<()> {
        if self.started
            || gradients.len() != self.plan.slots.len()
            || gradients
                .iter()
                .zip(&self.plan.slots)
                .any(|(g, s)| g.len() != s.elements)
            || (samples == 0 && gradients.iter().flatten().any(|x| *x != 0.))
        {
            return Err(Error::Invalid("no-sync gradient"));
        }
        let count = self
            .accumulated_samples
            .checked_add(samples)
            .ok_or(Error::Overflow)?;
        for (dst, &src) in self.sums.iter_mut().zip(gradients.iter().flatten()) {
            *dst += src;
        }
        self.accumulated_samples = count;
        Ok(())
    }
    pub fn start_sync(&mut self, samples: u64) -> Result<()> {
        if self.started {
            return Err(Error::Mismatch);
        }
        let total = self
            .accumulated_samples
            .checked_add(samples)
            .ok_or(Error::Overflow)?;
        self.send(Command::Begin(total))?;
        self.started = true;
        self.sync_samples = samples;
        Ok(())
    }
    /// One producer contribution, or explicit unused producer (None).
    /// Canonical order is enforced by the worker launch cursor, not local
    /// backward order; tied parameter contributions sum before readiness.
    pub fn contribute(
        &mut self,
        slot: usize,
        producer: usize,
        gradient: Option<&[f64]>,
    ) -> Result<()> {
        if !self.started
            || slot >= self.plan.slots.len()
            || producer >= self.plan.slots[slot].contributors
            || self.seen[slot][producer]
            || gradient.is_some_and(|g| {
                g.len() != self.plan.slots[slot].elements
                    || (self.sync_samples == 0 && g.iter().any(|x| *x != 0.))
            })
        {
            return Err(Error::Invalid("gradient contribution"));
        }
        let range = self.plan.offsets[slot]..self.plan.offsets[slot + 1];
        if let Some(g) = gradient {
            for (dst, &v) in self.sums[range].iter_mut().zip(g) {
                *dst += v;
            }
        }
        self.seen[slot][producer] = true;
        while self.next < self.plan.bucket_count()
            && self.plan.bucket_ranges[self.next]
                .clone()
                .all(|s| self.seen[s].iter().all(|x| *x))
        {
            let values = self.sums[self.plan.elements(self.next)].to_vec();
            self.send(Command::Bucket(self.next, values))?;
            self.next += 1;
        }
        Ok(())
    }
    /// Wait for actual completed reductions, without exposing partial result.
    /// Useful for scheduling independent backward work and diagnostics.
    pub fn wait_completed(&self, buckets: usize, timeout: Duration) -> Result<bool> {
        if buckets > self.plan.bucket_count() {
            return Err(Error::Invalid("bucket count"));
        }
        let deadline = Instant::now().checked_add(timeout).ok_or(Error::Overflow)?;
        let mut p = self.progress.0.lock().map_err(|_| Error::Poisoned)?;
        loop {
            if p.stats.completed >= buckets {
                return Ok(true);
            }
            if p.terminal {
                return Err(Error::Cancelled);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(false);
            }
            let (next, _) = self
                .progress
                .1
                .wait_timeout(p, left)
                .map_err(|_| Error::Poisoned)?;
            p = next;
        }
    }
    pub fn stats(&self) -> Result<BucketStats> {
        Ok(self.progress.0.lock().map_err(|_| Error::Poisoned)?.stats)
    }
    pub fn finish(mut self) -> Result<(LoopbackRank, BucketOutcome, BucketStats)> {
        if !self.started || self.next != self.plan.bucket_count() {
            return Err(Error::Invalid("incomplete gradient buckets"));
        }
        self.send(Command::Finish)?;
        drop(self.tx.take());
        let (rank, out) = self
            .worker
            .take()
            .ok_or(Error::Cancelled)?
            .join()
            .map_err(|_| Error::Cancelled)??;
        Ok((rank, out, self.stats()?))
    }
    /// Cancel incomplete local backward and join the worker. A peer blocked in
    /// an earlier native collective drains via the configured transport timeout.
    pub fn cancel(mut self) {
        drop(self.tx.take());
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
impl Drop for ReadyBuckets {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}
