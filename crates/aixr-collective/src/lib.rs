//! Actual in-process CPU collectives across independent rank threads.
//! The generation protocol permits at most one collective in flight per
//! group. It never waits for another rank while holding the compute lock;
//! cancellation or timeout terminally poisons the group, avoiding stale
//! values from a previous generation. No network, GPU, process transport
//! or distributed performance claim is made by this implementation.
mod compute;
mod expert;
pub mod spmd;
pub use expert::{
    execute_expert_parallel, ExpertLimits, ExpertOutput, ExpertPlacement, ExpertRankInput,
    ExpertRankStats, ExpertReplica, ExpertRoute, ExpertWeights, RoutedExpert,
};
pub mod elastic_checkpoint;
mod fsdp;
pub mod fsdp_model;
mod optimizer_offload;
mod packed_optimizer;
pub mod pipeline_training;
pub mod tensor_parallel;
pub use optimizer_offload::{
    reopen_offload_generation, OffloadLimits, OffloadStats, OffloadTicket, OffloadUpdate,
    OptimizerOffload, OptimizerTier,
};
pub use packed_optimizer::{
    PackedAlgorithm, PackedGradient, PackedMemoryPlan, PackedOptimizer, PackedOptimizerLimits,
    PackedParameter, PackedStep, PackedStepOptions, PackedTensorInfo,
};
mod gradient_buckets;
mod gradient_consensus;
pub use fsdp::{
    load_fsdp_checkpoint, reshard_layer, save_fsdp_checkpoint, FsdpConfig, FsdpLayer, FsdpLimits,
    FsdpMemory, FsdpShard, FsdpStep,
};
pub use gradient_buckets::{
    BucketLimits, BucketOutcome, BucketPlan, BucketStats, GradientSlot, ReadyBuckets,
};
mod sample_order;
mod zero_adam;
pub use sample_order::{
    GlobalBatch, GlobalSampler, SamplerCheckpoint, SamplerConfig, SamplerLimits,
};
pub use zero_adam::{
    Partition, ZeroAdam, ZeroAdamConfig, ZeroLimits, ZeroMemory, ZeroStage, ZeroStep,
    ZeroStepMetrics,
};
mod loopback;
pub use gradient_consensus::{
    global_gradient_clip, sharded_sgd_step, ClipConsensus, DynamicLossScaler, GradientClip,
    GradientConsensus, ShardedSgdConfig, ShardedStep,
};
mod point_to_point;
use aixr_core::Tensor;
pub use loopback::{LoopbackConfig, LoopbackCoordinator, LoopbackRank, LoopbackStatistics};
pub use point_to_point::{
    PeerGroup, PeerLimits, PeerRank, PeerStats, ReceiptStatus, Received, SendReceipt,
};
use std::{
    fmt,
    sync::{Arc, Condvar, Mutex, MutexGuard},
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduction {
    Sum,
    Product,
    Minimum,
    Maximum,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    AllReduce(Reduction),
    AllGather { axis: usize },
    ReduceScatter { axis: usize, reduction: Reduction },
    Broadcast { root: usize },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_world_size: usize,
    /// Logical input bytes across all ranks in a generation.
    pub max_input_bytes: usize,
    /// Sum of each input handle's backing buffer size, conservatively
    /// counted even when two input views share physical storage.
    pub max_retained_input_bytes: usize,
    /// Logical result bytes summed across ranks; not physical RSS.
    pub max_output_bytes: usize,
    /// Aggregate scalar-work units, including input/output finite checks.
    pub max_work: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_world_size: 64,
            max_input_bytes: 256 * 1024 * 1024,
            max_retained_input_bytes: 256 * 1024 * 1024,
            max_output_bytes: 256 * 1024 * 1024,
            max_work: 128 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Invalid(&'static str),
    Limit(&'static str),
    Overflow,
    Timeout,
    Cancelled,
    RankDropped(usize),
    Mismatch,
    NonFinite,
    Native(aixr_core::Error),
    Poisoned,
    Transport(String),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(s) => write!(f, "collective invalid: {s}"),
            Self::Limit(s) => write!(f, "collective limit: {s}"),
            Self::Overflow => f.write_str("collective size overflow"),
            Self::Timeout => f.write_str("collective timeout"),
            Self::Cancelled => f.write_str("collective cancelled"),
            Self::RankDropped(r) => write!(f, "collective rank {r} dropped"),
            Self::Mismatch => f.write_str("collective rank operation or tensor metadata mismatch"),
            Self::NonFinite => f.write_str("collective nonfinite input or result"),
            Self::Native(e) => e.fmt(f),
            Self::Poisoned => f.write_str("collective lock poisoned"),
            Self::Transport(e) => write!(f, "collective transport: {e}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<aixr_core::Error> for Error {
    fn from(e: aixr_core::Error) -> Self {
        Self::Native(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Statistics {
    pub generation: u64,
    pub world_size: usize,
    pub input_bytes: usize,
    pub retained_input_handle_bytes: usize,
    pub aggregate_output_logical_bytes: usize,
    pub logical_work: usize,
}
#[derive(Debug)]
pub struct Completed {
    pub tensor: Tensor,
    pub statistics: Statistics,
}
#[derive(Debug)]
struct Submission {
    operation: Operation,
    input: Option<Tensor>,
}
#[derive(Debug)]
struct Generation {
    sequence: u64,
    inputs: Vec<Option<Submission>>,
    operation: Option<Operation>,
    input_bytes: usize,
    retained: usize,
    submitted: usize,
    earliest_deadline: Option<Instant>,
    results: Option<Vec<Option<Tensor>>>,
    statistics: Option<Statistics>,
    remaining: usize,
}
impl Generation {
    fn new(sequence: u64, world: usize) -> Self {
        Self {
            sequence,
            inputs: (0..world).map(|_| None).collect(),
            operation: None,
            input_bytes: 0,
            retained: 0,
            submitted: 0,
            earliest_deadline: None,
            results: None,
            statistics: None,
            remaining: world,
        }
    }
}
#[derive(Debug)]
struct State {
    generation: Generation,
    terminal: Option<Error>,
    dropped: Vec<bool>,
}
#[derive(Debug)]
struct Inner {
    world: usize,
    limits: Limits,
    state: Mutex<State>,
    changed: Condvar,
}
impl Inner {
    fn lock(&self) -> Result<MutexGuard<'_, State>> {
        self.state.lock().map_err(|_| Error::Poisoned)
    }
    fn abort(&self, state: &mut State, error: Error) -> Error {
        if state.terminal.is_none() {
            state.terminal = Some(error);
            // Release uncommitted submissions. A fully published generation
            // remains committed for every rank even if a later cancellation
            // or fast-rank next-generation timeout poisons the group.
            state.generation.inputs.clear();
        }
        self.changed.notify_all();
        state.terminal.clone().expect("terminal error set")
    }
    fn wait<'a>(
        &self,
        mut state: MutexGuard<'a, State>,
        deadline: Instant,
    ) -> Result<MutexGuard<'a, State>> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(self.abort(&mut state, Error::Timeout));
        }
        let (state, _) = self
            .changed
            .wait_timeout(state, remaining)
            .map_err(|_| Error::Poisoned)?;
        Ok(state)
    }
}
/// Group control is cloneable, rank identities are not. A control handle
/// can abort all outstanding and future operations. A rank cannot submit
/// two collectives without first consuming the previous generation result.
#[derive(Debug, Clone)]
pub struct CpuGroup {
    inner: Arc<Inner>,
}
#[derive(Debug)]
pub struct Rank {
    inner: Arc<Inner>,
    id: usize,
    sequence: u64,
}
impl CpuGroup {
    pub fn new(world: usize, limits: Limits) -> Result<(Self, Vec<Rank>)> {
        // A hard implementation cap bounds metadata even if caller raises
        // its configurable limit to usize::MAX.
        if world == 0 || world > limits.max_world_size || world > 4096 {
            return Err(Error::Limit("world size"));
        }
        let inner = Arc::new(Inner {
            world,
            limits,
            state: Mutex::new(State {
                generation: Generation::new(0, world),
                terminal: None,
                dropped: vec![false; world],
            }),
            changed: Condvar::new(),
        });
        let ranks = (0..world)
            .map(|id| Rank {
                inner: inner.clone(),
                id,
                sequence: 0,
            })
            .collect();
        Ok((Self { inner }, ranks))
    }
    pub fn world_size(&self) -> usize {
        self.inner.world
    }
    pub fn cancel(&self) -> Result<()> {
        let mut state = self.inner.lock()?;
        self.inner.abort(&mut state, Error::Cancelled);
        Ok(())
    }
    pub fn terminal_error(&self) -> Result<Option<Error>> {
        Ok(self.inner.lock()?.terminal.clone())
    }
}
impl Rank {
    pub fn id(&self) -> usize {
        self.id
    }
    pub fn world_size(&self) -> usize {
        self.inner.world
    }
    /// Abort the entire group when local application work fails before a collective commit.
    pub fn cancel_group(&self) -> Result<()> {
        let mut state = self.inner.lock()?;
        self.inner.abort(&mut state, Error::Cancelled);
        Ok(())
    }
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
    pub fn all_reduce(
        &mut self,
        reduction: Reduction,
        input: Tensor,
        timeout: Duration,
    ) -> Result<Completed> {
        self.collective(Operation::AllReduce(reduction), Some(input), timeout)
    }
    pub fn all_gather(
        &mut self,
        axis: usize,
        input: Tensor,
        timeout: Duration,
    ) -> Result<Completed> {
        self.collective(Operation::AllGather { axis }, Some(input), timeout)
    }
    pub fn reduce_scatter(
        &mut self,
        axis: usize,
        reduction: Reduction,
        input: Tensor,
        timeout: Duration,
    ) -> Result<Completed> {
        self.collective(
            Operation::ReduceScatter { axis, reduction },
            Some(input),
            timeout,
        )
    }
    /// Only the designated root supplies an input; other ranks pass None.
    pub fn broadcast(
        &mut self,
        root: usize,
        input: Option<Tensor>,
        timeout: Duration,
    ) -> Result<Completed> {
        self.collective(Operation::Broadcast { root }, input, timeout)
    }
    pub fn collective(
        &mut self,
        operation: Operation,
        input: Option<Tensor>,
        timeout: Duration,
    ) -> Result<Completed> {
        let inner = self.inner.clone();
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            let mut state = inner.lock()?;
            return Err(inner.abort(&mut state, Error::Invalid("timeout range")));
        };
        let mut state = inner.lock()?;
        // Wait for every preceding result to be consumed. A fast rank can
        // start its next call without confusing pending older generations.
        loop {
            if let Some(e) = state.terminal.clone() {
                return Err(e);
            }
            if let Some(rank) = state.dropped.iter().position(|&v| v) {
                return Err(inner.abort(&mut state, Error::RankDropped(rank)));
            }
            if Instant::now() >= deadline {
                return Err(inner.abort(&mut state, Error::Timeout));
            }
            if state.generation.sequence == self.sequence {
                break;
            }
            if state.generation.sequence > self.sequence {
                return Err(inner.abort(&mut state, Error::Mismatch));
            }
            state = inner.wait(state, deadline)?;
        }
        let expected_input = match operation {
            Operation::Broadcast { root } if root >= inner.world => {
                return Err(inner.abort(&mut state, Error::Invalid("broadcast root")))
            }
            Operation::Broadcast { root } => self.id == root,
            _ => true,
        };
        if expected_input != input.is_some() {
            return Err(inner.abort(&mut state, Error::Invalid("rank input presence")));
        }
        if state.generation.operation.is_some_and(|op| op != operation) {
            return Err(inner.abort(&mut state, Error::Mismatch));
        }
        if state.generation.inputs[self.id].is_some() {
            return Err(inner.abort(&mut state, Error::Mismatch));
        }
        let charge = || -> Result<(usize, usize)> {
            let (bytes, retained) = match &input {
                Some(t) => (
                    mul(t.numel(), t.dtype().size_bytes())?,
                    mul(t.storage_len(), t.dtype().size_bytes())?,
                ),
                None => (0, 0),
            };
            let bytes = add(state.generation.input_bytes, bytes)?;
            let retained = add(state.generation.retained, retained)?;
            if bytes > inner.limits.max_input_bytes {
                return Err(Error::Limit("collective input bytes"));
            }
            if retained > inner.limits.max_retained_input_bytes {
                return Err(Error::Limit("retained input handles"));
            }
            Ok((bytes, retained))
        };
        let (bytes, retained) = match charge() {
            Ok(v) => v,
            Err(e) => return Err(inner.abort(&mut state, e)),
        };
        if self.sequence == u64::MAX {
            return Err(inner.abort(&mut state, Error::Overflow));
        }
        let g = &mut state.generation;
        g.operation = Some(operation);
        g.input_bytes = bytes;
        g.retained = retained;
        g.inputs[self.id] = Some(Submission { operation, input });
        g.submitted += 1;
        g.earliest_deadline = Some(
            g.earliest_deadline
                .map_or(deadline, |old| old.min(deadline)),
        );
        if g.submitted == inner.world {
            let submitted = std::mem::take(&mut g.inputs);
            let seq = g.sequence;
            let commit_deadline = g.earliest_deadline.expect("at least one submitter");
            drop(state);
            // The last arriving rank computes with real native tensor ops.
            // While compute runs, other ranks can time out and abort; the
            // result is then discarded, never published after group poison.
            let result =
                compute::execute(submitted, seq, inner.world, inner.limits, bytes, retained);
            state = inner.lock()?;
            if let Some(e) = state.terminal.clone() {
                return Err(e);
            }
            if Instant::now() >= commit_deadline {
                return Err(inner.abort(&mut state, Error::Timeout));
            }
            match result {
                Ok((outputs, statistics)) => {
                    state.generation.results = Some(outputs.into_iter().map(Some).collect());
                    state.generation.statistics = Some(statistics);
                    inner.changed.notify_all();
                }
                Err(e) => return Err(inner.abort(&mut state, e)),
            }
        }
        loop {
            if let Some(results) = state.generation.results.as_mut() {
                let tensor = results[self.id].take().expect("rank result exactly once");
                let statistics = state
                    .generation
                    .statistics
                    .expect("completed generation statistics");
                let Some(next) = self.sequence.checked_add(1) else {
                    return Err(inner.abort(&mut state, Error::Overflow));
                };
                self.sequence = next;
                state.generation.remaining -= 1;
                if state.generation.remaining == 0 {
                    state.generation = Generation::new(next, inner.world);
                    inner.changed.notify_all();
                }
                return Ok(Completed { tensor, statistics });
            }
            if let Some(e) = state.terminal.clone() {
                return Err(e);
            }
            if Instant::now() >= deadline {
                return Err(inner.abort(&mut state, Error::Timeout));
            }
            state = inner.wait(state, deadline)?;
        }
    }
}
impl Drop for Rank {
    fn drop(&mut self) {
        let Ok(mut state) = self.inner.lock() else {
            return;
        };
        state.dropped[self.id] = true;
        // Do not invalidate results already published for other ranks in
        // this generation when a fast rank drops after consuming its own.
        if state.generation.results.is_none() && state.generation.submitted != 0 {
            self.inner.abort(&mut state, Error::RankDropped(self.id));
        }
        self.inner.changed.notify_all();
    }
}
