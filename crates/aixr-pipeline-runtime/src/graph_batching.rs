//! A bounded, explicit-clock compatible-graph deadline batcher. Real leading
//! batch dimension specialization, one native provider execution for a wave;
//! not a sequential loop over the requests. Unsupported lifting is rejected.
use crate::owned_layout::OwnedTensor;
use crate::typed_provider::{Feeds, Policy, ProviderLimits, RunTrace, Session};
use crate::{bad, ext, Result};
use aixr_typed_graph as tg;
use std::{
    collections::{BTreeMap, VecDeque},
    time::{Duration, Instant},
};

#[derive(Debug, Clone, Copy)]
pub struct BatchConfig {
    pub max_batch: usize,
    pub max_pending: usize,
    pub max_pending_bytes: usize,
    pub max_wait: Duration,
}
#[derive(Debug)]
struct Pending {
    id: u64,
    arrival: Instant,
    deadline: Instant,
    data: tg::BinaryTensorSet,
    bytes: usize,
    cancel: tg::CancellationToken,
}
#[derive(Debug)]
pub enum RequestResult {
    Completed(tg::BinaryTensorSet),
    Cancelled,
    Expired,
    Failed(String),
}
#[derive(Debug)]
pub struct Wave {
    pub results: BTreeMap<u64, RequestResult>,
    pub attempted_requests: usize,
    pub executed_requests: usize,
    pub wall_time: Duration,
    /// Logical queued input bytes, not a physical device transfer count.
    pub gathered_bytes: usize,
    pub scattered_bytes: usize,
    pub trace: Option<RunTrace>,
}
pub struct GraphBatcher<'a> {
    session: &'a Session,
    graph: tg::Graph,
    validated: tg::ValidatedGraph,
    policy: Policy,
    limits: ProviderLimits,
    cfg: BatchConfig,
    queue: VecDeque<Pending>,
    pending_bytes: usize,
    next: u64,
    last_clock: Option<Instant>,
}
fn leading(n: usize, shape: &[usize]) -> Vec<usize> {
    let mut s = Vec::with_capacity(shape.len() + 1);
    s.push(n);
    s.extend_from_slice(shape);
    s
}
fn duplicate_data(d: &tg::Data, n: usize) -> Result<tg::Data> {
    macro_rules! dup {
        ($x:expr,$variant:ident) => {{
            let cap = $x
                .len()
                .checked_mul(n)
                .ok_or_else(|| bad("constant batch overflow"))?;
            let mut a = Vec::new();
            a.try_reserve_exact(cap).map_err(ext)?;
            for _ in 0..n {
                a.extend_from_slice($x);
            }
            tg::Data::$variant(a)
        }};
    }
    Ok(match d {
        tg::Data::F32(x) => dup!(x, F32),
        tg::Data::F64(x) => dup!(x, F64),
        tg::Data::I32(x) => dup!(x, I32),
        tg::Data::I64(x) => dup!(x, I64),
        tg::Data::U8(x) => dup!(x, U8),
        tg::Data::Bool(x) => dup!(x, Bool),
    })
}
fn shift(a: usize) -> Result<usize> {
    a.checked_add(1).ok_or_else(|| bad("axis overflow"))
}
fn axes_shift(a: &[usize]) -> Result<Vec<usize>> {
    a.iter().map(|v| shift(*v)).collect()
}
/// Change every original tensor shape S to [N,S...]. Broadcast operations
/// with unlike ranks are explicitly rejected rather than allowing the leading
/// request axis to accidentally participate in broadcasting.
pub fn lift_graph(g: &tg::Graph, n: usize, l: &tg::Limits) -> Result<tg::Graph> {
    if n == 0 || n > 256 {
        return Err(bad("invalid batch size"));
    }
    let original = tg::validate(g, l).map_err(ext)?;
    if original
        .total_logical_bytes()
        .checked_mul(n)
        .is_none_or(|b| b > l.max_logical_bytes)
    {
        return Err(bad("batch logical byte cap"));
    }
    let mut graph = g.clone();
    for i in &mut graph.inputs {
        i.shape = leading(n, &i.shape);
        if let Some(d) = &i.constant {
            i.constant = Some(duplicate_data(d, n)?);
        }
    }
    use tg::Op::*;
    for node in &mut graph.nodes {
        let ranks = node
            .inputs
            .iter()
            .map(|x| original.values()[x].shape.len())
            .collect::<Vec<_>>();
        let equal = ranks.windows(2).all(|w| w[0] == w[1]);
        node.op = match &node.op {
            FloatBinary { .. }
            | IntegerBinary { .. }
            | Compare { .. }
            | Logical { .. }
            | Select
                if equal =>
            {
                node.op.clone()
            }
            FloatUnary { .. }
            | FloatPowI { .. }
            | FloatUnaryChain { .. }
            | FloatAssertFinite
            | IntegerUnary { .. }
            | Cast { .. }
            | Not => node.op.clone(),
            FloatMatmul | IntegerMatmul { .. }
                if equal && ranks.first().is_some_and(|r| *r >= 2) =>
            {
                node.op.clone()
            }
            FloatReduce { op, axis: Some(a) } => FloatReduce {
                op: *op,
                axis: Some(shift(*a)?),
            },
            IntegerReduce {
                op,
                axis: Some(a),
                overflow,
            } => IntegerReduce {
                op: *op,
                axis: Some(shift(*a)?),
                overflow: *overflow,
            },
            BoolReduce { op, axis: Some(a) } => BoolReduce {
                op: *op,
                axis: Some(shift(*a)?),
            },
            FloatReduceAxes { op, axes, keepdim } => FloatReduceAxes {
                op: *op,
                axes: axes_shift(axes)?,
                keepdim: *keepdim,
            },
            IntegerReduceAxes {
                op,
                axes,
                keepdim,
                overflow,
            } => IntegerReduceAxes {
                op: *op,
                axes: axes_shift(axes)?,
                keepdim: *keepdim,
                overflow: *overflow,
            },
            BoolReduceAxes { op, axes, keepdim } => BoolReduceAxes {
                op: *op,
                axes: axes_shift(axes)?,
                keepdim: *keepdim,
            },
            Concat { axis } => Concat {
                axis: shift(*axis)?,
            },
            Stack { axis } => Stack {
                axis: shift(*axis)?,
            },
            Slice {
                axis,
                start,
                end,
                step,
            } => Slice {
                axis: shift(*axis)?,
                start: *start,
                end: *end,
                step: *step,
            },
            Reshape { shape } => Reshape {
                shape: leading(n, shape),
            },
            Permute { axes } => {
                let mut a = vec![0];
                a.extend(axes_shift(axes)?);
                Permute { axes: a }
            }
            Broadcast { shape } if ranks.first() == Some(&shape.len()) => Broadcast {
                shape: leading(n, shape),
            },
            _ => return Err(bad("graph op has no proven request-axis lifting")),
        };
    }
    let lifted = tg::validate(&graph, l).map_err(ext)?;
    for (id, info) in original.values() {
        let li = &lifted.values()[id];
        if li.shape != leading(n, &info.shape) || li.dtype != info.dtype {
            return Err(bad("batch axis inference mismatch"));
        }
    }
    Ok(graph)
}
impl<'a> GraphBatcher<'a> {
    pub fn new(
        session: &'a Session,
        graph: tg::Graph,
        policy: Policy,
        limits: ProviderLimits,
        cfg: BatchConfig,
    ) -> Result<Self> {
        if cfg.max_batch == 0
            || cfg.max_batch > 256
            || cfg.max_pending < cfg.max_batch
            || cfg.max_pending > 4096
            || cfg.max_pending_bytes == 0
            || cfg.max_wait.is_zero()
        {
            return Err(bad("invalid graph batch limits"));
        }
        let validated = tg::validate(&graph, &limits.graph).map_err(ext)?;
        lift_graph(&graph, cfg.max_batch, &limits.graph)?;
        Ok(Self {
            session,
            graph,
            validated,
            policy,
            limits,
            cfg,
            queue: VecDeque::new(),
            pending_bytes: 0,
            next: 0,
            last_clock: None,
        })
    }
    fn clock(&mut self, now: Instant) -> Result<()> {
        if self.last_clock.is_some_and(|x| now < x) {
            return Err(bad("batch clock regressed"));
        }
        self.last_clock = Some(now);
        Ok(())
    }
    pub fn pending(&self) -> usize {
        self.queue.len()
    }
    pub fn pending_bytes(&self) -> usize {
        self.pending_bytes
    }
    /// Caller supplies a monotonic admission time and hard deadline. Queue
    /// admission is exact and does not allocate native tensors.
    pub fn admit(
        &mut self,
        now: Instant,
        deadline: Instant,
        data: tg::BinaryTensorSet,
        cancel: tg::CancellationToken,
    ) -> Result<u64> {
        self.clock(now)?;
        if deadline <= now || cancel.is_cancelled() || self.queue.len() >= self.cfg.max_pending {
            return Err(bad("expired/cancelled/full request"));
        }
        let expected = self
            .graph
            .inputs
            .iter()
            .filter(|x| x.constant.is_none())
            .count();
        if data.len() != expected {
            return Err(bad("wrong batch feed count"));
        }
        let mut bytes = 0usize;
        for i in self.graph.inputs.iter().filter(|x| x.constant.is_none()) {
            let v = data.get(&i.id).ok_or_else(|| bad("missing batch feed"))?;
            let shape = &self.validated.values()[&i.id];
            if v.shape != i.shape
                || v.dtype != i.dtype
                || v.bytes.len() != shape.logical_bytes
                || (v.dtype == tg::DType::Bool && v.bytes.iter().any(|b| *b > 1))
            {
                return Err(bad("incompatible batch feed"));
            }
            bytes = bytes
                .checked_add(v.bytes.len())
                .ok_or_else(|| bad("pending bytes overflow"))?;
        }
        let new_bytes = self
            .pending_bytes
            .checked_add(bytes)
            .ok_or_else(|| bad("pending bytes overflow"))?;
        if new_bytes > self.cfg.max_pending_bytes {
            return Err(bad("pending byte limit"));
        }
        let id = self.next;
        self.next = self
            .next
            .checked_add(1)
            .ok_or_else(|| bad("request id overflow"))?;
        self.pending_bytes = new_bytes;
        self.queue.push_back(Pending {
            id,
            arrival: now,
            deadline,
            data,
            bytes,
            cancel,
        });
        Ok(id)
    }
    pub fn next_flush(&self) -> Option<Instant> {
        self.queue
            .iter()
            .map(|p| {
                p.arrival
                    .checked_add(self.cfg.max_wait)
                    .unwrap_or(p.deadline)
                    .min(
                        p.deadline
                            .checked_sub(self.cfg.max_wait)
                            .unwrap_or(p.arrival)
                            .max(p.arrival),
                    )
            })
            .min()
    }
    /// Expired/cancelled queue entries are removed regardless of ready status.
    /// Full waves or oldest latency deadline flush immediately; no fixed-delay
    /// sleeps and no unbounded retention. Native operations are cooperative:
    /// a cancellation during the collective wave suppresses only that result.
    pub fn flush_ready(&mut self, now: Instant) -> Result<Option<Wave>> {
        self.clock(now)?;
        let mut results = BTreeMap::new();
        let mut kept = VecDeque::new();
        while let Some(p) = self.queue.pop_front() {
            let state = if p.cancel.is_cancelled() {
                Some(RequestResult::Cancelled)
            } else if now >= p.deadline {
                Some(RequestResult::Expired)
            } else {
                None
            };
            if let Some(state) = state {
                self.pending_bytes -= p.bytes;
                results.insert(p.id, state);
            } else {
                kept.push_back(p);
            }
        }
        self.queue = kept;
        let ready =
            self.queue.len() >= self.cfg.max_batch || self.next_flush().is_some_and(|t| now >= t);
        if !ready {
            return Ok((!results.is_empty()).then_some(Wave {
                results,
                attempted_requests: 0,
                executed_requests: 0,
                wall_time: Duration::ZERO,
                gathered_bytes: 0,
                scattered_bytes: 0,
                trace: None,
            }));
        }
        let number = self.queue.len().min(self.cfg.max_batch);
        let requests = self.queue.drain(..number).collect::<Vec<_>>();
        let gathered = requests.iter().map(|p| p.bytes).sum();
        self.pending_bytes -= gathered;
        let started = Instant::now();
        let execution = self.execute(&requests);
        let (trace, scattered) = match execution {
            Ok((output, trace, scattered)) => {
                for (p, data) in requests.iter().zip(output) {
                    let value = if p.cancel.is_cancelled() {
                        RequestResult::Cancelled
                    } else if Instant::now().max(now) >= p.deadline {
                        RequestResult::Expired
                    } else {
                        RequestResult::Completed(data)
                    };
                    results.insert(p.id, value);
                }
                (Some(trace), scattered)
            }
            Err(error) => {
                for p in &requests {
                    results.insert(
                        p.id,
                        if p.cancel.is_cancelled() {
                            RequestResult::Cancelled
                        } else {
                            RequestResult::Failed(error.to_string())
                        },
                    );
                }
                (None, 0)
            }
        };
        Ok(Some(Wave {
            results,
            attempted_requests: number,
            executed_requests: if trace.is_some() { number } else { 0 },
            wall_time: started.elapsed(),
            gathered_bytes: gathered,
            scattered_bytes: scattered,
            trace,
        }))
    }
    fn execute(
        &mut self,
        batch: &[Pending],
    ) -> Result<(Vec<tg::BinaryTensorSet>, RunTrace, usize)> {
        let n = batch.len();
        // The provider already owns a byte-bounded compiled-plan cache.
        // Do not retain another unbounded collection of repeated constants.
        let graph = lift_graph(&self.graph, n, &self.limits.graph)?;
        let mut feeds = Feeds::new();
        for i in self.graph.inputs.iter().filter(|x| x.constant.is_none()) {
            let single = self.validated.values()[&i.id].logical_bytes;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(
                    single
                        .checked_mul(n)
                        .ok_or_else(|| bad("batch input bytes overflow"))?,
                )
                .map_err(ext)?;
            for p in batch {
                bytes.extend_from_slice(&p.data[&i.id].bytes);
            }
            feeds.insert(
                i.id.clone(),
                OwnedTensor::host_binary(
                    tg::BinaryLiteral {
                        shape: leading(n, &i.shape),
                        dtype: i.dtype,
                        bytes,
                    },
                    &self.limits.layout,
                )?,
            );
        }
        let plan = self.session.compile(&graph, self.policy, &feeds)?;
        let output = self
            .session
            .execute(&plan, &feeds, &tg::CancellationToken::new())
            .map_err(ext)?;
        let mut split = vec![tg::BinaryTensorSet::new(); n];
        let mut total = 0usize;
        for id in &self.graph.outputs {
            let info = &self.validated.values()[id];
            let b = output
                .outputs
                .get(id)
                .ok_or_else(|| bad("batch missing output"))?;
            if b.dtype != info.dtype
                || b.shape != leading(n, &info.shape)
                || b.bytes.len()
                    != info
                        .logical_bytes
                        .checked_mul(n)
                        .ok_or_else(|| bad("batch output bytes overflow"))?
            {
                return Err(bad("batch scatter shape mismatch"));
            }
            for (i, d) in split.iter_mut().enumerate() {
                let start = i * info.logical_bytes;
                let end = start + info.logical_bytes;
                d.insert(
                    id.clone(),
                    tg::BinaryLiteral {
                        shape: info.shape.clone(),
                        dtype: info.dtype,
                        bytes: b.bytes[start..end].to_vec(),
                    },
                );
            }
            total = total
                .checked_add(b.bytes.len())
                .ok_or_else(|| bad("scatter bytes overflow"))?;
        }
        Ok((split, output.trace, total))
    }
}

/// Registry of explicitly admitted graph specializations. Ragged requests are
/// bucketed by their exact static graph and contiguous host dtype/shape; no
/// zero padding or speculative broadcasting across requests.
pub struct BatchRouter<'a> {
    session: &'a Session,
    limits: ProviderLimits,
    config: BatchConfig,
    groups: BTreeMap<u64, GraphBatcher<'a>>,
    keys: BTreeMap<u64, Vec<u8>>,
    key_bytes: usize,
    max_groups: usize,
    cursor: Option<u64>,
    next_group: u64,
    last: Option<Instant>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RoutedId {
    pub group: u64,
    pub request: u64,
}
#[derive(Debug)]
pub struct RoutedWave {
    pub group: u64,
    pub wave: Wave,
}
impl<'a> BatchRouter<'a> {
    pub fn new(
        session: &'a Session,
        limits: ProviderLimits,
        config: BatchConfig,
        max_groups: usize,
    ) -> Result<Self> {
        if !(1..=128).contains(&max_groups) {
            return Err(bad("invalid router group cap"));
        }
        Ok(Self {
            session,
            limits,
            config,
            groups: BTreeMap::new(),
            keys: BTreeMap::new(),
            key_bytes: 0,
            max_groups,
            cursor: None,
            next_group: 1,
            last: None,
        })
    }
    pub fn register(&mut self, graph: tg::Graph, policy: Policy) -> Result<u64> {
        let key = router_key(&graph, self.limits.max_key_bytes)?;
        if let Some((id, _)) = self
            .keys
            .iter()
            .find(|(id, k)| **k == key && self.groups[id].policy == policy)
        {
            return Ok(*id);
        }
        if self.groups.len() >= self.max_groups
            || self
                .key_bytes
                .checked_add(key.len())
                .is_none_or(|n| n > self.limits.max_key_bytes)
        {
            return Err(bad("router group or aggregate key cap"));
        }
        let batch = GraphBatcher::new(
            self.session,
            graph,
            policy,
            self.limits.clone(),
            self.config,
        )?;
        let id = self.next_group;
        self.next_group = id
            .checked_add(1)
            .ok_or_else(|| bad("router id exhausted"))?;
        self.groups.insert(id, batch);
        self.key_bytes += key.len();
        self.keys.insert(id, key);
        Ok(id)
    }
    pub fn remove(&mut self, id: u64) -> Result<()> {
        let b = self
            .groups
            .get(&id)
            .ok_or_else(|| bad("unknown router group"))?;
        if b.pending() != 0 {
            return Err(bad("router group contains pending jobs"));
        }
        self.groups.remove(&id);
        self.key_bytes -= self.keys.remove(&id).unwrap().len();
        Ok(())
    }
    pub fn pending(&self) -> usize {
        self.groups.values().map(GraphBatcher::pending).sum()
    }
    pub fn pending_bytes(&self) -> usize {
        self.groups.values().map(GraphBatcher::pending_bytes).sum()
    }
    fn clock(&mut self, now: Instant) -> Result<()> {
        if self.last.is_some_and(|v| now < v) {
            return Err(bad("router clock regressed"));
        }
        self.last = Some(now);
        Ok(())
    }
    pub fn admit(
        &mut self,
        group: u64,
        now: Instant,
        deadline: Instant,
        data: tg::BinaryTensorSet,
        cancel: tg::CancellationToken,
    ) -> Result<RoutedId> {
        self.clock(now)?;
        if self.pending() >= self.config.max_pending {
            return Err(bad("router global request cap"));
        }
        let bytes = data.values().try_fold(0usize, |a, b| {
            a.checked_add(b.bytes.len())
                .ok_or_else(|| bad("router input bytes overflow"))
        })?;
        if self
            .pending_bytes()
            .checked_add(bytes)
            .is_none_or(|b| b > self.config.max_pending_bytes)
        {
            return Err(bad("router global byte cap"));
        }
        let b = self
            .groups
            .get_mut(&group)
            .ok_or_else(|| bad("unknown router group"))?;
        Ok(RoutedId {
            group,
            request: b.admit(now, deadline, data, cancel)?,
        })
    }
    /// Ready groups receive one wave each in rotating registration order.
    /// A hot group cannot consume more than one wave while another is ready.
    /// Cancellation and expiration also make a group ready for cleanup.
    pub fn flush_one(&mut self, now: Instant) -> Result<Option<RoutedWave>> {
        self.clock(now)?;
        let ready = |b: &GraphBatcher<'_>| {
            b.pending() >= b.cfg.max_batch
                || b.next_flush().is_some_and(|t| now >= t)
                || b.queue
                    .iter()
                    .any(|p| p.cancel.is_cancelled() || now >= p.deadline)
        };
        let chosen = self
            .groups
            .iter()
            .filter(|(_, b)| ready(b))
            .find(|(id, _)| self.cursor.is_none_or(|c| **id > c))
            .or_else(|| self.groups.iter().find(|(_, b)| ready(b)))
            .map(|(id, _)| *id);
        if let Some(id) = chosen {
            self.cursor = Some(id);
            let wave = self.groups.get_mut(&id).unwrap().flush_ready(now)?;
            return Ok(wave.map(|wave| RoutedWave { group: id, wave }));
        }
        Ok(None)
    }
}

fn router_key(g: &tg::Graph, cap: usize) -> Result<Vec<u8>> {
    struct Writer {
        buf: Vec<u8>,
        cap: usize,
    }
    impl std::io::Write for Writer {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            if self
                .buf
                .len()
                .checked_add(b.len())
                .is_none_or(|n| n > self.cap)
            {
                return Err(std::io::Error::other("router key cap"));
            }
            self.buf.extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut w = Writer { buf: vec![], cap };
    serde_json::to_writer(&mut w, g).map_err(ext)?;
    Ok(w.buf)
}
