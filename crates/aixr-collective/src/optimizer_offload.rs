//! Bounded asynchronous CPU AdamW owner. Each worker owns the persistent
//! state, either in host RAM or an immutable synced file generation. Client
//! submits owned gradients and only receives committed parameters. No GPU
//! DMA or distributed rank-atomic checkpoint guarantee is implied.
use crate::{Error, FsdpConfig, FsdpShard, Result};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, SyncSender, TrySendError},
    thread::JoinHandle,
    time::Duration,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimizerTier {
    Host,
    File,
}
#[derive(Clone, Copy, Debug)]
pub struct OffloadLimits {
    pub queue_depth: usize,
    pub max_layers: usize,
    pub max_layer_elements: usize,
    pub max_host_elements: usize,
    pub max_file_bytes: u64,
}
impl Default for OffloadLimits {
    fn default() -> Self {
        Self {
            queue_depth: 4,
            max_layers: 64,
            max_layer_elements: 4_000_000,
            max_host_elements: 12_000_000,
            max_file_bytes: 1 << 30,
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OffloadStats {
    pub host_elements: usize,
    pub file_bytes: u64,
    pub read_bytes: u64,
    pub written_bytes: u64,
    pub committed_updates: u64,
    pub skipped_updates: u64,
}
#[derive(Debug)]
pub struct OffloadUpdate {
    pub layer: u64,
    pub step: u64,
    pub parameters: Vec<f64>,
    pub applied: bool,
}
pub struct OffloadTicket<T>(Receiver<Result<T>>);
impl<T> OffloadTicket<T> {
    pub fn wait(self) -> Result<T> {
        self.0.recv().map_err(|_| Error::Cancelled)?
    }
    pub fn poll(&self, timeout: Duration) -> Result<Option<T>> {
        match self.0.recv_timeout(timeout) {
            Ok(r) => r.map(Some),
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(Error::Cancelled),
        }
    }
}
enum Request {
    Register(FsdpShard, OptimizerTier, SyncSender<Result<()>>),
    Update(u64, u64, Vec<f64>, SyncSender<Result<OffloadUpdate>>),
    Read(u64, SyncSender<Result<FsdpShard>>),
    Move(u64, u64, OptimizerTier, SyncSender<Result<()>>),
    Stats(SyncSender<Result<OffloadStats>>),
}
enum State {
    Host(FsdpShard),
    File {
        path: PathBuf,
        bytes: u64,
        step: u64,
    },
}
impl State {
    fn step(&self) -> u64 {
        match self {
            Self::Host(s) => s.step,
            Self::File { step, .. } => *step,
        }
    }
    fn tier(&self) -> OptimizerTier {
        match self {
            Self::Host(_) => OptimizerTier::Host,
            Self::File { .. } => OptimizerTier::File,
        }
    }
}
pub struct OptimizerOffload {
    tx: Option<SyncSender<Request>>,
    join: Option<JoinHandle<()>>,
    limits: OffloadLimits,
}
impl OptimizerOffload {
    /// New exclusive workspace. It is retained after worker shutdown;
    /// immutable files can be reopened without the worker.
    pub fn open(path: &Path, limits: OffloadLimits) -> Result<Self> {
        if limits.queue_depth == 0 || limits.max_layers == 0 || limits.max_layer_elements == 0 {
            return Err(Error::Invalid("offload limits"));
        }
        std::fs::create_dir(path).map_err(io)?;
        let root = path.to_owned();
        let (tx, rx) = mpsc::sync_channel(limits.queue_depth);
        let join = std::thread::Builder::new()
            .name("aixr-optimizer-offload".into())
            .spawn(move || {
                Worker {
                    root,
                    limits,
                    states: BTreeMap::new(),
                    stats: OffloadStats::default(),
                    serial: 0,
                }
                .run(rx)
            })
            .map_err(io)?;
        Ok(Self {
            tx: Some(tx),
            join: Some(join),
            limits,
        })
    }
    fn request<T>(
        &self,
        f: impl FnOnce(SyncSender<Result<T>>) -> Request,
    ) -> Result<OffloadTicket<T>> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.tx
            .as_ref()
            .ok_or(Error::Cancelled)?
            .try_send(f(tx))
            .map_err(|e| match e {
                TrySendError::Full(_) => Error::Limit("offload queue full"),
                TrySendError::Disconnected(_) => Error::Cancelled,
            })?;
        Ok(OffloadTicket(rx))
    }
    pub fn register(&self, shard: FsdpShard, tier: OptimizerTier) -> Result<OffloadTicket<()>> {
        validate(&shard, self.limits)?;
        self.request(|t| Request::Register(shard, tier, t))
    }
    /// Only the current generation may update; stale writers are rejected.
    pub fn update(
        &self,
        layer: u64,
        step: u64,
        gradient: Vec<f64>,
    ) -> Result<OffloadTicket<OffloadUpdate>> {
        if gradient.len() > self.limits.max_layer_elements
            || gradient.capacity() > self.limits.max_layer_elements
        {
            return Err(Error::Limit("offload gradient"));
        }
        self.request(|t| Request::Update(layer, step, gradient, t))
    }
    pub fn read(&self, layer: u64) -> Result<OffloadTicket<FsdpShard>> {
        self.request(|t| Request::Read(layer, t))
    }
    pub fn migrate(&self, layer: u64, step: u64, tier: OptimizerTier) -> Result<OffloadTicket<()>> {
        self.request(|t| Request::Move(layer, step, tier, t))
    }
    pub fn stats(&self) -> Result<OffloadTicket<OffloadStats>> {
        self.request(Request::Stats)
    }
}
impl Drop for OptimizerOffload {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}
fn io(e: std::io::Error) -> Error {
    Error::Transport(format!("optimizer offload I/O: {e}"))
}
fn validate(s: &FsdpShard, l: OffloadLimits) -> Result<()> {
    let c = s.config;
    let p = crate::Partition::new(
        s.elements,
        s.world,
        s.elements.checked_add(s.world).ok_or(Error::Overflow)?,
    )?;
    let n = p.actual_range(s.rank)?.len();
    let finite = (0.0..1.0).contains(&c.beta1)
        && (0.0..1.0).contains(&c.beta2)
        && c.learning_rate.is_finite()
        && c.learning_rate > 0.
        && c.epsilon.is_finite()
        && c.epsilon > 0.
        && c.weight_decay.is_finite()
        && c.weight_decay >= 0.
        && c.learning_rate * c.weight_decay <= 1.;
    if !finite || s.parameters.len() != n || s.first.len() != n || s.second.len() != n {
        return Err(Error::Invalid("offload shard geometry/config"));
    }
    if n > l.max_layer_elements
        || [&s.parameters, &s.first, &s.second]
            .iter()
            .any(|v| v.capacity() > l.max_layer_elements)
    {
        return Err(Error::Limit("offload shard capacity"));
    }
    if [&s.parameters, &s.first, &s.second]
        .iter()
        .any(|v| v.iter().any(|x| !x.is_finite()))
        || s.second.iter().any(|x| *x < 0.)
    {
        return Err(Error::NonFinite);
    }
    Ok(())
}
fn size(n: usize) -> Result<u64> {
    u64::try_from(n)
        .map_err(|_| Error::Overflow)?
        .checked_mul(24)
        .and_then(|v| v.checked_add(104))
        .ok_or(Error::Overflow)
}
fn hash(mut h: u64, b: &[u8]) -> u64 {
    for x in b {
        h = (h ^ u64::from(*x)).wrapping_mul(0x100000001b3);
    }
    h
}
const BASIS: u64 = 0xcbf29ce484222325;
fn write_word(w: &mut impl Write, h: &mut u64, x: u64) -> Result<()> {
    let b = x.to_le_bytes();
    *h = hash(*h, &b);
    w.write_all(&b).map_err(io)
}
fn read_word(r: &mut impl Read, h: &mut u64) -> Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b).map_err(io)?;
    *h = hash(*h, &b);
    Ok(u64::from_le_bytes(b))
}
/// Read a synced immutable optimizer generation with exact dimensions,
/// finite validation, file length and checksum. Local accidental corruption
/// only; not cryptographic authentication against malicious writers.
pub fn reopen_offload_generation(path: &Path, limits: OffloadLimits) -> Result<FsdpShard> {
    let file = File::open(path).map_err(io)?;
    let bytes = file.metadata().map_err(io)?.len();
    if bytes > limits.max_file_bytes {
        return Err(Error::Limit("offload file"));
    }
    let mut r = BufReader::new(file);
    let mut magic = [0; 8];
    r.read_exact(&mut magic).map_err(io)?;
    if &magic != b"AXOPT001" {
        return Err(Error::Mismatch);
    }
    let mut h = hash(BASIS, &magic);
    let layer = read_word(&mut r, &mut h)?;
    let elements = usize::try_from(read_word(&mut r, &mut h)?).map_err(|_| Error::Overflow)?;
    let world = usize::try_from(read_word(&mut r, &mut h)?).map_err(|_| Error::Overflow)?;
    let rank = usize::try_from(read_word(&mut r, &mut h)?).map_err(|_| Error::Overflow)?;
    let step = read_word(&mut r, &mut h)?;
    let n = usize::try_from(read_word(&mut r, &mut h)?).map_err(|_| Error::Overflow)?;
    let config = FsdpConfig {
        learning_rate: f64::from_bits(read_word(&mut r, &mut h)?),
        beta1: f64::from_bits(read_word(&mut r, &mut h)?),
        beta2: f64::from_bits(read_word(&mut r, &mut h)?),
        epsilon: f64::from_bits(read_word(&mut r, &mut h)?),
        weight_decay: f64::from_bits(read_word(&mut r, &mut h)?),
    };
    if n > limits.max_layer_elements || size(n)? != bytes {
        return Err(Error::Mismatch);
    }
    let mut read_vec = || -> Result<Vec<f64>> {
        let mut v = Vec::new();
        v.try_reserve_exact(n)
            .map_err(|_| Error::Limit("offload allocation"))?;
        for _ in 0..n {
            v.push(f64::from_bits(read_word(&mut r, &mut h)?));
        }
        Ok(v)
    };
    let shard = FsdpShard {
        layer,
        elements,
        world,
        rank,
        step,
        config,
        parameters: read_vec()?,
        first: read_vec()?,
        second: read_vec()?,
    };
    let mut stored = [0; 8];
    r.read_exact(&mut stored).map_err(io)?;
    if u64::from_le_bytes(stored) != h || r.read(&mut [0]).map_err(io)? != 0 {
        return Err(Error::Mismatch);
    }
    validate(&shard, limits)?;
    Ok(shard)
}
fn write_generation(path: &Path, s: &FsdpShard) -> Result<()> {
    let mut w = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(io)?,
    );
    let magic = b"AXOPT001";
    let mut h = hash(BASIS, magic);
    w.write_all(magic).map_err(io)?;
    for x in [
        s.layer,
        s.elements as u64,
        s.world as u64,
        s.rank as u64,
        s.step,
        s.parameters.len() as u64,
        s.config.learning_rate.to_bits(),
        s.config.beta1.to_bits(),
        s.config.beta2.to_bits(),
        s.config.epsilon.to_bits(),
        s.config.weight_decay.to_bits(),
    ] {
        write_word(&mut w, &mut h, x)?;
    }
    for values in [&s.parameters, &s.first, &s.second] {
        for x in values {
            write_word(&mut w, &mut h, x.to_bits())?;
        }
    }
    w.write_all(&h.to_le_bytes()).map_err(io)?;
    w.flush().map_err(io)?;
    w.get_ref().sync_all().map_err(io)?;
    Ok(())
}
fn host_capacity(s: &FsdpShard) -> usize {
    s.parameters.capacity() + s.first.capacity() + s.second.capacity()
}
struct Worker {
    root: PathBuf,
    limits: OffloadLimits,
    states: BTreeMap<u64, State>,
    stats: OffloadStats,
    serial: u64,
}
impl Worker {
    fn run(&mut self, rx: Receiver<Request>) {
        for r in rx {
            match r {
                Request::Register(s, t, reply) => {
                    let result = self.register(s, t);
                    let _ = reply.send(result);
                }
                Request::Update(id, step, g, reply) => {
                    let result = self.update(id, step, &g);
                    let _ = reply.send(result);
                }
                Request::Read(id, reply) => {
                    let result = self.read(id);
                    let _ = reply.send(result);
                }
                Request::Move(id, step, tier, reply) => {
                    let result = self.migrate(id, step, tier);
                    let _ = reply.send(result);
                }
                Request::Stats(reply) => {
                    let _ = reply.send(Ok(self.stats));
                }
            }
        }
    }
    fn read(&mut self, id: u64) -> Result<FsdpShard> {
        match self
            .states
            .get(&id)
            .ok_or(Error::Invalid("offload layer"))?
        {
            State::Host(s) => Ok(s.clone()),
            State::File { path, bytes, .. } => {
                let shard = reopen_offload_generation(path, self.limits)?;
                self.stats.read_bytes = self.stats.read_bytes.saturating_add(*bytes);
                Ok(shard)
            }
        }
    }
    fn current(&self, id: u64, step: u64) -> Result<OptimizerTier> {
        let state = self
            .states
            .get(&id)
            .ok_or(Error::Invalid("offload layer"))?;
        if state.step() != step {
            return Err(Error::Mismatch);
        }
        Ok(state.tier())
    }
    fn register(&mut self, s: FsdpShard, t: OptimizerTier) -> Result<()> {
        if self.states.contains_key(&s.layer) {
            return Err(Error::Mismatch);
        }
        if self.states.len() >= self.limits.max_layers {
            return Err(Error::Limit("offload layer count"));
        }
        self.commit(s, t)
    }
    fn commit(&mut self, s: FsdpShard, tier: OptimizerTier) -> Result<()> {
        validate(&s, self.limits)?;
        let id = s.layer;
        let previous = match self.states.get(&id) {
            Some(State::Host(v)) => host_capacity(v),
            _ => 0,
        };
        let host = self
            .stats
            .host_elements
            .checked_sub(previous)
            .ok_or(Error::Overflow)?;
        let new_state = match tier {
            OptimizerTier::Host => {
                let next = host.checked_add(host_capacity(&s)).ok_or(Error::Overflow)?;
                if next > self.limits.max_host_elements {
                    return Err(Error::Limit("offload host cap"));
                }
                self.stats.host_elements = next;
                State::Host(s)
            }
            OptimizerTier::File => {
                let bytes = size(s.parameters.len())?;
                let next = self
                    .stats
                    .file_bytes
                    .checked_add(bytes)
                    .ok_or(Error::Overflow)?;
                if next > self.limits.max_file_bytes {
                    return Err(Error::Limit("offload file cap"));
                }
                let serial = self.serial.checked_add(1).ok_or(Error::Overflow)?;
                let temp = self.root.join(format!("generation-{serial}.tmp"));
                let path = self.root.join(format!("generation-{serial}.bin"));
                self.serial = serial;
                // Reserve the whole generation before writing, including
                // failure/partial files. No unbounded orphan accumulation.
                self.stats.file_bytes = next;
                write_generation(&temp, &s)?;
                std::fs::rename(&temp, &path).map_err(io)?;
                #[cfg(unix)]
                File::open(&self.root)
                    .and_then(|f| f.sync_all())
                    .map_err(io)?;
                self.stats.written_bytes = self.stats.written_bytes.saturating_add(bytes);
                self.stats.host_elements = host;
                State::File {
                    path,
                    bytes,
                    step: s.step,
                }
            }
        };
        self.states.insert(id, new_state);
        Ok(())
    }
    fn migrate(&mut self, id: u64, step: u64, tier: OptimizerTier) -> Result<()> {
        if self.current(id, step)? == tier {
            return Ok(());
        }
        let s = self.read(id)?;
        self.commit(s, tier)
    }
    fn update(&mut self, id: u64, step: u64, grad: &[f64]) -> Result<OffloadUpdate> {
        let tier = self.current(id, step)?;
        let mut s = self.read(id)?;
        if grad.len() != s.parameters.len() {
            return Err(Error::Invalid("offload gradient length"));
        }
        let next = step.checked_add(1).ok_or(Error::Overflow)?;
        if grad.iter().any(|x| !x.is_finite()) {
            self.stats.skipped_updates = self.stats.skipped_updates.saturating_add(1);
            return Ok(OffloadUpdate {
                layer: id,
                step,
                parameters: s.parameters,
                applied: false,
            });
        }
        let c = s.config;
        let mut candidate = s.clone();
        let corr1 = 1. - c.beta1.powf(next as f64);
        let corr2 = 1. - c.beta2.powf(next as f64);
        for (i, &g) in grad.iter().enumerate() {
            candidate.first[i] = c.beta1 * s.first[i] + (1. - c.beta1) * g;
            candidate.second[i] = c.beta2 * s.second[i] + (1. - c.beta2) * g * g;
            candidate.parameters[i] = s.parameters[i] * (1. - c.learning_rate * c.weight_decay)
                - c.learning_rate * (candidate.first[i] / corr1)
                    / ((candidate.second[i] / corr2).sqrt() + c.epsilon);
        }
        if [&candidate.parameters, &candidate.first, &candidate.second]
            .iter()
            .any(|v| v.iter().any(|x| !x.is_finite()))
        {
            self.stats.skipped_updates = self.stats.skipped_updates.saturating_add(1);
            return Ok(OffloadUpdate {
                layer: id,
                step,
                parameters: std::mem::take(&mut s.parameters),
                applied: false,
            });
        }
        candidate.step = next;
        let parameters = candidate.parameters.clone();
        self.commit(candidate, tier)?;
        self.stats.committed_updates = self.stats.committed_updates.saturating_add(1);
        Ok(OffloadUpdate {
            layer: id,
            step: next,
            parameters,
            applied: true,
        })
    }
}
