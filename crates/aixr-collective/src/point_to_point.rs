//! Native same-process rank transport. An asynchronous send transfers
//! ownership of an immutable tensor to a bounded mailbox. A receipt is
//! signalled only when the exact matching FIFO receive consumes that tensor.
//! No CPU copy or GPU/network transfer is invented: storage ownership moves
//! between rank threads. Timeouts abort the group, releasing queued payloads.
use super::*;
use aixr_core::DType;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::atomic::{AtomicBool, Ordering},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerLimits {
    pub max_world_size: usize,
    pub max_pending_messages: usize,
    pub max_directions: usize,
    pub max_pending_logical_bytes: usize,
    pub max_pending_backing_bytes: usize,
    pub max_message_elements: usize,
}
impl Default for PeerLimits {
    fn default() -> Self {
        Self {
            max_world_size: 64,
            max_pending_messages: 1024,
            max_directions: 4096,
            max_pending_logical_bytes: 64 * 1024 * 1024,
            max_pending_backing_bytes: 64 * 1024 * 1024,
            max_message_elements: 4 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerStats {
    pub pending_messages: usize,
    pub pending_logical_bytes: usize,
    pub pending_backing_bytes: usize,
    pub peak_pending_messages: usize,
    pub peak_pending_backing_bytes: usize,
    pub delivered_messages: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiptStatus {
    Pending,
    Delivered,
}
#[derive(Debug)]
struct Message {
    sequence: u64,
    tensor: Tensor,
    logical: usize,
    backing: usize,
    delivered: Arc<AtomicBool>,
}
#[derive(Debug, Default)]
struct Direction {
    next_send: u64,
    next_receive: u64,
    messages: VecDeque<Message>,
}
#[derive(Debug)]
struct PeerState {
    directions: BTreeMap<(usize, usize), Direction>,
    dropped: Vec<bool>,
    terminal: Option<Error>,
    stats: PeerStats,
}
#[derive(Debug)]
struct PeerInner {
    world: usize,
    limits: PeerLimits,
    state: Mutex<PeerState>,
    changed: Condvar,
}
impl PeerInner {
    fn lock(&self) -> Result<MutexGuard<'_, PeerState>> {
        self.state.lock().map_err(|_| Error::Poisoned)
    }
    fn abort(&self, state: &mut PeerState, e: Error) -> Error {
        if state.terminal.is_none() {
            state.terminal = Some(e);
            for direction in state.directions.values_mut() {
                direction.messages.clear();
            }
            state.stats.pending_messages = 0;
            state.stats.pending_logical_bytes = 0;
            state.stats.pending_backing_bytes = 0;
        }
        self.changed.notify_all();
        state.terminal.clone().expect("terminal set")
    }
    fn check(&self, state: &PeerState) -> Result<()> {
        if let Some(e) = &state.terminal {
            Err(e.clone())
        } else {
            Ok(())
        }
    }
    fn wait<'a>(
        &self,
        mut state: MutexGuard<'a, PeerState>,
        deadline: Instant,
    ) -> Result<MutexGuard<'a, PeerState>> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(self.abort(&mut state, Error::Timeout));
        }
        Ok(self
            .changed
            .wait_timeout(state, remaining)
            .map_err(|_| Error::Poisoned)?
            .0)
    }
}
#[derive(Debug, Clone)]
pub struct PeerGroup {
    inner: Arc<PeerInner>,
}
#[derive(Debug)]
pub struct PeerRank {
    inner: Arc<PeerInner>,
    id: usize,
}
#[derive(Debug)]
pub struct SendReceipt {
    inner: Arc<PeerInner>,
    delivered: Arc<AtomicBool>,
    source: usize,
    destination: usize,
    sequence: u64,
}
#[derive(Debug)]
pub struct Received {
    pub tensor: Tensor,
    pub source: usize,
    pub destination: usize,
    pub sequence: u64,
}
impl PeerGroup {
    pub fn new(world: usize, limits: PeerLimits) -> Result<(Self, Vec<PeerRank>)> {
        if world == 0 || world > limits.max_world_size || world > 4096 {
            return Err(Error::Limit("peer world size"));
        }
        if limits.max_pending_messages == 0
            || limits.max_pending_messages > 1_048_576
            || limits.max_directions == 0
            || limits.max_directions > 65536
        {
            return Err(Error::Limit("peer queue capacity"));
        }
        let inner = Arc::new(PeerInner {
            world,
            limits,
            state: Mutex::new(PeerState {
                directions: BTreeMap::new(),
                dropped: vec![false; world],
                terminal: None,
                stats: PeerStats {
                    pending_messages: 0,
                    pending_logical_bytes: 0,
                    pending_backing_bytes: 0,
                    peak_pending_messages: 0,
                    peak_pending_backing_bytes: 0,
                    delivered_messages: 0,
                },
            }),
            changed: Condvar::new(),
        });
        let ranks = (0..world)
            .map(|id| PeerRank {
                inner: inner.clone(),
                id,
            })
            .collect();
        Ok((Self { inner }, ranks))
    }
    pub fn stats(&self) -> Result<PeerStats> {
        Ok(self.inner.lock()?.stats)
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
impl PeerRank {
    pub fn id(&self) -> usize {
        self.id
    }
    fn peer(&self, other: usize) -> Result<()> {
        if other == self.id || other >= self.inner.world {
            return Err(Error::Invalid("peer rank"));
        }
        Ok(())
    }
    /// Nonblocking admission. Queue exhaustion fails without publishing
    /// a message or advancing a sequence. Payload is returned to caller
    /// on rejection so they may drain other ranks and retry.
    pub fn try_send(
        &mut self,
        destination: usize,
        tensor: Tensor,
    ) -> std::result::Result<SendReceipt, Box<(Error, Tensor)>> {
        let mut payload = Some(tensor);
        let result = (|| -> Result<SendReceipt> {
            self.peer(destination)?;
            let t = payload.as_ref().expect("payload");
            if t.numel() > self.inner.limits.max_message_elements {
                return Err(Error::Limit("peer message elements"));
            }
            let logical = mul(t.numel(), t.dtype().size_bytes())?;
            let backing = mul(t.storage_len(), t.dtype().size_bytes())?;
            let mut state = self.inner.lock()?;
            self.inner.check(&state)?;
            if state.dropped[destination] {
                return Err(self
                    .inner
                    .abort(&mut state, Error::RankDropped(destination)));
            }
            let count = add(state.stats.pending_messages, 1)?;
            let bytes = add(state.stats.pending_logical_bytes, logical)?;
            let retained = add(state.stats.pending_backing_bytes, backing)?;
            if count > self.inner.limits.max_pending_messages
                || bytes > self.inner.limits.max_pending_logical_bytes
                || retained > self.inner.limits.max_pending_backing_bytes
            {
                return Err(Error::Limit("peer mailbox capacity"));
            }
            if !state.directions.contains_key(&(self.id, destination))
                && state.directions.len() >= self.inner.limits.max_directions
            {
                return Err(Error::Limit("peer direction count"));
            }
            let direction = state.directions.entry((self.id, destination)).or_default();
            let sequence = direction.next_send;
            direction.next_send = sequence.checked_add(1).ok_or(Error::Overflow)?;
            let delivered = Arc::new(AtomicBool::new(false));
            direction.messages.push_back(Message {
                sequence,
                tensor: payload.take().expect("admitted payload"),
                logical,
                backing,
                delivered: delivered.clone(),
            });
            state.stats.pending_messages = count;
            state.stats.pending_logical_bytes = bytes;
            state.stats.pending_backing_bytes = retained;
            state.stats.peak_pending_messages = state.stats.peak_pending_messages.max(count);
            state.stats.peak_pending_backing_bytes =
                state.stats.peak_pending_backing_bytes.max(retained);
            self.inner.changed.notify_all();
            Ok(SendReceipt {
                inner: self.inner.clone(),
                delivered,
                source: self.id,
                destination,
                sequence,
            })
        })();
        result.map_err(|e| Box::new((e, payload.expect("rejected send retains its tensor"))))
    }
    /// FIFO receive with exact metadata; a mismatch or timeout invalidates
    /// outstanding work across all ranks. No implicit transpose or dtype cast.
    pub fn receive(
        &mut self,
        source: usize,
        shape: &[usize],
        dtype: DType,
        timeout: Duration,
    ) -> Result<Received> {
        self.peer(source)?;
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or(Error::Invalid("peer timeout range"))?;
        let mut state = self.inner.lock()?;
        loop {
            self.inner.check(&state)?;
            if Instant::now() >= deadline {
                return Err(self.inner.abort(&mut state, Error::Timeout));
            }
            if state.dropped[source] {
                return Err(self.inner.abort(&mut state, Error::RankDropped(source)));
            }
            let Some(direction) = state.directions.get_mut(&(source, self.id)) else {
                state = self.inner.wait(state, deadline)?;
                continue;
            };
            if let Some(message) = direction.messages.front() {
                if message.sequence != direction.next_receive
                    || message.tensor.shape() != shape
                    || message.tensor.dtype() != dtype
                {
                    return Err(self.inner.abort(&mut state, Error::Mismatch));
                }
                let next = direction
                    .next_receive
                    .checked_add(1)
                    .ok_or(Error::Overflow)?;
                let message = direction.messages.pop_front().expect("front present");
                direction.next_receive = next;
                state.stats.pending_messages -= 1;
                state.stats.pending_logical_bytes -= message.logical;
                state.stats.pending_backing_bytes -= message.backing;
                state.stats.delivered_messages = state
                    .stats
                    .delivered_messages
                    .checked_add(1)
                    .ok_or(Error::Overflow)?;
                message.delivered.store(true, Ordering::Release);
                self.inner.changed.notify_all();
                return Ok(Received {
                    tensor: message.tensor,
                    source,
                    destination: self.id,
                    sequence: message.sequence,
                });
            }
            state = self.inner.wait(state, deadline)?;
        }
    }
}
impl SendReceipt {
    pub fn source(&self) -> usize {
        self.source
    }
    pub fn destination(&self) -> usize {
        self.destination
    }
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
    pub fn poll(&self) -> Result<ReceiptStatus> {
        let state = self.inner.lock()?;
        if self.delivered.load(Ordering::Acquire) {
            return Ok(ReceiptStatus::Delivered);
        }
        self.inner.check(&state)?;
        Ok(ReceiptStatus::Pending)
    }
    pub fn wait(&self, timeout: Duration) -> Result<()> {
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or(Error::Invalid("peer timeout range"))?;
        let mut state = self.inner.lock()?;
        loop {
            if self.delivered.load(Ordering::Acquire) {
                return Ok(());
            }
            self.inner.check(&state)?;
            state = self.inner.wait(state, deadline)?;
        }
    }
}
impl Drop for PeerRank {
    fn drop(&mut self) {
        if let Ok(mut state) = self.inner.lock() {
            state.dropped[self.id] = true;
            // Completed receipts stay successful after abort. A rank drop
            // terminates all pending/future operations, not a partial send.
            self.inner.abort(&mut state, Error::RankDropped(self.id));
        }
    }
}
