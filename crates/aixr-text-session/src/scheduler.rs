//! Bounded persistent cooperative scheduler over native decoder sessions.
//! No fused kernels, shared KV caches, or common sampler state.
use crate::{add, Budget, Engine, Error, Result, Sampling, Session, Status};
use aixr_tokenizer::{EncodeSpecial, TokenId};
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SequenceId(u64);
impl SequenceId {
    pub fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub live_sequences: usize,
    pub running_sequences: usize,
    /// Conservative full-context reservation retained until release.
    pub reserved_cache_bytes: usize,
    pub reserved_dot_terms: usize,
    /// Current logical KV payload, not allocator capacity or RSS.
    pub live_cache_bytes: usize,
}
#[derive(Clone, Copy)]
struct Reservation {
    cache: usize,
    dot: usize,
}
struct Entry<'e, 'd> {
    session: Session<'e, 'd>,
    reservation: Reservation,
}
/// A selected sequence made one cooperative step (including a stop without a
/// token). On an execution error that sequence is cancelled; other sessions
/// remain runnable. No runnable sequence is represented by `tick() == None`.
#[derive(Debug)]
pub struct Tick {
    pub sequence: SequenceId,
    pub status: Status,
    pub result: Result<Option<TokenId>>,
}

pub struct Scheduler<'e, 'd> {
    engine: &'e Engine<'d>,
    entries: BTreeMap<SequenceId, Entry<'e, 'd>>,
    next: u64,
    ready: VecDeque<SequenceId>,
    cache: usize,
    dot: usize,
}
impl<'e, 'd> Scheduler<'e, 'd> {
    pub fn new(engine: &'e Engine<'d>) -> Self {
        Self {
            engine,
            entries: BTreeMap::new(),
            next: 1,
            ready: VecDeque::new(),
            cache: 0,
            dot: 0,
        }
    }
    fn admission(&self, prompt_len: usize, budget: Budget) -> Result<Reservation> {
        if self.entries.len() >= self.engine.limits.max_sequences {
            return Err(Error::Limit("scheduler sequences"));
        }
        self.next.checked_add(1).ok_or(Error::Overflow)?;
        let steps = add(prompt_len, budget.max_new_tokens)?;
        if steps > self.engine.model.config().max_sequence {
            return Err(Error::Limit("context"));
        }
        let reservation = Reservation {
            cache: self.engine.cache_bound(steps)?,
            dot: self.engine.dot_terms(steps)?,
        };
        if add(self.cache, reservation.cache)? > self.engine.limits.max_batch_cache_bytes {
            return Err(Error::Limit("scheduler cache"));
        }
        if add(self.dot, reservation.dot)? > self.engine.limits.max_batch_dot_terms {
            return Err(Error::Limit("scheduler dot terms"));
        }
        Ok(reservation)
    }
    fn insert(&mut self, session: Session<'e, 'd>, reservation: Reservation) -> Result<SequenceId> {
        let id = SequenceId(self.next);
        let next = self.next.checked_add(1).ok_or(Error::Overflow)?;
        let cache = add(self.cache, reservation.cache)?;
        let dot = add(self.dot, reservation.dot)?;
        if session.status() == Status::Running {
            self.ready.try_reserve(1).map_err(|_| Error::Allocation)?;
            self.ready.push_back(id);
        }
        self.entries.insert(
            id,
            Entry {
                session,
                reservation,
            },
        );
        self.next = next;
        self.cache = cache;
        self.dot = dot;
        Ok(id)
    }
    /// Preflight aggregate limits before creating native decoder or KV state.
    pub fn start_tokens(
        &mut self,
        prompt: &[TokenId],
        budget: Budget,
        sampling: Sampling,
    ) -> Result<SequenceId> {
        sampling.validate()?;
        self.engine.validate_prompt(prompt, budget)?;
        let reservation = self.admission(prompt.len(), budget)?;
        let session = self
            .engine
            .start_tokens_with_sampling(prompt, budget, sampling)?;
        self.insert(session, reservation)
    }
    pub fn start_text(
        &mut self,
        text: &str,
        policy: EncodeSpecial,
        budget: Budget,
        sampling: Sampling,
    ) -> Result<SequenceId> {
        let ids = self.engine.encode_text(text, policy)?;
        self.start_tokens(&ids, budget, sampling)
    }
    /// Validate aggregate reservation before deterministic checkpoint replay.
    /// A rejected checkpoint cannot consume a scheduler slot or reservation.
    pub fn restore(&mut self, checkpoint: &[u8]) -> Result<SequenceId> {
        let session = self.engine.restore_checked(checkpoint, |np, budget| {
            self.admission(np, budget).map(|_| ())
        })?;
        let reservation = self.admission(session.prompt().len(), session.budget())?;
        self.insert(session, reservation)
    }
    pub fn restore_native(&mut self, checkpoint: &[u8]) -> Result<SequenceId> {
        let session = self
            .engine
            .restore_native_checked(checkpoint, |np, budget| {
                self.admission(np, budget).map(|_| ())
            })?;
        let reservation = self.admission(session.prompt().len(), session.budget())?;
        self.insert(session, reservation)
    }
    pub fn session(&self, id: SequenceId) -> Result<&Session<'e, 'd>> {
        self.entries
            .get(&id)
            .map(|e| &e.session)
            .ok_or(Error::Invalid("scheduler sequence ID"))
    }
    fn entry_mut(&mut self, id: SequenceId) -> Result<&mut Entry<'e, 'd>> {
        self.entries
            .get_mut(&id)
            .ok_or(Error::Invalid("scheduler sequence ID"))
    }
    /// Explicit single-sequence step for compatibility. Does not move the
    /// round-robin cursor. On failure the individual sequence is cancelled.
    pub fn step(&mut self, id: SequenceId) -> Result<Option<TokenId>> {
        let session = &mut self.entry_mut(id)?.session;
        let result = session.step();
        if result.is_err() {
            session.cancel();
        }
        if session.status() != Status::Running {
            self.ready.retain(|&queued| queued != id);
        }
        result
    }
    pub fn cancel(&mut self, id: SequenceId) -> Result<()> {
        self.entry_mut(id)?.session.cancel();
        self.ready.retain(|&queued| queued != id);
        Ok(())
    }
    /// Releases actual session KV and full conservative reservation. IDs are
    /// never reused for this scheduler's lifetime.
    pub fn release(&mut self, id: SequenceId) -> Result<()> {
        let entry = self
            .entries
            .remove(&id)
            .ok_or(Error::Invalid("scheduler sequence ID"))?;
        self.ready.retain(|&queued| queued != id);
        self.cache -= entry.reservation.cache;
        self.dot -= entry.reservation.dot;
        Ok(())
    }
    pub fn usage(&self) -> Result<Usage> {
        let mut usage = Usage {
            live_sequences: self.entries.len(),
            reserved_cache_bytes: self.cache,
            reserved_dot_terms: self.dot,
            ..Usage::default()
        };
        for entry in self.entries.values() {
            usage.running_sequences += usize::from(entry.session.status() == Status::Running);
            usage.live_cache_bytes = add(usage.live_cache_bytes, entry.session.cache_bytes()?)?;
        }
        Ok(usage)
    }
    /// At most one native generated token per call. Running sessions rotate
    /// through a FIFO queue. New admissions append after already queued work;
    /// admission/release churn cannot postpone a queued session indefinitely.
    /// Cancellation is cooperative between calls, not in-flight kernel abort.
    pub fn tick(&mut self) -> Option<Tick> {
        let sequence = self.ready.pop_front()?;
        // Queue and entries are maintained under the same exclusive borrow.
        let entry = self
            .entries
            .get_mut(&sequence)
            .expect("selected live entry");
        let result = entry.session.step();
        if result.is_err() {
            entry.session.cancel();
        }
        let status = entry.session.status();
        if status == Status::Running {
            // Reuses the slot just removed; no additional allocation.
            self.ready.push_back(sequence);
        }
        Some(Tick {
            sequence,
            status,
            result,
        })
    }
}
