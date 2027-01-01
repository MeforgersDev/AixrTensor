//! Continuous CPU generation over actual native ragged matrix projections.
//! KV budgets charge page backing, not only visible tokens. Preempted rows
//! retain immutable token history and sampler state, but no decoder pages.
use crate::continuous_prefix::{ContinuousPrefixConfig, ContinuousPrefixStats, PrefixCache};
use crate::{add, mul, Budget, Engine, Error, Result, Sampler, Sampling};
use aixr_compact_decoder::{BatchLimits, BatchStats, Session as Decoder};
use aixr_tokenizer::{EncodeSpecial, Piece, TokenId};
use std::collections::{BTreeMap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestId(u64);
impl RequestId {
    pub fn get(self) -> u64 {
        self.0
    }
}
#[derive(Debug, Clone, Copy)]
pub struct ContinuousConfig {
    pub batch: BatchLimits,
    /// Maximum history tokens per request per tick.
    pub prefill_chunk: usize,
    /// Aggregate resident KV backing budget (excludes model and workspace).
    pub max_kv_bytes: usize,
    /// Maximum cumulative work, including replays, per request.
    pub max_request_dot_terms: usize,
}
impl Default for ContinuousConfig {
    fn default() -> Self {
        Self {
            batch: BatchLimits::default(),
            prefill_chunk: 32,
            max_kv_bytes: 256 * 1024 * 1024,
            max_request_dot_terms: 4_000_000_000,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    Eos,
    TokenLimit,
    ByteLimit,
    Cancelled,
    Timeout,
    WorkLimit,
    ExecutionError,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    Prefill {
        id: RequestId,
        tokens: usize,
        replayed: usize,
    },
    Preempt {
        id: RequestId,
        /// Actual session page capacities released from its ownership.
        /// When a prefix cache shares backing the physical allocation may remain.
        released_bytes: usize,
    },
    PrefixStored {
        id: RequestId,
        prefix_tokens: usize,
        charged_bytes: usize,
    },
    Token {
        id: RequestId,
        token: TokenId,
    },
    Finished {
        id: RequestId,
        reason: Finish,
    },
}
#[derive(Debug, Default)]
pub struct ContinuousTick {
    pub events: Vec<Event>,
    pub stats: BatchStats,
    pub resident_backing_bytes: usize,
    /// Conservative aggregate request plus prefix capacity charge.
    pub total_cache_charge: usize,
    pub prefix_evicted_entries: usize,
    pub prefix_evicted_charge: usize,
    pub peak_planned_backing_bytes: usize,
    pub elapsed: std::time::Duration,
}
pub struct Request<'e, 'd> {
    decoder: Option<Decoder<'e, 'e>>,
    prompt: Vec<TokenId>,
    generated: Vec<TokenId>,
    bytes: Vec<u8>,
    logits: Vec<f32>,
    sampler: Sampler,
    budget: Budget,
    finish: Option<Finish>,
    deadline: Option<u64>,
    /// Highest position ever evaluated; replay does not change this.
    high_water: usize,
    reused_prefix_tokens: usize,
    dot_terms: usize,
    error: Option<Error>,
    _data: std::marker::PhantomData<&'d ()>,
}
impl Request<'_, '_> {
    pub fn prompt(&self) -> &[TokenId] {
        &self.prompt
    }
    pub fn generated(&self) -> &[TokenId] {
        &self.generated
    }
    pub fn generated_bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }
    pub fn rng_state(&self) -> u64 {
        self.sampler.rng_state()
    }
    pub fn finish(&self) -> Option<Finish> {
        self.finish
    }
    pub fn error(&self) -> Option<&Error> {
        self.error.as_ref()
    }
    pub fn resident_tokens(&self) -> usize {
        self.decoder.as_ref().map_or(0, Decoder::position)
    }
    pub fn reused_prefix_tokens(&self) -> usize {
        self.reused_prefix_tokens
    }
    pub fn resident_page_report(&self) -> Result<Option<aixr_compact_decoder::PageReport>> {
        self.decoder
            .as_ref()
            .map(|s| s.page_report().map_err(Error::from))
            .transpose()
    }
    pub fn backing_bytes(&self) -> Result<usize> {
        self.decoder
            .as_ref()
            .map_or(Ok(0), |s| Ok(s.page_report()?.backing_bytes))
    }
    fn history_len(&self) -> Result<usize> {
        add(self.prompt.len(), self.generated.len())
    }
    fn history_token(&self, pos: usize) -> TokenId {
        if pos < self.prompt.len() {
            self.prompt[pos]
        } else {
            self.generated[pos - self.prompt.len()]
        }
    }
    pub fn dot_terms(&self) -> usize {
        self.dot_terms
    }
}
struct Plan {
    id: RequestId,
    tokens: Vec<usize>,
    // None = prompt/replay, Some = generated token + prospective sampler.
    next: Option<(TokenId, Sampler)>,
    terms: usize,
}
pub struct ContinuousScheduler<'e, 'd> {
    engine: &'e Engine<'d>,
    cfg: ContinuousConfig,
    entries: BTreeMap<RequestId, Request<'e, 'd>>,
    ready: VecDeque<RequestId>,
    next: u64,
    tick: u64,
    page_tokens: usize,
    prefixes: Option<PrefixCache<'e>>,
}
impl<'e, 'd> ContinuousScheduler<'e, 'd> {
    pub fn new(engine: &'e Engine<'d>, cfg: ContinuousConfig) -> Result<Self> {
        if cfg.prefill_chunk == 0
            || cfg.batch.max_sequences == 0
            || cfg.batch.max_tokens == 0
            || cfg.batch.activation_tile == 0
            || cfg.max_kv_bytes == 0
            || cfg.max_request_dot_terms == 0
        {
            return Err(Error::Invalid("continuous configuration"));
        }
        if cfg.max_kv_bytes > engine.limits.max_batch_cache_bytes {
            return Err(Error::Limit("continuous cache"));
        }
        if cfg
            .batch
            .max_output_elements
            .min(engine.model.config().max_elements)
            < engine.model.config().vocab
        {
            return Err(Error::Limit("batch output cannot hold one token"));
        }
        let page_tokens = engine.model.session()?.page_report()?.page_tokens;
        Ok(Self {
            engine,
            cfg,
            entries: BTreeMap::new(),
            ready: VecDeque::new(),
            next: 1,
            tick: 0,
            page_tokens,
            prefixes: None,
        })
    }
    /// Configure model-scoped partial-prefix reuse before admitting requests.
    /// The prefix charge shares the overall residence cap, with cache eviction
    /// preferred over preempting live requests.
    pub fn enable_prefix_cache(&mut self, config: ContinuousPrefixConfig) -> Result<()> {
        if !self.entries.is_empty()
            || self.prefixes.is_some()
            || config.max_entries == 0
            || config.max_entries > 1024
            || config.max_bytes == 0
            || config.max_bytes > self.cfg.max_kv_bytes
            || config.low_watermark_bytes > config.max_bytes
        {
            return Err(Error::Invalid("continuous prefix configuration"));
        }
        self.prefixes = Some(PrefixCache::new(config));
        Ok(())
    }
    pub fn prefix_stats(&self) -> ContinuousPrefixStats {
        self.prefixes
            .as_ref()
            .map_or(Default::default(), PrefixCache::stats)
    }
    pub fn invalidate_prefixes(&mut self) -> Result<()> {
        if let Some(cache) = &mut self.prefixes {
            cache.trim_to(0)?;
        }
        Ok(())
    }
    pub fn total_cache_charge(&self) -> Result<usize> {
        add(
            self.resident_backing_bytes()?,
            self.prefix_stats().charged_bytes,
        )
    }
    fn page_bound(&self, pos: usize) -> Result<usize> {
        let rounded = mul(pos.div_ceil(self.page_tokens), self.page_tokens)?
            .min(self.engine.model.config().max_sequence);
        self.engine.cache_bound(rounded)
    }
    pub fn admit_tokens(
        &mut self,
        prompt: &[TokenId],
        budget: Budget,
        sampling: Sampling,
        timeout_ticks: Option<u64>,
    ) -> Result<RequestId> {
        self.engine.validate_prompt(prompt, budget)?;
        if self.entries.len() >= self.engine.limits.max_sequences {
            return Err(Error::Limit("continuous requests"));
        }
        let full = add(prompt.len(), budget.max_new_tokens)?;
        if self.page_bound(full)? > self.cfg.max_kv_bytes {
            return Err(Error::Limit("request cannot fit resident KV budget"));
        }
        let terms = self.engine.dot_terms(full)?;
        if terms > self.cfg.max_request_dot_terms {
            return Err(Error::Limit("request work"));
        }
        let next = self.next.checked_add(1).ok_or(Error::Overflow)?;
        let deadline = timeout_ticks
            .map(|n| self.tick.checked_add(n).ok_or(Error::Overflow))
            .transpose()?;
        let sampler = Sampler::new(sampling)?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(prompt.len())
            .map_err(|_| Error::Allocation)?;
        owned.extend_from_slice(prompt);
        self.ready.try_reserve(1).map_err(|_| Error::Allocation)?;
        let room = self
            .cfg
            .max_kv_bytes
            .saturating_sub(self.total_cache_charge()?);
        let (decoder, logits, high_water) = match &mut self.prefixes {
            Some(cache) => match cache.lookup(prompt, room)? {
                Some(hit) => (Some(hit.session), hit.logits, hit.tokens.len()),
                None => (None, Vec::new(), 0),
            },
            None => (None, Vec::new(), 0),
        };
        let id = RequestId(self.next);
        self.entries.insert(
            id,
            Request {
                decoder,
                prompt: owned,
                generated: Vec::new(),
                bytes: Vec::new(),
                logits,
                sampler,
                budget,
                finish: None,
                deadline,
                high_water,
                reused_prefix_tokens: high_water,
                dot_terms: 0,
                error: None,
                _data: std::marker::PhantomData,
            },
        );
        self.ready.push_back(id);
        self.next = next;
        Ok(id)
    }
    pub fn admit_text(
        &mut self,
        text: &str,
        special: EncodeSpecial,
        budget: Budget,
        sampling: Sampling,
        timeout_ticks: Option<u64>,
    ) -> Result<RequestId> {
        let ids = self.engine.encode_text(text, special)?;
        self.admit_tokens(&ids, budget, sampling, timeout_ticks)
    }
    pub fn request(&self, id: RequestId) -> Result<&Request<'e, 'd>> {
        self.entries
            .get(&id)
            .ok_or(Error::Invalid("continuous request ID"))
    }
    pub fn resident_backing_bytes(&self) -> Result<usize> {
        self.entries
            .values()
            .try_fold(0, |n, r| add(n, r.backing_bytes()?))
    }
    fn finish(&mut self, id: RequestId, reason: Finish) {
        let r = self.entries.get_mut(&id).expect("request exists");
        r.finish = Some(reason);
        r.decoder = None;
        self.ready.retain(|&v| v != id);
    }
    pub fn cancel(&mut self, id: RequestId) -> Result<()> {
        if self.request(id)?.finish.is_none() {
            self.finish(id, Finish::Cancelled);
        }
        Ok(())
    }
    pub fn release(&mut self, id: RequestId) -> Result<()> {
        self.entries
            .remove(&id)
            .ok_or(Error::Invalid("continuous request ID"))?;
        self.ready.retain(|&v| v != id);
        Ok(())
    }
    fn terminate(&mut self, id: RequestId, reason: Finish, out: &mut ContinuousTick) {
        self.finish(id, reason);
        out.events.push(Event::Finished { id, reason });
    }
    /// Logical-clock deadlines, deterministic round-robin at generated-token
    /// boundaries. The head retains priority until replay/prompt completion
    /// to avoid endless eviction thrash when only one context fits.
    pub fn tick(&mut self) -> Result<Option<ContinuousTick>> {
        if self.ready.is_empty() {
            return Ok(None);
        }
        let started = std::time::Instant::now();
        self.tick = self.tick.checked_add(1).ok_or(Error::Overflow)?;
        let mut out = ContinuousTick::default();
        let prefix_before = self.prefix_stats();
        let order: Vec<_> = self.ready.iter().copied().collect();
        for &id in &order {
            if self.entries[&id].deadline.is_some_and(|d| self.tick > d) {
                self.terminate(id, Finish::Timeout, &mut out);
            }
        }
        let mut plans = Vec::new();
        let mut proposed = 0;
        let mut total_terms = 0;
        let mut total_tokens = 0;
        let mut scores = 0;
        let c = self.engine.model.config();
        let q = self.engine.model.query_width()?;
        let k = self.engine.model.kv_width()?;
        let per = [
            mul(8, c.width)?,
            mul(4, q)?,
            mul(4, k)?,
            mul(6, c.hidden)?,
            mul(2, c.vocab)?,
        ]
        .into_iter()
        .try_fold(0, add)?;
        let max_tokens = self
            .cfg
            .batch
            .max_tokens
            .min(self.cfg.batch.max_output_elements.min(c.max_elements) / c.vocab);
        let max_terms = self
            .cfg
            .batch
            .max_dot_terms
            .min(self.engine.limits.max_batch_dot_terms)
            .min(self.engine.limits.runtime.decoder.max_dot_terms);
        for id in order {
            let r = &self.entries[&id];
            if r.finish.is_some() {
                continue;
            }
            if plans.len() == self.cfg.batch.max_sequences || total_tokens == max_tokens {
                break;
            }
            let pos = r.resident_tokens();
            let end = r.history_len()?;
            if pos == end && r.generated.len() == r.budget.max_new_tokens {
                self.terminate(id, Finish::TokenLimit, &mut out);
                continue;
            }
            let mut next = None;
            let mut requested = if pos < end {
                (end - pos)
                    .min(self.cfg.prefill_chunk)
                    .min(max_tokens - total_tokens)
            } else {
                let mut sampler = r.sampler;
                let token = self
                    .engine
                    .select(&r.logits, &mut sampler, &r.prompt, &r.generated)?;
                if self.engine.is_stop(token) {
                    let r = self.entries.get_mut(&id).unwrap();
                    r.generated.try_reserve(1).map_err(|_| Error::Allocation)?;
                    r.generated.push(token);
                    r.sampler = sampler;
                    out.events.push(Event::Token { id, token });
                    self.terminate(id, Finish::Eos, &mut out);
                    continue;
                }
                let Piece::Bytes(piece) = self.engine.tokenizer.piece(token)? else {
                    return Err(Error::Invalid("control output"));
                };
                if add(r.bytes.len(), piece.len())? > r.budget.max_new_bytes {
                    self.terminate(id, Finish::ByteLimit, &mut out);
                    continue;
                }
                next = Some((token, sampler));
                1
            };
            let mut selected = None;
            while requested > 0 {
                let target = add(pos, requested)?;
                let terms = self.engine.dot_terms(target)? - self.engine.dot_terms(pos)?;
                let backing = self.page_bound(target)?;
                let workspace = add(mul(per, plans.len() + 1)?, add(scores, target)?)?;
                if add(proposed, backing)? <= self.cfg.max_kv_bytes
                    && add(total_terms, terms)? <= max_terms
                    && workspace <= self.cfg.batch.max_workspace_elements
                    && add(r.dot_terms, terms)? <= self.cfg.max_request_dot_terms
                {
                    selected = Some((target, terms, backing));
                    break;
                }
                requested -= 1;
            }
            let Some((target, terms, backing)) = selected else {
                if plans.is_empty() {
                    // No feasible one-token work for the head: stop explicitly,
                    // never spin indefinitely on exhausted work or workspace.
                    self.terminate(id, Finish::WorkLimit, &mut out);
                }
                continue;
            };
            let tokens = if let Some((token, _)) = next {
                vec![token as usize]
            } else {
                (pos..target).map(|i| r.history_token(i) as usize).collect()
            };
            if let Some((token, _)) = next {
                let Piece::Bytes(piece) = self.engine.tokenizer.piece(token)? else {
                    unreachable!()
                };
                let r = self.entries.get_mut(&id).unwrap();
                r.generated.try_reserve(1).map_err(|_| Error::Allocation)?;
                r.bytes
                    .try_reserve(piece.len())
                    .map_err(|_| Error::Allocation)?;
            }
            proposed = add(proposed, backing)?;
            total_terms = add(total_terms, terms)?;
            total_tokens = add(total_tokens, tokens.len())?;
            scores = add(scores, target)?;
            plans.push(Plan {
                id,
                tokens,
                next,
                terms,
            });
        }
        // Retain non-selected pages if they fit after planned growth; evict
        // newest ready requests first (tail of the deterministic FIFO).
        let mut planned_total = proposed;
        for id in self
            .ready
            .iter()
            .copied()
            .filter(|id| !plans.iter().any(|p| p.id == *id))
        {
            planned_total = add(planned_total, self.entries[&id].backing_bytes()?)?;
        }
        // Cache is disposable; evict cached prefixes before evicting requests.
        if let Some(cache) = &mut self.prefixes {
            cache.trim_to(self.cfg.max_kv_bytes.saturating_sub(planned_total))?;
        }
        let victims: Vec<_> = self
            .ready
            .iter()
            .rev()
            .copied()
            .filter(|id| !plans.iter().any(|p| p.id == *id))
            .collect();
        for id in victims {
            if planned_total <= self.cfg.max_kv_bytes {
                break;
            }
            let r = self.entries.get_mut(&id).unwrap();
            let released = r.backing_bytes()?;
            if released != 0 {
                r.decoder = None;
                planned_total -= released;
                out.events.push(Event::Preempt {
                    id,
                    released_bytes: released,
                });
            }
        }
        out.peak_planned_backing_bytes = add(planned_total, self.prefix_stats().charged_bytes)?;
        if !plans.is_empty() {
            // Move independent native sessions out temporarily to obtain
            // disjoint mutable borrows without unsafe aliasing.
            let mut sessions = Vec::new();
            for p in &plans {
                if self.entries[&p.id].decoder.is_none() {
                    self.entries.get_mut(&p.id).unwrap().decoder =
                        Some(self.engine.model.session()?);
                }
            }
            for p in &plans {
                sessions.push(self.entries.get_mut(&p.id).unwrap().decoder.take().unwrap());
            }
            let mut refs: Vec<_> = sessions.iter_mut().collect();
            let tokens: Vec<_> = plans.iter().map(|p| p.tokens.as_slice()).collect();
            let result = self
                .engine
                .model
                .append_batch(&mut refs, &tokens, self.cfg.batch);
            for (p, s) in plans.iter().zip(sessions) {
                self.entries.get_mut(&p.id).unwrap().decoder = Some(s);
            }
            match result {
                Ok(batch) => {
                    out.stats = batch.stats;
                    for (p, mut logits) in plans.into_iter().zip(batch.logits) {
                        let r = self.entries.get_mut(&p.id).unwrap();
                        let end = r.resident_tokens();
                        let start = end - p.tokens.len();
                        r.dot_terms = add(r.dot_terms, p.terms)?;
                        let last = logits.pop().ok_or(Error::Invalid("continuous logits"))?;
                        // Never expose stale intermediate replay logits as the
                        // next-token distribution for already generated history.
                        let replay_incomplete = end < r.history_len()? && start < r.high_water;
                        if !replay_incomplete {
                            r.logits = last;
                        }
                        let replayed = r.high_water.saturating_sub(start).min(p.tokens.len());
                        r.high_water = r.high_water.max(end);
                        if let Some((token, sampler)) = p.next {
                            let Piece::Bytes(piece) = self.engine.tokenizer.piece(token)? else {
                                unreachable!()
                            };
                            r.generated.push(token);
                            r.bytes.extend_from_slice(piece);
                            r.sampler = sampler;
                            out.events.push(Event::Token { id: p.id, token });
                            if r.generated.len() == r.budget.max_new_tokens {
                                self.terminate(p.id, Finish::TokenLimit, &mut out);
                            } else {
                                self.ready.retain(|&v| v != p.id);
                                self.ready.push_back(p.id);
                            }
                        } else {
                            out.events.push(Event::Prefill {
                                id: p.id,
                                tokens: p.tokens.len(),
                                replayed,
                            });
                            if end == r.history_len()? && r.budget.max_new_tokens == 0 {
                                self.terminate(p.id, Finish::TokenLimit, &mut out);
                            }
                        }
                    }
                }
                Err(err) => {
                    // append_batch is transactional; preserve committed histories.
                    // Shared native failure terminates only participating requests.
                    let mut exact_error = Some(Error::Decoder(err));
                    for p in plans {
                        self.entries.get_mut(&p.id).unwrap().error = Some(
                            exact_error
                                .take()
                                .unwrap_or(Error::Invalid("native batch execution failed")),
                        );
                        self.terminate(p.id, Finish::ExecutionError, &mut out);
                    }
                }
            }
        }
        // Capture native partial prompts only. Use the room remaining after
        // request execution so prefix insertion cannot exceed the common cap.
        let request_bytes = self.resident_backing_bytes()?;
        if let Some(cache) = &mut self.prefixes {
            let room = self.cfg.max_kv_bytes.saturating_sub(request_bytes);
            let mut stored = Vec::new();
            for event in &out.events {
                if let Event::Prefill { id, .. } = event {
                    let r = &self.entries[id];
                    let pos = r.resident_tokens();
                    if let Some(session) = &r.decoder {
                        if pos > 0
                            && pos <= r.prompt.len()
                            && r.high_water == pos
                            && r.generated.is_empty()
                            && !r.logits.is_empty()
                        {
                            let before = cache.stats();
                            if cache.insert(&r.prompt[..pos], session, &r.logits, room)? {
                                let after = cache.stats();
                                let evicted = after.evicted_bytes - before.evicted_bytes;
                                let charged =
                                    add(after.charged_bytes, evicted)? - before.charged_bytes;
                                stored.push(Event::PrefixStored {
                                    id: *id,
                                    prefix_tokens: pos,
                                    charged_bytes: charged,
                                });
                            }
                        }
                    }
                }
            }
            out.events.extend(stored);
        }
        let prefix_after = self.prefix_stats();
        out.prefix_evicted_entries = prefix_after.evicted - prefix_before.evicted;
        out.prefix_evicted_charge = prefix_after.evicted_bytes - prefix_before.evicted_bytes;
        out.resident_backing_bytes = self.resident_backing_bytes()?;
        out.total_cache_charge = self.total_cache_charge()?;
        if out.total_cache_charge > self.cfg.max_kv_bytes {
            return Err(Error::Limit("actual cache charge"));
        }
        if out.resident_backing_bytes > self.cfg.max_kv_bytes {
            return Err(Error::Limit("actual KV backing"));
        }
        out.elapsed = started.elapsed();
        Ok(Some(out))
    }
}
