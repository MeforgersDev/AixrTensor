//! Bounded continuous generation over native grouped Vulkan decoding.
//! Scheduling metadata and sampling are CPU operations; every model
//! activation and KV update remains in the selected Vulkan context.
//! A preempted request keeps only tokens and RNG state. Replay must not sample
//! a token before the pending history has been evaluated again.
use super::*;
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContinuousId(pub u64);
#[derive(Clone, Copy, Debug)]
pub struct ContinuousLimits {
    pub max_live_requests: usize,
    pub max_tracked_requests: usize,
    /// Maximum retained logical KV bytes. Candidate buffers and temporary
    /// activations also obey the backend's independent allocation budget.
    pub max_retained_kv_bytes: usize,
    /// Maximum old + candidate logical KV bytes across a tick.
    pub max_transaction_kv_bytes: usize,
    pub max_request_evaluations: usize,
    pub batch: GroupedBatchLimits,
}
impl Default for ContinuousLimits {
    fn default() -> Self {
        Self {
            max_live_requests: 128,
            max_tracked_requests: 256,
            max_retained_kv_bytes: 1 << 28,
            max_transaction_kv_bytes: 1 << 29,
            max_request_evaluations: 1 << 20,
            batch: GroupedBatchLimits::default(),
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub enum ContinuousSampling {
    Greedy,
    Temperature { temperature: f64, seed: u64 },
}
impl ContinuousSampling {
    fn state(self) -> Result<(f64, u64)> {
        match self {
            Self::Greedy => Ok((0., 0)),
            Self::Temperature { temperature, seed }
                if temperature.is_finite() && temperature > 0. =>
            {
                Ok((temperature, seed))
            }
            _ => Err(Error::Invalid("sampling temperature")),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinuousFinish {
    TokenLimit,
    Eos,
    Cancelled,
    Deadline,
    WorkLimit,
}
#[derive(Clone, Debug)]
pub struct ContinuousOptions {
    pub max_new_tokens: usize,
    pub eos: Option<usize>,
    /// Absolute logical scheduler clock, supplied by the caller.
    pub deadline: Option<u64>,
    pub sampling: ContinuousSampling,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ContinuousEvent {
    Evaluated {
        id: ContinuousId,
        position: usize,
        replay: bool,
    },
    Preempted {
        id: ContinuousId,
        released_bytes: usize,
    },
    Token {
        id: ContinuousId,
        token: usize,
    },
    Finished {
        id: ContinuousId,
        reason: ContinuousFinish,
    },
}
#[derive(Debug, Default)]
pub struct ContinuousReport {
    pub events: Vec<ContinuousEvent>,
    pub native: GroupedBatchReport,
    pub retained_kv_bytes: usize,
    /// Conservative old+candidate logical KV charge, not a device allocation.
    pub transaction_kv_bytes: usize,
    /// Backend-wide driver memory stats; other users of this context may
    /// contribute to these values.
    pub device_live_bytes_before: u64,
    pub device_live_bytes_after: u64,
    pub device_peak_live_bytes: u64,
}
struct Request<'a> {
    session: Option<Session<'a>>,
    adapter: Option<AdapterLease>,
    history: Vec<usize>,
    prompt_len: usize,
    max_new: usize,
    eos: Option<usize>,
    deadline: Option<u64>,
    temperature: f64,
    rng: u64,
    high_water: usize,
    evaluations: usize,
    finish: Option<ContinuousFinish>,
}
impl Request<'_> {
    fn position(&self) -> usize {
        self.session.as_ref().map_or(0, Session::position)
    }
    fn generated(&self) -> &[usize] {
        &self.history[self.prompt_len..]
    }
    fn cache_bytes(&self) -> Result<usize> {
        self.session
            .as_ref()
            .map_or(Ok(0), Session::cache_payload_bytes)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContinuousStatus {
    pub position: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub evaluations: usize,
    pub high_water: usize,
    pub cache_bytes: usize,
    pub finish: Option<ContinuousFinish>,
}

/// Stable lowest-index tie-breaking; SplitMix64 state advances only when a
/// token is published. Replay and unrelated requests do not advance it.
fn sample(logits: &[f32], temperature: f64, state: &mut u64) -> Result<usize> {
    let mut best = None;
    for (i, &x) in logits.iter().enumerate() {
        if !x.is_finite() {
            return Err(Error::NonFinite("continuous logit"));
        }
        if best.is_none_or(|(_, v)| x > v) {
            best = Some((i, x));
        }
    }
    let (argmax, max) = best.ok_or(Error::Invalid("empty logits"))?;
    if temperature == 0. {
        return Ok(argmax);
    }
    let weights = logits
        .iter()
        .map(|&x| ((f64::from(x) - f64::from(max)) / temperature).exp());
    let sum: f64 = weights.clone().sum();
    if !sum.is_finite() || sum <= 0. {
        return Err(Error::NonFinite("continuous sample weights"));
    }
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    let mut draw = ((z >> 11) as f64 * (1. / (1u64 << 53) as f64)) * sum;
    let mut last = argmax;
    for (i, w) in weights.enumerate() {
        if w > 0. {
            last = i;
            if draw < w {
                return Ok(i);
            }
            draw -= w;
        }
    }
    Ok(last)
}

pub struct ContinuousScheduler<'a> {
    model: &'a VulkanModel,
    limits: ContinuousLimits,
    kv_per_token: usize,
    cache_format: CacheFormat,
    arena: Option<PackedKvArena>,
    next_id: u64,
    clock: u64,
    requests: BTreeMap<ContinuousId, Request<'a>>,
    queue: VecDeque<ContinuousId>,
    /// Keep one request primary through prompt/replay, otherwise a tight
    /// cache budget might repeatedly evict every partially rebuilt prompt.
    primary: Option<ContinuousId>,
}
impl<'a> ContinuousScheduler<'a> {
    pub fn new(model: &'a VulkanModel, limits: ContinuousLimits) -> Result<Self> {
        Self::with_cache_format(model, limits, model.default_cache_format())
    }
    pub fn with_cache_format(
        model: &'a VulkanModel,
        limits: ContinuousLimits,
        cache_format: CacheFormat,
    ) -> Result<Self> {
        let kv_per_token = cache_format.payload_bytes(model, 1)?;
        if limits.max_live_requests == 0
            || limits.max_live_requests > limits.max_tracked_requests
            || limits.max_tracked_requests > 65536
            || limits.max_retained_kv_bytes < kv_per_token
            || limits.max_transaction_kv_bytes < kv_per_token
            || limits.max_request_evaluations == 0
            || limits.batch.max_requests == 0
            || limits.batch.max_total_tokens == 0
            || limits.batch.max_wave_elements == 0
            || limits.batch.max_total_dot_terms == 0
            || model.adapter.is_some()
        {
            return Err(Error::Invalid("continuous limits or model"));
        }
        Ok(Self {
            model,
            limits,
            kv_per_token,
            cache_format,
            arena: None,
            next_id: 1,
            clock: 0,
            requests: BTreeMap::new(),
            queue: VecDeque::new(),
            primary: None,
        })
    }
    /// Shared arena mode: all independently admitted and replayed sessions
    /// use the same bounded native page allocator. Logical scheduler budgets
    /// remain in force; physical slot exhaustion is a transactional error.
    pub fn with_packed_cache_arena(
        model: &'a VulkanModel,
        limits: ContinuousLimits,
        arena: &PackedKvArena,
    ) -> Result<Self> {
        let _ = model.session_with_packed_cache_arena(arena)?;
        let mut s = Self::with_cache_format(model, limits, CacheFormat::Packed(arena.format()))?;
        s.arena = Some(arena.clone());
        Ok(s)
    }
    fn fresh_session(&self, adapter: Option<&AdapterLease>) -> Result<Session<'a>> {
        let mut s = match adapter {
            Some(a) => self
                .model
                .session_with_adapter_and_cache_format(a.clone(), self.cache_format)?,
            None => self.model.session_with_cache_format(self.cache_format)?,
        };
        if let Some(arena) = &self.arena {
            s.set_empty_arena(arena)?;
        }
        Ok(s)
    }
    pub fn admit(
        &mut self,
        prompt: &[usize],
        options: ContinuousOptions,
        adapter: Option<AdapterLease>,
    ) -> Result<ContinuousId> {
        if self.queue.len() >= self.limits.max_live_requests
            || self.requests.len() >= self.limits.max_tracked_requests
        {
            return Err(Error::Limit("continuous request count"));
        }
        if prompt.is_empty()
            || options.max_new_tokens == 0
            || options.deadline.is_some_and(|d| d <= self.clock)
        {
            return Err(Error::Invalid("continuous request options"));
        }
        if let Some(&bad) = prompt.iter().find(|&&x| x >= self.model.config.vocab) {
            return Err(Error::InvalidToken(bad));
        }
        if let Some(eos) = options.eos {
            if eos >= self.model.config.vocab {
                return Err(Error::InvalidToken(eos));
            }
        }
        let history_max = checked_add(prompt.len(), options.max_new_tokens)?;
        let last_evaluated = history_max - 1;
        let retained = checked_mul(last_evaluated, self.kv_per_token)?;
        let transient = checked_add(retained, retained - self.kv_per_token)?;
        if last_evaluated > self.model.config.max_sequence
            || last_evaluated > self.limits.max_request_evaluations
            || retained > self.limits.max_retained_kv_bytes
            || transient > self.limits.max_transaction_kv_bytes
        {
            return Err(Error::Limit("continuous request cannot fit alone"));
        }
        let (temperature, rng) = options.sampling.state()?;
        let mut history = reserve(history_max)?;
        history.extend_from_slice(prompt);
        // Check adapter ownership on admission, even without allocating KV.
        let mut session = self.fresh_session(adapter.as_ref())?;
        // A request must be able to execute its worst-position single wave
        // alone, otherwise the queue could admit a permanently blocked row.
        session.position = last_evaluated - 1;
        request_batch::preflight(
            std::slice::from_ref(&session),
            &[&[prompt[0]]],
            self.limits.batch,
        )?;
        session.position = 0;
        let id = ContinuousId(self.next_id);
        self.next_id = self.next_id.checked_add(1).ok_or(Error::Overflow)?;
        self.requests.insert(
            id,
            Request {
                session: Some(session),
                adapter,
                history,
                prompt_len: prompt.len(),
                max_new: options.max_new_tokens,
                eos: options.eos,
                deadline: options.deadline,
                temperature,
                rng,
                high_water: 0,
                evaluations: 0,
                finish: None,
            },
        );
        self.queue.push_back(id);
        Ok(id)
    }
    pub fn status(&self, id: ContinuousId) -> Result<ContinuousStatus> {
        let r = self
            .requests
            .get(&id)
            .ok_or(Error::Invalid("unknown request"))?;
        Ok(ContinuousStatus {
            position: r.position(),
            prompt_tokens: r.prompt_len,
            generated_tokens: r.generated().len(),
            evaluations: r.evaluations,
            high_water: r.high_water,
            cache_bytes: r.cache_bytes()?,
            finish: r.finish,
        })
    }
    pub fn generated(&self, id: ContinuousId) -> Result<&[usize]> {
        self.requests
            .get(&id)
            .map(Request::generated)
            .ok_or(Error::Invalid("unknown request"))
    }
    pub fn retained_kv_bytes(&self) -> Result<usize> {
        self.requests
            .values()
            .try_fold(0, |a, r| checked_add(a, r.cache_bytes()?))
    }
    fn finish(&mut self, id: ContinuousId, reason: ContinuousFinish) -> Result<ContinuousEvent> {
        let r = self
            .requests
            .get_mut(&id)
            .ok_or(Error::Invalid("unknown request"))?;
        if r.finish.is_some() {
            return Err(Error::Invalid("request already finished"));
        }
        r.session = None;
        r.adapter = None;
        r.finish = Some(reason);
        self.queue.retain(|&x| x != id);
        if self.primary == Some(id) {
            self.primary = None;
        }
        Ok(ContinuousEvent::Finished { id, reason })
    }
    pub fn cancel(&mut self, id: ContinuousId) -> Result<ContinuousEvent> {
        self.finish(id, ContinuousFinish::Cancelled)
    }
    /// Reclaim completed history metadata and allow another admission.
    pub fn reap(&mut self, id: ContinuousId) -> Result<Vec<usize>> {
        let state = self.status(id)?;
        if state.finish.is_none() {
            return Err(Error::Invalid("request not finished"));
        }
        let mut r = self
            .requests
            .remove(&id)
            .ok_or(Error::Invalid("unknown request"))?;
        Ok(r.history.split_off(r.prompt_len))
    }
    pub fn active_requests(&self) -> usize {
        self.queue.len()
    }

    /// One native ragged wave; dynamically admitted/cancelled requests may
    /// join or leave between ticks. A global cancellation callback can abort
    /// native execution before any selected candidate state or RNG is published.
    pub fn tick(&mut self, now: u64, mut cancel: impl FnMut() -> bool) -> Result<ContinuousReport> {
        if now < self.clock {
            return Err(Error::Invalid("non-monotonic continuous clock"));
        }
        if cancel() {
            return Err(Error::Cancelled);
        }
        self.clock = now;
        let gpu = self.model.backend();
        let mut report = ContinuousReport {
            device_live_bytes_before: gpu.memory_usage().device.live_bytes,
            ..Default::default()
        };
        let expired = self
            .queue
            .iter()
            .filter_map(|id| {
                let r = &self.requests[id];
                if r.deadline.is_some_and(|d| d <= now) {
                    Some((*id, ContinuousFinish::Deadline))
                } else if r.evaluations >= self.limits.max_request_evaluations {
                    Some((*id, ContinuousFinish::WorkLimit))
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        for (id, why) in expired {
            report.events.push(self.finish(id, why)?);
        }
        if self.primary.is_none() {
            self.primary = self.queue.front().copied();
        }
        let order = self
            .primary
            .into_iter()
            .chain(
                self.queue
                    .iter()
                    .copied()
                    .filter(|id| Some(*id) != self.primary),
            )
            .collect::<Vec<_>>();
        // The budget includes all selected old and candidate KV buffers.
        // Nonselected caches are preserved if room permits, evicted otherwise.
        let mut ids = Vec::new();
        let mut sessions = Vec::new();
        let mut token_rows: Vec<[usize; 1]> = Vec::new();
        let mut new_charge = 0usize;
        let mut old_charge = 0usize;
        for id in order {
            if ids.len()
                >= self
                    .limits
                    .batch
                    .max_requests
                    .min(self.limits.batch.max_total_tokens)
            {
                break;
            }
            let r = &self.requests[&id];
            let pos = r.position();
            let token = *r
                .history
                .get(pos)
                .ok_or(Error::Invalid("missing pending token"))?;
            let old = r.cache_bytes()?;
            let next = checked_mul(checked_add(pos, 1)?, self.kv_per_token)?;
            let planned = checked_add(new_charge, next)?;
            let old_planned = checked_add(old_charge, old)?;
            if planned > self.limits.max_retained_kv_bytes
                || checked_add(old_planned, planned)? > self.limits.max_transaction_kv_bytes
            {
                continue;
            }
            let session = match &r.session {
                Some(s) => s.fork(),
                None => self.fresh_session(r.adapter.as_ref())?,
            };
            sessions.push(session);
            token_rows.push([token]);
            let refs = token_rows
                .iter()
                .map(<[usize; 1]>::as_slice)
                .collect::<Vec<_>>();
            match request_batch::preflight(&sessions, &refs, self.limits.batch) {
                Ok(_) => {}
                Err(Error::Limit(_)) if !ids.is_empty() => {
                    sessions.pop();
                    token_rows.pop();
                    continue;
                }
                Err(e) => return Err(e),
            }
            ids.push(id);
            new_charge = planned;
            old_charge = old_planned;
        }
        if !self.queue.is_empty() && ids.is_empty() {
            return Err(Error::Limit("no admissible continuous wave"));
        }
        let current = self.retained_kv_bytes()?;
        let mut idle_charge = current.checked_sub(old_charge).ok_or(Error::Overflow)?;
        // Evict least-favored idle rows only as needed. Never evict a row
        // selected for this native call, whose old buffers are still owned.
        let victims = self
            .queue
            .iter()
            .rev()
            .copied()
            .filter(|id| !ids.contains(id))
            .collect::<Vec<_>>();
        for id in victims {
            let retained = checked_add(idle_charge, new_charge)?;
            let transaction = checked_add(retained, old_charge)?;
            if retained <= self.limits.max_retained_kv_bytes
                && transaction <= self.limits.max_transaction_kv_bytes
            {
                break;
            }
            let r = self
                .requests
                .get_mut(&id)
                .ok_or(Error::Invalid("missing victim"))?;
            let released = r.cache_bytes()?;
            if released > 0 {
                r.session = None;
                idle_charge = idle_charge.checked_sub(released).ok_or(Error::Overflow)?;
                report.events.push(ContinuousEvent::Preempted {
                    id,
                    released_bytes: released,
                });
            }
        }
        report.transaction_kv_bytes =
            checked_add(checked_add(idle_charge, old_charge)?, new_charge)?;
        if report.transaction_kv_bytes > self.limits.max_transaction_kv_bytes
            || checked_add(idle_charge, new_charge)? > self.limits.max_retained_kv_bytes
        {
            return Err(Error::Limit("continuous KV transaction"));
        }
        if !ids.is_empty() {
            let refs = token_rows
                .iter()
                .map(<[usize; 1]>::as_slice)
                .collect::<Vec<_>>();
            let (outputs, native) = append_grouped_requests_device(
                &mut sessions,
                &refs,
                self.limits.batch,
                &mut cancel,
            )?;
            report.native = native;
            // Validate and sample all newly evaluable rows before publishing.
            // Replayed prompt rows are not downloaded; only actual next-token
            // logits cross the device boundary.
            let mut sampled = Vec::new();
            for ((id, session), output) in ids.iter().zip(&sessions).zip(outputs) {
                check_cancel(&mut cancel)?;
                let r = &self.requests[id];
                let selected = if session.position() == r.history.len() {
                    let buf = output
                        .first()
                        .ok_or(Error::Invalid("missing native logits"))?;
                    let logits = gpu.download(buf)?;
                    report.native.explicit_logit_readback_bytes = report
                        .native
                        .explicit_logit_readback_bytes
                        .checked_add(buf.logical_bytes())
                        .ok_or(Error::Overflow)?;
                    let mut rng = r.rng;
                    let token = sample(&logits, r.temperature, &mut rng)?;
                    Some((token, rng))
                } else {
                    None
                };
                sampled.push(selected);
            }
            check_cancel(&mut cancel)?;
            for ((id, session), selected) in ids.into_iter().zip(sessions).zip(sampled) {
                let r = self
                    .requests
                    .get_mut(&id)
                    .ok_or(Error::Invalid("request vanished"))?;
                let position = session.position();
                let replay = position <= r.high_water;
                r.high_water = r.high_water.max(position);
                r.evaluations += 1;
                r.session = Some(session);
                report.events.push(ContinuousEvent::Evaluated {
                    id,
                    position,
                    replay,
                });
                let mut finish = None;
                if let Some((token, rng)) = selected {
                    r.rng = rng;
                    r.history.push(token);
                    report.events.push(ContinuousEvent::Token { id, token });
                    if r.eos == Some(token) {
                        finish = Some(ContinuousFinish::Eos);
                    } else if r.generated().len() >= r.max_new {
                        finish = Some(ContinuousFinish::TokenLimit);
                    }
                    // Rotate after progress; primary replay remains pinned
                    // until a genuinely new token is emitted.
                    self.queue.retain(|&x| x != id);
                    self.queue.push_back(id);
                    if self.primary == Some(id) {
                        self.primary = None;
                    }
                }
                if let Some(why) = finish {
                    report.events.push(self.finish(id, why)?);
                }
            }
        }
        report.retained_kv_bytes = self.retained_kv_bytes()?;
        let device = gpu.memory_usage().device;
        report.device_live_bytes_after = device.live_bytes;
        report.device_peak_live_bytes = device.peak_live_bytes;
        Ok(report)
    }
}

fn check_cancel(cancel: &mut impl FnMut() -> bool) -> Result<()> {
    if cancel() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deterministic_sampling_ties_bounds_and_rng() {
        let mut state = 15;
        assert_eq!(sample(&[1., 2., 2.], 0., &mut state).unwrap(), 1);
        assert_eq!(state, 15);
        assert!(sample(&[0., f32::NAN], 0.7, &mut state).is_err());
        assert_eq!(state, 15);
        let mut first = state;
        let mut second = state;
        let mut hist = [0usize; 3];
        for _ in 0..10000 {
            let a = sample(&[-1., 0., 1.], 1., &mut first).unwrap();
            let b = sample(&[-1., 0., 1.], 1., &mut second).unwrap();
            assert_eq!(a, b);
            hist[a] += 1;
        }
        assert_eq!(first, second);
        let reference = [(-1f64).exp(), 1., 1f64.exp()];
        let sum = reference.iter().sum::<f64>();
        for (actual, expected) in hist.into_iter().zip(reference) {
            assert!((actual as f64 / 10000. - expected / sum).abs() < 0.015);
        }
    }
}
