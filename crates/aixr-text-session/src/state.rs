//! LE data-only checkpoint format, verified replay. Not authenticated.
use crate::{add, mul, AdvancedSampling, Budget, Engine, Error, Result, Sampling, Session, Status};
use aixr_tokenizer::TokenId;
pub const CHECKPOINT_VERSION: u32 = 3;
const SAMPLE_VERSION: u32 = 2;
const ADVANCED_BYTES: usize = 48;
const GREEDY_VERSION: u32 = 1;
const SAMPLE_BYTES: usize = 40;
const MAGIC: &[u8; 8] = b"AIXRSESS";
const HEADER: usize = 8 + 4 + 32 + 1 + 8 * 4;
fn usize_u64(n: usize) -> Result<u64> {
    u64::try_from(n).map_err(|_| Error::Overflow)
}
fn status_code(s: Status) -> u8 {
    match s {
        Status::Running => 0,
        Status::Eos => 1,
        Status::TokenLimit => 2,
        Status::ByteLimit => 3,
        Status::Cancelled => 4,
    }
}
fn decode_status(x: u8) -> Result<Status> {
    match x {
        0 => Ok(Status::Running),
        1 => Ok(Status::Eos),
        2 => Ok(Status::TokenLimit),
        3 => Ok(Status::ByteLimit),
        4 => Ok(Status::Cancelled),
        _ => Err(Error::Invalid("checkpoint status")),
    }
}
impl Session<'_, '_> {
    pub fn checkpoint(&self) -> Result<Vec<u8>> {
        self.checkpoint_with_cap(self.engine.limits.max_checkpoint_bytes)
    }
    fn checkpoint_with_cap(&self, cap: usize) -> Result<Vec<u8>> {
        let count = add(self.prompt.len(), self.generated.len())?;
        let version = match self.sampling() {
            Sampling::Greedy => GREEDY_VERSION,
            Sampling::Sample { .. } => SAMPLE_VERSION,
            Sampling::Advanced(_) => CHECKPOINT_VERSION,
        };
        let header = match version {
            GREEDY_VERSION => HEADER,
            SAMPLE_VERSION => add(HEADER, SAMPLE_BYTES)?,
            _ => add(add(HEADER, SAMPLE_BYTES)?, ADVANCED_BYTES)?,
        };
        let size = add(header, mul(count, 4)?)?;
        if size > cap {
            return Err(Error::Limit("checkpoint bytes"));
        }
        let mut v = Vec::new();
        v.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
        v.extend(MAGIC);
        v.extend(version.to_le_bytes());
        v.extend(self.engine.fingerprint);
        v.push(status_code(self.status));
        for n in [
            self.budget.max_new_tokens,
            self.budget.max_new_bytes,
            self.prompt.len(),
            self.generated.len(),
        ] {
            v.extend(usize_u64(n)?.to_le_bytes());
        }
        if let Sampling::Sample {
            temperature,
            top_k,
            top_p,
            seed,
        } = self.sampling()
        {
            v.extend(temperature.to_le_bytes());
            v.extend(usize_u64(top_k.unwrap_or(0))?.to_le_bytes());
            v.extend(top_p.to_le_bytes());
            v.extend(seed.to_le_bytes());
            v.extend(self.rng_state().to_le_bytes());
        } else if let Sampling::Advanced(c) = self.sampling() {
            v.extend(c.temperature.to_le_bytes());
            v.extend(usize_u64(c.top_k.unwrap_or(0))?.to_le_bytes());
            v.extend(c.top_p.to_le_bytes());
            v.extend(c.seed.to_le_bytes());
            v.extend(self.rng_state().to_le_bytes());
            v.extend(c.min_p.to_le_bytes());
            v.extend(usize_u64(c.min_keep)?.to_le_bytes());
            v.extend(usize_u64(c.last_n)?.to_le_bytes());
            v.extend(c.repeat_penalty.to_le_bytes());
            v.extend(c.frequency_penalty.to_le_bytes());
            v.extend(c.presence_penalty.to_le_bytes());
        }
        for &id in self.prompt.iter().chain(&self.generated) {
            v.extend(id.to_le_bytes());
        }
        Ok(v)
    }
}
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let end = add(self.pos, N)?;
        let bytes = self
            .data
            .get(self.pos..end)
            .ok_or(Error::Invalid("truncated checkpoint"))?;
        self.pos = end;
        Ok(bytes.try_into().expect("checked length"))
    }
    fn size(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.take()?)).map_err(|_| Error::Overflow)
    }
}
struct History {
    status: Status,
    budget: Budget,
    sampling: Sampling,
    saved_rng: u64,
    prompt: Vec<TokenId>,
    generated: Vec<TokenId>,
}
impl<'data> Engine<'data> {
    /// Restores by replaying all prompt and generated IDs. Generated history
    /// must agree with deterministic configured selection and stop policy.
    pub fn restore(&self, checkpoint: &[u8]) -> Result<Session<'_, 'data>> {
        self.restore_checked(checkpoint, |_, _| Ok(()))
    }
    pub(crate) fn restore_checked(
        &self,
        checkpoint: &[u8],
        admit: impl FnOnce(usize, Budget) -> Result<()>,
    ) -> Result<Session<'_, 'data>> {
        let History {
            status,
            budget,
            sampling,
            saved_rng,
            prompt,
            generated,
        } = self.parse_history(checkpoint, admit)?;
        let mut session = self.start_tokens_with_sampling(&prompt, budget, sampling)?;
        for expected in generated {
            if session.step()? != Some(expected) {
                return Err(Error::HistoryMismatch);
            }
        }
        if status == Status::ByteLimit
            && session.status == Status::Running
            && session.step()?.is_some()
        {
            return Err(Error::HistoryMismatch);
        }
        if status == Status::Cancelled {
            session.cancel();
        }
        if session.status != status || session.rng_state() != saved_rng {
            return Err(Error::HistoryMismatch);
        }
        Ok(session)
    }
    fn parse_history(
        &self,
        checkpoint: &[u8],
        admit: impl FnOnce(usize, Budget) -> Result<()>,
    ) -> Result<History> {
        if checkpoint.len() > self.limits.max_checkpoint_bytes {
            return Err(Error::Limit("checkpoint bytes"));
        }
        let mut r = Reader {
            data: checkpoint,
            pos: 0,
        };
        if &r.take::<8>()? != MAGIC {
            return Err(Error::Invalid("checkpoint magic"));
        }
        let version = u32::from_le_bytes(r.take()?);
        if !matches!(
            version,
            GREEDY_VERSION | SAMPLE_VERSION | CHECKPOINT_VERSION
        ) {
            return Err(Error::Invalid("checkpoint version/magic"));
        }
        if r.take::<32>()? != self.fingerprint {
            return Err(Error::Fingerprint);
        }
        let status = decode_status(r.take::<1>()?[0])?;
        let budget = Budget {
            max_new_tokens: r.size()?,
            max_new_bytes: r.size()?,
        };
        let np = r.size()?;
        let ng = r.size()?;
        let (sampling, saved_rng, header) = if version != GREEDY_VERSION {
            let temperature = f64::from_le_bytes(r.take()?);
            let k = r.size()?;
            let top_p = f64::from_le_bytes(r.take()?);
            let seed = u64::from_le_bytes(r.take()?);
            let rng = u64::from_le_bytes(r.take()?);
            let sampling = if version == CHECKPOINT_VERSION {
                Sampling::Advanced(AdvancedSampling {
                    temperature,
                    top_k: (k != 0).then_some(k),
                    top_p,
                    seed,
                    min_p: f64::from_le_bytes(r.take()?),
                    min_keep: r.size()?,
                    last_n: r.size()?,
                    repeat_penalty: f64::from_le_bytes(r.take()?),
                    frequency_penalty: f64::from_le_bytes(r.take()?),
                    presence_penalty: f64::from_le_bytes(r.take()?),
                })
            } else {
                Sampling::Sample {
                    temperature,
                    top_k: (k != 0).then_some(k),
                    top_p,
                    seed,
                }
            };
            sampling.validate()?;
            let header = add(HEADER, SAMPLE_BYTES)?;
            (
                sampling,
                rng,
                if version == CHECKPOINT_VERSION {
                    add(header, ADVANCED_BYTES)?
                } else {
                    header
                },
            )
        } else {
            (Sampling::Greedy, 0, HEADER)
        };
        if np > self.limits.runtime.max_prompt_tokens
            || ng > budget.max_new_tokens
            || budget.max_new_tokens > self.limits.runtime.max_generated_tokens
        {
            return Err(Error::Limit("checkpoint tokens"));
        }
        let size = add(header, mul(add(np, ng)?, 4)?)?;
        if size != checkpoint.len() {
            return Err(Error::Invalid("checkpoint size"));
        }
        // Bounds and aggregate scheduler admission precede all decoder replay.
        admit(np, budget)?;
        let mut prompt = Vec::new();
        prompt
            .try_reserve_exact(np)
            .map_err(|_| Error::Allocation)?;
        for _ in 0..np {
            prompt.push(TokenId::from_le_bytes(r.take()?));
        }
        let mut generated = Vec::new();
        generated
            .try_reserve_exact(ng)
            .map_err(|_| Error::Allocation)?;
        for _ in 0..ng {
            generated.push(TokenId::from_le_bytes(r.take()?));
        }
        Ok(History {
            status,
            budget,
            sampling,
            saved_rng,
            prompt,
            generated,
        })
    }
}

const NATIVE_MAGIC: &[u8; 8] = b"AIXRNAT1";
const NATIVE_HEADER: usize = 8 + 8 * 3;
const NATIVE_HASH: usize = 32;

impl Session<'_, '_> {
    /// Explicit trusted-state continuation: history, native KV, logits and
    /// sampler state, not the legacy replay-verified history-only format.
    /// Snapshot integrity cannot authenticate who supplied the state.
    pub fn checkpoint_native(&self) -> Result<Vec<u8>> {
        self.checkpoint_native_with_cap(self.engine.limits.max_checkpoint_bytes)
    }
    pub(crate) fn checkpoint_native_with_cap(&self, requested_cap: usize) -> Result<Vec<u8>> {
        use sha2::{Digest, Sha256};
        let cap = self.engine.limits.max_checkpoint_bytes.min(requested_cap);
        let history = self.checkpoint_with_cap(cap)?;
        let logits_len = mul(self.logits.len(), 4)?;
        let overhead = add(
            add(add(NATIVE_HEADER, history.len())?, logits_len)?,
            NATIVE_HASH,
        )?;
        let kv = self.decoder.snapshot(
            cap.checked_sub(overhead)
                .ok_or(Error::Limit("native checkpoint bytes"))?,
        )?;
        let size = add(overhead, kv.len())?;
        if size > cap {
            return Err(Error::Limit("native checkpoint bytes"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
        out.extend(NATIVE_MAGIC);
        for n in [history.len(), logits_len, kv.len()] {
            out.extend(usize_u64(n)?.to_le_bytes());
        }
        out.extend(history);
        for &x in &self.logits {
            if !x.is_finite() {
                return Err(Error::Invalid("native logits"));
            }
            out.extend(x.to_le_bytes());
        }
        out.extend(kv);
        let digest = Sha256::digest(&out);
        out.extend(digest);
        Ok(out)
    }
}
impl<'data> Engine<'data> {
    /// Restore a trusted native snapshot without any prompt or token replay.
    /// The caller must authenticate/trust snapshots independently; a matching
    /// checksum is not proof of numerical authenticity. For untrusted
    /// history use restore(), which recomputes model outputs.
    pub fn restore_native(&self, checkpoint: &[u8]) -> Result<Session<'_, 'data>> {
        self.restore_native_checked(checkpoint, |_, _| Ok(()))
    }
    pub(crate) fn restore_native_checked(
        &self,
        checkpoint: &[u8],
        admit: impl FnOnce(usize, Budget) -> Result<()>,
    ) -> Result<Session<'_, 'data>> {
        use aixr_tokenizer::Piece;
        use sha2::{Digest, Sha256};
        if checkpoint.len() > self.limits.max_checkpoint_bytes {
            return Err(Error::Limit("native checkpoint bytes"));
        }
        let mut r = Reader {
            data: checkpoint,
            pos: 0,
        };
        if &r.take::<8>()? != NATIVE_MAGIC {
            return Err(Error::Invalid("native checkpoint magic"));
        }
        let history_len = r.size()?;
        let logits_len = r.size()?;
        let kv_len = r.size()?;
        if logits_len != mul(self.model.config().vocab, 4)? {
            return Err(Error::Invalid("native logits size"));
        }
        let h_end = add(NATIVE_HEADER, history_len)?;
        let l_end = add(h_end, logits_len)?;
        let kv_end = add(l_end, kv_len)?;
        if add(kv_end, NATIVE_HASH)? != checkpoint.len() {
            return Err(Error::Invalid("native checkpoint size"));
        }
        let expected = Sha256::digest(&checkpoint[..kv_end]);
        if expected[..] != checkpoint[kv_end..] {
            return Err(Error::Invalid("native checkpoint checksum"));
        }
        let History {
            status,
            budget,
            sampling,
            saved_rng,
            prompt,
            generated,
        } = self.parse_history(&checkpoint[NATIVE_HEADER..h_end], admit)?;
        self.validate_prompt(&prompt, budget)?;
        let mut bytes = Vec::new();
        let mut committed = 0usize;
        for (i, &id) in generated.iter().enumerate() {
            if self.is_stop(id) {
                if status != Status::Eos || i + 1 != generated.len() {
                    return Err(Error::Invalid("native stop history"));
                }
            } else {
                let Piece::Bytes(piece) = self.tokenizer.piece(id)? else {
                    return Err(Error::Invalid("native control history"));
                };
                if add(bytes.len(), piece.len())? > budget.max_new_bytes {
                    return Err(Error::Limit("native generated bytes"));
                }
                bytes
                    .try_reserve(piece.len())
                    .map_err(|_| Error::Allocation)?;
                bytes.extend(piece);
                committed = add(committed, 1)?;
            }
        }
        let has_stop = generated.last().is_some_and(|&id| self.is_stop(id));
        if match status {
            Status::Eos => !has_stop,
            Status::TokenLimit => has_stop || generated.len() != budget.max_new_tokens,
            Status::Running | Status::Cancelled | Status::ByteLimit => {
                has_stop || generated.len() >= budget.max_new_tokens
            }
        } {
            return Err(Error::Invalid("native history status"));
        }
        let mut sampler = crate::Sampler::new(sampling)?;
        // Exact deterministic PRNG state is derivable from committed choices,
        // including a terminal stop token. Rejected byte-limit draws never commit.
        if sampler.expected_state_after(generated.len()) != saved_rng {
            return Err(Error::HistoryMismatch);
        }
        sampler.restore_state(saved_rng);
        let mut logits = Vec::new();
        logits
            .try_reserve_exact(self.model.config().vocab)
            .map_err(|_| Error::Allocation)?;
        for word in checkpoint[h_end..l_end].as_chunks::<4>().0 {
            let value = f32::from_le_bytes(*word);
            if !value.is_finite() {
                return Err(Error::Invalid("native logits"));
            }
            logits.push(value)
        }
        if status == Status::ByteLimit {
            // Validate the terminal non-committing choice from saved logits.
            let mut next = sampler;
            let id = self.select(&logits, &mut next, &prompt, &generated)?;
            let Piece::Bytes(piece) = self.tokenizer.piece(id)? else {
                return Err(Error::Invalid("native byte-limit choice"));
            };
            if add(bytes.len(), piece.len())? <= budget.max_new_bytes {
                return Err(Error::Invalid("native byte-limit status"));
            }
        }
        let decoder = self
            .model
            .restore_snapshot(&checkpoint[l_end..kv_end], self.limits.max_checkpoint_bytes)?;
        if decoder.position() != add(prompt.len(), committed)? {
            return Err(Error::Invalid("native KV position"));
        }
        Ok(Session {
            engine: self,
            decoder,
            sampler,
            prompt,
            generated,
            bytes,
            logits,
            budget,
            status,
        })
    }
}
