//! LE data-only checkpoint format, verified replay. Not authenticated.
use crate::{add, mul, Budget, Engine, Error, Result, Sampling, Session, Status};
use aixr_tokenizer::TokenId;
pub const CHECKPOINT_VERSION: u32 = 2;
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
        let count = add(self.prompt.len(), self.generated.len())?;
        let sample = matches!(self.sampling(), Sampling::Sample { .. });
        let header = if sample {
            add(HEADER, SAMPLE_BYTES)?
        } else {
            HEADER
        };
        let size = add(header, mul(count, 4)?)?;
        if size > self.engine.limits.max_checkpoint_bytes {
            return Err(Error::Limit("checkpoint bytes"));
        }
        let mut v = Vec::new();
        v.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
        v.extend(MAGIC);
        v.extend(
            (if sample {
                CHECKPOINT_VERSION
            } else {
                GREEDY_VERSION
            })
            .to_le_bytes(),
        );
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
        if !matches!(version, GREEDY_VERSION | CHECKPOINT_VERSION) {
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
        let (sampling, saved_rng, header) = if version == CHECKPOINT_VERSION {
            let temperature = f64::from_le_bytes(r.take()?);
            let k = r.size()?;
            let top_p = f64::from_le_bytes(r.take()?);
            let seed = u64::from_le_bytes(r.take()?);
            let rng = u64::from_le_bytes(r.take()?);
            let sampling = Sampling::Sample {
                temperature,
                top_k: (k != 0).then_some(k),
                top_p,
                seed,
            };
            sampling.validate()?;
            (sampling, rng, add(HEADER, SAMPLE_BYTES)?)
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
        let mut session = self.start_tokens_with_sampling(&prompt, budget, sampling)?;
        for _ in 0..ng {
            let expected = TokenId::from_le_bytes(r.take()?);
            if session.step()? != Some(expected) {
                return Err(Error::HistoryMismatch);
            }
        }
        // ByteLimit occurs on a noncommitting step; cancellation is an
        // explicit external event and can be restored only from Running.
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
}
