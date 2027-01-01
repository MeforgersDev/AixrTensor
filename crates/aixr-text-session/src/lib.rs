//! Data-only resumable generation. Checkpoints store history, not KV
//! bytes; restore replays native model tokens with deterministic verification.
mod batch;
mod beam;
pub use beam::{BeamConfig, BeamHypothesis, BeamResult};
mod cfg;
mod grammar;
pub use cfg::{
    CfgGrammar, CfgLimits, CfgMaskMode, CfgProduction, CfgSession, CfgState, CfgSymbol,
    JsonGrammarSchema,
};
pub use grammar::{ByteGrammar, ConstrainedSession, GrammarLimits, Transition};
mod continuous;
mod continuous_prefix;
pub use continuous_prefix::{ContinuousPrefixConfig, ContinuousPrefixStats};
mod scheduler;
pub use continuous::{
    ContinuousConfig, ContinuousScheduler, ContinuousTick, Event as ContinuousEvent, Finish,
    Request, RequestId,
};
pub use scheduler::{Scheduler, SequenceId, Tick, Usage};
mod sampler;
mod speculative;
pub use sampler::{AdvancedSampling, Sampler, Sampling};
pub use speculative::{
    Distribution, Outcome, Proposal, RejectionSampler, SpeculativeLimits, SpeculativeSession,
    Verification,
};
pub mod disaggregate;
pub mod http;
mod state;
use aixr_compact_decoder::{Model, Session as Decoder};
use aixr_tokenizer::{EncodeSpecial, Piece, TokenId, Tokenizer};
pub use batch::Batch;
pub use state::CHECKPOINT_VERSION;

#[derive(Debug)]
pub enum Error {
    Decoder(aixr_compact_decoder::Error),
    Tokenizer(aixr_tokenizer::Error),
    Gguf(aixr_gguf::Error),
    Invalid(&'static str),
    Limit(&'static str),
    Overflow,
    Allocation,
    Fingerprint,
    HistoryMismatch,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
impl From<aixr_compact_decoder::Error> for Error {
    fn from(e: aixr_compact_decoder::Error) -> Self {
        Self::Decoder(e)
    }
}
impl From<aixr_tokenizer::Error> for Error {
    fn from(e: aixr_tokenizer::Error) -> Self {
        Self::Tokenizer(e)
    }
}
impl From<aixr_gguf::Error> for Error {
    fn from(e: aixr_gguf::Error) -> Self {
        Self::Gguf(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}
#[derive(Clone, Debug)]
pub struct Limits {
    pub runtime: aixr_text_runtime::Limits,
    pub max_checkpoint_bytes: usize,
    pub max_sequences: usize,
    /// Aggregate maximum future KV payload in a batch (conservative reserve).
    pub max_batch_cache_bytes: usize,
    /// Aggregate projection/attention dot-term upper bound for admitted sequences.
    pub max_batch_dot_terms: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            runtime: Default::default(),
            max_checkpoint_bytes: 4 * 1024 * 1024,
            max_sequences: 32,
            max_batch_cache_bytes: 256 * 1024 * 1024,
            max_batch_dot_terms: 4_000_000_000,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Running,
    Eos,
    TokenLimit,
    ByteLimit,
    Cancelled,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub max_new_tokens: usize,
    pub max_new_bytes: usize,
}
pub struct Engine<'data> {
    model: Model<'data>,
    tokenizer: Tokenizer,
    eos: TokenId,
    fingerprint: [u8; 32],
    limits: Limits,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadFamily {
    Custom,
    LlamaSpm,
    LlamaBpe,
    Qwen2Bpe,
    Qwen3Bpe,
    GemmaSpm,
    GemmaSpmFp16Gelu,
}
impl<'data> Engine<'data> {
    pub fn load(bytes: &'data [u8], limits: Limits) -> Result<Self> {
        Self::load_family(bytes, limits, LoadFamily::Custom)
    }
    /// Opt-in standard GGUF Llama architecture and scored SPM tokenizer.
    pub fn load_llama(bytes: &'data [u8], limits: Limits) -> Result<Self> {
        Self::load_family(bytes, limits, LoadFamily::LlamaSpm)
    }
    pub fn load_llama_bpe(bytes: &'data [u8], limits: Limits) -> Result<Self> {
        Self::load_family(bytes, limits, LoadFamily::LlamaBpe)
    }
    pub fn load_qwen2(bytes: &'data [u8], limits: Limits) -> Result<Self> {
        Self::load_family(bytes, limits, LoadFamily::Qwen2Bpe)
    }
    pub fn load_qwen3(bytes: &'data [u8], limits: Limits) -> Result<Self> {
        Self::load_family(bytes, limits, LoadFamily::Qwen3Bpe)
    }
    pub fn load_gemma(bytes: &'data [u8], limits: Limits) -> Result<Self> {
        Self::load_family(bytes, limits, LoadFamily::GemmaSpm)
    }
    pub fn load_gemma_fp16_gelu(bytes: &'data [u8], limits: Limits) -> Result<Self> {
        Self::load_family(bytes, limits, LoadFamily::GemmaSpmFp16Gelu)
    }
    fn load_family(bytes: &'data [u8], limits: Limits, family: LoadFamily) -> Result<Self> {
        if bytes.len() > limits.runtime.decoder.loader.max_file_bytes {
            return Err(Error::Limit("file bytes"));
        }
        let g = aixr_gguf::parse(bytes, &limits.runtime.decoder.loader.container)?;
        let tokenizer = match family {
            LoadFamily::Custom => aixr_tokenizer::from_gguf(&g, limits.runtime.tokenizer)?,
            LoadFamily::LlamaSpm | LoadFamily::GemmaSpm | LoadFamily::GemmaSpmFp16Gelu => {
                aixr_tokenizer::from_llama_gguf(&g, limits.runtime.tokenizer)?
            }
            LoadFamily::LlamaBpe | LoadFamily::Qwen2Bpe | LoadFamily::Qwen3Bpe => {
                let qwen = g.metadata.get("tokenizer.ggml.pre")
                    == Some(&aixr_gguf::Value::String("qwen2"));
                if qwen != matches!(family, LoadFamily::Qwen2Bpe | LoadFamily::Qwen3Bpe) {
                    return Err(Error::Invalid("pretokenizer/model family mismatch"));
                }
                aixr_tokenizer::from_gpt2_gguf(&g, limits.runtime.tokenizer)?
            }
        };
        let eos = if let Some(ids) = tokenizer.special_ids() {
            ids.eos
        } else {
            match g.metadata.get("aixr.generation.eos_id") {
                Some(aixr_gguf::Value::U32(id)) => *id,
                _ => return Err(Error::Invalid("EOS metadata")),
            }
        };
        if !matches!(tokenizer.piece(eos)?, Piece::Special(_)) {
            return Err(Error::Invalid("EOS not special"));
        }
        drop(g);
        let model = match family {
            LoadFamily::Custom => {
                aixr_compact_decoder::load_allow_text_metadata(bytes, &limits.runtime.decoder)?
            }
            LoadFamily::LlamaSpm | LoadFamily::LlamaBpe => {
                aixr_compact_decoder::load_llama(bytes, &limits.runtime.decoder)?
            }
            LoadFamily::Qwen2Bpe => {
                aixr_compact_decoder::load_qwen2(bytes, &limits.runtime.decoder)?
            }
            LoadFamily::Qwen3Bpe => {
                aixr_compact_decoder::load_qwen3(bytes, &limits.runtime.decoder)?
            }
            LoadFamily::GemmaSpm => {
                aixr_compact_decoder::load_gemma(bytes, &limits.runtime.decoder)?
            }
            LoadFamily::GemmaSpmFp16Gelu => {
                aixr_compact_decoder::load_gemma(bytes, &limits.runtime.decoder)?
                    .with_gemma_fp16_gelu()?
            }
        };
        if tokenizer.len() != model.config().vocab {
            return Err(Error::Invalid("vocabulary size"));
        }
        let fingerprint = model.identity();
        Ok(Self {
            model,
            tokenizer,
            eos,
            fingerprint,
            limits,
        })
    }
    pub fn is_stop(&self, id: TokenId) -> bool {
        id == self.eos
            || self
                .tokenizer
                .special_ids()
                .is_some_and(|ids| ids.is_stop(id))
    }
    pub fn encode_text(&self, text: &str, policy: EncodeSpecial) -> Result<Vec<TokenId>> {
        Ok(self.tokenizer.encode_with_model_specials(text, policy)?)
    }
    pub fn fingerprint(&self) -> [u8; 32] {
        self.fingerprint
    }
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    pub fn start_text(
        &self,
        text: &str,
        policy: EncodeSpecial,
        budget: Budget,
    ) -> Result<Session<'_, 'data>> {
        let ids = self.encode_text(text, policy)?;
        self.start_tokens(&ids, budget)
    }
    pub fn start_tokens(&self, prompt: &[TokenId], budget: Budget) -> Result<Session<'_, 'data>> {
        self.start_tokens_with_sampling(prompt, budget, Sampling::Greedy)
    }
    pub fn start_text_with_sampling(
        &self,
        text: &str,
        policy: EncodeSpecial,
        budget: Budget,
        sampling: Sampling,
    ) -> Result<Session<'_, 'data>> {
        let ids = self.encode_text(text, policy)?;
        self.start_tokens_with_sampling(&ids, budget, sampling)
    }
    pub fn start_tokens_with_sampling(
        &self,
        prompt: &[TokenId],
        budget: Budget,
        sampling: Sampling,
    ) -> Result<Session<'_, 'data>> {
        let sampler = Sampler::new(sampling)?;
        self.validate_prompt(prompt, budget)?;
        let mut decoder = self.model.session()?;
        let mut logits = Vec::new();
        for &id in prompt {
            logits = decoder.decode(id as usize)?;
        }
        let mut prompt_ids = Vec::new();
        prompt_ids
            .try_reserve_exact(prompt.len())
            .map_err(|_| Error::Allocation)?;
        prompt_ids.extend(prompt);
        Ok(Session {
            engine: self,
            sampler,
            decoder,
            prompt: prompt_ids,
            generated: Vec::new(),
            bytes: Vec::new(),
            logits,
            budget,
            status: if budget.max_new_tokens == 0 {
                Status::TokenLimit
            } else {
                Status::Running
            },
        })
    }
    fn validate_prompt(&self, prompt: &[TokenId], budget: Budget) -> Result<()> {
        if prompt.is_empty() {
            return Err(Error::Invalid("empty prompt"));
        }
        if prompt.len() > self.limits.runtime.max_prompt_tokens
            || prompt.len() > self.limits.runtime.tokenizer.max_output_tokens
        {
            return Err(Error::Limit("prompt tokens"));
        }
        if budget.max_new_tokens > self.limits.runtime.max_generated_tokens
            || budget.max_new_tokens > self.limits.runtime.tokenizer.max_output_tokens
        {
            return Err(Error::Limit("generated tokens"));
        }
        if budget.max_new_bytes > self.limits.runtime.max_generated_bytes
            || budget.max_new_bytes > self.limits.runtime.tokenizer.max_decoded_bytes
        {
            return Err(Error::Limit("generated bytes"));
        }
        let end = add(prompt.len(), budget.max_new_tokens)?;
        if end > self.model.config().max_sequence {
            return Err(Error::Limit("context"));
        }
        if self.dot_terms(end)? > self.limits.runtime.max_total_dot_terms {
            return Err(Error::Limit("dot terms"));
        }
        for &id in prompt {
            self.tokenizer.piece(id)?;
            if self.tokenizer.special_ids().is_none() && id == self.eos {
                return Err(Error::Invalid("EOS in prompt"));
            }
        }
        Ok(())
    }
    fn dot_terms(&self, steps: usize) -> Result<usize> {
        let c = self.model.config();
        let d = c.width;
        let k = self.model.kv_width().map_err(|_| Error::Overflow)?;
        let q = self.model.query_width().map_err(|_| Error::Overflow)?;
        let layer = add(
            add(mul(mul(2, q)?, d)?, mul(mul(2, k)?, d)?)?,
            mul(mul(3, c.hidden)?, d)?,
        )?;
        let projection = add(mul(layer, c.layers)?, mul(c.vocab, d)?)?;
        let attention = mul(mul(2, q)?, c.layers)?;
        // Sum 1..=steps with checked integer arithmetic, avoiding a
        // metadata-controlled loop at admission. Divide a factor before
        // multiplying to avoid false intermediate overflow.
        let next = add(steps, 1)?;
        let triangle = if steps.is_multiple_of(2) {
            mul(steps / 2, next)?
        } else {
            mul(steps, next / 2)?
        };
        add(mul(projection, steps)?, mul(attention, triangle)?)
    }
    fn cache_bound(&self, steps: usize) -> Result<usize> {
        let c = self.model.config();
        mul(
            mul(
                mul(
                    mul(steps, self.model.kv_width().map_err(|_| Error::Overflow)?)?,
                    c.layers,
                )?,
                2,
            )?,
            4,
        )
    }
    fn select(
        &self,
        logits: &[f32],
        sampler: &mut Sampler,
        prompt: &[TokenId],
        generated: &[TokenId],
    ) -> Result<TokenId> {
        if logits.len() != self.tokenizer.len() {
            return Err(Error::Invalid("logits"));
        }
        sampler.select_where_with_history(
            logits,
            |i| {
                self.is_stop(i as TokenId)
                    || matches!(self.tokenizer.piece(i as TokenId), Ok(Piece::Bytes(_)))
            },
            prompt,
            generated,
        )
    }
}
pub struct Session<'engine, 'data> {
    engine: &'engine Engine<'data>,
    decoder: Decoder<'engine, 'engine>,
    sampler: Sampler,
    prompt: Vec<TokenId>,
    generated: Vec<TokenId>,
    bytes: Vec<u8>,
    logits: Vec<f32>,
    budget: Budget,
    status: Status,
}
impl Session<'_, '_> {
    pub fn prompt(&self) -> &[TokenId] {
        &self.prompt
    }
    pub fn generated(&self) -> &[TokenId] {
        &self.generated
    }
    pub fn generated_bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn text(&self) -> std::result::Result<&str, std::str::Utf8Error> {
        std::str::from_utf8(&self.bytes)
    }
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }
    pub fn status(&self) -> Status {
        self.status
    }
    pub fn sampling(&self) -> Sampling {
        self.sampler.config()
    }
    pub fn rng_state(&self) -> u64 {
        self.sampler.rng_state()
    }
    pub fn budget(&self) -> Budget {
        self.budget
    }
    pub fn cache_bytes(&self) -> Result<usize> {
        Ok(self.decoder.cache_bytes()?)
    }
    pub fn cancel(&mut self) {
        if self.status == Status::Running {
            self.status = Status::Cancelled;
        }
    }
    /// Advance at most one generated token. EOS is recorded but not fed to KV.
    /// A byte-limit stop does not commit the proposed token.
    pub fn step(&mut self) -> Result<Option<TokenId>> {
        if self.status != Status::Running {
            return Ok(None);
        }
        let mut next_sampler = self.sampler;
        let id = self.engine.select(
            &self.logits,
            &mut next_sampler,
            &self.prompt,
            &self.generated,
        )?;
        self.commit_selected(id, next_sampler)
    }
    fn commit_selected(&mut self, id: TokenId, next_sampler: Sampler) -> Result<Option<TokenId>> {
        if self.engine.is_stop(id) {
            self.generated
                .try_reserve(1)
                .map_err(|_| Error::Allocation)?;
            self.generated.push(id);
            self.sampler = next_sampler;
            self.status = Status::Eos;
            return Ok(Some(id));
        }
        let Piece::Bytes(piece) = self.engine.tokenizer.piece(id)? else {
            return Err(Error::Invalid("control output"));
        };
        if add(self.bytes.len(), piece.len())? > self.budget.max_new_bytes {
            self.status = Status::ByteLimit;
            return Ok(None);
        }
        self.generated
            .try_reserve(1)
            .map_err(|_| Error::Allocation)?;
        self.bytes
            .try_reserve(piece.len())
            .map_err(|_| Error::Allocation)?;
        let logits = self.decoder.decode(id as usize)?;
        self.logits = logits;
        self.sampler = next_sampler;
        self.generated.push(id);
        self.bytes.extend(piece);
        if self.generated.len() == self.budget.max_new_tokens {
            self.status = Status::TokenLimit;
        }
        Ok(Some(id))
    }
    pub fn run(&mut self) -> Result<Status> {
        while self.status == Status::Running {
            self.step()?;
        }
        Ok(self.status)
    }
}
