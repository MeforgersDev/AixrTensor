//! End-to-end text inference for the explicit Aixr byte-BPE and GGUF decoder
//! dialect. Greedy generation only; no external model or tokenizer runtime.
pub mod bert;
pub mod chat;
use aixr_compact_decoder::{Model, WeightReport};
use aixr_tokenizer::{DecodeSpecial, EncodeSpecial, Piece, TokenId, Tokenizer};
#[derive(Debug)]
pub enum Error {
    Gguf(aixr_gguf::Error),
    Tokenizer(aixr_tokenizer::Error),
    Decoder(aixr_compact_decoder::Error),
    Metadata(&'static str),
    VocabMismatch,
    EmptyPrompt,
    PromptEos,
    Limit(&'static str),
    Overflow,
    Allocation,
    InvalidLogits,
    NoCandidate,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
impl From<aixr_tokenizer::Error> for Error {
    fn from(e: aixr_tokenizer::Error) -> Self {
        Self::Tokenizer(e)
    }
}
impl From<aixr_compact_decoder::Error> for Error {
    fn from(e: aixr_compact_decoder::Error) -> Self {
        Self::Decoder(e)
    }
}
impl From<aixr_gguf::Error> for Error {
    fn from(e: aixr_gguf::Error) -> Self {
        Self::Gguf(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone)]
pub struct Limits {
    pub tokenizer: aixr_tokenizer::Limits,
    pub decoder: aixr_compact_decoder::Limits,
    pub max_prompt_tokens: usize,
    pub max_total_dot_terms: usize,
    pub max_generated_tokens: usize,
    /// Maximum bytes of generated ordinary token payload, excluding EOS.
    pub max_generated_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            tokenizer: Default::default(),
            decoder: Default::default(),
            max_prompt_tokens: 4096,
            max_total_dot_terms: 2_000_000_000,
            max_generated_tokens: 256,
            max_generated_bytes: 64 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    Eos,
    TokenLimit,
    ByteLimit,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Generation {
    pub prompt_tokens: Vec<TokenId>,
    pub generated_tokens: Vec<TokenId>,
    /// Raw bytes, excluding EOS. May not end on a UTF-8 boundary.
    pub generated_bytes: Vec<u8>,
    pub stop: Stop,
    pub cache_payload_bytes: usize,
    /// Logits after the last committed input/cache token (EOS not fed).
    pub next_logits: Vec<f32>,
}
impl Generation {
    pub fn text(&self) -> std::result::Result<&str, std::str::Utf8Error> {
        std::str::from_utf8(&self.generated_bytes)
    }
}
pub struct Runtime<'a> {
    tokenizer: Tokenizer,
    model: Model<'a>,
    eos: TokenId,
    limits: Limits,
}
impl<'a> Runtime<'a> {
    pub fn load(bytes: &'a [u8], limits: Limits) -> Result<Self> {
        if bytes.len() > limits.decoder.loader.max_file_bytes {
            return Err(Error::Limit("file bytes"));
        }
        let g = aixr_gguf::parse(bytes, &limits.decoder.loader.container)?;
        let tokenizer = aixr_tokenizer::from_gguf(&g, limits.tokenizer)?;
        let eos = match g.metadata.get("aixr.generation.eos_id") {
            Some(aixr_gguf::Value::U32(id)) => *id,
            _ => return Err(Error::Metadata("aixr.generation.eos_id")),
        };
        if !matches!(tokenizer.piece(eos)?, Piece::Special(_)) {
            return Err(Error::Metadata("EOS must be special"));
        }
        drop(g);
        let model = aixr_compact_decoder::load_allow_text_metadata(bytes, &limits.decoder)?;
        if tokenizer.len() != model.config().vocab {
            return Err(Error::VocabMismatch);
        }
        Ok(Self {
            tokenizer,
            model,
            eos,
            limits,
        })
    }
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }
    pub fn eos(&self) -> TokenId {
        self.eos
    }
    pub fn weight_report(&self) -> &WeightReport {
        self.model.weight_report()
    }
    pub fn generate_text(
        &self,
        prompt: &str,
        policy: EncodeSpecial,
        max_new_tokens: usize,
    ) -> Result<Generation> {
        let ids = self.tokenizer.encode(prompt, policy)?;
        self.generate_tokens(&ids, max_new_tokens)
    }
    /// Fresh cache per request. Control tokens other than EOS are accepted as
    /// explicit prompt IDs but never generated. EOS is terminal and not fed
    /// through the decoder. Ties select smallest token ID.
    pub fn generate_tokens(&self, prompt: &[TokenId], max_new_tokens: usize) -> Result<Generation> {
        if prompt.is_empty() {
            return Err(Error::EmptyPrompt);
        }
        if prompt.len() > self.limits.max_prompt_tokens {
            return Err(Error::Limit("prompt tokens"));
        }
        if max_new_tokens > self.limits.max_generated_tokens
            || max_new_tokens > self.limits.tokenizer.max_output_tokens
        {
            return Err(Error::Limit("generated tokens"));
        }
        if prompt
            .len()
            .checked_add(max_new_tokens)
            .ok_or(Error::Overflow)?
            > self.model.config().max_sequence
        {
            return Err(Error::Limit("context"));
        }
        for &id in prompt {
            self.tokenizer.piece(id)?;
            if id == self.eos {
                return Err(Error::PromptEos);
            }
        }
        self.check_work(prompt.len() + max_new_tokens)?;
        let mut session = self.model.session()?;
        let mut logits = Vec::new();
        // Sequential prefill avoids retaining prompt×vocab logits.
        for &token in prompt {
            logits = session.decode(token as usize)?;
        }
        let mut generated = Vec::new();
        generated
            .try_reserve_exact(max_new_tokens)
            .map_err(|_| Error::Allocation)?;
        let mut bytes = Vec::new();
        let mut stop = Stop::TokenLimit;
        for _ in 0..max_new_tokens {
            let id = self.select(&logits)?;
            if id == self.eos {
                generated.push(id);
                stop = Stop::Eos;
                break;
            }
            let Piece::Bytes(piece) = self.tokenizer.piece(id)? else {
                return Err(Error::NoCandidate);
            };
            let next = bytes
                .len()
                .checked_add(piece.len())
                .ok_or(Error::Overflow)?;
            if next > self.limits.max_generated_bytes
                || next > self.limits.tokenizer.max_decoded_bytes
            {
                stop = Stop::ByteLimit;
                break;
            }
            bytes
                .try_reserve(piece.len())
                .map_err(|_| Error::Allocation)?;
            logits = session.decode(id as usize)?;
            generated.push(id);
            bytes.extend(piece);
        }
        // Independently validate the materialized bytes against tokenizer policy.
        if self
            .tokenizer
            .decode_bytes(&generated, DecodeSpecial::Skip)?
            != bytes
        {
            return Err(Error::InvalidLogits);
        }
        let mut prompt_tokens = Vec::new();
        prompt_tokens
            .try_reserve_exact(prompt.len())
            .map_err(|_| Error::Allocation)?;
        prompt_tokens.extend(prompt);
        Ok(Generation {
            prompt_tokens,
            generated_tokens: generated,
            generated_bytes: bytes,
            stop,
            cache_payload_bytes: session.cache_bytes()?,
            next_logits: logits,
        })
    }
    fn check_work(&self, steps: usize) -> Result<()> {
        let c = self.model.config();
        let mul = |a: usize, b: usize| a.checked_mul(b).ok_or(Error::Overflow);
        let add = |a: usize, b: usize| a.checked_add(b).ok_or(Error::Overflow);
        let d = c.width;
        let k = self.model.kv_width().map_err(|_| Error::Overflow)?;
        let q = self.model.query_width().map_err(|_| Error::Overflow)?;
        let per_layer = add(
            add(mul(mul(2, q)?, d)?, mul(mul(2, k)?, d)?)?,
            mul(mul(3, c.hidden)?, d)?,
        )?;
        let projection = add(mul(per_layer, c.layers)?, mul(c.vocab, d)?)?;
        let mut work = mul(projection, steps)?;
        let attention = mul(mul(2, q)?, c.layers)?;
        for i in 1..=steps {
            work = add(work, mul(i, attention)?)?;
        }
        if work > self.limits.max_total_dot_terms {
            return Err(Error::Limit("total dot terms"));
        }
        Ok(())
    }
    fn select(&self, logits: &[f32]) -> Result<TokenId> {
        if logits.len() != self.tokenizer.len() || logits.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidLogits);
        }
        let mut best = None;
        for (i, &score) in logits.iter().enumerate() {
            let id = i as TokenId;
            if id != self.eos && matches!(self.tokenizer.piece(id)?, Piece::Special(_)) {
                continue;
            }
            if best.is_none_or(|(_, value)| score > value) {
                best = Some((id, score));
            }
        }
        best.map(|(id, _)| id).ok_or(Error::NoCandidate)
    }
}
