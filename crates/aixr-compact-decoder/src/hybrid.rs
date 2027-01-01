//! Native bounded CPU reference model combining selective-state-space
//! recurrence and causal multi-head attention. State ownership is per
//! session: fixed convolution/SSM memory and paged COW attention memory.
//! This is an explicit typed model format, not an implicit Jamba GGUF loader.
use crate::pages::{Cache, PAGE_TOKENS};
use crate::{add, finite, mul, zeros, Error, Result};
use sha2::{Digest, Sha256};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    Attention,
    SelectiveScan,
}
impl LayerKind {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "attention" => Ok(Self::Attention),
            "selective-scan-v1" => Ok(Self::SelectiveScan),
            _ => Err(Error::Metadata("unsupported hybrid layer")),
        }
    }
}
#[derive(Clone, Debug)]
pub struct AttentionParams {
    pub heads: usize,
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub output: Vec<f32>,
}
#[derive(Clone, Debug)]
pub struct SelectiveParams {
    pub state_width: usize,
    pub kernel: usize,
    /// Per-channel causal convolution weights, newest lag first.
    pub conv: Vec<f32>,
    pub conv_bias: Vec<f32>,
    /// Element-wise nonpositive decay per channel/state component.
    pub decay: Vec<f32>,
    pub delta: Vec<f32>,
    pub delta_bias: Vec<f32>,
    /// Input-dependent B and C projections, [state_width,width].
    pub b: Vec<f32>,
    pub c: Vec<f32>,
    pub skip: Vec<f32>,
    pub output: Vec<f32>,
}
#[derive(Clone, Debug)]
pub enum Layer {
    Attention(AttentionParams),
    SelectiveScan(SelectiveParams),
}
#[derive(Clone, Debug)]
pub struct Parameters {
    pub width: usize,
    pub vocab: usize,
    pub embedding: Vec<f32>,
    pub output: Vec<f32>,
    pub layers: Vec<Layer>,
}
#[derive(Clone, Copy, Debug)]
pub struct HybridLimits {
    pub max_sequence: usize,
    pub max_weight_elements: usize,
    pub max_state_bytes: usize,
    pub max_output_elements: usize,
    pub max_work: usize,
}
impl Default for HybridLimits {
    fn default() -> Self {
        Self {
            max_sequence: 4096,
            max_weight_elements: 64 * 1024 * 1024,
            max_state_bytes: 256 * 1024 * 1024,
            max_output_elements: 16 * 1024 * 1024,
            max_work: 1 << 29,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateReport {
    pub recurrent_bytes: usize,
    pub attention_logical_bytes: usize,
    pub attention_backing_bytes: usize,
    pub attention_pages: usize,
    pub attention_shared_pages: usize,
}
impl StateReport {
    pub fn retained_bytes(self) -> Result<usize> {
        add(self.recurrent_bytes, self.attention_backing_bytes)
    }
}
pub struct HybridModel {
    p: Parameters,
    limits: HybridLimits,
    fingerprint: [u8; 32],
    fixed_state_elements: usize,
    attention_layers: usize,
    linear_work: usize,
}
fn check_weight(values: &[f32], expected: usize, total: &mut usize, h: &mut Sha256) -> Result<()> {
    if values.len() != expected {
        return Err(Error::Metadata("hybrid weight shape"));
    }
    finite(values)?;
    *total = add(*total, values.len())?;
    for x in values {
        h.update(x.to_le_bytes());
    }
    Ok(())
}
fn hash_size(h: &mut Sha256, size: usize) -> Result<()> {
    h.update(
        u64::try_from(size)
            .map_err(|_| Error::Overflow)?
            .to_le_bytes(),
    );
    Ok(())
}
impl HybridModel {
    pub fn new(p: Parameters, limits: HybridLimits) -> Result<Self> {
        if p.width == 0
            || p.vocab == 0
            || p.layers.is_empty()
            || limits.max_sequence == 0
            || limits.max_state_bytes == 0
        {
            return Err(Error::Metadata("hybrid geometry"));
        }
        let mut h = Sha256::new();
        h.update(b"AIXR-HYBRID-MODEL1");
        for n in [p.width, p.vocab, p.layers.len()] {
            hash_size(&mut h, n)?;
        }
        let w = p.width;
        let square = mul(w, w)?;
        let mut total = 0;
        let mut fixed_state_elements = 0;
        let mut attention_layers = 0;
        let mut linear_work = mul(w, p.vocab)?;
        check_weight(&p.embedding, mul(w, p.vocab)?, &mut total, &mut h)?;
        check_weight(&p.output, mul(w, p.vocab)?, &mut total, &mut h)?;
        for l in &p.layers {
            match l {
                Layer::Attention(a) => {
                    if a.heads == 0 || !w.is_multiple_of(a.heads) {
                        return Err(Error::Metadata("hybrid attention heads"));
                    }
                    h.update([0]);
                    hash_size(&mut h, a.heads)?;
                    for v in [&a.query, &a.key, &a.value, &a.output] {
                        check_weight(v, square, &mut total, &mut h)?;
                    }
                    linear_work = add(linear_work, mul(square, 4)?)?;
                    attention_layers = add(attention_layers, 1)?;
                }
                Layer::SelectiveScan(s) => {
                    if s.state_width == 0 || s.kernel == 0 {
                        return Err(Error::Metadata("hybrid SSM geometry"));
                    }
                    h.update([1]);
                    hash_size(&mut h, s.state_width)?;
                    hash_size(&mut h, s.kernel)?;
                    let state = mul(w, s.state_width)?;
                    let conv = mul(w, s.kernel)?;
                    for (v, n) in [
                        (&s.conv, conv),
                        (&s.conv_bias, w),
                        (&s.decay, state),
                        (&s.delta, square),
                        (&s.delta_bias, w),
                        (&s.b, state),
                        (&s.c, state),
                        (&s.skip, w),
                        (&s.output, square),
                    ] {
                        check_weight(v, n, &mut total, &mut h)?;
                    }
                    if s.decay.iter().any(|v| *v > 0.) {
                        return Err(Error::Metadata("positive SSM decay"));
                    }
                    fixed_state_elements = add(fixed_state_elements, add(state, conv)?)?;
                    linear_work = add(
                        linear_work,
                        add(add(mul(state, 5)?, conv)?, mul(square, 2)?)?,
                    )?;
                }
            }
        }
        if total > limits.max_weight_elements
            || mul(fixed_state_elements, 4)? > limits.max_state_bytes
        {
            return Err(Error::Limit("hybrid parameters or fixed state"));
        }
        if attention_layers == 0 || attention_layers == p.layers.len() {
            return Err(Error::Metadata("hybrid requires both layer kinds"));
        }
        let fingerprint = h.finalize().into();
        Ok(Self {
            p,
            limits,
            fingerprint,
            fixed_state_elements,
            attention_layers,
            linear_work,
        })
    }
    pub fn parameters(&self) -> &Parameters {
        &self.p
    }
    pub fn session(&self) -> Result<HybridSession<'_>> {
        let mut states = Vec::new();
        states
            .try_reserve_exact(self.p.layers.len())
            .map_err(|_| Error::Allocation)?;
        for l in &self.p.layers {
            states.push(match l {
                Layer::Attention(_) => LayerState::Attention(Cache::empty()),
                Layer::SelectiveScan(s) => LayerState::Selective {
                    conv: zeros(mul(self.p.width, s.kernel)?)?,
                    memory: zeros(mul(self.p.width, s.state_width)?)?,
                    cursor: 0,
                },
            });
        }
        Ok(HybridSession {
            model: self,
            states,
            position: 0,
        })
    }
    fn check_work(&self, start: usize, count: usize) -> Result<()> {
        if add(start, count)? > self.limits.max_sequence
            || mul(count, self.p.vocab)? > self.limits.max_output_elements
        {
            return Err(Error::Limit("hybrid position or output"));
        }
        let mut work = mul(self.linear_work, count)?;
        for i in start..add(start, count)? {
            work = add(
                work,
                mul(
                    mul(mul(self.attention_layers, self.p.width)?, 2)?,
                    add(i, 1)?,
                )?,
            )?;
        }
        if work > self.limits.max_work {
            return Err(Error::Limit("hybrid computation"));
        }
        Ok(())
    }
}
struct ScanInput<'a> {
    input: &'a [f32],
    delta: &'a [f32],
    decay: &'a [f32],
    b: &'a [f32],
    c: &'a [f32],
}
fn softplus(x: f32) -> f32 {
    if x > 20. {
        x
    } else if x < -20. {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}
fn silu(x: f32) -> f32 {
    if x >= 0. {
        x / (1. + (-x).exp())
    } else {
        let e = x.exp();
        x * e / (1. + e)
    }
}
/// Independent native selective scan step. The shared B/C vector is
/// reused by every channel, while decay and dt are channel-specific.
/// State is updated atomically: malformed or nonfinite output leaves it unchanged.
pub fn selective_step(
    state: &mut [f32],
    input: &[f32],
    delta: &[f32],
    decay: &[f32],
    b: &[f32],
    c: &[f32],
) -> Result<Vec<f32>> {
    let mut next = zeros(state.len())?;
    next.copy_from_slice(state);
    let output = scan(
        &mut next,
        ScanInput {
            input,
            delta,
            decay,
            b,
            c,
        },
    )?;
    state.copy_from_slice(&next);
    Ok(output)
}
fn scan(state: &mut [f32], p: ScanInput<'_>) -> Result<Vec<f32>> {
    let w = p.input.len();
    let n = p.b.len();
    if w == 0
        || n == 0
        || p.delta.len() != w
        || p.c.len() != n
        || p.decay.len() != mul(w, n)?
        || state.len() != mul(w, n)?
    {
        return Err(Error::Metadata("SSM scan shape"));
    }
    for x in [p.input, p.delta, p.decay, p.b, p.c, &*state] {
        finite(x)?;
    }
    if p.decay.iter().any(|x| *x > 0.) {
        return Err(Error::Metadata("positive SSM decay"));
    }
    let mut out = zeros(w)?;
    for channel in 0..w {
        let dt = softplus(p.delta[channel]);
        let injection = p.input[channel] * dt;
        let mut sum = 0.;
        for j in 0..n {
            let i = channel * n + j;
            state[i] = state[i] * (dt * p.decay[i]).exp() + p.b[j] * injection;
            sum += state[i] * p.c[j];
        }
        out[channel] = sum;
    }
    finite(state)?;
    finite(&out)?;
    Ok(out)
}
fn mv(a: &[f32], x: &[f32], rows: usize) -> Result<Vec<f32>> {
    if x.is_empty() || a.len() != mul(rows, x.len())? {
        return Err(Error::Metadata("hybrid matvec shape"));
    }
    let mut out = zeros(rows)?;
    for (y, row) in out.iter_mut().zip(a.chunks_exact(x.len())) {
        *y = row.iter().zip(x).map(|(&a, &x)| a * x).sum();
    }
    finite(&out)?;
    Ok(out)
}
fn copy(x: &[f32]) -> Result<Vec<f32>> {
    let mut y = zeros(x.len())?;
    y.copy_from_slice(x);
    Ok(y)
}
enum LayerState {
    Attention(Cache),
    Selective {
        conv: Vec<f32>,
        memory: Vec<f32>,
        cursor: usize,
    },
}
pub struct HybridSession<'m> {
    model: &'m HybridModel,
    states: Vec<LayerState>,
    position: usize,
}
impl<'m> HybridSession<'m> {
    pub fn position(&self) -> usize {
        self.position
    }
    /// Recurrent state is not invertible in general. Rewind only to an
    /// explicit earlier model-bound native checkpoint; never reconstruct
    /// state from visible attention keys alone.
    pub fn rewind_to_checkpoint(&mut self, bytes: &[u8], max_bytes: usize) -> Result<()> {
        let restored = self.model.restore_checkpoint(bytes, max_bytes)?;
        if restored.position > self.position {
            return Err(Error::Rewind);
        }
        *self = restored;
        Ok(())
    }
    pub fn fork(&self) -> Result<Self> {
        let mut states = Vec::new();
        states
            .try_reserve_exact(self.states.len())
            .map_err(|_| Error::Allocation)?;
        for s in &self.states {
            states.push(match s {
                LayerState::Attention(kv) => LayerState::Attention(kv.fork()?),
                LayerState::Selective {
                    conv,
                    memory,
                    cursor,
                } => LayerState::Selective {
                    conv: copy(conv)?,
                    memory: copy(memory)?,
                    cursor: *cursor,
                },
            });
        }
        Ok(Self {
            model: self.model,
            states,
            position: self.position,
        })
    }
    pub fn report(&self) -> Result<StateReport> {
        let mut r = StateReport::default();
        for s in &self.states {
            match s {
                LayerState::Attention(cache) => {
                    if cache.visible() != self.position {
                        return Err(Error::Snapshot("hybrid KV length"));
                    }
                    r.attention_logical_bytes = add(
                        r.attention_logical_bytes,
                        mul(mul(cache.visible(), self.model.p.width)?, 8)?,
                    )?;
                    r.attention_pages = add(r.attention_pages, cache.pages().len())?;
                    for p in cache.pages() {
                        r.attention_backing_bytes = add(r.attention_backing_bytes, p.bytes()?)?;
                        r.attention_shared_pages = add(
                            r.attention_shared_pages,
                            usize::from(Arc::strong_count(p) > 1),
                        )?;
                    }
                }
                LayerState::Selective { conv, memory, .. } => {
                    r.recurrent_bytes = add(
                        r.recurrent_bytes,
                        mul(add(conv.capacity(), memory.capacity())?, 4)?,
                    )?;
                }
            }
        }
        Ok(r)
    }
    fn precheck_state(&self, position: usize) -> Result<()> {
        let slots =
            mul(position.div_ceil(PAGE_TOKENS), PAGE_TOKENS)?.min(self.model.limits.max_sequence);
        let kv = mul(
            mul(mul(slots, self.model.p.width)?, 8)?,
            self.model.attention_layers,
        )?;
        let bytes = add(kv, mul(self.model.fixed_state_elements, 4)?)?;
        if bytes > self.model.limits.max_state_bytes {
            return Err(Error::Limit("hybrid state bytes"));
        }
        Ok(())
    }
    /// Run all tokens atomically. Any cancellation at a token/layer boundary
    /// or invalid data leaves the exact old recurrence and visible KV.
    pub fn append_with_cancel(
        &mut self,
        tokens: &[usize],
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Vec<Vec<f32>>> {
        self.model.check_work(self.position, tokens.len())?;
        self.precheck_state(add(self.position, tokens.len())?)?;
        if let Some(&bad) = tokens.iter().find(|&&id| id >= self.model.p.vocab) {
            return Err(Error::InvalidToken(bad));
        }
        let mut next = self.fork()?;
        let mut out = Vec::new();
        out.try_reserve_exact(tokens.len())
            .map_err(|_| Error::Allocation)?;
        for &token in tokens {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            out.push(next.step(token, &mut cancelled)?);
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        if next.report()?.retained_bytes()? > next.model.limits.max_state_bytes {
            return Err(Error::Limit("hybrid actual state bytes"));
        }
        *self = next;
        Ok(out)
    }
    pub fn append(&mut self, tokens: &[usize]) -> Result<Vec<Vec<f32>>> {
        self.append_with_cancel(tokens, || false)
    }
    fn step(&mut self, token: usize, cancelled: &mut impl FnMut() -> bool) -> Result<Vec<f32>> {
        let w = self.model.p.width;
        let base = mul(token, w)?;
        let mut x = copy(&self.model.p.embedding[base..base + w])?;
        for (layer, state) in self.model.p.layers.iter().zip(&mut self.states) {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            let y = match (layer, state) {
                (Layer::Attention(a), LayerState::Attention(cache)) => {
                    attention(a, cache, &x, self.model.limits.max_sequence)?
                }
                (
                    Layer::SelectiveScan(s),
                    LayerState::Selective {
                        conv,
                        memory,
                        cursor,
                    },
                ) => recurrent(s, conv, memory, cursor, &x)?,
                _ => return Err(Error::Metadata("hybrid layer state mismatch")),
            };
            for (x, y) in x.iter_mut().zip(y) {
                *x += y;
            }
            finite(&x)?;
        }
        let logits = mv(&self.model.p.output, &x, self.model.p.vocab)?;
        self.position = add(self.position, 1)?;
        Ok(logits)
    }
}
fn recurrent(
    s: &SelectiveParams,
    conv: &mut [f32],
    memory: &mut [f32],
    cursor: &mut usize,
    x: &[f32],
) -> Result<Vec<f32>> {
    let w = x.len();
    let mut filtered = zeros(w)?;
    for channel in 0..w {
        let at = channel * s.kernel;
        conv[at + *cursor] = x[channel];
        let v = (0..s.kernel)
            .map(|lag| s.conv[at + lag] * conv[at + (*cursor + s.kernel - lag) % s.kernel])
            .sum::<f32>()
            + s.conv_bias[channel];
        filtered[channel] = silu(v);
    }
    *cursor = (*cursor + 1) % s.kernel;
    let mut delta = mv(&s.delta, &filtered, w)?;
    for (d, b) in delta.iter_mut().zip(&s.delta_bias) {
        *d += *b;
    }
    let b = mv(&s.b, &filtered, s.state_width)?;
    let c = mv(&s.c, &filtered, s.state_width)?;
    let mut y = scan(
        memory,
        ScanInput {
            input: &filtered,
            delta: &delta,
            decay: &s.decay,
            b: &b,
            c: &c,
        },
    )?;
    for ((y, x), d) in y.iter_mut().zip(filtered).zip(&s.skip) {
        *y += x * d;
    }
    mv(&s.output, &y, w)
}
fn attention(
    a: &AttentionParams,
    cache: &mut Cache,
    x: &[f32],
    max_seq: usize,
) -> Result<Vec<f32>> {
    let w = x.len();
    let head = w / a.heads;
    let q = mv(&a.query, x, w)?;
    let k = mv(&a.key, x, w)?;
    let v = mv(&a.value, x, w)?;
    cache.append(&k, &v, w, max_seq)?;
    let mut output = zeros(w)?;
    let mut scores = zeros(cache.visible())?;
    let inv = (head as f32).sqrt().recip();
    for h in 0..a.heads {
        let lo = h * head;
        let hi = lo + head;
        for (s, key) in scores.iter_mut().zip(cache.keys(w)) {
            *s = q[lo..hi]
                .iter()
                .zip(&key[lo..hi])
                .map(|(q, k)| q * k)
                .sum::<f32>()
                * inv;
        }
        finite(&scores)?;
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for s in &mut scores {
            *s = (*s - max).exp();
        }
        let total = scores.iter().sum::<f32>();
        if !total.is_finite() || total <= 0. {
            return Err(Error::Nonfinite);
        }
        for (&s, value) in scores.iter().zip(cache.values(w)) {
            for (out, v) in output[lo..hi].iter_mut().zip(&value[lo..hi]) {
                *out += (s / total) * v;
            }
        }
    }
    mv(&a.output, &output, w)
}

const MAGIC: &[u8; 8] = b"AIXRHY01";
const HEADER: usize = 48;
const HASH: usize = 32;
fn checkpoint_size(model: &HybridModel, position: usize) -> Result<usize> {
    let recurrent = mul(model.fixed_state_elements, 4)?;
    let kv = mul(
        mul(mul(position, model.p.width)?, 8)?,
        model.attention_layers,
    )?;
    add(add(add(HEADER, recurrent)?, kv)?, HASH)
}
impl HybridSession<'_> {
    /// Model-bound native snapshot of recurrent state, physical convolution
    /// ring and visible attention keys/values. No token replay or hidden
    /// dense intermediate. SHA-256 detects corruption; not authentication.
    pub fn checkpoint(&self, max_bytes: usize) -> Result<Vec<u8>> {
        let size = checkpoint_size(self.model, self.position)?;
        if size > max_bytes {
            return Err(Error::Limit("hybrid checkpoint bytes"));
        }
        let mut out = Vec::new();
        out.try_reserve_exact(size).map_err(|_| Error::Allocation)?;
        out.extend(MAGIC);
        out.extend(self.model.fingerprint);
        out.extend(
            u64::try_from(self.position)
                .map_err(|_| Error::Overflow)?
                .to_le_bytes(),
        );
        for (state, layer) in self.states.iter().zip(&self.model.p.layers) {
            match (state, layer) {
                (LayerState::Attention(cache), Layer::Attention(_)) => {
                    if cache.visible() != self.position {
                        return Err(Error::Snapshot("hybrid checkpoint KV position"));
                    }
                    for (k, v) in cache
                        .keys(self.model.p.width)
                        .zip(cache.values(self.model.p.width))
                    {
                        finite(k)?;
                        finite(v)?;
                        for &x in k.iter().chain(v) {
                            out.extend(x.to_le_bytes());
                        }
                    }
                }
                (
                    LayerState::Selective {
                        conv,
                        memory,
                        cursor,
                    },
                    Layer::SelectiveScan(s),
                ) => {
                    if *cursor != self.position % s.kernel {
                        return Err(Error::Snapshot("hybrid convolution phase"));
                    }
                    finite(conv)?;
                    finite(memory)?;
                    for &x in conv.iter().chain(memory) {
                        out.extend(x.to_le_bytes());
                    }
                }
                _ => return Err(Error::Snapshot("hybrid checkpoint state kind")),
            }
        }
        let checksum = Sha256::digest(&out);
        out.extend(checksum);
        if out.len() != size {
            return Err(Error::Snapshot("hybrid checkpoint payload"));
        }
        Ok(out)
    }
}
fn load_values(bytes: &[u8], cursor: &mut usize, out: &mut [f32]) -> Result<()> {
    let end = add(*cursor, mul(out.len(), 4)?)?;
    let raw = bytes
        .get(*cursor..end)
        .ok_or(Error::Snapshot("truncated hybrid checkpoint"))?;
    for (x, word) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
        *x = f32::from_le_bytes(*word);
    }
    finite(out)?;
    *cursor = end;
    Ok(())
}
impl HybridModel {
    pub fn restore_checkpoint(&self, bytes: &[u8], max_bytes: usize) -> Result<HybridSession<'_>> {
        if bytes.len() > max_bytes {
            return Err(Error::Limit("hybrid checkpoint bytes"));
        }
        if bytes.len() < HEADER + HASH || &bytes[..8] != MAGIC {
            return Err(Error::Snapshot("hybrid checkpoint header"));
        }
        if bytes[8..40] != self.fingerprint {
            return Err(Error::Snapshot("hybrid checkpoint model identity"));
        }
        let position = usize::try_from(u64::from_le_bytes(
            bytes[40..48].try_into().expect("checked header"),
        ))
        .map_err(|_| Error::Overflow)?;
        if position > self.limits.max_sequence || bytes.len() != checkpoint_size(self, position)? {
            return Err(Error::Snapshot("hybrid checkpoint size"));
        }
        let payload_len = bytes.len() - HASH;
        if Sha256::digest(&bytes[..payload_len])[..] != bytes[payload_len..] {
            return Err(Error::Snapshot("hybrid checkpoint checksum"));
        }
        let mut s = self.session()?;
        s.precheck_state(position)?;
        let mut cursor = HEADER;
        let payload = &bytes[..payload_len];
        for (layer, state) in self.p.layers.iter().zip(&mut s.states) {
            match (layer, state) {
                (Layer::Attention(_), LayerState::Attention(cache)) => {
                    cache.reserve_tokens(position)?;
                    let mut k = zeros(self.p.width)?;
                    let mut v = zeros(self.p.width)?;
                    for _ in 0..position {
                        load_values(payload, &mut cursor, &mut k)?;
                        load_values(payload, &mut cursor, &mut v)?;
                        cache.append(&k, &v, self.p.width, self.limits.max_sequence)?;
                    }
                }
                (
                    Layer::SelectiveScan(p),
                    LayerState::Selective {
                        conv,
                        memory,
                        cursor: phase,
                    },
                ) => {
                    load_values(payload, &mut cursor, conv)?;
                    load_values(payload, &mut cursor, memory)?;
                    *phase = position % p.kernel;
                }
                _ => return Err(Error::Snapshot("hybrid restored kind")),
            }
        }
        if cursor != payload_len {
            return Err(Error::Snapshot("hybrid checkpoint trailing bytes"));
        }
        s.position = position;
        if s.report()?.retained_bytes()? > self.limits.max_state_bytes {
            return Err(Error::Limit("hybrid actual state bytes"));
        }
        Ok(s)
    }
}
