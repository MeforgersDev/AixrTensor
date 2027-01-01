//! Copy-only native text C ABI. C caller promises valid pointers/extents;
//! this API cannot validate arbitrary non-null foreign pointers.
mod worker;
use aixr_text_session::{AdvancedSampling, Budget, Limits, Sampling, Status};
use aixr_tokenizer::{DecodeSpecial, EncodeSpecial};
use std::{
    collections::BTreeMap,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{Mutex, OnceLock},
};
use worker::{Command, Reply, Worker};

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Code {
    Ok = 0,
    Invalid = 1,
    Limit = 2,
    NotFound = 3,
    WrongKind = 4,
    Busy = 5,
    BufferTooSmall = 6,
    Native = 7,
    Internal = 8,
}
type Result<T> = std::result::Result<T, Code>;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TextLimits {
    pub max_model_bytes: u64,
    pub max_sessions: u64,
    pub max_prompt_tokens: u64,
    pub max_generated_tokens: u64,
    pub max_generated_bytes: u64,
    pub max_checkpoint_bytes: u64,
    pub max_cache_elements: u64,
    pub max_dot_terms: u64,
}
impl Default for TextLimits {
    fn default() -> Self {
        Self {
            max_model_bytes: 512 * 1024 * 1024,
            max_sessions: 8,
            max_prompt_tokens: 4096,
            max_generated_tokens: 256,
            max_generated_bytes: 64 * 1024,
            max_checkpoint_bytes: 4 * 1024 * 1024,
            max_cache_elements: 32 * 1024 * 1024,
            max_dot_terms: 2_000_000_000,
        }
    }
}
impl TextLimits {
    fn native(self) -> Result<Limits> {
        let d = Self::default();
        let check = |v: u64, cap: u64| {
            if v > cap {
                Err(Code::Limit)
            } else {
                usize::try_from(v).map_err(|_| Code::Limit)
            }
        };
        let mut n = Limits::default();
        n.runtime.decoder.loader.max_file_bytes = check(self.max_model_bytes, d.max_model_bytes)?;
        n.max_sequences = check(self.max_sessions, d.max_sessions)?;
        n.runtime.max_prompt_tokens = check(self.max_prompt_tokens, d.max_prompt_tokens)?;
        n.runtime.max_generated_tokens = check(self.max_generated_tokens, d.max_generated_tokens)?;
        n.runtime.max_generated_bytes = check(self.max_generated_bytes, d.max_generated_bytes)?;
        n.max_checkpoint_bytes = check(self.max_checkpoint_bytes, d.max_checkpoint_bytes)?;
        n.runtime.decoder.loader.max_cache_elements =
            check(self.max_cache_elements, d.max_cache_elements)?;
        n.runtime.max_total_dot_terms = check(self.max_dot_terms, d.max_dot_terms)?;
        n.runtime.decoder.max_dot_terms = n.runtime.max_total_dot_terms;
        // Aggregate reservation is enforced by the worker scheduler as well
        // as independent per-session and global model caps.
        Ok(n)
    }
}
/// Optional aggregate limits for a model's native cooperative scheduler.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TextQueueLimits {
    pub max_reserved_cache_bytes: u64,
    pub max_reserved_dot_terms: u64,
}
impl Default for TextQueueLimits {
    fn default() -> Self {
        let native = Limits::default();
        Self {
            max_reserved_cache_bytes: native.max_batch_cache_bytes as u64,
            max_reserved_dot_terms: native.max_batch_dot_terms as u64,
        }
    }
}
impl TextQueueLimits {
    fn apply(self, native: &mut Limits) -> Result<()> {
        let defaults = Self::default();
        if self.max_reserved_cache_bytes > defaults.max_reserved_cache_bytes
            || self.max_reserved_dot_terms > defaults.max_reserved_dot_terms
        {
            return Err(Code::Limit);
        }
        native.max_batch_cache_bytes =
            usize::try_from(self.max_reserved_cache_bytes).map_err(|_| Code::Limit)?;
        native.max_batch_dot_terms =
            usize::try_from(self.max_reserved_dot_terms).map_err(|_| Code::Limit)?;
        Ok(())
    }
}
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextTick {
    pub session: u64,
    pub has_sequence: u32,
    pub has_token: u32,
    pub token: u32,
    pub status: u32,
    /// Per-sequence step result. A native step failure cancels only the sequence.
    pub result: Code,
}
impl Default for TextTick {
    fn default() -> Self {
        Self {
            session: 0,
            has_sequence: 0,
            has_token: 0,
            token: 0,
            status: 0,
            result: Code::Ok,
        }
    }
}
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TextUsage {
    pub live_sequences: u64,
    pub running_sequences: u64,
    pub reserved_cache_bytes: u64,
    pub reserved_dot_terms: u64,
    pub live_cache_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TextSampling {
    pub mode: u32,
    pub temperature: f64,
    pub top_k: u64,
    pub top_p: f64,
    pub seed: u64,
}
impl TextSampling {
    fn native(self) -> Result<Sampling> {
        let s = match self.mode {
            0 => Sampling::Greedy,
            1 => Sampling::Sample {
                temperature: self.temperature,
                top_k: if self.top_k == 0 {
                    None
                } else {
                    Some(usize::try_from(self.top_k).map_err(|_| Code::Limit)?)
                },
                top_p: self.top_p,
                seed: self.seed,
            },
            _ => return Err(Code::Invalid),
        };
        s.validate().map_err(|_| Code::Invalid)?;
        Ok(s)
    }
}
const TOKEN_NAMESPACE: u64 = 0xA107_0000_0000_0000;
const TOKEN_LOCAL_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;
struct Registry {
    next: u64,
    models: BTreeMap<u64, Worker>,
    sessions: BTreeMap<u64, u64>,
}
impl Registry {
    fn next(&mut self) -> Result<u64> {
        let id = self.next;
        if id > TOKEN_LOCAL_MASK {
            return Err(Code::Limit);
        }
        self.next = self.next.checked_add(1).ok_or(Code::Limit)?;
        Ok(TOKEN_NAMESPACE | id)
    }
    fn model(&self, id: u64) -> Result<&Worker> {
        self.models
            .get(&id)
            .ok_or(if self.sessions.contains_key(&id) {
                Code::WrongKind
            } else {
                Code::NotFound
            })
    }
    fn session(&self, id: u64) -> Result<&Worker> {
        let model = self
            .sessions
            .get(&id)
            .ok_or(if self.models.contains_key(&id) {
                Code::WrongKind
            } else {
                Code::NotFound
            })?;
        self.model(*model)
    }
    fn admit(&self, model: u64) -> Result<&Worker> {
        let worker = self.model(model)?;
        if self.sessions.values().filter(|&&id| id == model).count() as u64
            >= worker.limits.max_sessions
        {
            return Err(Code::Limit);
        }
        Ok(worker)
    }
}
fn registry() -> &'static Mutex<Registry> {
    static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
    REG.get_or_init(|| {
        Mutex::new(Registry {
            next: 1,
            models: BTreeMap::new(),
            sessions: BTreeMap::new(),
        })
    })
}
fn boundary(f: impl FnOnce() -> Result<()>) -> Code {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => Code::Ok,
        Ok(Err(e)) => e,
        Err(_) => Code::Internal,
    }
}
fn lock() -> Result<std::sync::MutexGuard<'static, Registry>> {
    registry().lock().map_err(|_| Code::Internal)
}
fn valid<T>(ptr: *const T, n: usize) -> bool {
    n == 0
        || (!ptr.is_null()
            && (ptr as usize).is_multiple_of(std::mem::align_of::<T>())
            && n <= isize::MAX as usize / std::mem::size_of::<T>())
}
unsafe fn read<T: Copy>(ptr: *const T) -> Result<T> {
    if !valid(ptr, 1) {
        return Err(Code::Invalid);
    }
    // SAFETY: alignment/null checked; extent/readability guaranteed by caller.
    Ok(unsafe { ptr.read() })
}
unsafe fn write<T>(ptr: *mut T, value: T) -> Result<()> {
    if !valid(ptr, 1) {
        return Err(Code::Invalid);
    }
    // SAFETY: caller provides writable non-overlapping storage.
    unsafe { ptr.write(value) };
    Ok(())
}
unsafe fn copy_in<T: Copy>(ptr: *const T, n: usize, limit: usize) -> Result<Vec<T>> {
    if n > limit {
        return Err(Code::Limit);
    }
    if !valid(ptr, n) {
        return Err(Code::Invalid);
    }
    let mut data = Vec::new();
    data.try_reserve_exact(n).map_err(|_| Code::Limit)?;
    if n != 0 {
        // SAFETY: caller promises readable extent and no concurrent mutation.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, data.as_mut_ptr(), n);
            data.set_len(n);
        }
    }
    Ok(data)
}
unsafe fn copy_out<T: Copy>(
    values: &[T],
    ptr: *mut T,
    cap: usize,
    required: *mut usize,
) -> Result<()> {
    if !valid(required, 1) || !valid(ptr, cap) {
        return Err(Code::Invalid);
    }
    // SAFETY: caller guarantees required and output buffers do not overlap.
    unsafe {
        write(required, values.len())?;
    }
    if cap < values.len() {
        return Err(Code::BufferTooSmall);
    }
    if !values.is_empty() {
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), ptr, values.len()) };
    }
    Ok(())
}
fn unit(reply: Reply) -> Result<()> {
    if matches!(reply, Reply::Unit) {
        Ok(())
    } else {
        Err(Code::Internal)
    }
}
fn budget(w: &Worker, max_new: u64, max_bytes: u64) -> Result<Budget> {
    if max_new > w.limits.max_generated_tokens || max_bytes > w.limits.max_generated_bytes {
        return Err(Code::Limit);
    }
    Ok(Budget {
        max_new_tokens: max_new as usize,
        max_new_bytes: max_bytes as usize,
    })
}
fn policy(n: u32) -> Result<EncodeSpecial> {
    match n {
        0 => Ok(EncodeSpecial::Literal),
        1 => Ok(EncodeSpecial::Reject),
        2 => Ok(EncodeSpecial::Recognize),
        _ => Err(Code::Invalid),
    }
}
fn status(s: Status) -> u32 {
    match s {
        Status::Running => 0,
        Status::Eos => 1,
        Status::TokenLimit => 2,
        Status::ByteLimit => 3,
        Status::Cancelled => 4,
    }
}

/// # Safety
/// All non-null pointers must be aligned and valid for their documented extent.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_default_limits(out: *mut TextLimits) -> Code {
    boundary(|| unsafe { write(out, TextLimits::default()) })
}
/// # Safety
/// Caller supplies readable model bytes and limits, writable handle output.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_model_open(
    bytes: *const u8,
    len: usize,
    limits: *const TextLimits,
    out: *mut u64,
) -> Code {
    boundary(|| unsafe {
        open_model(
            bytes,
            len,
            read(limits)?,
            TextQueueLimits::default(),
            0,
            out,
        )
    })
}
unsafe fn open_model(
    bytes: *const u8,
    len: usize,
    limits: TextLimits,
    queue: TextQueueLimits,
    family: u32,
    out: *mut u64,
) -> Result<()> {
    if !valid(out, 1) {
        return Err(Code::Invalid);
    }
    let mut native = limits.native()?;
    queue.apply(&mut native)?;
    let mut r = lock()?;
    if r.models.len() >= 16 {
        return Err(Code::Limit);
    }
    let data = unsafe { copy_in(bytes, len, limits.max_model_bytes as usize) }?;
    let id = r.next()?;
    let worker = Worker::spawn(data, limits, native, family)?;
    r.models.insert(id, worker);
    unsafe { write(out, id) }
}
/// # Safety
/// Caller supplies writable aggregate limit output.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_default_queue_limits(out: *mut TextQueueLimits) -> Code {
    boundary(|| unsafe { write(out, TextQueueLimits::default()) })
}
/// # Safety
/// Caller supplies readable model bytes and both limit structs, writable handle.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_model_open_scheduled(
    bytes: *const u8,
    len: usize,
    limits: *const TextLimits,
    queue: *const TextQueueLimits,
    out: *mut u64,
) -> Code {
    boundary(|| unsafe { open_model(bytes, len, read(limits)?, read(queue)?, 0, out) })
}
/// # Safety
/// Caller supplies a writable non-overlapping tick output.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_model_tick(model: u64, out: *mut TextTick) -> Code {
    boundary(|| {
        if !valid(out, 1) {
            return Err(Code::Invalid);
        }
        let r = lock()?;
        let Reply::Tick(tick) = r.model(model)?.call(Command::Tick)? else {
            return Err(Code::Internal);
        };
        unsafe { write(out, tick) }
    })
}
/// # Safety
/// Caller supplies writable usage output.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_model_usage(model: u64, out: *mut TextUsage) -> Code {
    boundary(|| {
        if !valid(out, 1) {
            return Err(Code::Invalid);
        }
        let r = lock()?;
        let Reply::Usage(u) = r.model(model)?.call(Command::Usage)? else {
            return Err(Code::Internal);
        };
        unsafe {
            write(
                out,
                TextUsage {
                    live_sequences: u.live_sequences as u64,
                    running_sequences: u.running_sequences as u64,
                    reserved_cache_bytes: u.reserved_cache_bytes as u64,
                    reserved_dot_terms: u.reserved_dot_terms as u64,
                    live_cache_bytes: u.live_cache_bytes as u64,
                },
            )
        }
    })
}
#[no_mangle]
pub extern "C" fn aixr_text_model_release(model: u64) -> Code {
    boundary(|| {
        let mut r = lock()?;
        r.model(model)?;
        if r.sessions.values().any(|&id| id == model) {
            return Err(Code::Busy);
        }
        r.models.remove(&model).ok_or(Code::NotFound)?.shutdown()
    })
}
/// # Safety
/// Caller provides readable UTF-8 text, sampler, and writable output handle.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_session_start_text(
    model: u64,
    text: *const u8,
    len: usize,
    special: u32,
    max_new: u64,
    max_bytes: u64,
    sampling: *const TextSampling,
    out: *mut u64,
) -> Code {
    boundary(|| {
        if !valid(out, 1) {
            return Err(Code::Invalid);
        }
        let mut r = lock()?;
        let w = r.admit(model)?;
        let budget = budget(w, max_new, max_bytes)?;
        let text = String::from_utf8(unsafe { copy_in(text, len, 1024 * 1024) }?)
            .map_err(|_| Code::Invalid)?;
        let sampling = unsafe { read(sampling) }?.native()?;
        let policy = policy(special)?;
        let key = r.next()?;
        unit(r.model(model)?.call(Command::Start {
            key,
            text,
            policy,
            budget,
            sampling,
        })?)?;
        r.sessions.insert(key, model);
        unsafe { write(out, key) }
    })
}
/// # Safety
/// Caller provides readable token IDs/sampler and writable handle output.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_session_start_tokens(
    model: u64,
    tokens: *const u32,
    count: usize,
    max_new: u64,
    max_bytes: u64,
    sampling: *const TextSampling,
    out: *mut u64,
) -> Code {
    boundary(|| {
        if !valid(out, 1) {
            return Err(Code::Invalid);
        }
        let mut r = lock()?;
        let w = r.admit(model)?;
        let budget = budget(w, max_new, max_bytes)?;
        let tokens = unsafe { copy_in(tokens, count, w.limits.max_prompt_tokens as usize) }?;
        let sampling = unsafe { read(sampling) }?.native()?;
        let key = r.next()?;
        unit(r.model(model)?.call(Command::StartTokens {
            key,
            tokens,
            budget,
            sampling,
        })?)?;
        r.sessions.insert(key, model);
        unsafe { write(out, key) }
    })
}
/// # Safety
/// Caller provides readable checkpoint bytes and writable handle output.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_session_restore(
    model: u64,
    data: *const u8,
    len: usize,
    out: *mut u64,
) -> Code {
    boundary(|| {
        if !valid(out, 1) {
            return Err(Code::Invalid);
        }
        let mut r = lock()?;
        let w = r.admit(model)?;
        let checkpoint = unsafe { copy_in(data, len, w.limits.max_checkpoint_bytes as usize) }?;
        let key = r.next()?;
        unit(r.model(model)?.call(Command::Restore { key, checkpoint })?)?;
        r.sessions.insert(key, model);
        unsafe { write(out, key) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_text_session_release(session: u64) -> Code {
    boundary(|| {
        let mut r = lock()?;
        let result = r.session(session)?.call(Command::Release(session));
        r.sessions.remove(&session);
        unit(result?)
    })
}
#[no_mangle]
pub extern "C" fn aixr_text_session_cancel(session: u64) -> Code {
    boundary(|| unit(lock()?.session(session)?.call(Command::Cancel(session))?))
}
/// # Safety
/// The two output pointers must be writable and non-overlapping.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_session_step(
    session: u64,
    has_token: *mut u32,
    token: *mut u32,
) -> Code {
    boundary(|| {
        if !valid(has_token, 1) || !valid(token, 1) {
            return Err(Code::Invalid);
        }
        let r = lock()?;
        let Reply::Step(value) = r.session(session)?.call(Command::Step(session))? else {
            return Err(Code::Internal);
        };
        unsafe {
            write(has_token, u32::from(value.is_some()))?;
            write(token, value.unwrap_or(0))
        }
    })
}
/// # Safety
/// Caller provides writable status output.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_session_status(session: u64, out: *mut u32) -> Code {
    boundary(|| {
        if !valid(out, 1) {
            return Err(Code::Invalid);
        }
        let r = lock()?;
        let Reply::Status(s) = r.session(session)?.call(Command::Status(session))? else {
            return Err(Code::Internal);
        };
        unsafe { write(out, status(s)) }
    })
}
macro_rules! getter {
    ($name:ident,$ty:ty,$command:ident,$reply:ident) => {
        /// # Safety
        /// Output buffer must be valid for cap elements, and required must
        /// point to a separate writable usize. Null buffer allowed if cap=0.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            session: u64,
            out: *mut $ty,
            cap: usize,
            required: *mut usize,
        ) -> Code {
            boundary(|| {
                if !valid(required, 1) || !valid(out, cap) {
                    return Err(Code::Invalid);
                }
                let r = lock()?;
                let Reply::$reply(values) = r.session(session)?.call(Command::$command(session))?
                else {
                    return Err(Code::Internal);
                };
                unsafe { copy_out(&values, out, cap, required) }
            })
        }
    };
}
getter!(aixr_text_session_tokens, u32, Tokens, Tokens);
getter!(aixr_text_session_logits, f32, Logits, Logits);
getter!(aixr_text_session_bytes, u8, Bytes, Bytes);
getter!(aixr_text_session_checkpoint, u8, Checkpoint, Bytes);

/// Open a model in an explicitly selected architecture/tokenizer family.
/// Family 0 custom; 1 Llama scored SPM; 2 Llama ranked byte BPE; 3 Qwen2 ranked byte BPE; 4 Qwen3 ranked byte BPE; 5 original Gemma scored SPM (FP32 GELU); 6 original Gemma (explicit GGML FP16 GELU).
/// # Safety
/// Caller supplies readable bytes, limits, queue limits and writable handle.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_model_open_family(
    bytes: *const u8,
    len: usize,
    family: u32,
    limits: *const TextLimits,
    queue: *const TextQueueLimits,
    out: *mut u64,
) -> Code {
    boundary(|| unsafe {
        if family > 6 {
            return Err(Code::Invalid);
        }
        open_model(bytes, len, read(limits)?, read(queue)?, family, out)
    })
}

getter!(
    aixr_text_session_checkpoint_native,
    u8,
    NativeCheckpoint,
    Bytes
);

/// Explicit trusted native state (NOT legacy replay verified).
/// # Safety
/// Caller provides readable checkpoint bytes and writable handle output.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_session_restore_native(
    model: u64,
    data: *const u8,
    len: usize,
    out: *mut u64,
) -> Code {
    boundary(|| {
        if !valid(out, 1) {
            return Err(Code::Invalid);
        }
        let mut r = lock()?;
        let w = r.admit(model)?;
        let checkpoint = unsafe { copy_in(data, len, w.limits.max_checkpoint_bytes as usize) }?;
        let key = r.next()?;
        unit(
            r.model(model)?
                .call(Command::RestoreNative { key, checkpoint })?,
        )?;
        r.sessions.insert(key, model);
        unsafe { write(out, key) }
    })
}
fn bool_arg(x: u32) -> Result<bool> {
    match x {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(Code::Invalid),
    }
}
/// Query native tokenizer output without creating a decoder session.
/// # Safety
/// Caller supplies readable UTF-8 and valid nonoverlapping output extents.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_model_tokenize(
    model: u64,
    text: *const u8,
    len: usize,
    special: u32,
    model_specials: u32,
    out: *mut u32,
    cap: usize,
    required: *mut usize,
) -> Code {
    boundary(|| {
        if !valid(out, cap) || !valid(required, 1) {
            return Err(Code::Invalid);
        }
        let text = String::from_utf8(unsafe { copy_in(text, len, 1024 * 1024) }?)
            .map_err(|_| Code::Invalid)?;
        let r = lock()?;
        let w = r.model(model)?;
        let Reply::Tokens(ids) = w.call(Command::Encode {
            text,
            policy: policy(special)?,
            model_specials: bool_arg(model_specials)?,
        })?
        else {
            return Err(Code::Internal);
        };
        if ids.len() > w.limits.max_prompt_tokens as usize {
            return Err(Code::Limit);
        }
        unsafe { copy_out(&ids, out, cap, required) }
    })
}
/// Native raw byte rendering, optionally stripping one artificial prefix.
/// # Safety
/// Caller supplies readable token IDs and nonoverlapping output extents.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_model_detokenize(
    model: u64,
    tokens: *const u32,
    count: usize,
    special: u32,
    strip_prefix: u32,
    out: *mut u8,
    cap: usize,
    required: *mut usize,
) -> Code {
    boundary(|| {
        if !valid(out, cap) || !valid(required, 1) {
            return Err(Code::Invalid);
        }
        let r = lock()?;
        let w = r.model(model)?;
        let tokens = unsafe { copy_in(tokens, count, w.limits.max_prompt_tokens as usize) }?;
        let policy = match special {
            0 => DecodeSpecial::Render,
            1 => DecodeSpecial::Skip,
            2 => DecodeSpecial::Reject,
            _ => return Err(Code::Invalid),
        };
        let Reply::Bytes(bytes) = w.call(Command::Decode {
            tokens,
            policy,
            strip_prefix: bool_arg(strip_prefix)?,
        })?
        else {
            return Err(Code::Internal);
        };
        if bytes.len() > w.limits.max_generated_bytes as usize {
            return Err(Code::Limit);
        }
        unsafe { copy_out(&bytes, out, cap, required) }
    })
}

/// Additive ABI v3 sampler chain. No existing C struct layout changed.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TextAdvancedSampling {
    pub temperature: f64,
    pub top_k: u64,
    pub top_p: f64,
    pub min_p: f64,
    pub min_keep: u64,
    pub last_n: u64,
    pub repeat_penalty: f64,
    pub frequency_penalty: f64,
    pub presence_penalty: f64,
    pub seed: u64,
}
impl TextAdvancedSampling {
    fn native(self) -> Result<Sampling> {
        let size = |n: u64| usize::try_from(n).map_err(|_| Code::Limit);
        let s = Sampling::Advanced(AdvancedSampling {
            temperature: self.temperature,
            top_k: if self.top_k == 0 {
                None
            } else {
                Some(size(self.top_k)?)
            },
            top_p: self.top_p,
            min_p: self.min_p,
            min_keep: size(self.min_keep)?,
            last_n: size(self.last_n)?,
            repeat_penalty: self.repeat_penalty,
            frequency_penalty: self.frequency_penalty,
            presence_penalty: self.presence_penalty,
            seed: self.seed,
        });
        s.validate().map_err(|_| Code::Invalid)?;
        Ok(s)
    }
}
/// # Safety
/// Caller provides readable UTF-8, sampler configuration and writable output.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_session_start_text_advanced(
    model: u64,
    text: *const u8,
    len: usize,
    special: u32,
    max_new: u64,
    max_bytes: u64,
    sampling: *const TextAdvancedSampling,
    out: *mut u64,
) -> Code {
    boundary(|| {
        if !valid(out, 1) {
            return Err(Code::Invalid);
        }
        let mut r = lock()?;
        let w = r.admit(model)?;
        let budget = budget(w, max_new, max_bytes)?;
        let text = String::from_utf8(unsafe { copy_in(text, len, 1024 * 1024) }?)
            .map_err(|_| Code::Invalid)?;
        let sampling = unsafe { read(sampling) }?.native()?;
        let policy = policy(special)?;
        let key = r.next()?;
        unit(r.model(model)?.call(Command::Start {
            key,
            text,
            policy,
            budget,
            sampling,
        })?)?;
        r.sessions.insert(key, model);
        unsafe { write(out, key) }
    })
}
/// # Safety
/// Caller provides readable token IDs and sampler, writable output handle.
#[no_mangle]
pub unsafe extern "C" fn aixr_text_session_start_tokens_advanced(
    model: u64,
    tokens: *const u32,
    count: usize,
    max_new: u64,
    max_bytes: u64,
    sampling: *const TextAdvancedSampling,
    out: *mut u64,
) -> Code {
    boundary(|| {
        if !valid(out, 1) {
            return Err(Code::Invalid);
        }
        let mut r = lock()?;
        let w = r.admit(model)?;
        let budget = budget(w, max_new, max_bytes)?;
        let tokens = unsafe { copy_in(tokens, count, w.limits.max_prompt_tokens as usize) }?;
        let sampling = unsafe { read(sampling) }?.native()?;
        let key = r.next()?;
        unit(r.model(model)?.call(Command::StartTokens {
            key,
            tokens,
            budget,
            sampling,
        })?)?;
        r.sessions.insert(key, model);
        unsafe { write(out, key) }
    })
}

#[cfg(test)]
mod namespace_boundary_tests {
    use super::*;
    #[test]
    fn exhausted_text_generation_is_sticky() {
        let mut registry = Registry {
            next: TOKEN_LOCAL_MASK,
            models: BTreeMap::new(),
            sessions: BTreeMap::new(),
        };
        assert_eq!(registry.next().unwrap(), TOKEN_NAMESPACE | TOKEN_LOCAL_MASK);
        assert!(matches!(registry.next(), Err(Code::Limit)));
    }
}
