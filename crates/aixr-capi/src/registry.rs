use crate::error::{Failure, Result, INTERNAL, INVALID_ARGUMENT, INVALID_HANDLE, LIMIT, OVERFLOW};
use aixr_core::{DType, Layout, Tensor};
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, MutexGuard, OnceLock,
    },
};

pub type Handle = u64;
pub const ABI_VERSION: u32 = 0x0001_0000;
const MAX_CONTEXTS: usize = 1024;
const TOKEN_NAMESPACE: u64 = 0xA101_0000_0000_0000;
const TOKEN_LOCAL_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;
const MAX_HANDLES: usize = 1_000_000;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextConfig {
    pub struct_size: usize,
    pub max_live_handles: usize,
    pub max_tensor_elements: usize,
    /// Conservative sum of live handles' logical tensor bytes; aliases charged separately.
    /// Does not represent physical allocator capacity or temporary kernel allocations.
    pub max_total_logical_bytes: usize,
    pub max_matmul_scalar_work: u64,
}
impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>(),
            max_live_handles: 4096,
            max_tensor_elements: 16_777_216,
            max_total_logical_bytes: 256 * 1024 * 1024,
            max_matmul_scalar_work: 1_000_000_000,
        }
    }
}
impl ContextConfig {
    pub fn validate(self) -> Result<Self> {
        if self.struct_size != std::mem::size_of::<Self>() {
            return Err(Failure::new(
                crate::error::ABI_MISMATCH,
                "context config struct size mismatch",
            ));
        }
        if self.max_live_handles == 0
            || self.max_live_handles > MAX_HANDLES
            || self.max_tensor_elements == 0
            || self.max_tensor_elements > isize::MAX as usize / 8
            || self.max_total_logical_bytes == 0
            || self.max_matmul_scalar_work == 0
        {
            return Err(Failure::new(
                INVALID_ARGUMENT,
                "invalid context resource limits",
            ));
        }
        Ok(self)
    }
}
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextStats {
    pub live_handles: usize,
    pub charged_logical_bytes: usize,
    pub max_live_handles: usize,
    pub max_tensor_elements: usize,
    pub max_total_logical_bytes: usize,
    pub max_matmul_scalar_work: u64,
}
pub struct State {
    closed: bool,
    tensors: BTreeMap<Handle, Tensor>,
    charge: usize,
    pub config: ContextConfig,
}
pub struct Context {
    state: Mutex<State>,
}
impl Context {
    pub fn lock(&self) -> Result<MutexGuard<'_, State>> {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.closed {
            return Err(Failure::new(INVALID_HANDLE, "context is closed"));
        }
        Ok(s)
    }
}
impl State {
    pub fn tensor(&self, id: Handle) -> Result<&Tensor> {
        self.tensors.get(&id).ok_or_else(|| {
            Failure::new(
                INVALID_HANDLE,
                "invalid/stale tensor handle or wrong context",
            )
        })
    }
    pub fn stats(&self) -> ContextStats {
        ContextStats {
            live_handles: self.tensors.len(),
            charged_logical_bytes: self.charge,
            max_live_handles: self.config.max_live_handles,
            max_tensor_elements: self.config.max_tensor_elements,
            max_total_logical_bytes: self.config.max_total_logical_bytes,
            max_matmul_scalar_work: self.config.max_matmul_scalar_work,
        }
    }
    pub fn admit(&self, shape: &[usize], dtype: DType) -> Result<usize> {
        let numel = Layout::checked_numel(shape)?;
        self.admit_elements(numel, dtype)?;
        Ok(numel)
    }
    pub fn admit_elements(&self, numel: usize, dtype: DType) -> Result<usize> {
        if self.tensors.len() >= self.config.max_live_handles {
            return Err(Failure::new(LIMIT, "context handle limit exceeded"));
        }
        if numel > self.config.max_tensor_elements {
            return Err(Failure::new(LIMIT, "tensor element limit exceeded"));
        }
        let bytes = numel
            .checked_mul(dtype.size_bytes())
            .ok_or_else(|| Failure::new(OVERFLOW, "tensor byte size overflow"))?;
        if bytes > self.config.max_total_logical_bytes - self.charge {
            return Err(Failure::new(LIMIT, "context logical byte limit exceeded"));
        }
        Ok(bytes)
    }
    pub fn insert(&mut self, tensor: Tensor) -> Result<Handle> {
        let bytes = self.admit_elements(tensor.numel(), tensor.dtype())?;
        let id = next(&NEXT_TENSOR, 1)?;
        if self.tensors.insert(id, tensor).is_some() {
            return Err(Failure::new(INTERNAL, "tensor handle collision"));
        }
        self.charge += bytes;
        Ok(id)
    }
    pub fn release(&mut self, id: Handle) -> Result<()> {
        let t = self.tensors.remove(&id).ok_or_else(|| {
            Failure::new(
                INVALID_HANDLE,
                "invalid/stale tensor handle or wrong context",
            )
        })?;
        self.charge = self
            .charge
            .checked_sub(t.logical_bytes()?)
            .ok_or_else(|| Failure::new(INTERNAL, "logical byte accounting underflow"))?;
        Ok(())
    }
}
static NEXT_CONTEXT: AtomicU64 = AtomicU64::new(1);
static NEXT_TENSOR: AtomicU64 = AtomicU64::new(1);
fn next(counter: &AtomicU64, tag: u64) -> Result<Handle> {
    loop {
        let id = counter.load(Ordering::Relaxed);
        let token = id
            .checked_mul(2)
            .and_then(|v| v.checked_add(tag))
            .filter(|v| *v <= TOKEN_LOCAL_MASK)
            .ok_or_else(|| Failure::new(OVERFLOW, "opaque token space exhausted"))?;
        let n = id
            .checked_add(1)
            .ok_or_else(|| Failure::new(OVERFLOW, "handle ID space exhausted"))?;
        if counter
            .compare_exchange_weak(id, n, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            return Ok(TOKEN_NAMESPACE | token);
        }
    }
}
fn registry() -> &'static Mutex<BTreeMap<Handle, Arc<Context>>> {
    static REG: OnceLock<Mutex<BTreeMap<Handle, Arc<Context>>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(BTreeMap::new()))
}
pub fn create(config: ContextConfig) -> Result<Handle> {
    let config = config.validate()?;
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    if reg.len() >= MAX_CONTEXTS {
        return Err(Failure::new(LIMIT, "global context limit exceeded"));
    }
    let id = next(&NEXT_CONTEXT, 0)?;
    reg.insert(
        id,
        Arc::new(Context {
            state: Mutex::new(State {
                closed: false,
                tensors: BTreeMap::new(),
                charge: 0,
                config,
            }),
        }),
    );
    Ok(id)
}
pub fn context(id: Handle) -> Result<Arc<Context>> {
    registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&id)
        .cloned()
        .ok_or_else(|| Failure::new(INVALID_HANDLE, "invalid/stale context handle"))
}
pub fn destroy(id: Handle) -> Result<()> {
    let ctx = registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&id)
        .ok_or_else(|| Failure::new(INVALID_HANDLE, "invalid/stale context handle"))?;
    // Never hold global registry lock while waiting for a per-context operation.
    let mut s = ctx.state.lock().unwrap_or_else(|e| e.into_inner());
    s.closed = true;
    s.tensors.clear();
    s.charge = 0;
    Ok(())
}

#[cfg(test)]
mod namespace_boundary_tests {
    use super::*;
    #[test]
    fn final_generation_never_wraps_into_another_registry() {
        let counter = AtomicU64::new(TOKEN_LOCAL_MASK / 2);
        assert_eq!(
            next(&counter, 1).unwrap(),
            TOKEN_NAMESPACE | TOKEN_LOCAL_MASK
        );
        assert!(next(&counter, 1).is_err());
        assert!(next(&counter, 0).is_err());
    }
}
