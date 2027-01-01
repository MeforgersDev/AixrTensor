use crate::{error::*, value::Value};
use std::{
    collections::HashMap,
    sync::{Mutex, MutexGuard, OnceLock},
};
const MAX_CONTEXTS: usize = 8;
const TOKEN_NAMESPACE: u64 = 0xA102_0000_0000_0000;
const TOKEN_LOCAL_BITS: u32 = 24;
const TOKEN_LOCAL_MASK: u64 = (1 << TOKEN_LOCAL_BITS) - 1;
const MAX_HANDLES: usize = 4096;
const MAX_BYTES: usize = 256 * 1024 * 1024;
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Context {
    pub token: u64,
}
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Handle {
    pub token: u64,
}
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub handles: usize,
    pub logical_bytes: usize,
    pub limit_bytes: usize,
}
pub struct Scope {
    values: HashMap<u64, Value>,
    used: usize,
    limit: usize,
    ids: u64,
}
pub struct Registry {
    contexts: HashMap<u64, Scope>,
    ids: u64,
}
static GLOBAL: OnceLock<Mutex<Registry>> = OnceLock::new();
pub fn registry() -> Result<MutexGuard<'static, Registry>> {
    GLOBAL
        .get_or_init(|| {
            Mutex::new(Registry {
                contexts: HashMap::new(),
                ids: 1,
            })
        })
        .lock()
        .map_err(|_| Failure::new(INTERNAL, "registry lock poisoned"))
}
fn invalid() -> Failure {
    Failure::new(
        INVALID_HANDLE,
        "unknown, stale, wrong-kind or foreign handle",
    )
}
fn limit() -> Failure {
    Failure::new(LIMIT, "context budget or descriptor limit exceeded")
}
impl Registry {
    pub fn open(&mut self, budget: usize) -> Result<Context> {
        if budget == 0 || budget > MAX_BYTES {
            return Err(limit());
        }
        if self.contexts.len() >= MAX_CONTEXTS {
            return Err(limit());
        }
        // 16 namespace bits, 24 scope bits; lower 24 bits zero mark context.
        // Never recycle; bound issuance to 16,777,215 contexts/lifetime.
        if self.ids > TOKEN_LOCAL_MASK {
            return Err(limit());
        }
        let id = TOKEN_NAMESPACE | (self.ids << TOKEN_LOCAL_BITS);
        self.ids += 1;
        self.contexts.insert(
            id,
            Scope {
                values: HashMap::new(),
                used: 0,
                limit: budget,
                ids: 1,
            },
        );
        Ok(Context { token: id })
    }
    pub fn close(&mut self, c: Context) -> Result<()> {
        self.contexts
            .remove(&c.token)
            .map(|_| ())
            .ok_or_else(invalid)
    }
    pub fn scope(&mut self, c: Context) -> Result<&mut Scope> {
        self.contexts.get_mut(&c.token).ok_or_else(invalid)
    }
}
impl Scope {
    pub fn get(&self, h: Handle) -> Result<&Value> {
        self.values.get(&h.token).ok_or_else(invalid)
    }
    pub fn reserve(&self, n: usize) -> Result<()> {
        if self.values.len() >= MAX_HANDLES
            || self.used.checked_add(n).is_none_or(|v| v > self.limit)
            || self.ids > TOKEN_LOCAL_MASK
        {
            return Err(limit());
        }
        Ok(())
    }
    pub fn insert(&mut self, c: Context, value: Value) -> Result<Handle> {
        let bytes = value.bytes()?;
        self.reserve(bytes)?;
        let id = c.token | self.ids;
        self.ids += 1;
        self.values.insert(id, value);
        self.used += bytes;
        Ok(Handle { token: id })
    }
    pub fn release(&mut self, h: Handle) -> Result<()> {
        let bytes = self.get(h)?.bytes()?;
        self.values.remove(&h.token);
        self.used -= bytes;
        Ok(())
    }
    pub fn stats(&self) -> Stats {
        Stats {
            handles: self.values.len(),
            logical_bytes: self.used,
            limit_bytes: self.limit,
        }
    }
}

#[cfg(test)]
mod namespace_boundary_tests {
    use super::*;
    #[test]
    fn final_scope_and_value_generations_do_not_cross_namespace() {
        let mut registry = Registry {
            contexts: HashMap::new(),
            ids: TOKEN_LOCAL_MASK,
        };
        let c = registry.open(4096).unwrap();
        assert_eq!(
            c.token,
            TOKEN_NAMESPACE | (TOKEN_LOCAL_MASK << TOKEN_LOCAL_BITS)
        );
        let scope = registry.scope(c).unwrap();
        scope.ids = TOKEN_LOCAL_MASK;
        let value = Value::I32(aixr_integer::I32Tensor::from_vec(vec![17], &[]).unwrap());
        let token = scope.insert(c, value.clone()).unwrap();
        assert_eq!(token.token, TOKEN_NAMESPACE | 0x0000_FFFF_FFFF_FFFF);
        scope.release(token).unwrap();
        assert!(scope.insert(c, value).is_err());
        registry.close(c).unwrap();
        assert!(registry.open(4096).is_err());
    }
}
