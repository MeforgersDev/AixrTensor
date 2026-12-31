use crate::{
    error::*,
    session::{OwnedResult, Session},
};
use std::{
    collections::HashMap,
    sync::{Mutex, MutexGuard, OnceLock},
};
macro_rules! token {
    ($t:ident) => {
        #[repr(C)]
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
        pub struct $t {
            pub token: u64,
        }
    };
}
token!(Context);
token!(SessionHandle);
token!(ResultHandle);
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub sessions: usize,
    pub results: usize,
    pub charged_bytes: usize,
    pub budget_bytes: usize,
}
pub struct Scope {
    sessions: HashMap<u64, Session>,
    results: HashMap<u64, OwnedResult>,
    used: usize,
    budget: usize,
    next: u64,
}
pub struct Registry {
    scopes: HashMap<u64, Scope>,
    next: u64,
}
static REG: OnceLock<Mutex<Registry>> = OnceLock::new();
pub fn lock() -> Result<MutexGuard<'static, Registry>> {
    REG.get_or_init(|| {
        Mutex::new(Registry {
            scopes: HashMap::new(),
            next: 1,
        })
    })
    .lock()
    .map_err(|_| Failure::new(INTERNAL, "typed graph registry poisoned"))
}
fn invalid() -> Failure {
    Failure::new(
        INVALID_HANDLE,
        "invalid, stale, wrong-kind or foreign token",
    )
}
fn limit() -> Failure {
    Failure::new(LIMIT, "registry descriptor or byte limit")
}
impl Registry {
    pub fn open(&mut self, budget: usize) -> Result<Context> {
        if self.scopes.len() >= 8
            || budget == 0
            || budget > 256 * 1024 * 1024
            || self.next > u32::MAX as u64
        {
            return Err(limit());
        }
        let id = self.next << 32;
        self.next += 1;
        self.scopes.insert(
            id,
            Scope {
                sessions: HashMap::new(),
                results: HashMap::new(),
                used: 0,
                budget,
                next: 1,
            },
        );
        Ok(Context { token: id })
    }
    pub fn close(&mut self, c: Context) -> Result<()> {
        self.scopes.remove(&c.token).map(|_| ()).ok_or_else(invalid)
    }
    pub fn scope(&mut self, c: Context) -> Result<&mut Scope> {
        self.scopes.get_mut(&c.token).ok_or_else(invalid)
    }
}
impl Scope {
    fn reserve(&self, n: usize) -> Result<()> {
        if self.used.checked_add(n).is_none_or(|v| v > self.budget) || self.next > u32::MAX as u64 {
            return Err(limit());
        }
        Ok(())
    }
    pub fn compile(&mut self, c: Context, bytes: &[u8]) -> Result<SessionHandle> {
        if self.sessions.len() >= 64 {
            return Err(limit());
        }
        self.reserve(bytes.len())?;
        let v = Session::compile(bytes, self.budget - self.used - bytes.len())?;
        self.reserve(v.charge)?;
        let id = c.token | self.next;
        self.next += 1;
        self.used += v.charge;
        self.sessions.insert(id, v);
        Ok(SessionHandle { token: id })
    }
    pub fn session(&self, h: SessionHandle) -> Result<&Session> {
        self.sessions.get(&h.token).ok_or_else(invalid)
    }
    pub fn drop_session(&mut self, h: SessionHandle) -> Result<()> {
        let v = self.sessions.remove(&h.token).ok_or_else(invalid)?;
        self.used -= v.charge;
        Ok(())
    }
    pub fn run(&mut self, c: Context, h: SessionHandle, bytes: &[u8]) -> Result<ResultHandle> {
        if self.results.len() >= 256 {
            return Err(limit());
        }
        let s = self.session(h)?;
        self.reserve(s.result_charge)?;
        let v = s.run(bytes)?;
        let id = c.token | self.next;
        self.next += 1;
        self.used += v.charge;
        self.results.insert(id, v);
        Ok(ResultHandle { token: id })
    }
    pub fn result(&self, h: ResultHandle) -> Result<&OwnedResult> {
        self.results.get(&h.token).ok_or_else(invalid)
    }
    pub fn drop_result(&mut self, h: ResultHandle) -> Result<()> {
        let v = self.results.remove(&h.token).ok_or_else(invalid)?;
        self.used -= v.charge;
        Ok(())
    }
    pub fn stats(&self) -> Stats {
        Stats {
            sessions: self.sessions.len(),
            results: self.results.len(),
            charged_bytes: self.used,
            budget_bytes: self.budget,
        }
    }
}
