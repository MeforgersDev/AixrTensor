use std::{
    cell::RefCell,
    panic::{catch_unwind, AssertUnwindSafe},
};
pub type Status = i32;
pub const OK: Status = 0;
pub const NULL: Status = 1;
pub const INVALID: Status = 2;
pub const HANDLE: Status = 3;
pub const FOREIGN: Status = 4;
pub const PARSE: Status = 5;
pub const VALIDATION: Status = 6;
pub const LIMIT: Status = 7;
pub const UNSUPPORTED: Status = 8;
pub const BUSY: Status = 9;
pub const TIMEOUT: Status = 10;
pub const NOT_TERMINAL: Status = 11;
pub const NO_RESULT: Status = 12;
pub const ALREADY_TAKEN: Status = 13;
pub const BOUNDS: Status = 14;
pub const DTYPE: Status = 15;
pub const TOO_SMALL: Status = 16;
pub const OVERFLOW: Status = 17;
pub const EXECUTION: Status = 18;
pub const MEMORY: Status = 19;
pub const SHUTDOWN: Status = 20;
pub const ABI_MISMATCH: Status = 21;
pub const PANIC: Status = 22;
pub const INTERNAL: Status = 23;
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub code: Status,
    pub message: String,
}
pub type Result<T> = std::result::Result<T, Error>;
pub(crate) fn err(code: Status, message: impl Into<String>) -> Error {
    Error {
        code,
        message: message.into(),
    }
}
impl From<aixr_runtime::Error> for Error {
    fn from(e: aixr_runtime::Error) -> Self {
        use aixr_runtime::Error as E;
        let code = match &e {
            E::InvalidConfig(_) => INVALID,
            E::Shutdown => SHUTDOWN,
            E::ForeignHandle => FOREIGN,
            E::StaleSession | E::StaleEvent | E::StaleOutput => HANDLE,
            E::UnsupportedDevice(_) | E::GraphUnsupported(_) | E::AdapterChanged(_) => UNSUPPORTED,
            E::Busy { .. } => BUSY,
            E::Overflow => OVERFLOW,
            E::GraphValidation(_) => VALIDATION,
            E::GraphExecution(_) => EXECUTION,
            E::Memory(_) => MEMORY,
            E::Timeout => TIMEOUT,
            E::EventNotTerminal => NOT_TERMINAL,
            E::WorkerPanicked => PANIC,
            E::WorkerSpawn(_) => EXECUTION,
            _ => INTERNAL,
        };
        err(code, e.to_string())
    }
}
impl From<aixr_graph::GraphError> for Error {
    fn from(e: aixr_graph::GraphError) -> Self {
        use aixr_graph::GraphError as E;
        let code = match &e {
            E::Json(_) => PARSE,
            E::Validation(_) => VALIDATION,
            E::Limit(_) => LIMIT,
            E::Unsupported(_) => UNSUPPORTED,
            E::Execution { .. } => EXECUTION,
            _ => INTERNAL,
        };
        err(code, e.to_string())
    }
}
thread_local! {static LAST:RefCell<Option<Error>>=const{RefCell::new(None)};}
fn set(e: Option<Error>) {
    let _ = LAST.try_with(|s| {
        if let Ok(mut v) = s.try_borrow_mut() {
            *v = e;
        }
    });
}
pub(crate) fn last() -> Option<Error> {
    LAST.try_with(|s| s.try_borrow().ok().and_then(|v| v.clone()))
        .ok()
        .flatten()
}
pub(crate) fn boundary(f: impl FnOnce() -> Result<()>) -> Status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            set(None);
            OK
        }
        Ok(Err(e)) => {
            let c = e.code;
            set(Some(e));
            c
        }
        Err(_) => {
            set(Some(err(PANIC, "Rust panic contained at runtime C ABI")));
            PANIC
        }
    }
}
pub(crate) fn query(f: impl FnOnce() -> Result<()>) -> Status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => OK,
        Ok(Err(e)) => e.code,
        Err(_) => PANIC,
    }
}
