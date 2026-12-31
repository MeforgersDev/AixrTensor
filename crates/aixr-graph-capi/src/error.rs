use std::{
    cell::RefCell,
    panic::{catch_unwind, AssertUnwindSafe},
};
pub type Status = i32;
pub const OK: Status = 0;
pub const NULL: Status = 1;
pub const INVALID: Status = 2;
pub const HANDLE: Status = 3;
pub const PARSE: Status = 4;
pub const VALIDATION: Status = 5;
pub const LIMIT: Status = 6;
pub const UNSUPPORTED: Status = 7;
pub const EXECUTION: Status = 8;
pub const BOUNDS: Status = 9;
pub const DTYPE: Status = 10;
pub const TOO_SMALL: Status = 11;
pub const OVERFLOW: Status = 12;
pub const PANIC: Status = 13;
pub const INTERNAL: Status = 14;
pub const ALLOCATION: Status = 15;
pub const ABI_MISMATCH: Status = 16;
pub const BUSY: Status = 17;
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub status: Status,
    pub message: String,
}
impl Error {
    pub fn new(status: Status, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}
impl From<aixr_graph::GraphError> for Error {
    fn from(e: aixr_graph::GraphError) -> Self {
        use aixr_graph::GraphError as E;
        let status = match &e {
            E::Json(_) => PARSE,
            E::Validation(_) => VALIDATION,
            E::Limit(_) => LIMIT,
            E::Unsupported(_) => UNSUPPORTED,
            E::Execution { .. } => EXECUTION,
            _ => INTERNAL,
        };
        Self::new(status, e.to_string())
    }
}
pub type Result<T> = std::result::Result<T, Error>;
pub(crate) fn err(status: Status, message: &str) -> Error {
    Error::new(status, message)
}
thread_local! {static LAST:RefCell<Option<Error>>=const{RefCell::new(None)};}
fn set(e: Option<Error>) {
    let _ = LAST.try_with(|s| {
        if let Ok(mut slot) = s.try_borrow_mut() {
            *slot = e;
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
            let code = e.status;
            set(Some(e));
            code
        }
        Err(_) => {
            set(Some(err(PANIC, "Rust panic contained at graph C ABI")));
            PANIC
        }
    }
}
pub(crate) fn query(f: impl FnOnce() -> Result<()>) -> Status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => OK,
        Ok(Err(e)) => e.status,
        Err(_) => PANIC,
    }
}
