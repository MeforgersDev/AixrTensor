use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};

pub type Status = i32;
pub const OK: Status = 0;
pub const NULL_POINTER: Status = 1;
pub const INVALID_ARGUMENT: Status = 2;
pub const INVALID_HANDLE: Status = 3;
pub const SHAPE_ERROR: Status = 4;
pub const DTYPE_ERROR: Status = 5;
pub const BOUNDS_ERROR: Status = 6;
pub const OVERFLOW: Status = 7;
pub const LIMIT: Status = 8;
pub const ALLOCATION: Status = 9;
pub const UNSUPPORTED: Status = 10;
pub const BUFFER_TOO_SMALL: Status = 11;
pub const ABI_MISMATCH: Status = 12;
pub const PANIC: Status = 13;
pub const INTERNAL: Status = 14;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    pub code: Status,
    pub message: String,
}
impl Failure {
    pub fn new(code: Status, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}
pub type Result<T> = std::result::Result<T, Failure>;
thread_local! {
    static LAST:RefCell<Failure>=RefCell::new(Failure::new(OK,""));
}
pub fn last() -> Failure {
    LAST.try_with(|x| x.try_borrow().ok().map(|v| v.clone()))
        .ok()
        .flatten()
        .unwrap_or_else(|| Failure::new(INTERNAL, "last error unavailable"))
}
fn set(value: Failure) {
    let _ = LAST.try_with(|x| {
        if let Ok(mut slot) = x.try_borrow_mut() {
            *slot = value;
        }
    });
}
/// No Rust unwind may escape the C ABI. Abort-mode builds/process-wide allocator
/// aborts cannot be recovered by catch_unwind and are outside this guarantee.
pub fn boundary(f: impl FnOnce() -> Result<()>) -> Status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            set(Failure::new(OK, ""));
            OK
        }
        Ok(Err(e)) => {
            let code = e.code;
            set(e);
            code
        }
        Err(_) => {
            set(Failure::new(
                PANIC,
                "Rust panic contained at C ABI boundary",
            ));
            PANIC
        }
    }
}
/// Error getter preserves the previous thread-local diagnostic.
pub fn query(f: impl FnOnce() -> Result<()>) -> Status {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => OK,
        Ok(Err(e)) => e.code,
        Err(_) => PANIC,
    }
}
pub const PARSE: Status = 15;
pub const VALIDATION: Status = 16;
pub const EXECUTION: Status = 17;
pub const BUSY: Status = 18;
pub const CANCELLED: Status = 19;
pub const TIMEOUT: Status = 20;
