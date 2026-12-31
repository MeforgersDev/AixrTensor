#![deny(unsafe_op_in_unsafe_fn)]
//! Bounded C ABI for native CPU graph execution and owned result handles.
//! The API takes bounded graph JSON and explicit JSON/SafeTensors input bytes,
//! retains only owned parsed data, and dispatches the real aixr-graph executor.
//! A C caller must provide actual valid readable/writable foreign ranges.
mod error;
mod pointers;
mod registry;
mod session;
pub use error::{
    Status, ABI_MISMATCH, ALLOCATION, BOUNDS, BUSY, DTYPE, EXECUTION, HANDLE, INTERNAL, INVALID,
    LIMIT, NULL, OK, OVERFLOW, PANIC, PARSE, TOO_SMALL, UNSUPPORTED, VALIDATION,
};
pub use registry::{RegistryInfo, ResultId, SessionId};
pub use session::{
    Config, PortInfo, ResultInfo, SessionInfo, BACKEND_CPU, F32, F64, FORMAT_JSON, FORMAT_NONE,
    FORMAT_SAFETENSORS,
};

use aixr_graph::schema::FloatType;
use error::{boundary, err, query};
use pointers::{copy_out, prepare_out, read, validate, with_bytes, write};
use registry::{Permit, PermitKind};
use session::Session;
use std::ffi::c_char;

#[no_mangle]
pub extern "C" fn aixr_graph_abi_version() -> u32 {
    0x0001_0000
}
#[no_mangle]
pub extern "C" fn aixr_graph_last_error_code() -> Status {
    std::panic::catch_unwind(|| error::last().map_or(OK, |e| e.status)).unwrap_or(PANIC)
}
/// Copy thread-local last error, NUL-inclusive query. Does not reset it.
///
/// # Safety
/// dst/needed valid writable do not overlap.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_last_error_message(
    dst: *mut c_char,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    query(|| {
        let mut bytes = error::last().map_or_else(Vec::new, |e| e.message.into_bytes());
        bytes
            .iter_mut()
            .filter(|b| **b == 0)
            .for_each(|b| *b = b'?');
        bytes.push(0);
        unsafe { copy_out(&bytes, dst.cast(), capacity, needed) }
    })
}
/// Initialize current version graph limits. Limits can be narrowed by caller.
///
/// # Safety
/// out is a valid writable Config.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_config_default(out: *mut Config) -> Status {
    boundary(|| unsafe { write(out, Config::default()) })
}
/// Open an immutable native graph session from graph JSON and optional weight tensors.
/// Weight format NONE requires zero bytes. Null config selects bounded defaults.
///
/// # Safety
/// graph/weights are readable initialized byte arrays for their explicit lengths;
/// config is readable if non-null; out valid writable and not overlapping inputs.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_session_create(
    graph: *const u8,
    graph_len: usize,
    weight_format: u32,
    weights: *const u8,
    weights_len: usize,
    config: *const Config,
    out: *mut SessionId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let config = if config.is_null() {
            Config::default()
        } else {
            let size = unsafe { read(config.cast::<usize>()) }?;
            if size != std::mem::size_of::<Config>() {
                return Err(err(ABI_MISMATCH, "graph config size mismatch"));
            }
            unsafe { read(config) }?
        }
        .check()?;
        let permit = Permit::begin(PermitKind::Session)?;
        let session = unsafe {
            with_bytes(graph, graph_len, config.max_graph_bytes, |g| {
                with_bytes(weights, weights_len, config.max_input_bytes, |w| {
                    Session::create(g, weight_format, w, config)
                })
            })
        }?;
        let id = permit.publish_session(session)?;
        unsafe { write(out, id) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_graph_session_release(session: SessionId) -> Status {
    boundary(|| registry::release_session(session))
}
/// Query session graph declarations/required runtime input count.
///
/// # Safety
/// out is valid writable SessionInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_session_info(
    session: SessionId,
    out: *mut SessionInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let s = registry::session(session)?;
        unsafe { write(out, s.info) }
    })
}
/// Query a required runtime input, excluding inline/immutable weights.
///
/// # Safety
/// out valid writable PortInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_session_input_info(
    session: SessionId,
    index: usize,
    out: *mut PortInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let s = registry::session(session)?;
        let p = s
            .required
            .get(index)
            .ok_or_else(|| err(BOUNDS, "input index out of range"))?;
        unsafe { write(out, p.info()?) }
    })
}
/// Copy a required runtime input's NUL-terminated name.
///
/// # Safety
/// out and needed valid writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_session_input_name(
    session: SessionId,
    index: usize,
    out: *mut c_char,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let s = registry::session(session)?;
        let p = s
            .required
            .get(index)
            .ok_or_else(|| err(BOUNDS, "input index out of range"))?;
        let mut bytes = p.name.as_bytes().to_vec();
        bytes.push(0);
        unsafe { copy_out(&bytes, out.cast(), capacity, needed) }
    })
}
/// Copy a required runtime input shape (dimension count query allowed).
///
/// # Safety
/// out and needed valid writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_session_input_shape(
    session: SessionId,
    index: usize,
    out: *mut usize,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let s = registry::session(session)?;
        let p = s
            .required
            .get(index)
            .ok_or_else(|| err(BOUNDS, "input index out of range"))?;
        unsafe { copy_out(&p.shape, out, capacity, needed) }
    })
}
/// Synchronously dispatch the native CPU graph. Backend must be BACKEND_CPU.
/// Result owns outputs independent of session and all caller buffers.
///
/// # Safety
/// input is readable initialized bytes for explicit len; out valid writable
/// nonoverlapping result handle storage.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_session_run(
    session: SessionId,
    backend: u32,
    format: u32,
    input: *const u8,
    len: usize,
    out: *mut ResultId,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        if backend != BACKEND_CPU {
            return Err(err(
                UNSUPPORTED,
                "only explicit native CPU dispatch supported",
            ));
        }
        let s = registry::session(session)?;
        let permit = Permit::begin(PermitKind::Result)?;
        let result = unsafe {
            with_bytes(input, len, s.config().max_input_bytes, |bytes| {
                s.run(backend, format, bytes)
            })
        }?;
        let id = permit.publish_result(result)?;
        unsafe { write(out, id) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_graph_result_release(result: ResultId) -> Status {
    boundary(|| registry::release_result(result))
}
/// Query real CPU timing and result metadata.
///
/// # Safety
/// out valid writable ResultInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_result_info(result: ResultId, out: *mut ResultInfo) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let r = registry::result(result)?;
        unsafe { write(out, r.info) }
    })
}
/// Query declared graph output by graph declaration order (not sorted map order).
///
/// # Safety
/// out valid writable PortInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_result_output_info(
    result: ResultId,
    index: usize,
    out: *mut PortInfo,
) -> Status {
    boundary(|| {
        validate(out.cast_const(), 1)?;
        let r = registry::result(result)?;
        let p = r
            .ports
            .get(index)
            .ok_or_else(|| err(BOUNDS, "output index out of range"))?;
        unsafe { write(out, p.info()?) }
    })
}
/// Copy a NUL-terminated output name.
///
/// # Safety
/// out and needed valid writable nonoverlapping memory.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_result_output_name(
    result: ResultId,
    index: usize,
    out: *mut c_char,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = registry::result(result)?;
        let p = r
            .ports
            .get(index)
            .ok_or_else(|| err(BOUNDS, "output index out of range"))?;
        let mut name = p.name.as_bytes().to_vec();
        name.push(0);
        unsafe { copy_out(&name, out.cast(), capacity, needed) }
    })
}
/// Copy output logical shape.
///
/// # Safety
/// out and needed valid writable disjoint ranges.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_result_output_shape(
    result: ResultId,
    index: usize,
    out: *mut usize,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = registry::result(result)?;
        let p = r
            .ports
            .get(index)
            .ok_or_else(|| err(BOUNDS, "output index out of range"))?;
        unsafe { copy_out(&p.shape, out, capacity, needed) }
    })
}
macro_rules! output_read {
    ($name:ident,$ty:ty,$dtype:expr) => {
        /// Exact-dtype native output copy; NULL/zero capacity queries length.
        ///
        /// # Safety
        /// out and needed valid writable disjoint ranges.
        #[no_mangle]
        pub unsafe extern "C" fn $name(
            result: ResultId,
            index: usize,
            out: *mut $ty,
            capacity: usize,
            needed: *mut usize,
        ) -> Status {
            boundary(|| {
                let r = registry::result(result)?;
                let t = r.tensor(index)?;
                if t.dtype != $dtype {
                    return Err(err(DTYPE, "output dtype differs from requested typed read"));
                }
                if !unsafe { prepare_out(t.data.len(), out, capacity, needed) }? {
                    return Ok(());
                }
                // All errors are checked before writing. No foreign borrowed live native memory.
                for (i, scalar) in t.data.iter().enumerate() {
                    unsafe { out.add(i).write(scalar.value() as $ty) };
                }
                Ok(())
            })
        }
    };
}
output_read!(aixr_graph_result_read_f32, f32, FloatType::F32);
output_read!(aixr_graph_result_read_f64, f64, FloatType::F64);

/// Serialize output tensor set as bounded JSON or SafeTensors.
/// Needed is byte count (not NUL-terminated). Query with NULL/zero.
///
/// # Safety
/// out and needed valid writable disjoint regions.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_result_data(
    result: ResultId,
    format: u32,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = registry::result(result)?;
        let data = r.serialize(format)?;
        unsafe { copy_out(&data, out, capacity, needed) }
    })
}
/// Read actual operator trace JSON (byte count without NUL).
///
/// # Safety
/// out and needed valid writable disjoint regions.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_result_trace(
    result: ResultId,
    out: *mut u8,
    capacity: usize,
    needed: *mut usize,
) -> Status {
    boundary(|| {
        let r = registry::result(result)?;
        unsafe { copy_out(&r.trace_json, out, capacity, needed) }
    })
}
/// Query bounded registry accounting (logical/serialized estimates, not RSS).
///
/// # Safety
/// out valid writable RegistryInfo.
#[no_mangle]
pub unsafe extern "C" fn aixr_graph_registry_info(out: *mut RegistryInfo) -> Status {
    boundary(|| unsafe { write(out, registry::info()) })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panic_contained_and_failed_permit_rolled_back() {
        let before = registry::info();
        assert_eq!(
            boundary(|| {
                let _p = Permit::begin(PermitKind::Session)?;
                panic!("explicit C ABI fault injection")
            }),
            PANIC
        );
        assert_eq!(aixr_graph_last_error_code(), PANIC);
        assert_eq!(registry::info(), before);
        assert_eq!(boundary(|| Ok(())), OK);
        assert_eq!(aixr_graph_last_error_code(), OK);
    }
}
