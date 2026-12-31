//! Native C entrypoints. Numeric buffers are copied and all values immutable.
//! Foreign pointer allocation and lifetime validity are caller obligations.
#![allow(clippy::missing_safety_doc)]
mod error;
mod pointers;
mod registry;
mod value;
use aixr_core::{Layout, MAX_RANK};
pub use error::*;
use registry::registry;
pub use registry::{Context, Handle, Stats};
use std::ffi::c_void;
pub use value::Kind;
use value::{broadcast_shape, bytes, policy, Value};
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct Info {
    pub dtype: u32,
    pub rank: usize,
    pub elements: usize,
    pub bytes: usize,
}
fn rank(n: usize) -> Result<()> {
    if n > MAX_RANK {
        return Err(Failure::new(SHAPE_ERROR, "rank exceeds ABI limit"));
    }
    Ok(())
}
/// Validate output before any mutation; on error leave caller output untouched.
fn produce(
    c: Context,
    out: *mut Handle,
    f: impl FnOnce(&mut registry::Scope) -> Result<Value>,
) -> Result<()> {
    pointers::validate(out, 1)?;
    let mut g = registry()?;
    let s = g.scope(c)?;
    let v = f(s)?;
    let h = s.insert(c, v)?;
    unsafe { pointers::write_one(out, h) }
}
#[no_mangle]
pub extern "C" fn aixr_typed_abi_version() -> u32 {
    1
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_last_error(
    dst: *mut u8,
    capacity: usize,
    required: *mut usize,
) -> Status {
    query(|| {
        let mut msg = last().message.into_bytes();
        msg.push(0);
        unsafe { pointers::copy_output(&msg, dst, capacity, required) }
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_context_create(budget: usize, out: *mut Context) -> Status {
    boundary(|| {
        pointers::validate(out, 1)?;
        let c = registry()?.open(budget)?;
        unsafe { pointers::write_one(out, c) }
    })
}
#[no_mangle]
pub extern "C" fn aixr_typed_context_release(c: Context) -> Status {
    boundary(|| registry()?.close(c))
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_context_stats(c: Context, out: *mut Stats) -> Status {
    boundary(|| unsafe { pointers::write_one(out, registry()?.scope(c)?.stats()) })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_create(
    c: Context,
    k: u32,
    dims: *const usize,
    r: usize,
    data: *const c_void,
    nbytes: usize,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        produce(c, out, |s| {
            rank(r)?;
            let shape = unsafe { pointers::copy_input(dims, r)? };
            let k = Kind::try_from(k)?;
            s.reserve(bytes(k, &shape)?)?;
            unsafe { Value::create(k, &shape, data, nbytes) }
        })
    })
}
#[no_mangle]
pub extern "C" fn aixr_typed_release(c: Context, h: Handle) -> Status {
    boundary(|| registry()?.scope(c)?.release(h))
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_retain(c: Context, h: Handle, out: *mut Handle) -> Status {
    boundary(|| {
        produce(c, out, |s| {
            let x = s.get(h)?;
            s.reserve(x.bytes()?)?;
            Ok(x.clone())
        })
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_info(c: Context, h: Handle, out: *mut Info) -> Status {
    boundary(|| {
        let mut g = registry()?;
        let v = g.scope(c)?.get(h)?;
        unsafe {
            pointers::write_one(
                out,
                Info {
                    dtype: v.kind() as u32,
                    rank: v.shape().len(),
                    elements: v.numel(),
                    bytes: v.bytes()?,
                },
            )
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_shape(
    c: Context,
    h: Handle,
    dst: *mut usize,
    capacity: usize,
    required: *mut usize,
) -> Status {
    boundary(|| {
        let mut g = registry()?;
        unsafe { pointers::copy_output(g.scope(c)?.get(h)?.shape(), dst, capacity, required) }
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_read(
    c: Context,
    h: Handle,
    k: u32,
    data: *mut c_void,
    nbytes: usize,
    required: *mut usize,
) -> Status {
    boundary(|| {
        let mut g = registry()?;
        unsafe {
            g.scope(c)?
                .get(h)?
                .read(Kind::try_from(k)?, data, nbytes, required)
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_cast(
    c: Context,
    h: Handle,
    k: u32,
    p: u32,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        produce(c, out, |s| {
            let v = s.get(h)?;
            let k = Kind::try_from(k)?;
            s.reserve(bytes(k, v.shape())?)?;
            v.cast(k, policy(p)?)
        })
    })
}
fn binary(
    c: Context,
    a: Handle,
    b: Handle,
    out: *mut Handle,
    k: Option<Kind>,
    op: impl FnOnce(&Value, &Value) -> Result<Value>,
) -> Result<()> {
    produce(c, out, |s| {
        let (x, y) = (s.get(a)?, s.get(b)?);
        if x.kind() != y.kind() {
            return Err(Failure::new(DTYPE_ERROR, "binary input dtypes differ"));
        }
        s.reserve(bytes(
            k.unwrap_or(x.kind()),
            &broadcast_shape(x.shape(), y.shape())?,
        )?)?;
        op(x, y)
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_arithmetic(
    c: Context,
    a: Handle,
    b: Handle,
    op: u32,
    p: u32,
    out: *mut Handle,
) -> Status {
    boundary(|| binary(c, a, b, out, None, |x, y| x.arithmetic(y, op, policy(p)?)))
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_compare(
    c: Context,
    a: Handle,
    b: Handle,
    op: u32,
    out: *mut Handle,
) -> Status {
    boundary(|| binary(c, a, b, out, Some(Kind::Bool), |x, y| x.compare(y, op)))
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_logical(
    c: Context,
    a: Handle,
    b: Handle,
    op: u32,
    out: *mut Handle,
) -> Status {
    boundary(|| binary(c, a, b, out, Some(Kind::Bool), |x, y| x.logical(y, op)))
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_not(c: Context, h: Handle, out: *mut Handle) -> Status {
    boundary(|| {
        produce(c, out, |s| {
            let x = s.get(h)?;
            s.reserve(bytes(Kind::Bool, x.shape())?)?;
            x.not()
        })
    })
}
#[no_mangle]
pub unsafe extern "C" fn aixr_typed_reduce(
    c: Context,
    h: Handle,
    op: u32,
    axis: i64,
    p: u32,
    out: *mut Handle,
) -> Status {
    boundary(|| {
        produce(c, out, |s| {
            let x = s.get(h)?;
            let mut shape = x.shape().to_vec();
            let axis = if axis == -1 {
                shape.clear();
                None
            } else {
                let i = usize::try_from(axis)
                    .map_err(|_| Failure::new(SHAPE_ERROR, "invalid reduction axis"))?;
                if i >= shape.len() {
                    return Err(Failure::new(SHAPE_ERROR, "axis outside rank"));
                }
                shape.remove(i);
                Some(i)
            };
            // Native integer reduction may visit entire input, already bounded at creation.
            Layout::checked_numel(&shape)?;
            s.reserve(bytes(x.kind(), &shape)?)?;
            x.reduce(op, axis, policy(p)?)
        })
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panic_boundary() {
        assert_eq!(boundary(|| panic!("test")), PANIC);
    }
}
