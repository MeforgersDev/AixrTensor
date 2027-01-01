//! Versioned native mixed-argument callable table. No language runtime or
//! stringly typed invocation: checked tags, exact signature and native ops.
use crate::{
    c_api::{boundary, insert, tensor, DlHandle, Status},
    error::{err, ErrorKind as K, Result},
    pointers, NativeTensor,
};
use aixr_integer::I64Tensor;

pub const CALL_I64_MASKED_AFFINE: u32 = 1;
pub const CALL_F64_MASKED_AFFINE: u32 = 2;
pub const ARG_TENSOR: u32 = 1;
pub const ARG_I64: u32 = 2;
pub const ARG_F64: u32 = 3;
pub const ARG_BYTES: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CallArg {
    pub tag: u32,
    pub reserved: u32,
    pub bits: u64,
    pub bytes: *const u8,
    pub length: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CallSignature {
    pub version: u32,
    pub id: u32,
    pub arity: u32,
    pub result_dtype: u32,
    pub tags: [u32; 4],
}

fn signature(id: u32) -> Result<CallSignature> {
    let (scalar, dtype) = match id {
        CALL_I64_MASKED_AFFINE => (ARG_I64, 1),
        CALL_F64_MASKED_AFFINE => (ARG_F64, 2),
        _ => return Err(err(K::InvalidHandle, "unknown callable ID")),
    };
    Ok(CallSignature {
        version: 1,
        id,
        arity: 4,
        result_dtype: dtype,
        tags: [ARG_TENSOR, scalar, scalar, ARG_BYTES],
    })
}

/// # Safety
/// Writable output slot.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_callable_signature(
    id: u32,
    out: *mut CallSignature,
) -> Status {
    boundary(|| unsafe { pointers::write(out, signature(id)?) })
}
fn validate(arg: &CallArg, tag: u32) -> Result<()> {
    if arg.tag != tag
        || arg.reserved != 0
        || (tag != ARG_BYTES && (!arg.bytes.is_null() || arg.length != 0))
        || (tag == ARG_BYTES && arg.bits != 0)
    {
        return Err(err(
            K::InvalidData,
            "callable argument tag or representation mismatch",
        ));
    }
    Ok(())
}
fn affine_i64(t: &I64Tensor, scale: i64, bias: i64, mask: &[u8]) -> Result<NativeTensor> {
    let out = t.to_vec().map_err(|e| err(K::Native, &e.to_string()))?;
    let out = out
        .into_iter()
        .zip(mask)
        .map(|(value, &active)| {
            if active == 0 {
                return Ok(value);
            }
            // Widen before narrowing, allowing cancellation in final expression.
            i64::try_from(i128::from(value) * i128::from(scale) + i128::from(bias))
                .map_err(|_| err(K::Overflow, "callable affine overflow"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(I64Tensor::from_vec(out, t.shape())
        .map_err(|e| err(K::Native, &e.to_string()))?
        .into())
}
fn affine_f64(t: &aixr_core::Tensor, scale: f64, bias: f64, mask: &[u8]) -> Result<NativeTensor> {
    if t.dtype() != aixr_core::DType::F64 {
        return Err(err(K::UnsupportedDType, "callable expects F64"));
    }
    let out = (0..t.numel())
        .map(|i| {
            let v = t.get_linear_f64(i)?;
            Ok(if mask[i] == 0 {
                v
            } else {
                v.mul_add(scale, bias)
            })
        })
        .collect::<std::result::Result<Vec<_>, aixr_core::Error>>()?;
    Ok(aixr_core::Tensor::from_f64(out, t.shape())?.into())
}
pub(crate) struct PreparedCall {
    id: u32,
    input: crate::InteropTensor,
    scale: u64,
    bias: u64,
    mask: Vec<u8>,
}
impl PreparedCall {
    pub(crate) fn shape(&self) -> &[usize] {
        self.input.shape()
    }
    pub(crate) fn dtype(&self) -> crate::DLPackDType {
        self.input.dtype()
    }
    pub(crate) fn run(&self) -> Result<NativeTensor> {
        let native = self.input.materialize()?;
        match (self.id, native) {
            (CALL_I64_MASKED_AFFINE, NativeTensor::I64(t)) => {
                affine_i64(&t, self.scale as i64, self.bias as i64, &self.mask)
            }
            (CALL_F64_MASKED_AFFINE, NativeTensor::Float(t)) => affine_f64(
                &t,
                f64::from_bits(self.scale),
                f64::from_bits(self.bias),
                &self.mask,
            ),
            _ => Err(err(
                K::UnsupportedDType,
                "callable tensor argument dtype mismatch",
            )),
        }
    }
}
pub(crate) unsafe fn prepare(id: u32, args: &[CallArg]) -> Result<PreparedCall> {
    let sig = signature(id)?;
    if args.len() != sig.arity as usize {
        return Err(err(K::InvalidData, "callable arity mismatch"));
    }
    for (arg, tag) in args.iter().zip(sig.tags) {
        validate(arg, tag)?;
    }
    let input = tensor(DlHandle {
        token: args[0].bits,
    })?;
    let expected = if id == CALL_I64_MASKED_AFFINE {
        crate::DLPackDType::I64
    } else {
        crate::DLPackDType::F64
    };
    if input.dtype() != expected {
        return Err(err(K::UnsupportedDType, "callable input dtype mismatch"));
    }
    let mask = &args[3];
    if mask.length != input.numel() {
        return Err(err(K::InvalidShape, "callable mask length mismatch"));
    }
    if mask.length > 64 * 1024 * 1024 {
        return Err(err(K::Limit, "callable mask cap"));
    }
    let mask = unsafe { pointers::copy(mask.bytes, mask.length) }?;
    if mask.iter().any(|&x| x > 1) {
        return Err(err(K::InvalidData, "callable mask must be canonical"));
    }
    Ok(PreparedCall {
        id,
        input,
        scale: args[1].bits,
        bias: args[2].bits,
        mask,
    })
}
/// # Safety
/// Argument array and byte argument range must be live initialized memory;
/// output slot must be writable and disjoint. Input tensor owner retained
/// across execution, independently owned result on success.
#[no_mangle]
pub unsafe extern "C" fn aixr_dlpack_callable_invoke(
    id: u32,
    args: *const CallArg,
    count: usize,
    out: *mut DlHandle,
) -> Status {
    boundary(|| {
        pointers::check(out.cast_const(), 1)?;
        if count != 4 {
            return Err(err(K::InvalidData, "callable arity mismatch"));
        }
        let args = unsafe { pointers::copy(args, count) }?;
        let call = unsafe { prepare(id, &args) }?;
        let handle = insert(call.run()?.into())?;
        unsafe { pointers::write(out, handle) }
    })
}
