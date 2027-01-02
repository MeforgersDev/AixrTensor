// SPDX-License-Identifier: AGPL-3.0-only
//! Metadata-only planning for contiguous, scalar F32 CUDA device tensors.
//! No CUDA pointer is ever interpreted as host-readable memory.
use crate::{
    abi::*,
    error::{err, ErrorKind as K, Result},
    layout::{compact_strides, DLPackDType, ImportLimits, StrideConvention, TypedViewPlan},
    pointers,
};
use aixr_core::MAX_RANK;

/// Checked CUDA metadata, not an allocation ownership or device proof.
/// A driver-backed consumer must independently verify the context and range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaF32DescriptorPlan {
    pub view: TypedViewPlan,
    pub device_ordinal: i32,
    /// Numeric address of the first logical element. Never dereference as host memory.
    pub device_address: u64,
}

#[cfg(feature = "cuda")]
pub(crate) fn cuda_metadata(
    shape: &[usize],
    backing_bytes: usize,
    limits: ImportLimits,
) -> Result<TypedViewPlan> {
    if shape.len() > limits.max_rank || shape.len() > MAX_RANK {
        return Err(err(K::InvalidRank, "CUDA rank exceeds limit"));
    }
    let strides = compact_strides(shape)?;
    TypedViewPlan::new(
        shape.to_vec(),
        strides,
        DLPackDType::F32,
        0,
        backing_bytes,
        limits,
    )
}

/// Validate only descriptor metadata and numeric address range. Allows an
/// aligned byte offset into a contiguous F32 allocation. Rejects strided,
/// broadcast, and negative-stride layouts; no hidden host materialization.
/// This does not contact CUDA and must not be mistaken for device proof.
///
/// # Safety
/// Shape/strides arrays must be initialized readable host metadata for
/// ndim entries; backing_bytes must be the truthful producer extent from
/// desc.data. Device address/lifetime/completion are the caller's contract.
pub unsafe fn plan_cuda_f32_descriptor(
    desc: &DLTensor,
    device_ordinal: i32,
    backing_bytes: usize,
    convention: StrideConvention,
    limits: ImportLimits,
) -> Result<CudaF32DescriptorPlan> {
    if device_ordinal < 0
        || desc.device
            != (DLDevice {
                device_type: K_DL_CUDA,
                device_id: device_ordinal,
            })
    {
        return Err(err(K::UnsupportedDevice, "expected CUDA device ordinal"));
    }
    if desc.dtype != DLPackDType::F32.abi() {
        return Err(err(
            K::UnsupportedDType,
            "CUDA interchange admits scalar F32 only",
        ));
    }
    let rank = usize::try_from(desc.ndim).map_err(|_| err(K::InvalidRank, "negative ndim"))?;
    if rank > limits.max_rank || rank > MAX_RANK {
        return Err(err(K::InvalidRank, "CUDA rank exceeds limit"));
    }
    let shape = unsafe { pointers::copy(desc.shape.cast_const(), rank) }?
        .into_iter()
        .map(|d| usize::try_from(d).map_err(|_| err(K::InvalidShape, "negative CUDA extent")))
        .collect::<Result<Vec<_>>>()?;
    let canonical = compact_strides(&shape)?;
    let strides = if desc.strides.is_null() {
        if rank != 0 && convention == StrideConvention::Explicit {
            return Err(err(
                K::InvalidStride,
                "CUDA DLPack requires explicit strides",
            ));
        }
        canonical.clone()
    } else {
        unsafe { pointers::copy(desc.strides.cast_const(), rank) }?
    };
    // Empty shapes touch no address; singleton axes carry no actual stride
    // contribution. Other axes must agree with compact row-major exactly.
    if !shape.contains(&0)
        && shape
            .iter()
            .zip(&strides)
            .zip(&canonical)
            .any(|((&dim, &actual), &expected)| dim > 1 && actual != expected)
    {
        return Err(err(
            K::InvalidStride,
            "CUDA interchange requires contiguous row-major layout",
        ));
    }
    let view = TypedViewPlan::new(
        shape,
        strides,
        DLPackDType::F32,
        desc.byte_offset,
        backing_bytes,
        limits,
    )?;
    let base =
        u64::try_from(desc.data as usize).map_err(|_| err(K::Overflow, "CUDA address overflow"))?;
    if view.elements == 0 {
        if base == 0 && view.byte_offset != 0 {
            return Err(err(
                K::Bounds,
                "null empty CUDA tensor has nonzero byte offset",
            ));
        }
        // Empty CUDA buffers have no imported data pointer.
        return Ok(CudaF32DescriptorPlan {
            view,
            device_ordinal,
            device_address: 0,
        });
    }
    if base == 0 {
        return Err(err(K::Null, "null nonempty CUDA device address"));
    }
    let final_address = base
        .checked_add(desc.byte_offset)
        .ok_or_else(|| err(K::Overflow, "CUDA logical pointer overflow"))?;
    let span =
        u64::try_from(view.max_end).map_err(|_| err(K::Overflow, "CUDA touched span overflow"))?;
    if !final_address.is_multiple_of(4) {
        return Err(err(
            K::Alignment,
            "CUDA F32 address must be four-byte aligned",
        ));
    }
    base.checked_add(span)
        .ok_or_else(|| err(K::Overflow, "CUDA range address overflow"))?;
    Ok(CudaF32DescriptorPlan {
        view,
        device_ordinal,
        device_address: final_address,
    })
}
