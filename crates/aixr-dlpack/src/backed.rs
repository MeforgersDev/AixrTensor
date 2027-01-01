//! A safe, allocation-proven CPU import path. Unlike external DLTensor
//! descriptors (which have no allocation-length field), this adapter accepts
//! initialized Rust slices and cannot lie about their address range. File
//! mappings are accepted only as slices whose mapping owner remains live.
use crate::error::{err, ErrorKind as K};
use crate::{
    abi::{DLDevice, DLTensor, K_DL_CPU},
    copy_native_borrowed, DLPackDType, ImportLimits, NativeTensor, Result, StrideConvention,
    TypedViewPlan,
};

/// Read-only, explicitly strided descriptor backed by a known Rust slice.
/// Strides count elements and byte_offset counts bytes, including unaligned
/// scalar addresses. The view does not acquire producer ownership or expose
/// writable memory. A caller may reuse it with different copy limits.
#[derive(Clone, Debug)]
pub struct CpuBackedView<'a> {
    backing: &'a [u8],
    plan: TypedViewPlan,
}

impl<'a> CpuBackedView<'a> {
    pub fn new(
        backing: &'a [u8],
        shape: &[usize],
        strides: &[i64],
        dtype: DLPackDType,
        byte_offset: u64,
        limits: ImportLimits,
    ) -> Result<Self> {
        let plan = TypedViewPlan::new(
            shape.to_vec(),
            strides.to_vec(),
            dtype,
            byte_offset,
            backing.len(),
            limits,
        )?;
        Ok(Self { backing, plan })
    }

    pub fn plan(&self) -> &TypedViewPlan {
        &self.plan
    }

    /// Exact native-endian scalar bytes; no unsafe pointer arithmetic and
    /// no integral/float conversion. This is a checked borrowed range.
    pub fn scalar_bytes(&self, logical_index: usize) -> Result<&'a [u8]> {
        let start = self.plan.offset_of(logical_index)?;
        let end = start
            .checked_add(self.plan.dtype.size_bytes())
            .ok_or_else(|| err(K::Overflow, "scalar end overflow"))?;
        self.backing
            .get(start..end)
            .ok_or_else(|| err(K::Bounds, "scalar leaves known backing range"))
    }

    pub fn materialize(&self, limits: ImportLimits) -> Result<NativeTensor> {
        let mut shape = self
            .plan
            .shape
            .iter()
            .map(|&d| i64::try_from(d).map_err(|_| err(K::InvalidShape, "dimension exceeds i64")))
            .collect::<Result<Vec<_>>>()?;
        let mut strides = self.plan.strides.clone();
        let desc = DLTensor {
            data: self.backing.as_ptr().cast_mut().cast(),
            device: DLDevice {
                device_type: K_DL_CPU,
                device_id: 0,
            },
            ndim: i32::try_from(shape.len())
                .map_err(|_| err(K::InvalidRank, "rank exceeds i32"))?,
            dtype: self.plan.dtype.abi(),
            shape: shape.as_mut_ptr(),
            strides: strides.as_mut_ptr(),
            byte_offset: self.plan.byte_offset as u64,
        };
        // SAFETY: self.backing is initialized, actual read-only slice; shape
        // and strides are local owned metadata, live throughout copy. This
        // descriptor never escapes to foreign code or mutable APIs.
        unsafe {
            copy_native_borrowed(
                &desc,
                self.backing.len(),
                StrideConvention::Explicit,
                limits,
            )
        }
    }
}
