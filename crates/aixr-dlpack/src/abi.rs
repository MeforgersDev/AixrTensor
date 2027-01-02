//! Minimal Rust representations of the official DLPack v1.4 managed ABI.
//! Adapted from include/dlpack/dlpack.h, commit 6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459.
//! Copyright (c) 2017 - by Contributors. Apache-2.0 (LICENSE-DLPACK).
use std::ffi::c_void;
pub const DLPACK_MAJOR: u32 = 1;
pub const DLPACK_MINOR: u32 = 4;
pub const K_DL_CPU: i32 = 1;
pub const K_DL_CUDA: i32 = 2;
pub const K_DL_INT: u8 = 0;
pub const K_DL_UINT: u8 = 1;
pub const K_DL_FLOAT: u8 = 2;
pub const K_DL_BFLOAT: u8 = 4;
pub const K_DL_COMPLEX: u8 = 5;
pub const K_DL_BCOMPLEX: u8 = 18;
pub const K_DL_BOOL: u8 = 6;
pub const FLAG_READ_ONLY: u64 = 1;
pub const FLAG_IS_COPIED: u64 = 2;
pub const FLAG_SUBBYTE_PADDED: u64 = 4;
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLPackVersion {
    pub major: u32,
    pub minor: u32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDevice {
    pub device_type: i32,
    pub device_id: i32,
}
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLDataType {
    pub code: u8,
    pub bits: u8,
    pub lanes: u16,
}
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DLTensor {
    pub data: *mut c_void,
    pub device: DLDevice,
    pub ndim: i32,
    pub dtype: DLDataType,
    pub shape: *mut i64,
    pub strides: *mut i64,
    pub byte_offset: u64,
}
pub type LegacyDeleter = unsafe extern "C" fn(*mut DLManagedTensor);
pub type VersionedDeleter = unsafe extern "C" fn(*mut DLManagedTensorVersioned);
#[repr(C)]
pub struct DLManagedTensor {
    pub dl_tensor: DLTensor,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<LegacyDeleter>,
}
#[repr(C)]
pub struct DLManagedTensorVersioned {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<VersionedDeleter>,
    pub flags: u64,
    pub dl_tensor: DLTensor,
}
/// DLPack freezes this prefix across major ABI changes so the deleter can still
/// be retrieved and invoked on an unknown-major managed object.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct VersionedPrefix {
    pub version: DLPackVersion,
    pub manager_ctx: *mut c_void,
    pub deleter: Option<VersionedDeleter>,
}
