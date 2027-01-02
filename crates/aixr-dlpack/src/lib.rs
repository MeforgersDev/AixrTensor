#![deny(unsafe_op_in_unsafe_fn)]
//! Native CPU scalar DLPack interop. Copy is the default.
//! Opt-in read-only foreign backing is retained under an explicit unsafe contract. Independent
//! copies never expose writable pointers to immutable AixrTensor storage.
//! DLPack has no allocation-length field: the caller must supply a truthful
//! readable backing extent and valid descriptor/data lifetimes.
pub mod abi;
mod cuda_descriptor;
pub use cuda_descriptor::{plan_cuda_f32_descriptor, CudaF32DescriptorPlan};
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub use cuda::{import_versioned_cuda_copy, with_cuda_f32_descriptor, CudaReadOnlyDescriptor};
mod backed;
mod batch;
pub use batch::*;
mod borrowed;
pub use backed::CpuBackedView;
pub use borrowed::{
    export_versioned_native, import_versioned_native, BorrowedTensor, BorrowedVersionedExport,
    CopyMode, InteropTensor, NegotiatedVersionedExport,
};
mod c_api;
mod complex;
pub use complex::{
    Complex32, Complex64, ComplexBFloat, ComplexHalf, ComplexOp, ComplexScalar, ComplexTensor,
};
mod epoch;
mod error;
pub use epoch::*;
mod exchange;
mod export;
pub use exchange::*;
mod import;
mod layout;
mod native;
mod official_exchange;
mod ops;
pub use native::NativeTensor;
pub use official_exchange::*;
mod async_ports;
mod callable;
pub use async_ports::*;
mod loan;
mod pointers;
mod retained;
mod writeback;
pub use c_api::*;
pub use callable::*;
pub use error::{Error, ErrorKind, Result};
pub use export::{
    allocate_versioned_cpu, export_legacy_copy, export_legacy_native_copy, export_versioned_copy,
    export_versioned_native_copy, LegacyExport, VersionedExport,
};
pub use import::{
    copy_borrowed, copy_native_borrowed, import_legacy_copy, import_legacy_native_copy,
    import_versioned_copy, import_versioned_native_copy, LegacyOwner, VersionedOwner,
};
pub use layout::{
    plan_descriptor, plan_typed_descriptor, DLPackDType, ImportLimits, StrideConvention,
    TypedViewPlan, ViewPlan,
};
pub use loan::*;
pub use retained::*;
pub use writeback::{aixr_dlpack_tensor_copy_into_versioned, CpuBackedMut};
