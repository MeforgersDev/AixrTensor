#![deny(unsafe_op_in_unsafe_fn)]
//! Native CPU F32/F64/I32/I64/U8/Bool DLPack interop. All import/export operations are explicit
//! independent copies; no mutable pointer to immutable AixrTensor storage escapes.
//! DLPack has no allocation-length field: the caller must supply a truthful
//! readable backing extent and valid descriptor/data lifetimes.
pub mod abi;
mod c_api;
mod error;
mod export;
mod import;
mod layout;
mod native;
pub use native::NativeTensor;
mod pointers;
pub use c_api::*;
pub use error::{Error, ErrorKind, Result};
pub use export::{
    export_legacy_copy, export_legacy_native_copy, export_versioned_copy,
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
