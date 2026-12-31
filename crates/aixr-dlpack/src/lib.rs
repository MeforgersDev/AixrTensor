#![deny(unsafe_op_in_unsafe_fn)]
//! Native CPU F32/F64 DLPack interop. All import/export operations are explicit
//! independent copies; no mutable pointer to immutable AixrTensor storage escapes.
//! DLPack has no allocation-length field: the caller must supply a truthful
//! readable backing extent and valid descriptor/data lifetimes.
pub mod abi;
mod c_api;
mod error;
mod export;
mod import;
mod layout;
mod pointers;
pub use c_api::*;
pub use error::{Error, ErrorKind, Result};
pub use export::{export_legacy_copy, export_versioned_copy, LegacyExport, VersionedExport};
pub use import::{
    copy_borrowed, import_legacy_copy, import_versioned_copy, LegacyOwner, VersionedOwner,
};
pub use layout::{plan_descriptor, ImportLimits, StrideConvention, ViewPlan};
