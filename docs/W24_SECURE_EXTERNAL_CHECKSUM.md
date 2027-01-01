# ONNX external data checksum and same-file conformance
The explicit Linux-only external data loader resolves model-relative paths
using descriptor-relative openat with no-follow; byte-only import stays
filesystem-free. Optional ONNX SHA-1 digest is checked over the complete
external file, as specified in ONNX v1.16.2
[ExternalData.md](https://github.com/onnx/onnx/blob/v1.16.2/docs/ExternalData.md).
Native RustCrypto sha1 0.10.6 (MIT OR Apache-2.0) is pinned in Cargo.lock.
This is compatibility-oriented legacy integrity, not authentication or
collision-resistant signatures. SHA1 file work has its own cumulative cap,
streams bounded 8 KiB buffers, and only caches a digest against the exact
descriptor identity (device/inode/size/mtime/ctime/link count). The
initializer range is read using the same verified descriptor and initial
identity is rechecked after the range. Repeated references to same path
reuse the validated hash, not an unchecked different identity. Invalid
hex, mismatch, changed file, declared length/shape and cap violations
reject before model execution. No weakened Windows fallback.

Actual official ORT CPU 1.22.0, f217402897f40ebba457e2421bc0a4702771968e,
12 same serialized model cases with nonzero offset, shared external file,
single/two initializers and lower/upper hash: 36 exact I64 output values.
Four scoped tests passed, including descriptor-relative path escapes,
symlink/hardlink, overflow, wrong hash, checksum cap, mutation outside
selected range, and original byte-only rejection behavior. Windows secure
descriptor loading remains unsupported (explicit error); no claim of
mmap zero-copy or unbounded file acceptance. Test runner is the existing
official ORT C adapter `tests/reference/typed_dynamic_ort.c`; set
`AIXR_EXTERNAL_ORT` to its compiled executable and run
`cargo test --locked -p aixr-onnx --test secure_external -- --nocapture`.
