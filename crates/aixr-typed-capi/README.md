# Native typed CPU C ABI

This standalone C interface invokes the actual `aixr-integer` and
`aixr-core` operations. The ABI exposes native I32, I64, U8, Boolean, F32,
and F64 arrays. Boolean array bytes must be exactly 0 or 1. The wrapper
never routes integer readback or integer arithmetic through floating point.
Opaque monotonic numeric tokens are scoped to a context; releasing a tensor
invalidates its token, retain creates a separately releasable immutable
handle, context release invalidates all its tensors. Inputs are copied;
no foreign allocation remains borrowed. No views/device pointers/GPU
execution are exposed. All API calls serialize the global registry lock
(threads may call concurrently but execution is deliberately serialized).
Rust panic boundary contains normal unwind; a poisoned registry returns
INTERNAL; OOM abort, process faults, invalid foreign pointers and abort-mode
unwind are not recoverable through this API.

## Semantics and bounds

* Rank <=64, each dimension and total logical elements <=16,777,216, rank
  zero is scalar; zero axes are empty. Native-endian arrays, byte counts
  exact for creation, byte capacity for read, shape capacity in elements.
* Eight contexts total, max 4,096 tensor tokens per context, explicit
  1..256 MiB context logical tensor-byte budget. Immutable retain is
  conservatively charged the full logical bytes despite shared storage.
  Preflights broadcast output shape and result byte budget before compute.
  On native error no result handle is published. This limits logical
  retained data and output size, not native allocator capacity, temporary
  allocation, metadata, process RSS, or foreign memory.
* Integer arithmetic (add/sub/mul/div/rem/min/max), integer comparisons
  and reduction, Boolean logical operations, and same-dtype floating
  add/sub/mul/div/min/max invoke actual native functions; ordinary right-
  aligned broadcasting, integer policy checked/saturating/wrapping. Division
  or remainder by zero errors for integers even under saturating/wrapping.
  Native integer reductions fold in logical order with chosen policy.
* Float arithmetic accepts CHECKED selector as the only allowed setting;
  IEEE arithmetic doesn't trap overflow. Float casts F32/F64 are native
  rounded conversions; integer/float conversion is exact only, including
  rejection of values beyond representable precision, nonfinite and
  fractional float-to-integer conversion. Boolean -> integer or float
  0/1; integer -> Boolean nonzero test; float -> Boolean unsupported.
  Integer narrowing policy applies only to integer-to-integer conversion.
  Cross-dtype arithmetic and comparison rejected, no implicit promotion.
* Caller must guarantee real valid aligned initialized foreign buffers,
  full readable/writable extent, lifetime and nonoverlap. Numeric scalar
  types use native representation. Null/alignment/length/address arithmetic
  checks do not establish actual allocation validity. No raw Rust bool
  constructed from external bytes. API status, TLS diagnostic and output
  handle updates are explicit; length queries write required bytes/elements.

## Validation (Linux)

```sh
cargo test --offline
cargo test --offline --release
cargo clippy --offline --all-targets -- -D warnings
bash tests/run_c_harness.sh debug
bash tests/run_c_harness.sh release
# Optional independent native reference, after obtaining ORT 1.22.0:
ORT_HOME=/path/to/onnxruntime-linux-x64-1.22.0 bash tests/run_c_harness.sh debug
```

The script builds and invokes a real C11 executable against the dynamic
library, checks exported symbols against the header using nm, and optionally
runs an independent native ORT typed tensor fixture. No native ORT dependency
in the crate. No Windows native harness execution claimed.
