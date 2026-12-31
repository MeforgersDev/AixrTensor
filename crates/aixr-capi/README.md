# aixr-capi

Native, versioned CPU tensor C ABI built directly on AixrTensor's own
`aixr-core`. No Python, external tensor framework, or reference library is
required for the crate or the ordinary C harness.

## Build and test

```sh
cargo test -p aixr-capi
cargo test -p aixr-capi --release
cargo clippy -p aixr-capi --all-targets -- -D warnings
crates/aixr-capi/tests/run_c_harness.sh debug
crates/aixr-capi/tests/run_c_harness.sh release
```

For a standalone package run `cargo test --manifest-path Cargo.toml`.
The C header is `include/aixr.h`. Cargo produces a Rust library, native shared
library, and static library. The harness compiles with a C11 compiler and links
the shared library directly.

```c
#include "aixr.h"
#include <assert.h>
int main(void) {
    aixr_context_t ctx = 0;
    aixr_tensor_t a = 0, b = 0, product = 0;
    size_t shape[2] = {2, 2}, written = 0;
    float av[4] = {1,2,3,4}, bv[4] = {5,6,7,8}, out[4];
    assert(aixr_context_create(NULL, &ctx) == AIXR_OK);
    assert(aixr_tensor_create_f32(ctx,av,4,shape,2,&a) == AIXR_OK);
    assert(aixr_tensor_create_f32(ctx,bv,4,shape,2,&b) == AIXR_OK);
    assert(aixr_tensor_matmul(ctx,a,b,&product) == AIXR_OK);
    assert(aixr_tensor_read_f32(ctx,product,out,4,&written) == AIXR_OK);
    assert(out[0]==19.f && out[1]==22.f && out[2]==43.f && out[3]==50.f);
    assert(aixr_context_destroy(ctx) == AIXR_OK);
}
```

## Ownership, safety, limits

- Context and tensor handles are disjoint nonzero opaque integer tokens, never
  raw pointers, with monotonically allocated IDs. Stale, wrong-context and
  wrong-kind tokens are rejected. Retaining a tensor creates a separate owning
  token to immutable shared storage. Views retain storage after their parent
  handle is released. Destroying a context invalidates every token therein.
- The registry lock is only used to acquire/remove contexts. Operations within
  one context serialize under its own lock, while independent contexts may
  execute concurrently. Context destruction synchronizes with active operations.
  A result racing context destruction can become stale immediately after it is
  returned: applications must coordinate teardown when they need result reuse.
- Allocation input copies initialized caller values. Reads return copies in
  logical row-major order, including strided and broadcast views. Contiguous
  data reads copy directly from checked native slices. Type-specific reads
  reject a dtype mismatch; explicitly request a cast instead.
- Numeric status codes plus thread-local, caller-buffer error text. Ordinary
  successful operations clear last error; status-name, version and last-error
  inspection do not. Handles and ordinary result objects are not overwritten
  after a failed operation; buffer queries can update required length. Invalid
  enum-like inputs are validated as integers, not Rust enum discriminants.
- Every fallible exported operation contains Rust unwinding with
  `catch_unwind`. The explicit panic fault test proves subsequent calls work.
  This cannot recover process aborts, invalid foreign memory, allocator aborts,
  or builds configured with panic=abort.
- All unsafe code is localized to the ABI boundary. Nonzero foreign pointer
  accesses check nullity, alignment, length, address and isize arithmetic.
  C callers must still provide valid initialized readable/writable ranges,
  correct lifetime, and non-overlap as specified in the header. No arbitrary
  non-null forged address is dereferenced as a Rust handle.
- Configurable limits cap handle count, elements per tensor, cumulative live
  logical bytes and matrix multiplication scalar-work estimate. Aliases charge
  logical bytes conservatively; no physical RAM/RSS/copy temporary memory cap
  is claimed. Output shapes and work are checked before native math allocation.
- Supported CPU subset: F32/F64 creation, metadata, rank-zero/empty, checked
  reads, immutable reshape/broadcast/transpose/permute/slice, contiguous
  materialization, cast, add/sub/mul/div, native batched/vector matmul,
  neg/abs/ReLU/exp/log/sqrt, sum/mean and softmax. No graph-session C ABI, raw
  external storage borrowing, GPU device handles, quantized C tensor API,
  training/gradient C ABI or binary compatibility with another runtime.

## Independent reference checks

See [REFERENCE_COMPARISON.md](REFERENCE_COMPARISON.md) for exact upstream
commits, source paths, licenses, tested intersection and unimplemented coverage.
The optional C fixtures compare numerical outputs only, not performance or API
equivalence. Build the pinned reference libraries separately and run
`tests/run_reference_harnesses.sh` with `ORT_HOME` and/or
`GGML_INCLUDE`, `GGML_LIB`. No reference implementation code is vendored.
