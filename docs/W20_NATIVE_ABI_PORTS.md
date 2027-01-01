# W20 native managed ports, versioned external backing and loader epochs

Baseline `b60d4e31ac9e3a267a5a543e90970067f3dfa03e`.
Native CPU paths only; no Python, no foreign device-pointer reinterpretation.
All ownership transfer is an explicit unsafe foreign contract: no portable
ABI can verify arbitrary foreign addresses or their actual allocation extent.

## Reference source boundaries

- OpenVINO Apache-2.0 at
  [84287e3261e297c55e762254f625b16387c482fc](https://github.com/openvinotoolkit/openvino/tree/84287e3261e297c55e762254f625b16387c482fc):
  actual `src/bindings/c/src/ov_tensor.cpp` (verified SHA256
  `3ba6990e08e4f0c95042abc187acd4ea701a3e0d484dc55cf7e4bb78befc5a70`),
  `ov_tensor_create_from_host_ptr` 68, `ov_tensor_set_shape` 109,
  `ov_tensor_data` 189; `ov_infer_request.cpp` source pin/functions
  in W19 report (set_tensor, by_port, start_async, wait_for, callback).
  Aixr retains the unique foreign producer and shares a checked version
  clock; unlike unrestricted host pointers, mutable access is never exposed.
- TVM Apache-2.0 at
  [51f2ced92f55aff18992ccfbe8c76834e5c4aa4c](https://github.com/apache/tvm/tree/51f2ced92f55aff18992ccfbe8c76834e5c4aa4c):
  actual `python/tvm/contrib/dlpack.py` `convert_func` line 22
  (verified SHA256
  `8d9e42aa2e35dcde5a3c3f3cf2f4ee44d4d35c4a4ac60cc60c8ddfbd9dc3f4e8`).
  Native registry validates mixed tensor, scalar, and byte arguments and
  dispatches independent Rust code, rather than using a Python adapter.
- DLPack Apache-2.0 official 1.4 header
  [6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459](https://github.com/dmlc/dlpack/tree/6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459),
  exact header SHA256 `61d04d0898d4eda1b7fca6a63d8076892c24d04d2dd44aca16452b13acef0ef2`.
  Temporary nonowning descriptor callback contract and process lifetime
  exchange table inform separate native synchronous loan and explicit
  loader epochs. Actual C code compiles against the official header.
  OpenVINO/TVM are source comparisons, not claims of runtime parity.

## Implemented bounded acceptance

- **ABI-X01** `retained.rs`: native owning producer lease on actual
  writable CPU storage, optimistic version aliases, checked rank/stride/
  injectivity/extent, transactional shape rebind and scatter, no writable
  export; original owner callback runs after final lease. Preflight errors
  leave geometry and memory unchanged. Foreign mutation outside the
  exclusive transfer contract is forbidden. Rust clones are serialized and
  stale expected version rejects. Output handle release refuses an active
  async reservation. Snapshot is an explicit independent native copy.
- **ABI-X02** `async_ports.rs`: four independently identified, typed
  native callable ports bind managed input owner and byte data, native
  worker computes actual tensor output, exclusively reserves a real
  preallocated external destination. Proposed shape/stride/offset are
  verified at prepare, committed together with exact contents/version at
  one cancellation-linearized boundary. Input token release after prepare
  does not remove its ownership lease. Prepared cancellation, running
  cancellation race, native numeric failure, terminal wait/release,
  callback lifetime and reentrant lock avoidance are covered. Bounded two
  callable operations; no claims of arbitrary model inference API or
  accelerator streams.
- **ABI-X03** `callable.rs`: immutable versioned native signature registry
  exposes I64 masked affine (i128 intermediate, checked final narrowing)
  and F64 masked affine (fused multiply-add) signatures. Rejects malformed
  tags, arity, dtype, masks, stale handles and nonzero reserved fields;
  retains original managed input for native execution. Result is an
  independent native owned tensor. Also executed through asynchronous
  request path. No language-runtime adapter.
- **ABI-X04** `loan.rs`: callback-scoped read-only `DLTensor` with original
  native logical contiguous payload, not managed ownership. All 17 native
  representations incl F16/BF16/complex/BOOL8. Original allocation stays
  live even if registry token is released during callback. No pointer
  retention or asynchronous use allowed. Rejects foreign-backed/noncompact
  views, same-thread same-handle recursion, null/error callbacks. Native
  pointer identity tested against actual Rust storage and repeated C loans.
- **ABI-X05** `epoch.rs`: opt-in host-managed unique nonzero 24-bit epoch
  before any handle allocation; remaining 24-bit generations per namespace.
  Legacy process-local allocation uses full 48-bit generation. Explicit
  initialization is a one-time atomic decision, exhaustion rejects. Tensor,
  retained and request namespace tokens share the epoch. Actual C host
  uses native loader API, monotonically increments epoch and never retains
  function pointers/managed descriptors beyond unload. Termination/join
  and host quiescence required before unload; not arbitrary unloading of
  busy native plugins.

## Executed validation

- Focused Rust DLPack/integer suite and strict Clippy, including
  3,872 independent signed geometry cases (2,080 accepted, 1,792 rejected),
  8,320 exact logical values for accepted geometries, actual writable mapped
  file reopens exact bytes, cross-thread version alias, native pointer
  identity for contiguous slice and non-contiguous rejection. Additional
  Rust test executes 64 actual C ABI native worker/cancellation cases with
  retained owner and exact complete backing checks.
- Actual independent C producer/consumer using official DLPack header:
  34,816 exact native payload comparisons across all 17 dtypes (repeated
  loan addresses identical); standalone 256 foreign producer deleters,
  1,024 callback loans and 6,144 exact I64 comparisons; F64 4 exact
  comparisons; 128 asynchronous managed requests (observed 33 success,
  63 cancelled, 32 numerical overflow failures; cancellation race counts
  may vary), 128 input callbacks and 128 destination callbacks. Cancelled
  and failed destination backing bytes and geometry unchanged. Original
  W18/W19 official C tests also pass.
- Actual Linux native dynamic loader: 16 `dlopen/dlclose` epochs, verified
  unloaded via `RTLD_NOLOAD`, 45 stale token read/release pairs across
  three namespaces, 48 exact I64 payloads, no function pointer retained.
  Host worker is joined before unload (TLS callbacks quiescent).
- W19 Windows hosted actual C official header/layout/managed tests all
  passed; multi-library harness compilation failed due MSVC Clang treating
  fopen as deprecated. W20 uses checked fopen_s on Windows, retains strict
  warning flags, and includes new C harness and real LoadLibrary/FreeLibrary
  epoch test. Actual Windows re-run and PE export audit remain pending.
  G28/DL04 are not closed solely by Linux validation.
- G22/DL07 independent external GPU runtime and physical backend-specific
  stream/handle qualification remain separate; no GPU claim in this ABI
  lane.

## Reproduction

```sh
cargo test --locked -p aixr-dlpack -p aixr-integer
cargo clippy --locked -p aixr-dlpack -p aixr-integer --all-targets -- -D warnings
DLPACK_INCLUDE=/path/to/pinned/include bash crates/aixr-dlpack/tests/run_c_harness.sh debug
DLPACK_INCLUDE=/path/to/pinned/include AIXR_SANITIZER_DETECT_LEAKS=0 bash crates/aixr-dlpack/tests/run_sanitizers.sh
```
