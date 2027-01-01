# W19 native exchange, foreign writable output and ABI isolation

Baseline `0be0825eabaac7ba0643b659b752cfea257c2274`.
Native CPU implementation, no Python runtime dependency. This report records
the executed software scope and explicitly separates remaining hosted and
device-specific acceptance gates.

## Source comparisons (actual pinned source read)

- DLPack [6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459](https://github.com/dmlc/dlpack/tree/6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459),
  Apache-2.0. Official `include/dlpack/dlpack.h` SHA256
  `61d04d0898d4eda1b7fca6a63d8076892c24d04d2dd44aca16452b13acef0ef2`.
  [Lines 398–654](https://github.com/dmlc/dlpack/blob/6eca9e643fcf7e870b7a1c99ee7fb166c5c2c459/include/dlpack/dlpack.h#L398):
  `DLPackManagedTensorAllocator` only reads prototype dtype/ndim/shape/device,
  `DLPackCurrentWorkStream` CPU success returns null,
  `DLPackExchangeAPIHeader` checks major compatibility and can follow
  predecessor tables, and the official table requires allocator, object
  conversion and stream callbacks. Temporary object descriptor callback
  is optional. The official producer discovery uses a Python type capsule;
  native use of valid table pointers does not require a Python runtime.
- PyTorch [ba56102387ef21a3b04b357e5b183d48f0afefc7](https://github.com/pytorch/pytorch/tree/ba56102387ef21a3b04b357e5b183d48f0afefc7),
  BSD-style LICENSE (SHA256 `a8a2c6b67cf8a597ffaa5c82380a6bd1b82629c0417e00673d8013d662eb500a`).
  [aten/src/ATen/DLConvertor.cpp](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/DLConvertor.cpp)
  SHA256 `1e24af91fb09743a7d1b42b23b6bd09232fa358da9a6e7c52531a3d1c66189ae`:
  lines 138–166 `getATenDevice` maps actual backend devices and oneAPI
  pointer lookup, lines 269–339 `ATenDLMTensor`, `deleter`, `toDLPack`
  own an ATen view (singleton strides normalized), `fromDLPack` wraps
  producer storage with an original deleter and explicit/compact stride
  contracts. Native Aixr implementation instead uses explicit opaque
  tokens and does not allow unrestricted mutation of immutable native
  storage or unsupported foreign GPU pointer reinterpretation.
- OpenVINO [84287e3261e297c55e762254f625b16387c482fc](https://github.com/openvinotoolkit/openvino/tree/84287e3261e297c55e762254f625b16387c482fc),
  Apache-2.0. Actual
  [src/bindings/c/src/ov_tensor.cpp](https://github.com/openvinotoolkit/openvino/blob/84287e3261e297c55e762254f625b16387c482fc/src/bindings/c/src/ov_tensor.cpp#L52)
  SHA256 `3ba6990e08e4f0c95042abc187acd4ea701a3e0d484dc55cf7e4bb78befc5a70`:
  `ov_tensor_create` 52, `ov_tensor_create_from_host_ptr` 68,
  `ov_tensor_set_shape` 109, `ov_tensor_data` 189, `ov_tensor_free` 200.
  Consumer may bind genuine caller backing, update shape, and obtain
  the underlying tensor's data pointer. The new Aixr exclusive writable
  backing is deliberately a scoped validated copy/scatter instead of an
  unchecked retained mutable pointer.
  [src/bindings/c/src/ov_infer_request.cpp](https://github.com/openvinotoolkit/openvino/blob/84287e3261e297c55e762254f625b16387c482fc/src/bindings/c/src/ov_infer_request.cpp#L15)
  SHA256 `52b2cade6d38544bbf0a282501b3a9eb0574aeaabf1b60ffa799bd9cadd6f9df`,
  `ov_infer_request_set_tensor` 15, `set_tensor_by_port` 30,
  `set_tensor_by_const_port` 45, `start_async` 264, `wait_for` 290,
  `set_callback` 303. Real input/output buffer bindings and infer-request
  lifetime remain important independent cross-runtime contracts.
- Apache TVM [51f2ced92f55aff18992ccfbe8c76834e5c4aa4c](https://github.com/apache/tvm/tree/51f2ced92f55aff18992ccfbe8c76834e5c4aa4c),
  Apache-2.0 license SHA256
  `d09045045216257b05efe68713a50384fb94eb8f31adb724bcdbea2c33a5fef2`.
  Actual
  [python/tvm/contrib/dlpack.py](https://github.com/apache/tvm/blob/51f2ced92f55aff18992ccfbe8c76834e5c4aa4c/python/tvm/contrib/dlpack.py#L22)
  SHA256 `8d9e42aa2e35dcde5a3c3f3cf2f4ee44d4d35c4a4ac60cc60c8ddfbd9dc3f4e8`.
  `convert_func` 22 converts matching typed foreign tensor arguments into
  DLPack-backed values while forwarding non-tensor arguments unchanged,
  and `to_pytorch_func` 49 selects an adapter. This is a source-only
  comparison, not execution of TVM or a proposal for a Python dependency.
  It identifies a native heterogeneous callable bridge as a further gap.

Official DLPack header C tests are actual executed external ABI
conformance. PyTorch/OpenVINO/TVM comparisons are source-only: no runtime
parity claim for any of those projects, no copied upstream implementation.

## Implemented native paths

### DL08 — genuine official exchange-table consumer

`aixr-dlpack::official_exchange` implements direct **consumer** access
to actual foreign `DLPackExchangeAPIHeader` and `DLPackExchangeAPI`
layouts, separate from W18's native-only provider capability table.
`aixr_dlpack_official_exchange_info` reads stable headers only while
walking unsupported versions, rejects cycles and caps traversal at 16
headers. It strictly selects the implemented v1.4 table, checks all
required callback pointers and reports optional temporary-view support
and exact C layout offsets. Unknown/older majors/minors can supply a
compatible predecessor. No reading of an unknown full table layout.

`aixr_dlpack_official_copy_cpu` validates the four initialized prototype
fields, explicit CPU0 dtype/shape/resource limits and exact input byte
length; queries the selected provider's CPU work stream (must return
NULL); then directly invokes the real official allocator callback.
Provider allocation status and synchronous error-count protocol are
checked. Every acquired live managed token retains its original deleter
even on malformed result status/descriptor/BOOL8 data or native admission
failure. Returned compact storage is populated from the exact caller
payload and independently copied to owned native representation. No
Python conversion callback is invoked; no fake official Python-object
producer table or claimed GPU sharing. The old native discovery producer
still explicitly rejects requests for Python/GPU capabilities.

The official table and managed owner pointers must be genuine and
process-live; the caller/provider guarantees readable metadata,
non-unwinding synchronous callbacks and actual allocation provenance.
Checking alignment, lengths, versions or status cannot make arbitrary
foreign pointers safe. Qualified bounded native DL08 scope; optional
higher/lower compatible table formats and a Python-specific producer
binding are not inferred.

### Scoped writable foreign output

`aixr-dlpack::writeback::CpuBackedMut` borrows actual initialized Rust
backing exclusively, proves typed view extents and computes an exact
injectivity proof over sorted scalar byte intervals. Proof memory capped
to 32 MiB before allocation. No partial write for any normal validation
error. Native source copy requires exact dtype/shape and a compact
independent staging snapshot. All 17 supported scalar representations
preserve their bytes, including signed zero, NaNs and exact large
integers. Arbitrary signed strides, unaligned offsets, empty views and
interleaved injective layouts are supported; aliased/broadcast writes
are rejected.

`aixr_dlpack_tensor_copy_into_versioned` implements the same
synchronous writeback to a live exclusively borrowed **writable foreign
CPU** versioned managed descriptor, including known-native producer
provenance where available. It refuses readonly flags and retained
read-only borrowed sources; the destination token/deleter is never
consumed. Caller guarantees no other retained aliases/concurrent
mutation, and destination extents and metadata truly allocated. This is
explicit scatter-copy and not zero-copy native writable storage,
not asynchronous I/O binding. Existing source/owner flags are unchanged.

### DL04 / G28 — process-local external ABI namespace hardening

All eight public ABI libraries independently mint opaque unsigned
64-bit generation tokens and use actual owned maps. Old low-number
generation counters could collide across unrelated libraries and even
between typed context encodings. W19 reserves disjoint high-16 registry
namespaces for core, typed, graph, typed-graph, asynchronous runtime,
pipeline, text and DLPack. Each map retains its own scope/kind checks and
nonrecycled monotonic generation. Scoped typed registries use 24 scope
bits and 24 value bits; all issuers cap their generation before
encoding. Arithmetic limits are checked; exhaustion is sticky, never
wrapping into another namespace. ABI layout and functions are additive/
unchanged. Tokens remain opaque and process-local: no serialization or
use across unloading/reloading libraries/processes, no pointer-token
interchange, no claim about unknown third-party libraries using similar
integers. C typed structs and numeric tokens are tested together.

Actual Windows W18 compile/lint/release succeeded but the DLPack C job
stopped at exact official-header SHA mismatch. Reproduced the suspected
Git line-ending problem by actual checkout of the exact pinned upstream
commit with core.autocrlf=true/core.eol=crlf:
`4d463d38a2db4194d61c4727bfe9b3d2abad812adf323c1d2125fbae6b5af026`.
With explicit `git -c core.autocrlf=false -c core.eol=lf checkout`,
the exact expected `61d04d...ef2` SHA is restored. Windows CI now uses
those options and still requires the original full-byte hash. Windows
C runner additionally compiles/links all 8 native libraries and audits
their actual PE exports with dumpbin. When the actual Windows Clang ASan
runtime and import library are present it also instruments and runs all
three official C consumers and the cross-library caller; otherwise records
NOT_RUN_UNAVAILABLE. Hosted execution remains to verify;
do not mark G28/DL04 complete from Linux alone.

## Reproduction and actual observed evidence

- All 97 focused native C-ABI Rust tests passed (including 7 isolated
  final-generation overflow tests). Strict Clippy all targets and
  formatting passed; actual C header/shared library audit of **259 declared
  and exported symbols** across 8 libraries on Linux.
- `bash crates/aixr-dlpack/tests/run_c_harness.sh debug` with official
  pinned header: unchanged W18 525,089 exact scalar comparisons and
  8,192 managed descriptor cases / 8,192 original callbacks. W19 actual
  foreign C provider delivers 8,483 exact scalar payloads; total 622
  actual producer allocations/deleters, 609 stream queries and three
  deliberate allocator error callbacks across official/writeback cases.
- 8,192 official header-chain corpus: 1,350 accepted, 1,395 no compatible
  table, 4,423 cycles, 1,024 depth rejections; separate integer-index
  chain oracle (no fake pointer dereferences). Official C ABI structure
  sizes, offsets, required/optional callbacks independently checked.
- Native writeback differential: 33,048 independent finite scalar-byte
  occupancy cases over all 17 representations; **14,964 accepted /
  18,084 rejected; 41,520 exact written scalar payloads**. Real writable
  file mapping reopens bytes from disk and matches signed-strided
  native I64 source including MIN/MAX and >2^53. Failed proof/BOOL
  validations retain original bytes. Actual C caller uses foreign
  managed writable padded/reversed layouts, 102 additional exact scalars
  over all 17 types; failed readonly/alias/extent/version writes leave
  bytes untouched, original deleter remains caller-owned.
- `bash crates/aixr-dlpack/tests/run_cross_abi.sh debug`: actual C
  shared-library process issues 42 distinct tokens, 1,128 cross-namespace
  rejection calls, 21 stale release checks, subsequent exact core graph,
  typed integer, native async result, text and DLPack values retained.
  Also exercised with C ASan+UBSan. C caller linked against native
  Rust libraries; no inference from tests of source alone.
- Linux `run_sanitizers.sh`: 65 native ASan Rust DLPack/integer tests
  and separate actual C ASan/UBSan consumers, explicitly LSan NOT_RUN
  under host ptrace restriction (`AIXR_SANITIZER_DETECT_LEAKS=0`).
  Arbitrary foreign pointer safety, Windows Rust sanitizers and
  LeakSanitizer are not claimed.

## Additional distinct competitor gaps (not modifying frozen W15 catalog)

Relative effort S=1/M=3/L=8/XL=20, same engineering scale as existing
audit. These are new narrower/beyond-catalog acceptance rows, not added
to the frozen denominator or double counted as completed original IDs.

| New ID | Priority / effort | Source and current native scope | Remaining acceptance |
|---|---|---|---|
| ABI-X01 | P1 / 8 | OpenVINO host-pointer tensor/set_shape/data; PyTorch retained strided view. W19 scoped exclusive writable scatter complete; retained writable object not supported. | Native Rust-owned external mutable backing with explicit alias/borrow tokens, checked dynamic reshape/rebinding and version invalidation, no uncovered writable export. Test independent writable mapping, alias rejection, lifetime/quiescence and stale views. |
| ABI-X02 | P1 / 8 | OpenVINO C set_tensor/by_port + asynchronous request. Existing Aixr JSON/typed jobs and W19 one-shot output writeback are real but not integrated foreign-port binding. | Bind actual managed inputs and preallocated external output by typed port identity to a native request, retain producer ownership across queued/in-flight work until terminal or cancellation and copy destination exactly (including output shape changes). No write on preflight/failure, verify concurrent release/cancel native C. |
| ABI-X03 | P2 / 8 | TVM convert_func forwards non-tensor arguments unchanged while converting matching tensors. Aixr exchanges scalar tensors and compiles graphs but lacks a common externally callable mixed-argument registry adapter. | Native C/Rust callable descriptor with typed scalar + managed tensor + byte argument signature, check argument type/arity/ownership, invoke actual compiled native kernel/function with mixed args, verify original callback counts and exact math. Optional language adapter separate, no Python runtime. |
| ABI-X04 | P2 / 8 | Official DLPack temporary nonowning descriptor callback and N0 execution scoped to control return; PyTorch view owns backing. W19 official consumer allocator/CPU-stream path and W18 foreign read-only managed retention exist, not a scoped native temporary loan protocol. | Native callback-scoped read-only descriptor loan of compatible owned native backing, verified identity/no extra copy, lifetime invalid after control return, strict unsupported layout/callback reentrancy errors; actual C consumer executes native operation in scope. Optional Python object-side bindings are external. |
| ABI-X05 | P2 / 3 | DLPack process-lifetime official table and OpenVINO dynamic C handle lifetime. W19 disjoint per-library process-local tokens are checked, but library unload/reload epoch is not a supported persistent handle contract. | If plugin reload supported, explicit instance epoch/registry lease and host loader ownership; old tokens after reload deterministically rejected. Test real dlopen/LoadLibrary lifetime, no stale function pointers. |

Original remaining G22/DL07 require actual compatible external
device handle and stream synchronization, not this CPU copy path.
Original DL04/G28 depend on native Windows and wider sanitizer proof;
physical device not run. No claim that all competitor functionality is
complete.
