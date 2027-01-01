# W21 bounded native provider qualification

Reference source inspection, not implementation copying or full runtime parity:

- ONNX Runtime MIT, pinned `f217402897f40ebba457e2421bc0a4702771968e`,
  `include/onnxruntime/core/session/onnxruntime_c_api.h` (SHA-256
  `d683537d0fdc29e977b5520f7f15d87a0ac212ae6d94fa9be8893a52655621ae`),
  lines 5059–5075 and 6017–6039 register/release native EP library and factory;
  `onnxruntime/core/framework/graph_partitioner.cc` SHA-256
  `33e4fb5c16ddc3438b03500620b1d8507f8c5c2fb7f274a52eba6d4e58f9b700`,
  lines 168–240 `GetCapabilityForEP` re-queries transformed regions.
  MIT LICENSE SHA-256 `2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c`.
- CubeCL MIT OR Apache-2.0, pinned `b0f5047569e3841fc28489df5a66d91e36b36e37`,
  `crates/cubecl-runtime/src/runtime.rs` SHA-256
  `42cdb275f5b5fe34f9739af7c7d132c5bc9fd88bfa283e786da171c7678f7d21`,
  release (43), utilization/temperature/power (115–131), unavailable states.
  MIT license SHA-256 `b3b77503e5498c5fb0a1a0b102d748d7baed9cae9f502086a3cfedad62d503a4`.
- oneDNN Apache-2.0, pinned `ff343c9b5ae692e7acae153328f74292cd8ecc4d`,
  `src/common/memory_desc_wrapper.hpp` SHA-256
  `b49dfd225caeff1694039eaf3c29f5a061a2e5f07ba5182b7a14d30e21c9dd91`,
  additional buffer size and compensation (234–307), off_v (620).
  LICENSE SHA-256 `e9fc874fc09801b9acf3411ba72394098473704d832d713404b6c4861a086318`.

## Native execution provider ABI (PVD01)

Separate `aixr-native-provider` crate isolates unsafe dynamic loading from
safe graph engine. Explicit trusted absolute library path (including its
native dependencies), no discovery. Version and table size prefix, CPU
device/dense layout, dtype/op capability bits, bounded shape/work limits,
identity, reserved fields and required callbacks validate before factory
creation. No arbitrary pointer ownership transfer. Synchronous C callbacks
borrow typed host buffers only for duration of call, cancellation context
points at actual host atomic flag. All calls serialized per factory; active
concurrent call produces Busy instead of waiting. Released registry generation
rejects new or unpublished in-flight outputs; lease retains library/factory
until last reference. Factory destroyed before unload. No claim about
untrusted malicious native code: loading is explicitly unsafe and caller
trust boundary. Safe pipeline external graph adapter verifies full graph,
actual per-node native query at compile, re-query at execution, rejects
unsupported non-dense/mixed shape/dtype and never silently falls back.
Native C fixture is independently compiled as shared library, exports
versioned factory, executes F32 dense add/multiply/ReLU/matmul and checked I32
add/multiply/ReLU. No external tensor wrapper.

Linux real shared library test: 8,568 exact independent scalars, actual
duplicate/bad ABI/foreign lease/stale/cancel/busy/overflow/unsupported
query and reload checks. Native C graph entry point produces 60 exact values
across three ops and rejects released plan. A real fresh process executes the
same graph through `aixr-external-provider --trusted-library ABS_LIB GRAPH.json
INPUT.axtbin OUTPUT.axtbin`, returning identical 60 values, rejects existing
output without overwriting. Run:

    cargo test --locked -p aixr-native-provider -- --ignored --nocapture
    cargo test --locked -p aixr-pipeline-runtime --test provider_w21 dynamic_provider_graph_entrypoint -- --ignored --nocapture

Windows native compiler invocation available (CC=clang in MSVC environment);
no actual Windows execution yet. Because PVD01's complete criterion includes
actual Windows C, report it as partial pending hosted proof.

## Preferred layout negotiation (PVD02)

Original graph validated and compiled against requested native provider.
Explicit registered CPU/Vulkan layout profiles expose Accept/Prefer/Require
NCHW/NHWC, reject duplicate/inconsistent or conflicting mixed-provider
profiles; a profile accepting only one layout imposes a requirement. Bounded
reorder cost, prefer applies
only when caller-provided estimated savings meets reorder cost (not a measured
speedup). Input/output permutation nodes transform native internal rank-four
pointwise/concat/slice/single-axis keep-dim reduction regions. Every internal
value shape/dtype/count and external output contract rechecked, all rewritten
ops independently compiled and capability-queried. No unproved reshape,
scatter, multi-axis reduction order changes, or runtime fallback. Original
feeds/strides unchanged. Reject required budget or unsupported layout; prefer
may keep previously admitted original at compile time. Compare actual baseline
and rewritten native dispatch counts and logical conversion bytes.

## Live lifecycle and telemetry (PVD04)

Managed provider grants generation-tagged compile plans, releases managed
session/backend references, retains independently leased immutable device
buffers under original context; stale/foreign plan or backing rejects against
new generation. In-flight work holds cloned session Arc and post-completion
generation check rejects publication after release. Atomic backend execution
counters are actual dispatch/upload/download/submission values; sampled at
bounded rate using nonblocking poll mutex separate from execution. Explicit
timestamp and UUID/driver/session/software provenance. Physical utilization,
temperature and power unsupported for software, unavailable otherwise, never
inferred from dispatch counters. Actual physical sensor collector/physical
device readings remain unqualified.

## Repeated-axis layouts and quant ancillary (PVD05)

Nested mixed-radix blocking (2–8 blocks on same axis), signed outer/inner
strides, explicit padded origin and extent, exact interval extrema through
bounded digit decomposition rather than scanning every address. Actual
CPU remap and native Vulkan explicit metadata gather (no hidden payload host
fallback), handle identity and independent dense address oracle.
QuantMatrix owns canonical nonoverlapping typed sections (I8 logical row-major
KxN weights, I8 column zero points, aligned LE F32 positive finite scales and
LE I32 checked column sums). Exact sum recomputation, canonical padding and
section/range validation, checked shape/work limits. Native typed graph
executes affine compensated integer products with raw I32-expanded signed
weight and U8 activation data, row sums, per-column compensation and optional
native exact F32 conversion/scale. Explicitly not a packed int8 SIMD/GPU kernel
or packed storage bandwidth claim; scalar ancillary semantics are independently
verified. Unsupported native path rejects rather than CPU fallback.

Actual focused evidence:
- 14,780 independent exhaustive mixed-radix interval/byte-span/host-payload
  cases including signed nonmonotonic tails and zero-size ranges; actual
  SoftwareCpu Vulkan remap 273 exact U8 words, including nonzero origin and
  singleton views (direct shader fast-path deliberately bypassed for nested).
- Native CPU and actual SoftwareCpu Vulkan layout transformation: 60
  independent exact pointwise outputs, original-vs-rewritten bit-identical.
  Actual device dispatches 3→6; explicit reorder bytes 720. Channel-axis
  reduction additional 20 baseline-bit-identical outputs, independent native
  compensated F32 oracle maximum 3.8146973e-6 (CPU zero), reorder 560B.
  Registered require-NHWC profile repeats the exact mathematical result.
  The observed extra reorder work is not claimed as a speedup.
- Native CPU and SoftwareCpu Vulkan 78 exact compensated I32 outputs and 78
  exact native F32 scaled outputs each across four matrix geometries.
  Corrupt sums, overlap and noncanonical metadata reject before execution.
- Actual concurrent native provider telemetry sampled while twelve device
  graph executions ran: observed runs 51 samples / 328 polls and 27 samples / 223 polls;
  actual counter increment and rate limit, not physical utilization. New
  device session rejects old plan and old backing; old immutable backing
  remains readable in its original device context.
- Native software Vulkan validation, no physical accelerator access.

Run:

    cargo test --locked -p aixr-pipeline-runtime --features vulkan --test provider_w21 -- --include-ignored --test-threads=1 --nocapture

PVD02 and PVD05 satisfy bounded software acceptance. PVD01 requires actual
Windows native caller and PVD04 requires separately qualified physical
sensor readings before claiming their complete original acceptance. No
external ORT/oneDNN/CubeCL runtime was executed by these particular tests.
