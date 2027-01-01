# W21 mixed native external / CPU / Vulkan provider regions

Extension of [W21 provider ABI and layout](W21_NATIVE_PROVIDERS.md).
Source comparison: pinned ONNX Runtime `f217402897f40ebba457e2421bc0a4702771968e`
`onnxruntime/core/framework/graph_partitioner.cc` SHA-256
`33e4fb5c16ddc3438b03500620b1d8507f8c5c2fb7f274a52eba6d4e58f9b700`,
`GetCapabilityForEP` and `GraphPartitioner::Partition`: capability
queries select provider-supported pieces of a validated graph. MIT license
and exact source evidence detailed in the provider report. Aixr implements
an independent bounded native graph partition, not an ORT wrapper.

`MixedSession` owns an explicit trusted external provider lease and
built-in CPU session, optionally a specifically selected native Vulkan
session. Caller supplies ordered allowed providers; provider candidate
queries are shape/dtype/operation-based. Actual external factory
`query_shape` invoked for each admitted candidate; unsupported/static
nonadmission may advance to another explicitly supplied provider, but
actual plugin error/busy/stale/cancel stops admission. Native Vulkan
candidate admission invokes actual registered adapter capability validation
at each node. Group contiguous topological regions of equal provider,
checking region count and node limits; independently revalidate whole
regions and their actual compiled provider executable. No graph constants
in this bounded mixed path; unsupported graph schema fails before native
payload execution. No runtime fallback or retries after execution failure.

Only cross-region live dependencies become published host binary outputs;
dead checked nodes still execute, and a dead region's final output is
explicitly discarded. Remaining-use tracking releases canonical host
bindings after their last region use. Region inputs have one canonical
host payload clone per binding; trace separates cross-provider payload
bytes from actual device upload/readback, validation and native dispatch
counts. Session ownership token prevents foreign plan use; external
identity/generation and optional exact native UUID/session/driver
provenance included in traces. Cancellation propagated to actual plugin
and builtin session token via a scoped bounded polling bridge; stale or
cancelled output is not published. Native validation failure returns
error; no CPU emulation of a native error. This is explicit host staging
between providers, not external device zero-copy or P2P.

## Verified actual native cases

- External C / builtin CPU / external C: 3 actual regions,
  2 cross-provider boundaries / 48 host payload bytes, 6 exact arithmetic
  outputs from independently evaluated finite input.
- External C / actual Mesa SoftwareCpu Vulkan / CPU / external C:
  4 regions, 3 explicit cross-provider host boundaries / 72 bytes,
  24 actual native tensor upload and 24 actual native readback bytes,
  1 actual native dispatch, 0 scalar validation bytes. Fresh CLI process
  executes the same shared C library, selected UUID and serialized graph /
  inputs with identical output and 4-region/3-boundary JSON trace. Checked against
  independent arithmetic and actual global backend counter deltas.
  Excluding CPU from allowed provider list rejects the unsupported
  FloatPowI graph before native traffic. Malformed inputs, cancellation
  and stale provider also reject before device traffic.
- 16 actual mixed fanout workloads: 366 exact independent scalar
  outputs, 4,392 host cross-provider bytes and 2,928 actual native
  upload/readback bytes; graph outputs and multiply-used values remain
  live correctly, unsupported plugin checked-overflow failure explicitly
  does not trigger another provider. No generalized speedup claim.

Actual native CLI:

    aixr-mixed-provider --trusted-library ABS_LIB --order external,vulkan,cpu \
      --device-uuid UUID GRAPH.json INPUT.axtbin OUTPUT.axtbin

For actual software Vulkan test only, explicitly add
`--allow-software-vulkan`. For host-only mixed execution, order
`external,cpu` and omit the device UUID. A user explicitly trusts the
library/dependencies; native code is not sandboxed. The CLI emits JSON
actual region/boundary/counter trace and never overwrites output.

Genuine native test entry point (Linux checked, Windows caller pending):

    cargo test --locked -p aixr-pipeline-runtime --features vulkan \
      --test mixed_native -- --include-ignored --test-threads=1 --nocapture

Physical GPU, full arbitrary provider layouts/specialization and Windows
real native execution remain independently unqualified.
