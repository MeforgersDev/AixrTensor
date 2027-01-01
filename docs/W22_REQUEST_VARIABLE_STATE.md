# W22 request-local typed state and model properties

## Native contract

The general typed provider now supports `typed_provider::stateful::StatefulModel`.
Each declared variable binds a checked external SSA input and same-type,
same-shape graph output, with an immutable initializer and CPU or explicit
Vulkan placement. This is not model-specific KV storage. State read inputs
are injected by the request and cannot be overridden by caller feeds.
Graph outputs may be private state writes, public outputs, or both.

Every request has an independent non-forgeable model/request identity and
checked monotonically increasing version. Named state can be queried as an
owned host snapshot (explicit native download when needed), assigned from
immutable provider-owned values, assigned from host by an explicit bounded
transfer, or reset partially/all. Foreign Vulkan context identity is rejected
even when UUIDs match. State metadata and capacity checks precede publication.

`InferRequest::prepare` executes the existing native typed graph and owns the
request lock and in-flight reservation. No state or public result is visible
until `PreparedInference::commit`. Checked computation errors, cancelled
preparation/commit, or dropped transactions leave all prior state untouched.
Cancellation is linearized by the final token check; cancellation after the
commit decision cannot retroactively undo a published result. Request operations
detect overlap with Busy. Immutable initial storage may physically alias between
requests; no request's current mutable state is shared.

Vulkan state assignments remain on the exact registered native context. A
public output that aliases state is explicitly read back separately. The native
provider publication mechanism preserves existing all-host `Session::execute`
semantics and offers internal explicit placement for state. Actual upload,
readback and dispatch counts are obtained from the provider. Counters require
exclusive use of the registered native context; the model serializes its own
native work across generations. Callers must not submit independent workloads
using an external clone of the same context while collecting attribution.

## Typed properties

A discoverable typed property snapshot describes ranges, allowed policies,
read-only values, provenance, scope and mutability. Atomic CAS patches modify
request and in-flight admission caps, charged-byte cap, actual native
per-region cap, execution policy and external dense-layout policy. Invalid
types, duplicate/read-only fields, stale generations, unsupported policies and
reductions below live reservations are rejected before any change. Successful
patches instantiate a distinct immutable provider plan cache generation;
admitted work keeps the prior configuration. Admission accounting includes
resident state templates, conservatively retained per-request state, graph
payload estimates and retained external backing, not global RSS or VRAM
allocator capacity. Caller-owned snapshots are not charged after return.

This implements compiled-model properties for the built-in typed CPU/Vulkan
providers. Arbitrary external C-provider-specific mutable property tables and
worker-pool replacement protocols remain a broader DEP06 limitation.

## Verified execution

* 6 native CPU integration tests: 120 independent request histories driven
  concurrently by 12 workers, 600 actual graph commits, 13,200 independently
  exact scalar comparisons across I64, F32 and BOOL, 1 actual cached plan
  compilation. Checked arithmetic failure, cancelled native preparation before
  commit, abandoned prepared result, stale versions, state override, atomic
  invalid assignments, resets, non-dense view rejection and snapshot isolation.
* Actual property tests: live cap rejection, stale CAS race with exactly one
  winner, invalid multi-field patches leaving old cache, fresh generation cache,
  old in-flight generation completing unchanged, actual dense/non-dense feed
  execution and policy change.
* 1 opt-in actual Vulkan adapter test on the software adapter: 7 independent
  request histories, 35 inference steps, 455 bit-exact resident state scalars
  and 35 public reductions against independent F64 reference (maximum absolute
  error 1.9073486328125e-6). 140 actual dispatches, 40 B initial state upload,
  1,400 B external inference uploads and 140 B public-output readback.
  No state read/write transfer during inference; explicit query downloads
  separately. Vulkan checked integer overflow rolls back state; a tiny native
  region cap actually rejects admission without changing state. Actual native
  foreign-context rejection, explicit state upload/reset, native prepare then
  cancel, and live switch to CPU compute while retaining native state with
  explicit transfers. This is software Vulkan, not discrete hardware proof.

Run:

```sh
cargo test --locked -p aixr-pipeline-runtime --test stateful_provider -- --nocapture
cargo test --locked -p aixr-pipeline-runtime --features vulkan --test stateful_provider -- --ignored --nocapture
```

## PVD01 Windows evidence

W21 exact commit `46405a0c9435f4ccef6e89b5b4557d7e922f0b99`,
[hosted run 53084339564](https://github.com/MeforgersDev/AixrTensor/actions/runs/53084339564),
Windows job 164381126246 passed actual test shared-library compilation/loading,
8,568 independent exact scalar results, stale/foreign/duplicate/cancel/busy and
factory reload, then actual external C provider graph 60 exact output scalars
with stale plan rejected. The Linux CPU job also passed. This closes the
previous Windows native DLL evidence gap; separate hosted software Vulkan
failure is not described as a successful full CI run.

Comparison reference: [OpenVINO variable_state.hpp](https://github.com/openvinotoolkit/openvino/blob/84287e3261e297c55e762254f625b16387c482fc/src/inference/include/openvino/runtime/variable_state.hpp)
and [OpenVINO compiled-model properties](https://github.com/openvinotoolkit/openvino/blob/84287e3261e297c55e762254f625b16387c482fc/src/inference/include/openvino/runtime/properties.hpp)
(Apache-2.0), architecture reference only. The implementation is native Rust
and actual existing Aixr graph execution.
