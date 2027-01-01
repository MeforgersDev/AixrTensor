# Native reusable module parameter stage

Source comparison: Apache TVM `51f2ced92f55aff18992ccfbe8c76834e5c4aa4c`
(Apache-2.0, LICENSE checked), actual
[`lift_transform_params.cc`](https://github.com/apache/tvm/blob/51f2ced92f55aff18992ccfbe8c76834e5c4aa4c/src/relax/transform/lift_transform_params.cc#L731)
`PartitionTransformParams` (731), `LiftTransformParams` (797),
`MakeGlobalLiftPlan` (623), `MakeCompileTimeFunc` (159). This is a
separate bounded native implementation of the additional
NX-COMP-01 module-parameter-stage gap in
[expanded audit](../../docs/W19_COMPILER_EXPANDED_GAPS.md), not a new
credit in the frozen W15 denominator. No TVM implementation code or
dependency is included.

`parameter_stage::ParameterModule` validates the complete original
immutable graphs and their shared external parameter declarations.
It discovers parameter-only dependency subgraphs using the existing
conservative total-immutable effect classification. Canonical native
ordered opcode/argument/shape/dtype/constant identity deduplicates
transforms across named entry points, even when local node and constant
IDs differ. Checked, indexing, uncertain and quantization boundary
operations stay at runtime in the source's verified topological order.
Input-dependent work is never moved into preparation. Runtime parameters
that are still live remain explicit; unused nonparameter feed contracts
are retained. Rewritten graph outputs are independently validated.
Only boundary result tensors are retained as shared transformed payload.

Explicit `prepare(version, exact_parameter_bytes)` executes the combined
native CPU typed graph once. Same-version equal bytes return a shared
immutable lease and perform no native preparation; same-version different
bytes and older versions reject. A foreign snapshot is not accepted by
`run(entry, prepared, external_inputs)`. Atomic generation replacement
requires previous external leases to retire and charges both old/new
retained payloads until the new preparation succeeds. Concurrent prepare
calls serialize for exactly one preparation. Native preparation failures
leave the previous snapshot unchanged. Inference executes only the
remaining native typed graph, feeding the actual transformed tensors
and any retained original parameter input. Byte-exact runtime input
signatures are checked and invalid inputs publish no partial result.
Per-module graph/key/node limits, native graph logical/work limits,
raw parameter and prepared snapshot payload caps are separate. Logical
snapshot bytes do not purport to measure temporary native tensor storage,
heap metadata or RSS. Binary native ingress copies are retained; no
zero-copy, disk artifact serialization, mutable training-weight updates,
general callable/region lifting, GPU preparation or external TVM execution
is claimed.

## Actual native evidence

- Two independent named entries, three immutable generations, changing
  F32/F64/I64 parameters (including high I64 bits beyond float precision),
  270 native entry invocations: 3,240 exact independent scalar values
  and exact original-graph binary output parity. Six candidate native
  parameter-only transforms share three actual native operations.
  Runtime has only the original two remaining operations per entry;
  an unrequested checked GatherAxis still fails on invalid data.
- Eight concurrent callers produce one preparation, seven exact-version
  hits, three actual executed transform nodes, eight exact runtime values
  sets. Stale version, changed bytes, foreign prepared generation, live
  older lease, atomic replacement payload budget, conflicting signatures
  and too-small graph/key/work/payload limits tested.
- All six admitted scalar formats (F32/F64/I32/I64/U8/Bool) native
  permutation of prepared parameter payloads shared across differently
  named entries: 48 exact raw scalar results, including IEEE NaN payload
  bits, signed-zero and both infinities. Shape/type and changed single
  bit at same version reject.
- Three native correctness tests and strict all-target Clippy passed.
  Optional same-input native microprofile uses the explicit parameter
  preparation boundary and separately prevalidated unlifted native graph.
  Neither route uses a reference library. Actual debug-profile host run
  (10 alternating samples after one warm sample, two 128×128 F32 entries):
  preparation 11.166 ms; original native median 28.942 ms / p95 48.454 ms,
  prepared native median 10.976 ms / p95 45.332 ms, 32,768 exact scalar
  outputs per matched pair; 65,536 B retained transformed payload.
  Initial independent integer oracle missed the native floating negative
  zero sign; rerun used actual ordered scalar F32 operations and matched
  exact bytes. Host timing is contended/debug-specific, not a general
  performance guarantee, physical GPU performance or model throughput.

```sh
cargo test --locked -p aixr-opt --test parameter_stage -- --nocapture
cargo clippy --locked -p aixr-opt --all-features --all-targets -- -D warnings
cargo test --locked -p aixr-opt --test parameter_stage parameter_stage_same_input_native_profile -- --ignored --nocapture
```
