# Aixr typed graph

Separate version-1 JSON/native CPU DAG dialect for F32, F64, I32, I64,
U8 and Bool. Does not replace the existing floating-point graph schema,
runtime capability registry, arena planner, ONNX loader or generic graph
dispatcher. No Python, unsafe code, external executor, or fallback.

## API and CLI

```sh
cargo run --offline -p aixr-typed-graph -- inspect fixtures/typed.json
cargo run --offline -p aixr-typed-graph -- run fixtures/typed.json
```
Graph paths are relative to caller's current working directory. Optional
third argument to run supplies external tensors as a JSON map:
`{"input_id":{"shape":[2],"data":{"dtype":"i64","values":[1,2]}}}`.
Graph constants are typed Data with matching declaration and cannot be
overridden. Explicit integer JSON arrays preserve I64 values exactly (even
beyond 2^53). Bool values are actual true/false. Float arrays use numeric
literals rounded to native dtype and explicit strings `"nan"`, `"+inf"`,
`"-inf"` for nonfinite categories. Numeric literals that overflow F32,
rather than explicit special tokens, are rejected. Float NaN payload bits
are not preserved in JSON. Finite signed zero is retained.

`validate(&Graph,&Limits) -> ValidatedGraph` produces a privately owned
validated snapshot, public read-only value metadata and deterministic order.
`execute_validated(&ValidatedGraph,&TensorSet)` can be called repeatedly with
different valid external values; `execute` validates and executes in one call.
Outputs retain explicit dtype/shape via Literal; implementation dispatches
actual native floating and typed integer/bool tensor kernels.

Validation: version, unique bounded IDs, exact arity and known dependencies,
cycle detection with deterministic topological order (forward references
and repeated edges supported), unique known retained outputs, input
shape/dtype/data count, checked rank/elements/logical bytes, node/edge limits,
broadcast/index shape contracts, cast mode and dtype combinations. CLI also
bounds input file sizes. Runtime index values and arithmetic domain errors
are checked by native kernels. Runtime outputs are checked against inferred
metadata. Error names failing node, no partial graph result is emitted.
Declared total logical bytes conservatively sums shape×dtype width of all
values, including views. Not a guarantee of actual process RSS: graph JSON,
temporary comparison masks, conversion buffers, allocator capacity and
returned literal data may add bytes. This dialect retains all native
values until graph completion, with no lifetime allocator optimization,
cancellation or concurrency support in the unprepared execute path. See SESSION.md for the explicit prepared job session.

## Supported typed operations
`Op` is a tagged object under each node's `op` field; see fixture for syntax.

| Family | Dtypes | Semantics |
|---|---|---|
| float_binary | F32/F64 | add/sub/mul/div/min/max, same dtype, broadcast |
| float_unary | F32/F64 | neg/abs/relu/exp/log/sqrt |
| float_reduce | F32/F64 | sum/mean/min/max, one axis or all |
| float_matmul | F32/F64 | rank>=1 vector/batch same dtype (see ND.md) |
| integer_binary | I32/I64/U8 | add/sub/mul/div/rem/min/max, required overflow mode |
| integer_unary | I32/I64/U8 | neg/abs, required overflow mode |
| integer_reduce | I32/I64/U8 | sum/product/min/max, required overflow mode |
| compare | floats/integers | Eq/Ne/Lt/Le/Gt/Ge, same dtype broadcast, Bool output |
| logical/not/bool_reduce | Bool | And/Or/Xor/not, all/any |
| gather | all | I64 exact nonnegative indices, matching non-axis dims |
| integer_scatter_add | integers | same source dtype, required overflow mode |
| float_scatter_add | floats | same source dtype |
| scatter_set | integers/Bool | last logical duplicate source wins |
| reshape/permute/broadcast | all | checked shape; reshape materializes logical order if needed |
| cast | explicit pairs below | no coercion |

Overflow policy checked/saturating/wrapping is required on integer arithmetic.
Remainder and division by zero error in all modes; division truncates toward
zero. Integer reductions apply policy per step. Float comparison uses
existing core equality/greater masks and explicit conversion to Bool;
ordered comparisons with NaN false and Ne true. Float arithmetic follows
core IEEE semantics. Reduction axis is optional (None=all); specified axis
removed. Empty sums/products and any/all follow native identities; empty
min/max output lanes error.

Cast modes:
- `checked`, `saturating`, `wrapping`: int→int explicit overflow policy.
- `exact`: same dtype identity, int→float exactly representable,
  finite integral float→int in range, Bool→int exact 0/1.
- `round_float`: float→float explicit native conversion.
- `truthy`: int→Bool nonzero.
No implicit promotion (even F32/F64 arithmetic or mixed integer widths
requires explicit graph cast), no implicit Boolean numeric arithmetic.
Float→Bool and Bool→float require supported explicit intermediate cast.
No quantized/GPU/complex dtypes, fusion, gradients,
in-place mutation, or claims of ONNX compatibility.

## Verification
`cargo test --offline`, release, strict Clippy all targets. Twelve tests:
actual CLI inspect/run, typed DAG order and output metadata, 48 random
cross-type integer-broadcast/reduce→exact F64 matmul/reduce graphs against
independent host loops, I64 exact large JSON, overflow failures/saturation/
wrapping, invalid casts and mixed dtype rejection, explicit float nonfinite
comparisons, Bool masks/reductions, integer and float gather/scatter,
duplicate scatter-set, logical reshape of noncontiguous view, empty
reductions, negative indices, DAG/cycle/resource limits and repeated
external-input execution. No performance claim.

## Source-only reference inspection
Candle pinned commit
[e3e84bdddd7166561f862054a54a82fa49bde1b8](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8),
MIT OR Apache-2.0 (upstream LICENSE-MIT and LICENSE-APACHE).
Inspected actual checkout: `candle-core/src/dtype.rs` DType,
`candle-core/src/cpu_backend/mod.rs` CpuStorage and binary_impl
(around line 2591); `candle-onnx/src/eval.rs` Add (337), Equal (379),
Gather (655), Greater (808), Cast (1113). Candle's CPU storage has wider
dtype coverage, but no Bool variant in the inspected enum; ONNX evaluator's
Cast explicitly maps Int32 to I64. This separate graph intentionally retains
I32 exactly and has Bool storage, mode-specific casts and no hidden
promotion. Source-only inspection, no current-wave Candle execution,
no vendor copy or external dependency. Executed comparisons use independent
native host scalar loops, not claims about Candle behavior beyond inspected
source.

Additive n-D operations (integer matmul, batch/vector float matmul,
multi-axis reductions, joins, slicing and Bool equality): see [ND.md](ND.md).

Additive coordinate indexing (rank-one select, arbitrary-rank axis gather,
batched gather_nd/scatter_nd): see [INDEXING.md](INDEXING.md).

## Checked work admission

`Limits::max_scalar_work` defaults to one billion conservative logical
work units. Graph validation accumulates checked U64 per-node and
input/output costs before input materialization. It charges matmul for
all broadcast output elements times the contraction width (multiply and
accumulate), reductions for source visits and output work, indexing for
index validation and output visits, and scatter updates per occurrence,
even when destinations repeat. Shape aliases and zero-size nodes retain
a checked admission cost. These are logical units, not hardware
instructions, measured FLOPs or timings. The common Runtime applies its
own global graph work cap before admitting native typed sessions. Inspect
and execution reports publish the validated estimate for reproducibility.

## Strict native typed Vulkan (optional feature)

`vulkan-run` selects exactly one explicit Vulkan adapter and never invokes
the CPU graph executor. Software permission must be explicit:

```sh
cargo run --locked -p aixr-typed-graph --features vulkan -- \
  vulkan-run crates/aixr-typed-graph/fixtures/typed-vulkan.json 0 physical
cargo run --locked -p aixr-typed-graph --features vulkan -- \
  vulkan-run crates/aixr-typed-graph/fixtures/typed-vulkan.json 0 allow-software
```

The native GPU subset accepts I32, U8 and Bool; all seven integer binary
operators (including div/rem), neg/abs, all integer comparisons, Bool
Eq/Ne, logical And/Or/Xor/Not, reshape aliases, materialized broadcast, and
integer Sum/Product/Min/Max and Bool All/Any single/all/multi-axis reductions.
The actual embedded integer-only shader uses checked 32-bit word
addressing with rank at most 16. U8 and Bool are explicitly widened to
four-byte words on this Vulkan path, not packed byte storage. Checked,
saturating and wrapping arithmetic follow widened integer semantics; zero
divisor fails regardless of overflow policy. One scalar device status
readback is made only for operations that can fail.

The API `execute_vulkan_validated(&validated, &inputs, &gpu, max_resident_bytes)`
preflights every dtype, node, shape and widened resident-word admission
before any tensor transfer, including dead nodes and empty tensors. I64,
F32/F64 in this dialect, and all unimplemented operators fail explicitly.
Supported node outputs stay device-resident until last consumer; only graph
outputs and arithmetic status words are downloaded. The report contains
actual adapter identity, session-counter deltas (exclusive session needed
for isolated accounting), no fallback, and a conservative sum of widened
word backing. The physical Vulkan ledger separately controls allocations.

`TypedSession`, the common asynchronous Runtime typed API, and the typed
C ABI remain CPU-only; this is the standalone strict Vulkan graph path,
not a claim of device-integrated session scheduling or physical GPU testing.
See [native typed Vulkan details](../aixr-vulkan/TYPED_OPERATIONS.md).

Reduction graph admission also enforces the native default limits of
65,536 terms per output lane and 16,777,216 total term visits before any
input upload. Ordered checked/saturating semantics, axes and keepdim,
empty identities and explicit empty-extrema rejection match the typed CPU
dialect on the supported shape domain.
