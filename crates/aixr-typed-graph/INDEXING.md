# W13 typed graph coordinate indexing

Additive version-one dialect variants. Existing same-rank Gather,
IntegerScatterAdd, FloatScatterAdd, ScatterSet contracts unchanged.
No changes to TypedSession ownership/admission or generic runtime dispatch.

| Kind | Parameter | Dtypes |
|---|---|---|
| index_select | axis | all six; rank-one I64 indices |
| gather_axis | axis | all six; arbitrary-rank I64 indices |
| gather_nd | batch_dims | all six; exact coordinate tuples |
| scatter_nd_set | batch_dims | all six; last logical duplicate wins |
| integer_scatter_nd_add | batch_dims, overflow | I32/I64/U8 |
| float_scatter_nd_add | batch_dims | F32/F64 |

Indices are always native I64, no implicit casting; reject negative and
out-of-bounds. Gather-axis shape inserts indices.shape in place of axis.
ND indices last dimension holds tuple width (1..=unbatched rank);
batch prefix must match data, output is indices prefix plus unindexed
data suffix. Scatter updates must exactly match gather result shape and
base dtype. Bool add is rejected. Integer arithmetic applies explicit
overflow policy per duplicate update in deterministic logical order.
Empty result still validates supplied coordinates.

Typed graph validation uses native plan shape helpers before execution.
Native Integer/Bool paths use checked block coordinate plans directly.
Float paths use existing core flat index_select/scatter_add (logical
contiguous preparation then reshape); float set uses native F32/F64 buffers
and checked offsets. No implicit float conversion of integer payloads.
Float scatter retains native strict accumulation order. All outputs checked
against validated shape and dtype. Intermediate offset buffers are outside
logical session admission accounting, not physical RSS bounds.

## Actual verification
Existing tests retained, seven new tests: all six dtypes, exact large-I64
typed session inputs/results and Bool outputs, independent 30 randomized
graph coordinate oracle workloads, static/runtime invalid shapes/indices,
empty and aliased/noncontiguous views, per-duplicate overflow, native float
signed zero after duplicate set, actual CLI session-run.
Native integer crate has seven additional tests (72 randomized native
coordinate cases) and 24/24 debug/release with strict Clippy.

Run from crate directory:
cargo run --offline -- session-run fixtures/nd-index-session.json fixtures/nd-index-requests.json 2 2 4 4096

New fixture executes two jobs on persistent typed session; exact output
9007199254740993 is preserved as an I64 JSON number, not F64. Graph session
math outputs compared to independent host loops.

## Reference source (source-only)
Actual pinned Candle checkout e3e84bdddd7166561f862054a54a82fa49bde1b8,
MIT OR Apache-2.0, inspected candle-core CPU backend IndexSelect/Gather/
Scatter and candle-onnx Gather/ScatterND, including their different negative
index, sentinel, update-shape and contiguous rules; see integer INDEXING.md
for exact paths/line ranges. No external execution in this wave, no vendor
copy or wrapper, no speed claim, no ONNX compatibility claim.

Observed CLI fixture: each job declared 476 native + 96 external + 172
output = 744 logical bytes reserved. Two jobs succeeded, final in-flight
jobs and bytes zero. In the first result selected values include
9007199254740993 unchanged; second includes 9007199254740997 and
9007199254741000 after exact integer updates. Worker completion snapshot may
lag result delivery (observed 1 while submitted/successful both 2), as
documented in existing session contract; shutdown joins workers.
