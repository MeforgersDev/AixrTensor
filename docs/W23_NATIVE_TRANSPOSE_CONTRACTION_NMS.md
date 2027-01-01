# Native spatial transpose, contraction, and suppression

The native ConvTranspose index planner covers rank-one through rank-three
spatial geometry, ONNX weight order, grouped channels, asymmetric pads,
stride, dilation and output padding. Allocation caps are checked before
materializing the input/weight index vectors. Absent contributions gather
dedicated zeros from both operands. The native Tape path differentiates
input, weights and optional bias through actual gather/multiply/reduce
primitives; ONNX lowering uses the same planner, ordinary typed graph ops
and no host input arithmetic. The importer supports explicit padding,
VALID and SAME_{UPPER,LOWER}; explicit output_shape must agree with inferred
geometry. Arbitrary conflicting output_shape/pad override and additional
backend capability paths remain unqualified.

Native Einsum parses explicit and implicit outputs, repeated labels/diagonals,
right-aligned ellipsis broadcasting, multiple operands and reduction over
contracted labels. Common two-dimensional matrix contraction uses native
MatMul without dense index materialization. The general route explicitly
bounds contraction volume and gathers flattened operand values before native
multiplication/reduction. General optimized contraction-order search and
large tiled GPU lowering are not yet qualified.

Batched/class-wise NMS returns actual variable-length selected index triples,
stable score ties and checked comparison/output budgets, with corner or
center box encoding. This is the native CPU primitive, not yet an ONNX
data-dependent shape output importer. Scores must exceed the supplied
threshold, IoU strictly greater than threshold suppresses. ORT equality
threshold/tie behavior remains to be checked rather than claimed equivalent.

Scoped tests: independent grouped transposed-convolution scatter oracle and
60 central finite difference components (24 input + 32 weight + 4 bias);
native rank-1/rank-3 overlap fixtures; ONNX grouped rank-two import and five
Einsum equations (matrix, diagonal, trace, ellipsis broadcasting, three
operands); native NMS two-batch/two-class exact index triples, center/corner
equivalence and invalid budget checks. Complete workspace, same-file ORT,
real native GPU and broader shape sweeps deferred for the final integrated
verification phase.

## Standalone ONNX dynamic NMS entrypoint

The subsequent native importer slice accepts a standalone NonMaxSuppression
model (typed F32 boxes/scores, optional I64 maximum and F32 thresholds,
runtime scalar feeds or initializers). Both JSON and binary session entrypoints
validate the actual output shape [selected,3] and run native CPU NMS. The raw
static Graph specialization explicitly rejects this data-dependent output;
the session does not cache a previously selected row count. Multi-node
graphs with NMS are rejected rather than returning padded indices or
claiming generic dynamic control-flow support. The new scoped test executes
the same input shapes with different values and verifies two, one and zero
selected rows. Optional same-file external ORT comparator is wired but is
deferred until the final integrated test sweep.
