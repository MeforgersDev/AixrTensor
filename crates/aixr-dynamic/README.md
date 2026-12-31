# Dynamic graph specialization

This native crate accepts typed symbolic dimensions and specializes a dynamic
graph against actual runtime tensor metadata. It does not execute an external
framework or guess unresolved dimensions. The resulting native graph is
independently validated by aixr-graph and executed on its native CPU backend.

A shape uses `{"fixed":3}` or `{"symbol":"B"}`. Every symbol obtains its
value from a supplied input axis. Repeated symbols require exact equality,
including zero dimensions. The first binding's input and axis is retained
in the specialization report. Unknown symbols fail explicitly.

Optional constraints are typed `equal` and `broadcast` (two dimension
expressions and a result). Broadcast checks trailing-alignment dimension
rules (equal, or one operand equals 1). In particular 0 broadcast with 1
produces 0, not 1. Explicit expected output shapes are checked against
lowered inference.

Reshape has a dedicated typed target array: `{"fixed":n}`,
`{"symbol":"B"}`, `{"copy_axis":i}`, or `"infer"`. Fixed zero is
literal zero, unlike the ONNX copy-axis convention. At most one inferred
dimension is accepted. A zero known product plus an inferred dimension
is ambiguous and rejected; a nonzero known product can infer zero.
All shape products, rank and dimension limits, logical elements and work
are bounded; graph bytes and number of constraints are bounded too.

Supported specialization: binary broadcasting arithmetic/comparisons,
matrix products, elementwise unary operations, softmax/log-softmax, cast,
contiguous, reductions, concat and reshape. The complete static validator
checks attributes, dtypes, layout and resource budgets independently.
Unsupported operations fail before execution. No symbolic equation solver,
symbol creation from intermediates, arbitrary graph reorder, cache,
external execution or GPU fallback.

## Commands

```sh
cargo run -p aixr-dynamic -- specialize crates/aixr-dynamic/fixtures/projection.dynamic.json crates/aixr-dynamic/fixtures/projection.inputs.json
cargo run -p aixr-dynamic -- run crates/aixr-dynamic/fixtures/projection.dynamic.json crates/aixr-dynamic/fixtures/projection.inputs.json
cargo run -p aixr-dynamic -- verify crates/aixr-dynamic/fixtures/projection.dynamic.json crates/aixr-dynamic/fixtures/projection.inputs.json
```

Runtime inputs are the native JSON/SafeTensors format. Specialization returns
a native Graph with external declarations, bindings and static validation
metadata; run executes native CPU; verify uses the independent scalar F64
oracle. Exit 2 denotes invalid or unsupported execution, exit 3 numerical
mismatch. The tests cover 150 input-shape combinations, including zero
dimensions, independent direct arithmetic, and real CLI execution.

## External source comparison

Pinned [Hugging Face Candle](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8)
commit `e3e84bdddd7166561f862054a54a82fa49bde1b8` (MIT OR Apache-2.0,
LICENSE-MIT / LICENSE-APACHE), inspected locally:

- `candle-core/src/shape.rs`, `Shape::broadcast_shape_binary_op`:
  concrete trailing alignment with singleton dimensions; exact equal sizes
  are preserved. Its `broadcast_shape_matmul` handles leading batch shapes.
- `candle-core/src/tensor.rs`, `Tensor::reshape`: resolves a
  `ShapeWithOneHole` against the element count, checks element count,
  shares contiguous storage or materializes a noncontiguous source.
- `candle-onnx/src/eval.rs`, `broadcast_shape`:
  concrete ONNX evaluator broadcast helper.

Our symbols bind only from actual input metadata, produce explicit
constraint diagnostics, then lower to a validated native static graph.
There is no upstream code copied and no Candle dependency in this crate.
The optional original comparison harness at
`tests/reference/candle_dynamic.rs` uses Candle and the native runtime
independently on identical finite inputs. To reproduce outside the
workspace, create a separate Rust package referencing the pinned Candle
`candle-core`, this crate, and `aixr-graph`; use the harness as its
main.rs and pass the projection fixture path.
