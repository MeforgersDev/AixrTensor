# Native typed formula compiler

A bounded scalar and pointwise F32/F64/Bool expression compiler and verified
native evaluator. Builds a typed pure SSA expression graph, performs ordered
common-subexpression elimination, safe constant folding and dead-value
elimination, evaluates explicit domains, and provides first-order forward
JVP and reverse VJP. Pointwise evaluation uses native tensors with checked
shape and limits. Bool outputs have no derivatives; select evaluates both
branches under checked policy. This is not a general graph JIT or a device
compiler.

Run the native conformance tests with `cargo test -p aixr-formula-compiler`.
The source-level MLIR and tinygrad comparison is in [REFERENCES.md](REFERENCES.md);
external engine runtime equivalence was not measured. Independent formulas
and finite differences verify the native implementation.

## Checked formula to native typed graph Runtime

The bounded `graph` bridge lowers the supported pure typed Formula SSA
subset into actual native typed graph execution and the shared asynchronous
Runtime. It preserves F32/F64 and Bool results, checks shape and input
binding, and observes the live floating intermediates required by checked
domain semantics. A hidden invalid intermediate cannot become a successful
finite output through masking. A failed domain check discards the result;
this is not early-aborting every graph instruction. Unsupported live formula
operations fail before dispatch (including unlowered FloatUnary and
floating select); no fallback to the scalar formula evaluator is made.
Actual CLI and independent finite-difference tests cover the documented
subset and reusable session lifecycle.
