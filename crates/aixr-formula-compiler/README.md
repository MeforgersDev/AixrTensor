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
