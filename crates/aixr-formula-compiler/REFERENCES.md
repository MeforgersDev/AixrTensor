# Source study and design boundaries

The native implementation in this crate is original Rust. It does not wrap
or run LLVM/MLIR, tinygrad, PyTorch, or another numerical engine.

* LLVM/MLIR, exact commit `de34a25a7cc4f6232803698f121abc4c0f0af2d1`:
  [mlir/lib/Transforms/Utils/CSE.cpp](https://github.com/llvm/llvm-project/blob/de34a25a7cc4f6232803698f121abc4c0f0af2d1/mlir/lib/Transforms/Utils/CSE.cpp)
  blob `a4c3cbb61f5709f41803e5346cf166ad76283629`,
  Apache-2.0 WITH LLVM-exception. Inspected `SimpleOperationInfo` (31–49)
  and `CSEDriver::simplifyOperation` (239–287): operation equivalence and
  operand identity are checked, and side-effecting ops require different
  treatment than pure ops. This crate deliberately accepts pure scalar SSA
  only; no regions, effects, mutable buffers or dominance analysis.
* tinygrad, exact commit `b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf`:
  [tinygrad/uop/ops.py](https://github.com/tinygrad/tinygrad/blob/b0b1c7c6e764c2bcc70a0a5e785ad24cd39063bf/tinygrad/uop/ops.py)
  blob `6a93d7857f6173787e4d1aaf43122e8a3d62d7b6`. The pinned LICENSE
  blob is `d42cf56fcd134d5b3b72bd95e645bd0fd8779d09` (MIT).
  Inspected `UOpMetaClass.__call__` (193–205), which interns typed operation
  keys, and `UOp.toposort` (291–303), which traverses dependencies.
  AixrFormula instead verifies a topologically ordered declared typed IR
  and hashes exact typed instruction/literal bits during compilation.

These are **source-only** design comparisons. No external engine comparison
or timing was executed. Native tests compare identical input rows across
our own unoptimized/optimized programs and against independent scalar
mathematical and finite-difference references. This distinguishes observed
native behavior from source inspiration without claiming third-party parity.
