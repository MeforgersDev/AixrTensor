# Transactional native regional dialect legalization

The native `aixr_opt::dialect` compiler accepts a bounded typed multi-entry
module of SSA regions, explicit argument bindings, typed yields, calls,
scalar-Boolean if/else and fixed-trip loops with carried tuples. It validates
all regions, detects recursive call cycles, checks every source and converted
branch/call/loop signature, and bounds expanded invocations, payload materialization,
native estimated work, source region depth and trip count before producing an
executable. Regions are pure/immutable, with ordered potentially rejecting
native operations. There are no external mutable effects or unbounded recursion.
The typed module remains unchanged on successful or failed legalization.

Conversion target policies include preserve, I32/U8→I64, U8→I32, U8→I64, and
I32→I64. Region, branch, loop and call boundaries carry converted values.
The public entry ABI retains its original shape/dtype through explicit
verified native cast graphs. Conversions are lossless integer widenings;
narrowing on return/bridging is checked, relying on preserved source semantics.
Floating values retain their physical types and identity payload bits.
Two actual alternative rewrite patterns are implemented:

- Direct native widening: rewrite source input signatures and constants, keep
  original operations only where their semantics commute with widening
  (compare, min/max, select and admitted structural index/layout operations).
  Infer and verify every internal SSA value's converted type.
- Source materialization: preserve source operation and overflow/rounding
  semantics, inserting native checked integer bridge casts at leaf input/output
  boundaries. This permits actual checked/wrapping arithmetic inside a region
  whose callable ABI is wider. It does not silently widen arithmetic.

Both are checked against explicit target native opcode legality and the real
typed-graph validator, including generated casts. The caller can prioritize
either rewrite. The candidate owns graph, identifier allocation, rewritten use
bindings and generated casts. Rejection discards the entire candidate; the next
attempt starts from the exact original leaf. Original observable native effect
order is checked against actual converted graph verifier ordering, ignoring
only generated source-range-preserving bridge casts. Module compilation
publishes no executable until all regions and entry adapters verify.
This is a bounded Rust compiler/use-case, not a general MLIR dialect importer.
There are no arbitrary lossy conversions, dynamic loop conditions, recursive
calls, foreign kernels, interprocedural mutable memory effects, or accelerator
fallback. Every accepted leaf and boundary cast uses the native checked CPU
binary tensor dispatcher. Branch selection and loop orchestration run in the
regional executor; cancellation is checked around native leaf execution.

## Reference source

Read pinned LLVM/MLIR `2078da43e25a4623cab2d0d60decddf709aaea28`
(llvmorg-21.1.8, Apache-2.0 WITH LLVM-exception). Exact source
`mlir/lib/Transforms/Utils/DialectConversion.cpp` SHA-256
`1648cc134baa2df50cb9fc7f426d57099b0b1cde40d027bebcafcb476f1d45c5`.
`OperationLegalizer::legalize` line 2069, rollback lines 1143–1222,
`TypeConverter::convertSignatureArgs` 3007, source and target materialization
3016/3026. LICENSE.TXT SHA-256
`8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee`.
The original Aixr Rust implementation does not copy LLVM code or invoke MLIR.
Reference comparison is to MLIR source behavior; mathematical tests below use
actual source and legalized Aixr native graph execution and independent value
oracles, not an external MLIR runtime.

## Conformance

```sh
cargo test --locked -p aixr-opt --test dialect -- --nocapture
cargo clippy --locked -p aixr-opt --all-targets -- -D warnings
```

Nested if→loop→call→if→leaf test spans five vector shapes (including empty),
three trip counts and twelve deterministic input tuples each. 6,300 exact
scalar results versus source execution and independent integer oracle; 980
native graph/cast invocations on the converted path. Exact output tuple
preservation, branch laziness, zero-trip behavior, checked division diagnostic
identity and wrapping overflow at original dtype are proven. Both direct and
source-bridged legal lowering paths produce the same output.

A bridge-first candidate allocates three distinct temporary SSA IDs (with
collision avoidance against an existing source identifier), changes bindings and
fails late native node-count validation. Direct fallback succeeds with zero
temporary bridge IDs. Original serialized module, operand bindings, observable
effects and exact native output bytes remain untouched; a target rejecting
both candidates errors explicitly, and a previously compiled plan continues
to execute unchanged. All 65,536 U8 wrapping sums match independent original
arithmetic and source execution; physical payload identity checked for F32/F64
NaN bit patterns, signed zero, I64 extrema and Booleans. Independent boundary
maps exercise widening of native constant data, preserving exact native output.
Recursive call, mismatched yields and disabled control-flow op acceptance,
module/file/budget/cancellation guards reject.

Expanded acceptance NX-COMP02 (20) is addressed for bounded typed CPU
regional conversion; broader generic MLIR interoperability/the remaining
interprocedural mutable effect, arbitrary custom lowering and accelerator
qualification remain separate gaps.
