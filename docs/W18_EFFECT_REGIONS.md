# W18 checked storage effect regions and alias versions

This additive CPU-native execution plan is distinct from the immutable
typed graph. Source pin: CubeCL
`b0f5047569e3841fc28489df5a66d91e36b36e37` (MIT OR Apache-2.0),
`crates/cubecl-opt/src/analyses/memory_ssa.rs::optimized_use` (878),
`next_clobbering_def` (1125), `memory_ssa` (1304), and
`crates/cubecl-ir/src/interfaces/side_effects.rs::has_memory_side_effects`
(217), `get_nested_memory_effects` (227); actual pinned source re-read.
CubeCL reasons about reaching/clobbering memory definitions and effect
interfaces. Aixr's independently implemented `aixr-opt::effect_ir` uses
an explicit checked linear regional program with buffer-local revisions,
exact bounded affine address sets and immutable snapshot SSA. It does not
copy the upstream optimizer or claim generalized loops/mutable GPU memory.

## GF10 bounded native CPU acceptance

- Six-dtype owning storage descriptors with explicit external data length,
  signed affine extent/offset/stride verification, exact ordered byte
  reads, zero-stride read-only alias and negative strides, checked empty
  views. Writes must be injective; malformed overlapping writes and
  out-of-backing accesses reject.
- Each buffer has a monotonically increasing version; every read/write
  explicitly names its observed version. A later overlapping write
  makes that version stale and rejects the program before execution.
  Disjoint later writes may retain the same reaching definition. Exact
  sorted address intersection, not merely interval bounds, proves
  nonoverlap for interleaved stride patterns.
- Only identical-affine-view reads with the same buffer/reaching write
  version may be deduplicated. No write or native checked subcomputation
  can be removed/reordered. A fresh overlapping read receives a new
  version key. Public alias output names reconstruct independent owned
  snapshots. No speculative domain or effect motion.
- Actual execution owns new buffer copies, reads/writes real bytes,
  dispatches bound immutable input snapshots through the ordinary native
  typed CPU graph executor, returns exact snapshots/final buffers/version
  and executed effect records only on success. A checked graph failure
  after an internal write leaves externally borrowed inputs unchanged,
  with no partial result.
- Cumulative proof storage entries, proof enumeration/comparison work,
  snapshot bytes including output and native-binding copies, buffer bytes,
  native work, graph limits, instruction counts, and bounded wire input
  size are enforced. JSON unknown effect opcodes, forward dependencies,
  duplicate values, missing or incompatible bindings and stale/future
  versions reject. Strictly CPU-owned buffers only; no imported/device
  pointer, writable FFI alias, GPU coherence, concurrency/reordering,
  or generalized control-flow effects are inferred.

### Executed evidence

`cargo test --locked -p aixr-opt --test effect_ir -- --nocapture`:

- 192 paired unoptimized/optimized programs, all six storage dtypes:
  18,432 exact returned snapshot values against independent arithmetic
  and indexed physical-storage oracle; also exact final backing bytes
  and buffer versions. Actual native typed graph compute executes in
  each program, two safe reads eliminated (11→9 effects), fresh read
  after overlapping write not eliminated.
- 768 deterministic randomized affine read/write address occupancy
  cases: **650 provably disjoint**, **118 stale overlapping rejects**
  followed by fresh-version execution; 4,428 exact returned native
  result lanes, exact independent final bytes and parity.
- Actual nonarithmetic signed zero/NaN payload read alias preservation,
  zero-stride and empty-view paths; invalid version, duplicate write
  addresses, negative/out-of-range span, unknown buffer, malformed
  subgraph binding, cap, buffer length, snapshot mismatch and checked
  native domain error tests.
- Bounded wire entry `compile_effect_program_bytes` deserializes the
  same effect graph contract only after byte cap, rejecting truncated
  or unsupported effect instructions and verifying the same typed plan.

This is GF10's checked native CPU alias/version scope, not general
cross-provider MemorySSA, physical multi-device effects or full GF09
lifetime/event schedule qualification.
