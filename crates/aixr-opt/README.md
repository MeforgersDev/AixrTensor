# Aixr typed graph optimization

The optimizer transforms validated functional AXT v1 graphs. It does not
rewrite JSON strings or replace tensors with fake values.

~~~rust
use aixr_graph::{Graph, Limits};
use aixr_opt::{optimize, OptimizationOptions};

fn optimize_graph(graph: &Graph) -> aixr_opt::Result<()> {
    let limits = Limits::default();
    let optimized = optimize(graph, &limits, &OptimizationOptions::default())?;
    // Pass the original external input set to optimized.execute(...).
    assert_eq!(graph.outputs, optimized.graph.outputs);
    Ok(())
}
~~~

## Passes and scope

- Validate the entire source graph before eliminating any dead node.
- Canonicalize topological ordering using lexicographic node IDs.
- Trace dependencies backwards from requested outputs and remove unreachable
  pure nodes; preserve every original input declaration and output ID.
- Structural common-subexpression elimination uses ordered operand IDs,
  exact typed attribute option values, shape, dtype, strides and contiguity.
  It neither commutes nor reassociates floating-point arithmetic. Preserve
  duplicate producers if their value ID is a requested output.
- Bounded constant folding of deterministic materialized W1 operations
  calls the real CPU graph runner, validates result metadata, and preserves
  finite typed values. Non-finite inputs/results and layout-sensitive view
  operations stay at runtime. Folded inputs use their original node IDs;
  unused synthetic constants are pruned, but original inputs remain.
- Validate the result and compare every surviving value's complete
  metadata with the original verifier's metadata.

For W2 graph extensions, newly added operations are conservatively excluded
from CSE and folding until their purity and attribute keys are separately
reviewed. Their explicit backing-storage contracts are represented in the
liveness model; unknown future backing semantics are rejected.

The guarantee concerns successful functional graph output values and input /
output declarations, not identical trace steps or allocator failures. Dead
pure operations need not execute. Folding evaluates native CPU semantics;
it does not certify other backend implementations.

## Liveness

Model each logical value from production to its last dependent use, retain
requested outputs through readback, and count result births before last-use
releases. All declared inputs are conservatively modeled present at stage
zero. Immutable views of one backing allocation count once in the unique
backing estimate; the separate logical byte count includes alias values.

These are checked analytic payload estimates, **not** observed allocator
peak, RSS, hardware memory or latency. The model excludes host serialization,
kernel temporary copies and scratch, alignment, capacity and concurrency.

Options can disable passes or tune compile-time evaluation budgets. Reports
contain dead IDs, structural aliases, retained named duplicates, constant
fold and skip reasons, chargeable folding work, verifier work estimates,
and original/optimized liveness.

~~~sh
cargo test -p aixr-opt
~~~

The tests compare actual native execution before and after optimization,
including randomized DAGs, nonfinite domains, mixed dtypes, broadcasting,
view layouts, repeated consumers, malformed graphs, structural key
distinctions, exact output names and liveness estimates.
