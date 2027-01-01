# W23 writable disjoint virtual byte arrays (R22-ST04)

The existing overlap-precedence `VirtualArray` remains read-only.
`WritableVirtualArray` is a separate opt-in API that maps contiguous
bounded destination-region writes to disjoint source intervals. It
rejects destination overlaps, source overlap/alias, mixed source generations,
unmapped fill gaps, and distinct handles with the same namespace (the
backend interface has no global storage identity; rejecting ambiguity
is preferable to accidental alias writes). Same-handle disjoint layers
are grouped into one source manifest CAS.

A write first routes every requested byte, calculates unique touched
chunk count and actual logical staged chunk byte capacity, checks
snapshot ownership/metadata capacity, and preflights exact current
manifest generation for **all** affected sources before payload staging.
It then reads/validates and stages only touched immutable chunks,
coalescing disjoint fragments in a shared chunk. No full virtual array
materialization. Cancellation or failure before publication leaves all
manifests unchanged by the operation, though orphan content-addressed
chunks can remain. Original snapshots stay immutable.

Publication is one atomic manifest CAS per source, in deterministic
first-layer order. It is **not** distributed atomic commit. Every touched
source gets `Committed`, `Failed`, `OutcomeUnknown`, or `NotAttempted`
in a structured report; commit stops at first failure, without pretending
to roll back earlier successful publications. Known successes advance
only their own view snapshots. A commit response marked outcome unknown
blocks further reads/writes on that view until caller reconstructs it
using individually reconciled actual source snapshots. No blind retry.
A conflict after preflight is still possible; publication CAS catches it.

Tests exercise real LocalStore backends with independent byte oracles,
immutable old snapshots, disjoint same-chunk layer coalescing, repeated
strided reads after writes, stale preflight and capacity rejection, and
fault-injected responses on actual local storage: failed stage with zero
manifest changes, second-source CAS conflict with first committed and
third not attempted, and second-source actual commit with lost response
and explicit reconciliation requirement. These are local storage
behavioral tests, not a claim of atomic multi-store distributed writes.
