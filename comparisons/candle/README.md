# Optional actual Candle CPU comparator

Not a member or dependency of the native runtime workspace. The script
downloads the exact Candle source revision into an ignored cache directory, checks
the revision and clean state, and builds the independently authored comparison in a separate workspace
with the pinned dependency lock. No upstream implementation is committed
to this repository. The referenced code is MIT OR Apache-2.0.

```sh
sh comparisons/candle/run.sh
sh comparisons/candle/run.sh --benchmark
```

Inputs: finite deterministic dyadic samples; 12 rectangular shapes, each
contiguous and transposed, each F32/F64 (48 cases). Both actual engines
execute matmul, broadcast bias and ReLU, and stable row softmax. Native
optimized fused bias/ReLU is also compared. Separately implemented F64
dot-product and stable softmax formulas check both engines. F32 tolerance
abs=3e-5 + 2e-5×abs(reference), F64 abs=1e-11 + 1e-11×abs(reference).
This scope does not establish arbitrary special-value, model or GPU parity.

## Historical run (nine-sample version)

Pinned Candle `e3e84bdddd7166561f862054a54a82fa49bde1b8`, actually compiled
and executed on an AMD EPYC 9V74 shared host. 48/48 cases passed,
maximum absolute difference vs Candle **5.483627319336e-6** and vs independent
F64 oracle **9.536743164062e-6** (aggregated across F32/F64 and operations).

Same-process, warm timing, median of nine rotated-order samples, two
warmups, input allocation excluded and output allocation included. Explicit
one thread for optimized AixrTensor and Candle; original native core is
single-threaded. Shared-host contention remains possible. No p95 claim
from these nine samples.

| dtype | M×K×N | Native core ms | Optimized ms | Candle ms |
|---|---:|---:|---:|---:|
| F32 | 192×192×192 | 3.433686 | 0.522468 | 0.227623 |
| F32 | 257×251×259 | 10.163879 | 1.447813 | 0.602969 |
| F64 | 192×192×192 | 3.995743 | 1.104835 | 0.466313 |
| F64 | 257×251×259 | 23.586832 | 7.172220 | 2.282911 |

Candle was approximately 2.3–3.1 times faster than the optimized path on
these measured cases. No performance parity claim. This identifies a useful
optimization gate: packed/tiled microkernels and reduced memory traffic,
then rerun with the same inputs and numeric tolerances.

## Current benchmark protocol

The current driver independently verifies all three exact timed inputs and
their matching F64 oracle before timing. It runs five warmups and 31
rotated-order samples, reports median and nearest-rank p95, preserves raw
nanoseconds, and prints logical input/output payload bytes (not peak
allocator bytes). All timings are single-host CPU, with no accelerator
transfer. The historical nine-sample run above is retained only for
context and does not use this updated protocol.

Updated W14 measured run on AMD EPYC 9V74 shared Linux x86-64 host:
48/48 cases passed, max absolute vs Candle 5.483627319336e-6,
and vs independent oracle 9.536743164062e-6. All four specifically timed
products matched Candle exactly at output precision and independently
qualified before timing. Full [31-sample observations](../results/w14-candle.txt)
record median/p95 (ms), e.g. F32 257×251×259 native core 9.430/17.328,
optimized 1.485/5.327, Candle 0.497/1.907. Optimization remains required;
this controlled measurement does not establish performance equivalence.
