# Native persistent resident tuning cache (W20)

## Source comparison

Triton MIT, pinned `8a02dd2bb279e456e8e9e451ce34f8ec9ea0cef0`,
`python/triton/runtime/autotuner.py` SHA-256
`5346a348a028594453835507358c808fa372d7dc8e43de3bd455a373dd4986af`.
`Autotuner.check_disk_cache` (190–227) derives a SHA key from implementation,
backend identity, environment, problem and candidates; the pre/post hooks
(65–98) reset and restore mutable tensor state. Top-level MIT LICENSE SHA-256
`92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946`.
This is a source-behavior comparison, not Triton runtime performance parity.

Aixr's independent Rust `PersistentResidentTuner::select` uses an exact
executable SHA, implementation source digest, OS/architecture, actual
CPU capabilities and stable Linux CPU/microcode/affinity/kernel fields
(where exposed), explicit caller scheduler/environment revision, shape,
dtype/layout revision, kernel, tile and all tuning limits. A driver/library
or power/placement policy not discoverable by this CPU-only route belongs
in the explicit context. Same-directory hard-link atomic no-replace
publication follows file sync, with directory sync on Unix. Record is
bounded to 64 KiB, canonical SHA-256 checked, and candidate membership,
order, counts, median/p95, selected policy, checked scalar term budget
and scratch bounds are independently revalidated. Corruption is an error,
not an apparently successful cache hit; the app owns cleanup of corrupt
or obsolete files and the cache directory. No arbitrary code or pointer
serialization. A digest is not authentication against malicious writers.

All six candidate kernels receive the same immutable input and retained
RHS; the only mutable output workspace is restored to the same poison
pattern before every qualification, warmup and timed trial. Each output
matches the independent scalar-order oracle (NaN category permitted).
The reset happens before the clock starts. A disk hit executes no tuning
trials, but the normal kernel continues to validate the requested inputs.
A concurrent winner is installed exactly once; competing measurements
cannot overwrite that record.

## Native verification

`cargo test --locked -p aixr-cpu-opt --test persistent_tune -- --nocapture`
passes four test cases, including an actual child process reading the
measured record with the identical executable. The same executable
reconstructs and executes the chosen native kernel on 133 outputs in
the child. Separate caller environment, sample configuration, M/K/N each
produce distinct new measured records. Six concurrent threads publish
one complete record, all use the same key, no temporary file survives.
Malformed, truncated, oversized and altered-checksum records reject.
Context change, cancelled request and out-of-bounds tile checked.
1,760 independently accumulated F32 output positions across these
calls are compared bit for bit. Existing six resident W16 test cases
also pass, including 68,544 strict blocked and 14,700 packed Q comparisons.
Strict Clippy for CPU crate all targets passed. No claimed persistent GPU
tuning or actual Windows durable-filesystem validation, and no claimed
performance gain from a selected algorithm beyond the recorded local
candidate timings. This closes X06's bounded CPU measured-cache acceptance.

The final native unit gate also validates eight semantically contradictory
records with correctly recomputed integrity digests: altered device,
driver/environment, implementation, median, winner, sample count, scratch
and work bound. All reject. The final CPU focused total includes four
library and four persistent-cache integration tests, plus six previous
resident tests.
