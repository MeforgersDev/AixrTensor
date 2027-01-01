# W23 native asynchronous optimizer offload

The CPU optimizer worker owns independent layer shards and serializes
all updates and migration commands on a bounded nonblocking submission
queue. A request carries an expected step; stale requests, duplicate
registration and malformed/oversized gradients are rejected. The
worker computes AdamW on locally owned parameters, first and second
moments. Nonfinite inputs/candidates cannot publish a new generation.

The host tier stores all three local vectors. File-tier state retains
only its generation path, size and step in the worker, reads and checks
the original file when needed, then syncs an immutable new generation
before publishing the new in-memory reference. Migration actually moves
the persistent owner between tiers. The file format includes shard
geometry, optimizer hyperparameters and step, exact lengths and an FNV
checksum; reopening a synced generation after worker shutdown is tested.
File generations are retained rather than silently reclaimed; their
cumulative byte reservations, including potential partial-failure files,
are bounded by the configured file cap. Host cap counts only persistent
vector capacity, not transient worker scratch or client-owned receipts.
Workspace is bounded indirectly by max-layer-elements and queue depth.
A ticket is single-consumption; dropping a receipt never interrupts
an already accepted update, so explicit read reconciles the latest step.

Test: two independent six-element rank shards, 12 updates each, host
and actual file-backed variants compared against an independent scalar
AdamW oracle. Migrate File→Host→File during training, verify moment
values and equal results, reject stale versions and nonfinite input.
216 scalar comparisons, 24 updates, ten actual 248-byte immutable
files (2,480 written bytes and 4,960 read bytes). Verify latest file
after worker shutdown; modified bytes reject. File/host cap failure
preserves the prior generation, and existing directory is not reused.

TRX03 bounded CPU host/file implementation: native asynchronous worker,
real durable files, ownership and checked updates. Remaining: integrating
offload into the distributed FSDP step with rank-wide commit/rollback,
pinned host memory/GPU DMA, direct NVMe and asynchronous overlap evidence,
automatic eviction/prefetch policies, restart manifest, multi-layer
checkpoint atomicity, hostile file authentication. The file tier is
filesystem I/O; no physical NVMe claim.
