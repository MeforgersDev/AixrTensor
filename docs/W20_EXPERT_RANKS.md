# Native CPU expert placement, targeted token scatter and weighted gather

`aixr_collective::execute_expert_parallel` executes independent logical CPU
rank threads. Input is a rank-local F32 token tensor, exact ordered routes
per token and an owned map of gate/up/down tensors for locally resident
expert replicas. Global topology validation resolves each expert/replica
to one owner; a repeated placement, missing expert, nonlocal weight
registration or bitwise-inconsistent replica is rejected. Each expert may
have its own intermediate width. Explicit replica selection is supported;
automatic routing prefers an available local replica, then deterministic
lowest assigned replica load and rank/replica tie order. A saturated local
replica redirects to a valid remote replica or produces an explicit error.
Duplicate logical expert routes, empty groups for nonempty tokens, malformed
weight shapes, nonfinite/negative routing probabilities and checked budget
overflow are rejected. Zero-token ranks and completely empty batches are
valid.

The actual dispatcher packs source rows into per-direction owned F32
tensors, sends them via `PeerRank::try_send`, and receives exact FIFO
metadata at the expert owner. Only that owner has the concrete expert
weight map. Native grouped projection is weight-major across the assigned
ragged tokens. It uses F64 scalar accumulation, stable SiLU, elementwise
gate/up multiplication and down projection. Each route output is narrowed
to F32 before origin gather; probability multiplication and ordered
summation use F64, then a final F32 output. Explicit routing weights are not
renormalized. A second directional scatter returns expert outputs to their
original source and local token position; the final gather restores original
route order. This is actual targeted point-to-point rank transport, not a
replicated all-gather or execution of all weights on every rank.

Limits preflight token counts, distinct placements, maximum routes per token
and replica, aggregate weight backing, workspace byte bound, actual dot
term bound, and mailbox direction/message/backing capacity. The workspace
bound excludes actual allocator metadata and is not RSS. Independent worker
threads take ownership of their own input and expert tensors; only route
metadata is shared. Send receipts are waited on, rank handles live through
completion, and pending messages/bytes must be zero before result publication.
A failure cancels remaining directions, reports causal worker error before
peer cancellation and publishes no partial success. Existing PeerGroup rank
drop, timeout and mismatch checks are retained.

**Scope:** CPU same-process actual native rank transport. The worker threads
move immutable tensor ownership; they do not claim a network copy. TCP
loopback collectives remain separate, not used as a substitute for targeted
MoE all-to-all, and no physical accelerator or distributed network
performance is claimed.

## Source-backed comparison

Read vLLM [`3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373`](https://github.com/vllm-project/vllm/tree/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373),
Apache-2.0 license SHA-256
`c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`.
File `vllm/model_executor/layers/fused_moe/layer.py` SHA-256
`a37cd5f076a7da2220ae8ab3d8f4b6e8021f7ce6ae52355ee22121b933a21f66`:
`FusedMoEFactory:95` receives global expert and top-K geometry, constructs
the expert map manager at 310, uses local expert count at 397, and passes
the map into routed experts at 456. This independently authored native Rust
implementation uses explicit replica topology, checked rank-local weights,
targeted token scatter and inverse weighted gather. No source was copied.
Its measured mathematical oracle is an independent scalar single-provider
reference, not an actual vLLM execution.

## Reproducible qualification

```sh
cargo test --locked -p aixr-collective --test expert -- --nocapture
cargo test --locked -p aixr-collective -- --nocapture
cargo clippy --locked -p aixr-collective --all-targets -- -D warnings
```

36 four-rank concrete workloads across varying widths, token counts, mixed
local/remote routes, unequal expert intermediate dimensions and zero-token
ranks: 2,366 independent scalar FFN/gather comparisons (absolute error
less than 2e-7), 540 actual targeted tensor transfers, 27,744 payload bytes
reported by the executing ranks, 800 B observed peak pending mailbox
backing, 180 actual expert groups, 63,942 actual projection dot terms, and
13,608 scalar weight loads. All message and backing counters returned to
zero. Exact direction cardinalities and per-rank input/output bytes were
checked against the assigned route records. Explicit remote replica,
empty input, duplicate route, invalid weight, duplicate placement,
inconsistent replica, absent rank-local weight, per-replica capacity,
workspace and mailbox pressure were tested. The capacity-redirection
case fills the local replica and routes the next token to the specified
remote copy, with exact 16-byte directional input and output. An actual
finite extreme-weight expert overflows on narrowing output; the worker
returns NonFinite and cancels other ranks with no published partial result.

**MX06 bounded CPU/rank completion:** actual expert-local placement and
replica ownership, native grouped FFN, targeted token scatter/gather with
explicit route order and weights, bounded route validation, independent
single-provider comparison and rank failure. Accelerator transport and
multi-process network expert dispatch remain independent requirements.
