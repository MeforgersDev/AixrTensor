# W24 elastic FSDP rank recovery and ambiguous commit

The native `aixr_collective::elastic_checkpoint` protocol publishes an
immutable local generation only after actual OS ranks agree on identical
model geometry, optimizer configuration and step, sampler state,
dataset identity and counter-based RNG state. Every rank writes and
syncs only its own parameter and AdamW moment shard. Rank zero checks
all rank payload digests, constructs the FSDP manifest, re-reads the
actual files with the streaming FSDP loader, and syncs the manifest and
cursor. A no-replace hard link into the checkpoint root is the commit
point, followed by a directory sync. A later group broadcast is only an
acknowledgement, not the commit point. Generation and attempt IDs are
distinct; incomplete attempts remain invisible. A trusted supervisor
must select strictly increasing generations and not start unrelated
concurrent branches. The latest commit marker binds its exact manifest
and cursor checksums. A corrupt latest generation is rejected rather
than silently falling back and duplicating already committed samples.

A caller must discard speculative in-memory state after a failed
publication and recover the last durable generation, including
parameter shards, AdamW first/second moments, step, sampler epoch,
cursor, seed, exact order checksum, dataset identity, and RNG key and
counter. It can create a new process group with a different world size;
the existing native streaming loader retains only the target ownership
range rather than reconstructing a full old-world optimizer replica.
Dataset content itself remains the responsibility of the caller.
This is bounded single-layer training on a trusted local filesystem
with hard links and directory sync (Unix-qualified); no multi-layer
checkpoint, GPU, cross-host store, Windows durability or actual power
loss qualification. Checksums are not authentication. Durable storage
faults are reported to the caller; process restart orchestration is
the supervisor's responsibility.

Scoped test: `cargo test --locked -p aixr-collective --test elastic_checkpoint -- --nocapture`.

Seven actual process groups (worlds 2,3,4,3,4,2,1; 19 independent
OS rank processes) cover successful epoch 1, failed rank write attempt,
failed root before commit, successful retry of epoch 2, root exit
after durable epoch 3 but before acknowledgement, then continued epochs
4 and 5. Three child processes terminate abruptly with exit code 77.
The former committed generation survives both pre-commit failures;
the committed generation is discovered despite a failed collective ACK.
The final epoch is loaded at all ranks of worlds 1,2,3,4,9. Actual
state and every sampler/RNG field are bit-identical to an independent
serial AdamW oracle using exact dyadic stochastic sample derivatives.
13 parameters and 26 moments are checked per full generation; the
final five world-size restores yield 195 exact parameter/moment
comparisons. Per-rank checks before/after each attempted update and ambiguous recovery produce 741 total exact parameter/moment comparisons, with
retried batches and reshards. A
one-byte corruption in the latest committed rank payload rejects
recovery, with no rollback.

Conceptual reference: PyTorch BSD-style pinned
[elastic agent](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/distributed/elastic/agent/server/api.py)
restart semantics and
[distributed checkpoint planner](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/distributed/checkpoint/default_planner.py).
No vendor code or external runtime equivalence claim. TRX08's bounded
rank-restart and ambiguous-commit acceptance is covered; generalized
elastic training, all-layer state/scaler and remote durable storage
remain separate. The epoch protocol is substantial TRX07 progress, not
an unrestricted checkpoint claim.
