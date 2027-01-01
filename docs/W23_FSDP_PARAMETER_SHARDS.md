# W23 native CPU fully sharded parameter lifetime and checkpoints

This bounded layer primitive keeps only the actual contiguous parameter
shard and its two AdamW moment shards persistently resident on each
rank. A temporary full parameter lease is produced by native TCP
allgather and scoped to a caller operation (forward or recomputed
backward). The caller supplies its local gradient sum and sample
count. Reduce-scatter produces only the rank's owned mean gradient,
followed by a global candidate-finite vote. Successful updates modify
only the shard and moments, without a replicated updated parameter.
Empty and nonfinite batches do not change optimizer state. Rank and
layer metadata, configuration and step are collectively matched.

Native tests execute 9 independent OS rank child processes, with worlds
2, 3 and 4, 12 updates for each of two layer sizes (17 and 2 elements,
including empty shards), with an independent scalar AdamW oracle.
Each rank gathers the layer transiently and validates all parameters.
Transport reports 198 generations per world, and respectively 42,272,
62,832 and 84,544 bytes sent and received. Local persistent numerical
capacity is 24 bytes per owned element; temporary gather and workspace
are separately reported. No physical GPU claims.

Checkpoint APIs accept exact old-world coverage, validate finite values
and identical layer metadata, reject duplicate/missing ranks, and
reshard by overlap. Local durable checkpoint writes each rank's file,
syncs it, then publishes a checksummed manifest by rename. Restore
streams each original payload without constructing a full replica.
A manifest or payload corruption and incomplete publication are
rejected; existing checkpoint directories are not overwritten. Tests
verify 3→1/2/4/9 rank durable roundtrips and multiple in-memory world
size combinations. Checksums are accidental-corruption detection, not
authentication against hostile writers.

Scope: layer-level bounded CPU runtime, not automatic wrapping of an
arbitrary full LLM; caller invokes layer gathers and computes backward,
no multi-layer prefetch, tied parameter ownership, GPU or cross-host
qualification. Checkpoint handles one layer's optimizer state;
distributed rank-local publication, multi-layer atomic epoch manifest,
dataset/scaler/RNG state and real process-kill recovery remain open.
Thus TRX02 and TRX07 are substantial verified subsets rather than
unrestricted closure.
