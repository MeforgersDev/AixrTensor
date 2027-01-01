# W22: native optimizer sharding and exact global data sampling

TRX01 (ZeRO-1/2 gradient and optimizer ownership) and TRX09 (deterministic
global sampler, uneven/empty rank join, sample-weighted updates and resume)
now have separate runnable CPU rank-process acceptance paths. This is
not a GPU throughput, asynchronous overlap, ZeRO-3/FSDP, distributed durable
checkpoint, or whole-model data-parallel integration claim.

## Source references and implementation boundary

The independently native implementation was informed by these pinned,
read-only upstream files (not runtime dependencies and not copied code):

| Upstream source | Relevant symbols | SHA-256 |
|---|---|---|
| [DeepSpeed stage_1_and_2.py](https://github.com/microsoft/DeepSpeed/blob/fa4f62f4f7a3661077dfed05e05ab8059f2ba52a/deepspeed/runtime/zero/stage_1_and_2.py), Apache-2.0 | initialize_gradient_partitioning_data_structures L1015; independent_gradient_partition_epilogue L1039; initialize_gradient_partition L1209; step L3225 | `69e9fdaf3ee0ee719678fad113c815427a0485594b29f2190a1f057f49736203` |
| [PyTorch DistributedSampler](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/utils/data/distributed.py), BSD | __iter__ L107; set_epoch L139 | `eecd72a5633082723e9c385f2e22039ca585384019e4bb085db7cc210a4a09e0` |

DeepSpeed implements general parameter-group optimization, hooks, gradient
partition/communication, accumulation and device-specific paths. Aixr's
new bounded interface takes an actual flattened replicated parameter vector
and each process's local summed gradient and sample count, with explicit
persistent AdamW ownership and actual network collectives. It executes
the sharded optimization algebra, rather than calling a Python implementation.
The sampler deliberately does not pad duplicated examples to make an epoch
evenly divisible by ranks: it has explicit empty participation and count
weighted optimization. This choice avoids counting padding samples as real
ones. It does not claim full behavioral equivalence to all DistributedSampler
options.

## Native ZeRO-1 and ZeRO-2

- `Partition` calculates bounded equal wire partitions with explicit zero
  tail padding, but allocated moments and reduced gradients contain only
  actual locally owned elements. Ranks whose partition is entirely padding
  allocate zero moments.
- ZeRO-1: native rank allreduce of the sample-count-normalized full gradient,
  then select local owned section. ZeRO-2: native reduce-scatter of the
  same gradient, so only an owned wire section is returned by the transport.
  Both retain only owned actual reduced gradients and local moments.
- Each rank independently performs explicit native AdamW on its own section,
  with exact step-dependent moment bias correction and decoupled decay.
  The preceding stable sharded global norm consensus optionally clips the
  actual distributed mean gradient. Only updated parameter shards are
  allgathered; neither Adam moment tensor is ever gathered.
- Before a rank-dependent collective, ranks agree configuration, shape,
  step, exact counts and a replica checksum, and vote bad local gradient
  metadata/nonfinite inputs and allocation failure. The weight checksum
  detects accidental mismatch, not cryptographic identity.
- A zero-work rank participates in collectives with zero contribution and
  valid global sample count. A universally empty batch does not advance
  optimizer state. Any nonfinite candidate submits a global skip vote before
  publication; no optimizer candidate is committed after a failed
  collective. Network/process failures **after** final consensus require
  external recovery, not claimed atomic across such failures.
- Every step reports local actual gradient section, global count, norm,
  stage-specific gradient receive geometry, parameter allgather geometry,
  actual owned moment and replicated parameter Vec capacities and a
  conservative local scratch scalar bound. Payload capacity is not
  estimated physical RSS or TCP wire-header bytes.

### Actual 2/3/4 process verification

The regular integration test launches separate executable native OS rank
processes for **both stages and 2/3/4 ranks**, six groups, 18 processes.
Each group completes 12 weighted AdamW updates on a 17-element parameter
vector with uneven final shard, ragged shuffled data from a 23-row
dataset, and two additional updates on a two-element model where 3/4-rank
groups have empty optimizer owners. Each rank independently compares
every replicated updated parameter and locally owned moments/gradients to
a full-vector scalar F64 oracle. **3,744 replicated parameter comparisons**
pass. Global clipping and actual sample counts agree every step; all
six groups have 125 actual collective generations.

| Stage | Physical OS ranks | Gradient receive F64/rank, main model | Local persistent Vec capacity bytes by rank | Actual collective payload bytes received by coordinator | Sent by coordinator |
|---|---:|---:|---|---:|---:|
| 1 | 2 | 18 | 288, 272 | 18,784 | 20,544 |
| 1 | 3 | 18 | 240, 240, 224 | 27,360 | 30,912 |
| 1 | 4 | 20 | 240, 240, 240, 192 | 36,992 | 42,944 |
| 2 | 2 | 9 | 288, 272 | 18,784 | 18,640 |
| 2 | 3 | 6 | 240, 240, 224 | 27,360 | 27,072 |
| 2 | 4 | 5 | 240, 240, 240, 192 | 36,992 | 36,512 |

The main model has precisely 34 global optimizer moment scalars distributed
among owners, versus 68/102/136 if independently replicated across
2/3/4 ranks. Physical allocated parameter Vec capacity includes checked
wire tail: 18/18/20 F64 values for 2/3/4 ranks, respectively. Actual
aggregate payload across all six groups is **166,272 received and 176,624
sent bytes**, including metadata/vote traffic, gradient operations and
updated parameter allgather. No optimizer moment allgather. The test
independently validates exact transport byte counts, not only algorithmic
estimates.

Actual adversarial tests cover all-empty batch, one NaN rank, invalid rank
gradient length, divergent replica checksum, mismatched ZeRO stage, and
finite gradient with overflow in Adam second moment. Every reject/skip
preserves weights, moments and step; the same group executes subsequent
valid operations. The algebra test uses a native synthetic convex loss;
this is not a claim of distributed training on the larger TinyStories
checkpoint or physical GPU collectives. ZeRO-3/FSDP parameter ownership,
gradient-ready overlap, tiered optimizer offload and durable distributed
checkpoints remain distinct.

## Deterministic sample ordering

`GlobalSampler` holds one bounded deterministic epoch permutation, using
native SplitMix64 with unbiased rejection sampling for shuffle choices.
`prepare(world)` returns a globally ordered batch and rank spans
partitioning only the actual IDs (no replicated padding). It does not
advance state. An identical seed, epoch, cursor and configuration produce
the same IDs independent of rank count. `commit` validates generation,
epoch order checksum, exact IDs and config; a stale/replayed plan is
rejected. The caller commits only when its globally agreed step succeeds.
The checkpoint describes config, epoch, cursor, committed step and a
checksum; restore checks cursor alignment, epoch/step relation, order
reconstruction and limits. This is sampler state only, not a complete
distributed model/optimizer checkpoint transaction.

The OS rank ZeRO tests exercise actual locally partitioned sample IDs,
exact global sample counts, weighted mean gradients (sum and count),
short final batches, and sampler restore after seven steps. The standalone
test additionally checks dataset sizes 1,2,3,5,7,11,23,100, global batches
1/3/8/25, shuffled and sequential modes, three epochs each, varying rank
count and resharded restore, rank weights, no duplicate or omitted sample,
stale commit and malformed checksum rejection. Partition geometry is
tested on every 1..99 elements × 1..15 ranks (1,485 combinations).

## Reproduce

```sh
cargo test --locked -p aixr-collective --test zero_adam -- --nocapture
cargo test --locked -p aixr-collective
cargo clippy --locked -p aixr-collective --all-targets -- -D warnings
```

`zero_rank_child` is an ignored helper that the normal integration test
launches in separate processes using an explicit local rank identity. The
normal test actually runs all 18 rank processes. No additional dependencies
or Python are required.
