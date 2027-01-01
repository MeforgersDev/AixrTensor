# W24: immutable eager writes and saved activation leases

## Source-backed design comparison

PyTorch v2.8.0, BSD-style license, pinned
[ba56102387ef21a3b04b357e5b183d48f0afefc7](https://github.com/pytorch/pytorch/tree/ba56102387ef21a3b04b357e5b183d48f0afefc7).
We inspected the actual source:
- [FunctionalTensorWrapper.cpp](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/FunctionalTensorWrapper.cpp#L160):
  `commit_update`, `replace_`, `sync_`, `regenerate_from_base` maintain
  alias views when a base changes, so stale aliases can be synchronized.
- [saved_variable.cpp](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/torch/csrc/autograd/saved_variable.cpp#L127):
  `SavedVariable::unpack`, `register_hooks`, `call_pack_hook` and
  `call_unpack_hook` establish the saved-value hook boundary.

Implementation here is first-party Rust and different from PyTorch's
dispatcher, wrapper and hook mechanisms. No third-party code copied. Actual
PyTorch runtime parity has not been claimed.

## A-C06

`aixr_core::functionalize::execute` interprets native eager instructions with
immutable value roots and affine alias descriptors. No caller provides
storage-version annotations. Copy/update creates a functional replacement base,
publishes one monotonically increasing root version, and regenerates later
alias reads from it without rewriting prior snapshots. Supported views:
positive-step slices, permutations/transposes, contiguous reshape, broadcasts.
Binary operations use real CPU F32/F64 kernels. Source aliases always read
the pre-update base; internal destination overlap rejects rather than choosing
arbitrary last-write-wins. Inputs are independent roots by contract, even if
caller Tensor handles share backing. Explicit Snapshot records earlier values.
Whole execution is transactional to caller, including later instruction
failure. Work, extent, number of values, and logical retained backing are
bounded. The backing is copy-on-write at the whole-base granularity, not an
optimal physical allocator; no GPU or implicit interception of arbitrary
native calls.

Native tests independently assemble transposed and sliced reference arrays,
check 42 shape pairs (3,699 exact scalar outputs), two successive write
versions, copied byte accounting, overlap between source/dest, and unchanged
original storage after late error. F32 overlap case verifies pre-write source
reading. No negative-stride public core view support.

## A-C07

`GraphGrad::backward_offloaded` runs the static native graph with bounded
saved RAM/disk leases. Each saved activation is kept in RAM only within the
conservative backing charge, otherwise exact logical IEEE bytes go to an
exclusive new file inside a private session directory. The stored trusted
layout metadata is used to reconstruct the original shape/strides/offset
with holes zeroed and repeated addresses checked bitwise. The returned Tensor
is an independent backing; internal graph operations are logical-indexed,
not physical storage inspection. Disk length and payload checksum checked.
Checksum is accidental-corruption detection, not authentication.

Backward unpacks only a node's unique operands and invokes the existing
native Tape VJP, reconstructing the local primal, not replaying ancestor
subgraphs. Multi-output seeded gradients accumulate; disconnected parameters
remain None. No Python or external runtime. Configurable saved-RAM, disk,
transfer, simultaneous operand backing and native tape working caps and lease
count; cooperative cancellation at node and I/O chunk boundaries.
Session directory removed by RAII on normal success, error or cancellation.
No power-loss recovery, asynchronous DMA, global allocator/RSS cap,
physical GPU, or public untrusted-directory use. Operand and tape backing
metrics exclude temporary operator/serialization scratch, gradient backing,
metadata; disk counters are actual payload bytes and RAM counters are
conservative charged backing.

Focused commands:
```sh
cargo test --locked -p aixr-core --test functionalize -- --nocapture
cargo test --locked -p aixr-graph-grad --test rematerialized disk_and_hybrid_activation_leases_native_backward -- --nocapture
cargo test --locked -p aixr-graph-grad --test rematerialized offloaded_noncontiguous_graph_vjp_matches_independent_scatter_gradient -- --nocapture
cargo test --locked -p aixr-graph-grad --lib transposed_sliced_leases_preserve_layout_and_token_corruption_is_rejected -- --nocapture
```
Full-workspace qualification intentionally deferred.

Observed branching dense F64 graph with two output seeds: 90 gradient
components compared with native store-all gradient (relative tolerance 1e-13)
and independent central differences (relative tolerance 1e-8), across all-disk,
hybrid and all-RAM policies. Each policy ran 50 native reverse node tapes and
129 unpack calls. Peak observed node working backing 696 bytes. All-disk
32 leases: written 6,304 bytes, read 24,104 bytes. Hybrid 1,024-byte RAM cap:
9 RAM leases charged 968 bytes, 23 disk leases written 5,336 bytes/read
15,776 bytes. All RAM: 32 leases charged 6,304 bytes, zero disk transfers.
All three clean up; transfer-cap and working-cap failures and pre-cancellation
also clean up without publication.

Additional 24 actual noncontiguous F32 graph cases: 486 bit-exact independent
slice-scatter and broadcast-reduction gradients. Internal lease test restores
a transposed/strided F32 value and repeated negative-zero F64 view, rejects
altered on-disk bytes, honors cancellation and removes the lease directory.
