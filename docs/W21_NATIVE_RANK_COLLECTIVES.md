# W21 resident native rank-group collectives

Source comparison: NVIDIA NCCL pinned
`351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/collectives.cc`,
SHA-256 `ec1ab0d268cad919bbb368f1ab5275cfac3e19d60ae403aa4bdf458a107d6d6d`.
`ncclAllReduceConfigImpl/ncclAllReduce` (192/206),
`ncclBroadcastConfigImpl/ncclBroadcast` (222/236),
`ncclReduceScatterConfigImpl/ncclReduceScatter` (320/334) establish
explicit count, datatype, communicator, root/operation and stream
contracts. NCCL is Apache-2.0 with retained per-file BSD notices;
LICENSE.txt SHA-256
`c1f53beabe4dbf05bd87c00f7ca6084c0cb541c3f7bf8edab7913f266018b7be`.
The implementation is independently written Rust with native Vulkan
buffer operations. No NCCL runtime or CUDA kernel parity or P2P
throughput is claimed.

`NativeRankGroup` checks distinct logical context IDs, rank count,
ownership and exact input extents, duplicate/missing ranks, positive
reduce-scatter splits, transfer and dispatch caps, and conservative
logical live payload bounds before traffic. Rank arrival order never
changes the reduction order (0,1,...,N−1). Selecting a root changes only
the native execution context. All-reduce uses actual rank-to-root
transfer and native F32 shader add then broadcasts the resident sum.
Reduce-scatter directly reduces independently sized contiguous output
chunks at their destination ranks, using actual native local buffer
copies and native add. Broadcast returns the root's immutable resident
buffer and explicit other-rank copies. These are deterministic
reference-oriented native collective algorithms, not an optimized
NCCL ring/tree implementation.

Routes are explicit and noninterchangeable:

- **ExternalCompatible:** actual same physical-device/driver UUID,
  independent logical contexts, resident dedicated copy + OPAQUE_FD
  native external release/acquire and actual completed fences.
  No host payload copy or implicit fallback; reports the one
  resident export-compatible copy.
- **ExplicitHostStaged:** transport through host bytes only, with
  both directed legs accounted explicitly. Every arithmetic step
  remains actual destination Vulkan compute. This path can be used
  between separately selected physical devices but no such hardware
  was run here. Unsupported external routes reject rather than stage.

Cancellation checks gate each transfer/dispatch; all already executed
fences drain before dropping ownership, no partial outputs publish.
Original inputs remain immutable. Reports include actual compute
dispatch count, native local and inter-context copy bytes, external
or staged route, source/destination rank and range, native submissions
and host staging legs. Native logical budget is separate from physical
backing allocation and actual PCIe measurements.

## Actual native verification

Mesa llvmpipe LLVM19.1.7 SoftwareCpu:
- 48 actual two/three-distinct-logical-context cases, both routes,
  31,872 exact scalar outputs (including raw IEEE bitwise broadcast),
  88 actual native shader add dispatches verified against executor
  counters, 127,488 directed logical transfer bytes.
- Nonassociative F32 input [1e10, -1e10, 1] reduces in rank order and
  yields 1 independently of root. Duplicate rank/session, foreign
  context, invalid root/splits, transfer/dispatch caps and cancellation
  before submission cause unchanged traffic. Mid-operation cancellation
  drains the native work, retains immutable inputs and allows recovery.
- Actual native CLI two logical contexts, 257 elements: all-reduce
  514 exact scalars, reduce-scatter 257, broadcast 514. External
  route reports zero host payload bytes. No Vulkan validation VUID or
  synchronization hazard observed in native test logs.

```sh
cargo test --locked -p aixr-vulkan --test native_collective -- --ignored --test-threads=1 --nocapture
cargo run --locked --release -p aixr-vulkan --example native_rank_qualification -- \
  --uuid <actual-first-uuid> --uuid <actual-second-uuid> \
  --route host-staged --elements 4097
```

CLI defaults to actual distinct physical GPU UUIDs and physical-only
selection; `--allow-software` is required for actual software adapters
or repeated same-device UUIDs. The CLI prints actual driver and
individual directional transfer path. Physical multi-GPU collective
and physical transfer/queue qualification (G12/D17) remain explicitly
open. No user's physical server accessed, no physical speed claim.
