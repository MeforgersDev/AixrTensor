# Expanded W19 source audit

This extends the bounded comparison at W18; it does not retroactively change the frozen W15 engineering index or its 50% milestone. The references below are actual pinned repository files, not copied implementation. The new entries are OPEN until independently implemented and tested, and they are not a claim of exhaustive competitor equivalence.

## New primary references

- [jax-ml/jax](https://github.com/jax-ml/jax/tree/a910e9f3ebccc0e33b30e6c26f329f664b5b221f) — `a910e9f3ebccc0e33b30e6c26f329f664b5b221f`, Apache-2.0.
- [ml-explore/mlx](https://github.com/ml-explore/mlx/tree/dc57a4699930bb992b7add01b652207a27971dea) — `dc57a4699930bb992b7add01b652207a27971dea`, MIT.
- [tinygrad/tinygrad](https://github.com/tinygrad/tinygrad/tree/53d86955bf2ba6817a24377a324af66d3ea4225e) — `53d86955bf2ba6817a24377a324af66d3ea4225e`, MIT.
- [vllm-project/vllm](https://github.com/vllm-project/vllm/tree/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373) — `3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373`, Apache-2.0.
- [iree-org/iree](https://github.com/iree-org/iree/tree/07c56e2c0c88bc93d6a7b182413cd7cb2501d98b) — `07c56e2c0c88bc93d6a7b182413cd7cb2501d98b`, Apache-2.0 WITH LLVM-exception.
- [triton-lang/triton](https://github.com/triton-lang/triton/tree/8a02dd2bb279e456e8e9e451ce34f8ec9ea0cef0) — `8a02dd2bb279e456e8e9e451ce34f8ec9ea0cef0`, MIT (top-level license).
- [google/tensorstore](https://github.com/google/tensorstore/tree/d40d3996aba8e2d1e8235bc03e3b3a17ae7fa0f9) — `d40d3996aba8e2d1e8235bc03e3b3a17ae7fa0f9`, Apache-2.0 (project sources; bundled components separately licensed).

## Additional acceptance rows

Relative weights are M=3, L=8, XL=20 (engineering complexity, not hours). The separate expansion index contains 14 rows / 208 points.

| ID | Priority / points | Capability |
|---|---|---|
| X01 | P0 / 20 | Native graph-wide vectorizing transform (vmap) with mapped/unmapped axes and primitive batching rules |
| X02 | P1 / 8 | Registered custom differentiation and batching rules for user-defined native primitives |
| X03 | P1 / 8 | Optional functional per-lane error values in transformed/batched graphs |
| X04 | P0 / 20 | Portable versioned compiled artifact with capability/signature/effect metadata and independent load validation |
| X05 | P1 / 20 | Native recorded command replay with late-bound tensor bindings |
| X06 | P1 / 8 | Persistent measured tuning-result cache with implementation+device+environment invalidation |
| X07 | P1 / 20 | Native dynamic kernel specialization lifecycle and content-addressed executable reuse |
| X08 | P1 / 8 | Native operation-level device timestamp/correlation profiling |
| X09 | P0 / 20 | Continuous native ragged batching including chunked prefill and mixed decode |
| X10 | P1 / 20 | Pressure-aware request preemption, resume and actual KV pool admission |
| X11 | P1 / 8 | Partially materialized prefix cache blocks and eviction policy observability |
| X12 | P1 / 20 | Chunked out-of-core multidimensional array storage with index-space transforms |
| X13 | P2 / 20 | Transactional multi-chunk storage commit/abort with generation conflict checks |
| X14 | P2 / 8 | Resizable sparse chunk metadata and bounded storage statistics |

Each entry records existing bounded implementation, exact reference file/function/commit/hash and explicit acceptance in [machine-readable expansion](expansion-w19.json).

Priority order: automatic batching and native continuous scheduler first, checked portable artifacts, then profiling, persistent tuning/executable lifecycle, pressure-aware generation and out-of-core tensor storage. Further hardware and architecture-specific gaps remain in the original [qualification record](qualification.json). No external performance equivalence or physical GPU qualification is inferred from this source audit.

The [consolidated expanded qualification](expanded-qualification-w19.json) adds deeper pinned comparator rows from the technical reports and deduplicates three overlapping proposals against X02/X04/X05. It records 41 distinct new rows / 553 points, with three bounded native acceptances (26 points) and 38 remaining rows (527 points), without changing the original W15 denominator.
