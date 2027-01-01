# W20 — persistent execution, actual model and interoperability qualification

Base: W19 `b60d4e31ac9e3a267a5a543e90970067f3dfa03e`.
The implementation is original native Rust/C/GLSL; the only imported
IQ wire codebooks are immutable MIT-licensed numerical format constants,
with notices retained and excluded from source line counts. No weights,
reference-runtime source or Python runtime/build/test dependency is
included. External fixtures and native reference libraries are pinned
optional conformance inputs.

## Implemented units and concrete evidence

| Unit | Actual native execution / comparison | Evidence |
|---|---|---|
| Pretrained model and quantization | Two unmodified, licensed pretrained TinyStories GGUFs, 910,336 dense/compact actual reference logit comparisons across full/step inputs, max absolute 7.3433e-5; exact argmax and native dense/compact bit parity. Seven remaining IQ wire formats, 243,712 bit-exact GGML decoded scalars, 504 independent F64 direct products, actual model strict decoded and same-packed comparisons | [IQ/pretrained/tokenizer](W20_NATIVE_IQ_PRETRAINED.md) |
| Actual tokenization and chat | Four actual pinned vocabularies, 4,800 token sequences / 56,008 ordered IDs, 362,449 exact pieces and 4,800 reconstructed sequences. Six closed chat grammars and actual same-input native reference 480 byte prompts / 53,240 bytes, 960 token sequences / 70,032 IDs | [Tokenizer](W20_NATIVE_IQ_PRETRAINED.md), [chat](W20_NATIVE_CHAT.md) |
| Native hybrid sequence state | Independent causal convolution, input-conditioned SSM and attention; 7,358 F64-oracle model logits, exact full/step/branch/checkpoint; linked GGML SSM 10,584 values across 64 cases; recurrent fixed 288B vs growing actual paged KV | [Hybrid](W20_HYBRID_STATE.md) |
| Continuous native decoding | Actual ragged chunked prefill/decode, pressure preemption and recomputation, partial prefix COW; 72 independently reconstructed request histories, 140 emitted tokens and 54,908 exact logits. Same-input grouped projection count 384→48, weight decodes 741,888→92,736 | [Continuous](W20_CONTINUOUS_NATIVE.md) |
| Expert rank placement | 36 four-rank native CPU workloads, 2,366 independent scalar outputs, 540 directed tensor transfers / 27,744 payload bytes; explicit replica/local capacity and failure semantics, no physical collective claim | [Expert ranks](W20_EXPERT_RANKS.md) |
| Compiler / typed regions | Native CPU reverse vmap, registered primal/JVP/VJP/batch tuples, actual fresh-process portable artifact/registered symbol relocation, native resident strict F32 arithmetic/reductions/matmul. Actual software Vulkan 136 exact gradient scalars +17 primal tolerance, 209 exact matrix VJP, 70 exact custom rule outputs, 225 exact fresh-context artifact values; CPU analytic/FD checks and input guards. Actual same-file ORT coverage extends to 111 native cases/1,264 exact values, nine unsupported native cases preflight reject; separate mixed-provider ORT 228 exact values | [Transforms/artifacts](W20_NATIVE_TRANSFORMS_AND_ARTIFACTS.md), [typed coverage](W20_TYPED_GPU_COVERAGE.json) |
| Dialect legalization | Native CPU independently typed call/if/loop legalization and competing checked patterns, rollback after partial candidate construction; 6,300 exact output scalars, 980 real native graph/cast invocations, 65,536 U8 wrapping sums | [Dialect](W20_DIALECT_LEGALIZATION.md) |
| Chunked native storage | Independent dense oracle, 904 operations/27,833 exact read scalars; transactional multi-file manifest, sparse/resize typed storage, 15 focused tests and actual six process exits at publication boundaries (three old and three new snapshots); six concurrent writers, one winner and five conflicts, bounded integrity/cleanup | [Chunked storage](W20_CHUNKED_STORAGE.md) |
| CPU persistent autotuning | Actual correctness-gated candidates, independent subprocess reload keyed to executable/device/config, atomically published checked record, output state restored for each trial, 1,760 bit-exact independent outputs and semantic corruption guards | [Persistent tuning](W20_PERSISTENT_TUNING.md) |
| Native device telemetry | Actual software device sync timestamps, allocation names/generation/ownership and priority pNext, actual driver cache persisted/reopened (32-byte header only), 48 real address command replays with 27,536 exact checks and no payload copy. General decoder replay remains open. Directed transfer probe 209,664 exact words; no physical P2P or speed claim | [Device](W20_NATIVE_DEVICE.md), [probe](W20_TRANSFER_PROBE.md) |
| External native ABI | Retained writable producer ownership, actual managed in-flight request ports, mixed scalar/tensor/byte call, scoped loan, loader epoch with 16 real unload/reloads; 34,816 zero-copy typed payload checks, 128 actual C managed requests, actual Linux C and sanitizer. Independent raw Vulkan foreign device external FD + real fence/release/acquire, 17,298 exact scalars, no staged handoff bytes | [Native ABI](W20_NATIVE_ABI_PORTS.md), [foreign Vulkan](W20_FOREIGN_VULKAN.md) |

All comparisons above retain their bounded dtype/model/device/fixture
scope. Independent F64 oracles and native external references are labeled
separately. The actual native software adapter is Mesa llvmpipe, not a
physical GPU.

## Integrated gates

- 1,109 default and 1,160 all-feature regular tests; 238 actual software Vulkan tests (150 backend, 28 graph, 20 typed graph, 17 runtime, 18 pipeline, 3 model, 2 training); 29 SPIR-V modules.
- 63 distinct integrated gates passed: strict formatting, default/all feature Clippy, Windows GNU cross-target strict Clippy, full release, real C callers and actual native ORT, GGML, llama.cpp, LAPACK, and official DLPack reference paths. New dedicated chat/model/vocab/IQ/SSM/probe reference gates passed.
- 70 actual instrumented Rust ASan tests and actual native C ASan/UBSan passed separately; LSan NOT_RUN due ptrace restriction. Windows hosted C/PE remains pending; physical GPU NOT_RUN.
- 233,841 raw Rust/GLSL native source/test lines (152,047 non-test-file and 81,794 test-file), approximately 222,850 nonblank/noncomment-prefix lines, 5,918 additional C/header lines, no Python files. Numeric codebook blobs and docs are excluded. No universal performance claim.

## Acceptance audit

W15 denominator remains frozen at 131 initially open rows / 1,354
relative engineering points, not measured hours or a percentage of all
other frameworks. The separately extended W19 catalog remains at 41
distinct rows / 553 points. No new denominator was added to count the
same capability twice. Actual results and remaining gates:

**Frozen first index:** W20 adds 4 accepted rows / 68 points (M01,M09,M11,G22). Cumulative 119/131, 1184/1,354 = 87.44% of the initial open weighted index. 12 rows / 170 points remain: G11, G12, G27, G28, C07, D03, D10, D12, D17, GF14, DL04, DL07. See [qualification](competitive-audit/qualification.json).

**Expanded index:** 23 new bounded complete rows / 287 points. Cumulative 26/41, 313/553. 15 rows / 240 points remain: X03, X05, X07, PVD01, PVD02, PVD04, PVD05, NX-COMP-03, NX-COMP-04, NX-COMP-05, MX01, MX03, MX04, GPU-X01, GPU-X02. X05 is partial, not credited. See [W20 expanded qualification](competitive-audit/expanded-qualification-w20.json).

Combined 27 separate remaining acceptance entries. Minimum 300,000 meaningful native-line goal: 77,150 more; this is a lower goal and not a reason to add filler or stop after reaching a line count.

The kernel/library remains a development branch, not a claimed
production replacement for every reference runtime. In particular
physical multi-GPU routing and collectives, full provider/type/ISA
qualification, actual Windows cross-ABI completion, physical foreign
accelerator interchange, and the remaining expanded engineering gates
are separate. The physical transfer probe is executable and requires
explicit device UUIDs; no physical server was accessed.
