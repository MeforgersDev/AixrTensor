# Additional model-runtime gaps from source inspection

These are new, distinct model feature obligations outside the frozen W15
index. They are **open** and not awarded any old acceptance points. Relative
complexity uses the existing S=1/M=3/L=8/XL=20 scale, not person-hours or
overall competitor parity. This complements, rather than duplicates, X09
continuous batching, X10 preemption and X11 partial-prefix work.

Source pins actually read: llama.cpp
`7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1` MIT
([repository](https://github.com/ggml-org/llama.cpp/tree/7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1));
vLLM `3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373` Apache-2.0
([repository](https://github.com/vllm-project/vllm/tree/3a5cc38a7b0b9ef7c17dc670ca186c3c651c1373));
Candle `e3e84bdddd7166561f862054a54a82fa49bde1b8` MIT OR Apache-2.0
([repository](https://github.com/huggingface/candle/tree/e3e84bdddd7166561f862054a54a82fa49bde1b8)).
Candle `candle-transformers/src/models/phi3.rs:77,153` and
`qwen2_moe.rs:226–332` confirm independent rotary/selected expert
family implementations; W19 actual native parity addresses a bounded
GGUF model profile, not all Candle model bindings.

| New ID | Effort / priority | Concrete missing structure and source | Acceptance to close; not merely an API |
|---|---|---|---|
| MX01 | XL20 / P1 | Multimodal prompt embeddings and projector/encoder. Actual llama.cpp `tools/mtmd/mtmd.cpp:2684,2698,2989,3000` `mtmd_tokenize/mtmd_tokenize_from_parts/mtmd_encode_chunk/mtmd_encode`, `src/models/qwen2vl.cpp:38–82` architecture graph/position handling. Aixr native text prompt accepts only token IDs or native tokenization; no media-token input binding. | Native image patch preprocessing and projector weight validation, multi-axis position IDs and ragged text/media spans; exact small synthetic encoder/projector reference, actual licensed model fixture output, bounded image shape/stride and rejected unsupported modalities. Separate from text model-family M07. |
| MX02 | XL20 / P1 | Hybrid recurrent sequence state and transformer KV ownership, not just another attention cache. Actual llama.cpp `src/llama-model.cpp:3116–3200` `create_memory` with recurrent and hybrid, `src/llama-memory-recurrent.cpp:207,310,851,938` `seq_rm/seq_cp/state_write/state_read`. Aixr ordinary attention-only decoder cache has no recurrent convolution/SSM state layout. | Actual small native recurrent + attention layers, full/step/branch/checkpoint exact independently, typed fixed-size recurrent state and paged attention state counted separately; concurrent cancellation and rollback, unsupported recurrence declarations reject. |
| MX03 | L8 / P1 | Cross-layer KV ownership/reuse explicitly declared by architecture; actual llama.cpp `src/models/gemma4.cpp:17` and `src/models/gemma3n.cpp:12` set `hparams.kv_source_impl`. Current native typed cache stores one K/V per layer even where a model intentionally shares another layer's keys. Distinct from sharing a token prefix across sequences (M13/X11). | Validate directed source layer IDs, compatible head/window/position types, no dependency cycles; actual one shared resident backing and independent layer-logit parity to expanded equivalent plus pinned matching model fixture, exact memory savings and no stale aliases on rewind. |
| MX04 | XL20 / P2 | Learned next-N multi-token prediction model branch, not generic draft distribution supplied by caller. Actual llama.cpp `src/models/qwen35moe.cpp:597` `graph_mtp`, `src/models/deepseek2.cpp:176` `graph_mtp`; loader `nextn_flags` at `src/llama-model.cpp:3931`. Aixr W18 speculative sampler validates supplied proposal distributions but does not load learned MTP trunk/heads. | Independently load explicit trunk and one learned predictor block from real compatible fixture, validate active tensor set and hidden/embedding contracts, actual target block verification exact accepted sequence and distributions, draft rejection/replay/ownership, physical performance separately. |
| MX05 | L8 / P1 | Native safe chat template/canonical role formatting. Actual llama.cpp `src/llama-chat.cpp:89,244` `llm_chat_detect_template/llm_chat_apply_template`; public C `src/llama.cpp:503` `llama_chat_apply_template`. Aixr tokenizer README explicitly preserves chat template as metadata and does not execute it. Distinct from M11 byte/tokenization algorithms. | Bounded deterministic supported template grammar, role/system/tool/assistant prefix formatting, escaping and resolution failure; exact bytes and exact token IDs against selected pinned template fixtures, malformed schema/unsupported constructs reject; no arbitrary embedded code execution. |
| MX06 | XL20 / P2 | Expert-local placement and dispatch/scatter back to global routes. vLLM `vllm/model_executor/layers/fused_moe/layer.py:95,310,397,456` `FusedMoEFactory` constructs expert map, local experts and routed dispatch. W19 M05 native single-provider expert selection mathematical path is not expert-parallel placement. Generic rank collectives alone (G12) do not establish an expert dispatch implementation. | Given explicit route mapping and replica IDs, actual bounded per-expert token batches, native scatter/gather preserving ordering and probabilities, all-to-all rank transport only if authorized/testable; compare against single-provider weighted expert output and exact byte ownership, duplicate/empty groups and rank failure. |

Future physical accelerator and production multimodal checkpoint claims
need separate tests. No fetched upstream code is included in AixrTensor.
