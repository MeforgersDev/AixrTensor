# Native queue events, mapped staging and pressure qualification

## Reference-source comparison

- OpenVINO `84287e3261e297c55e762254f625b16387c482fc`, `src/inference/include/openvino/runtime/infer_request.hpp:265,279,294,308`, cancel/start_async/wait_for/set_callback. The native graph job below submits, polls, waits and cancels; callbacks and common Runtime integration remain open.
- CubeCL `b0f5047569e3841fc28489df5a66d91e36b36e37`, `crates/cubecl-runtime/src/client/base.rs:985,1001` and `server/base.rs:931`, stream/buffer completion. Our F32 backend uses independent VkFence submissions and same-native-queue dependency barriers, not multi-stream typed scheduling.
- VMA `1d8f600fd424278486eade7ed3e877c99f0846b1`, `include/vk_mem_alloc.h:610,1811,2199,2237,2249,10361,14903`, mapped flags, heap budget and atom-aligned flush ranges. Own shared one-map blocks, atom-isolated ranges and advisory actual driver estimates, not a vendor wrapper.
- ONNX Runtime `f217402897f40ebba457e2421bc0a4702771968e`, `onnxruntime/core/framework/bfc_arena.cc:311,511,652,871`, BFCArena allocation, shrink, coalesce and cross-stream gates. Our opt-in cross-pool idle reclamation is separate from active relocation and cross-stream reuse.

## Implemented and tested

* D11: opt-in actual single-queue `AsyncExecution`, per-event native command pool/fence and resource lease bundle. Event IDs are scoped; already-issued dependencies retain immutable native backing. Poll/wait observe fences; cancellation drains and drops results, not preempts native commands. Explicit limits bound outstanding events and readback payload. Graph full preflight, `NativeGraphJob` and `aixr-async GRAPH --device vulkan:N` issue a supported F32 graph without waiting on its native fences at submission time.
* Actual llvmpipe tests: 25 submissions/12 dispatches and 42 independent graph values; two independent graphs and cancellation, CLI 7 submissions, 1,898 exact fork/join values. Device errors and unsupported operations fail explicitly, no CPU math fallback.
* D09: native VK_EXT_memory_budget negotiated if present, library exposes per-heap driver estimates separate from owned allocations; software adapter returned 10,451,402,752 budget and 1,415,163,904 estimated usage while the context owned 524,288 bytes. Estimates are advisory, not measured free VRAM.
* D06 opt-in cross-pool idle pressure reclamation; actual two cross-pool retries at the same cap and active leases protected. Existing default cache settings unchanged.
* D12 partial: actual persistently mapped staging buffers share one map/block, 160 sequential transfers on 4 KiB and 240 concurrent transfers on 64 KiB, 64-byte atom alignment. Coherent adapter verified; noncoherent range isolation mathematics and flush/invalidate code tested at contract level, physical noncoherent device test NOT_RUN.
* G10/GF09/TG13 partial: graph/user entrypoint native F32 only, no callback, typed GPU event DAG/common Runtime integration or event-aware liveness planner. No physical B580, multi-queue overlap or device-loss fault injection claim.

Reproduce with selected software ICD and validation:

    cargo test --locked -p aixr-vulkan -- --ignored --test-threads=1 --nocapture
    cargo test --locked -p aixr-graph --features vulkan --test native_async_graph -- --ignored --test-threads=1 --nocapture

Pin the selected actual adapter and enable synchronization validation. Software execution is not physical GPU qualification.
