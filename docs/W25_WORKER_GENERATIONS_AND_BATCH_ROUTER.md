# Native worker-generation replacement and routed batching

## DEP06 bounded CPU worker runtime
`WorkerProvider` creates actual named OS threads, each with its independent
native CPU Session and bounded compiled-plan cache. Factory-scoped typed
discoverable properties: worker count, admitted jobs, logical bytes, cache
bytes per worker and FIFO or aging smallest-first scheduling. All properties
are one generation CAS. A replacement pool is built before CAS publication;
failed range checks or races leave the original active generation unchanged.
Old jobs drain on original workers and old plans are rejected after
publication. The transition mutex serializes replacements: at most one old
pool drains alongside the new pool. Each pool accounts in-flight logical
graph payload; per-worker caches are separately capped, combined cache
quota validated against the generation limit. This is not physical RSS,
not retained caller result capacity, and the aggregate transient old/new
capacity may be twice the generation cap during transition.

Actual focused test: 1→4→2 worker replacement, 48 jobs ×8192 outputs =
393,216 exact independent F64 results; 4 distinct worker indices and 4
actual concurrently executing workers observed; 8 contending CAS calls,
one winner. All 12 old jobs returned generation 1 while new plans used
generation 2. Rejected invalid multi-property update and old-generation
submission. Actual external provider typed properties/ABI remain W24
separate; no Windows or GPU worker claim.

## DEP05 bounded routed graph batch scheduling
`BatchRouter` admits explicit graph specializations with byte-capped
canonical graph serialization and policy identity, deduplicates exact
identical graphs, and batches only compatible native contiguous layouts.
Ragged shapes are separate buckets, not silently padded. Requests in
each bucket are lifted to one native graph execution, scatter actual
outputs independently; this is not per-request execution disguised as
batching. Global pending count and byte caps include all buckets, and
round-robin ready-bucket waves prevent one hot graph from consuming
all ready-wave slots. Cancel/deadline cleanup is independent across
groups. Supported operation scope is still the strict `lift_graph`
proof set; unknown effects, dynamic arbitrary rank and unsupported
operator lifting reject; no claim of generic stateful batching.

Actual 240 new native requests, 60 real native graph waves, 672 exact
independent F64 outputs across three ragged shapes. Each wave executed
one native node (not four), hot group 12 requests vs two groups 4 each,
first three ready waves distinct; bounded admission rejects cross-group
byte overflow and releases cancelled request charges. Original 100-request
and native batched matmul tests still pass. Initially GPU path validated
single compatible group (W23); additional routed software Vulkan evidence below.

Source architecture comparison: OpenVINO AUTO_BATCH scheduler and typed
property plugin API previously pinned in W24 audit; independent native
implementation here, not external OpenVINO runtime equivalence.
Reproduce: `cargo test --locked -p aixr-pipeline-runtime --test graph_batching --test worker_generation -- --nocapture`.

## Source comparison (pinned primary upstream source)
OpenVINO Apache-2.0 commit
[84287e3261e297c55e762254f625b16387c482fc](https://github.com/openvinotoolkit/openvino/tree/84287e3261e297c55e762254f625b16387c482fc)
was read directly:
- [src/plugins/auto_batch/src/compiled_model.cpp:54–133](https://github.com/openvinotoolkit/openvino/blob/84287e3261e297c55e762254f625b16387c482fc/src/plugins/auto_batch/src/compiled_model.cpp#L54),
  `CompiledModel::GetWorkerInferRequest`, creates a batched infer request,
  collects tasks to batch size and dispatches once; on timeout runs available
  tasks as batch-1 requests. Aixr instead builds a checked partial-size
  lifted graph, keeping exactly one wave for ready compatible requests.
  Exact original file SHA256 71b1bdf2071198808b7f834974e2ab665a9e67ea85e77ac0a6de4dbd1a8efc2d.
- [src/inference/include/openvino/runtime/properties.hpp:249](https://github.com/openvinotoolkit/openvino/blob/84287e3261e297c55e762254f625b16387c482fc/src/inference/include/openvino/runtime/properties.hpp#L249)
  `supported_properties`, lines 1508/1514 `num_streams` and
  `inference_num_threads` typed RW properties (file SHA256
  ad42b97459827f446469a00472e850e0866844c49f4554491d2532497471d4d5).
- [src/inference/src/dev/threading/cpu_streams_executor.cpp:537–559](https://github.com/openvinotoolkit/openvino/blob/84287e3261e297c55e762254f625b16387c482fc/src/inference/src/dev/threading/cpu_streams_executor.cpp#L537),
  `CPUStreamsExecutor::~CPUStreamsExecutor/run/execute` handle stop,
  join and actual task route (file SHA256 e67f754495534a945ccdef7ae8710a20c01d655bf8def29d83954461a4977139).
  Aixr worker generations use native Rust threads and transactional swap,
  rather than claiming OpenVINO NUMA affinity or full property/API parity.

### Additional direct routed software Vulkan evidence
Actual Mesa software Vulkan adapter under validation layers, strict-vulkan
policy with no CPU fallback: 60 ragged requests (three shape buckets
3/17/65), 15 actual native dispatches, 1,700 exact F32 scalar results.
Real provider transfer counters: 6,800 uploaded and 6,800 downloaded
bytes; each batch contained four requests. The software backend result
is not a physical adapter throughput claim.
Reproduce with actual Vulkan ICD:
`cargo test --locked -p aixr-pipeline-runtime --features vulkan --test graph_batching actual_routed_vulkan -- --ignored --nocapture`.

Final native CPU rerun: 6 graph-batching tests + 2 worker tests passed.
The 60 routed CPU waves accounted 5,376 gathered and 5,376 scattered
logical bytes and measured 90,776,297 ns total execution/scatter wall time
(one concurrent build environment run, not a benchmark). The Vulkan-feature
test binary CPU route independently measured 38,144,360 ns; normal
variation is not claimed as speedup. New routed deadline test cancels
one hot-group request, dispatches a different group's urgent partial
request in one native wave, and preserves the unrelated hot-group request
for its later partial flush. Separate worker guard test rejects foreign
plan ownership, malformed feeds, pre-cancellation and graph over the
logical byte cap; no admission counter increments on failures. These
tests use explicit logical clock input for routing decisions, actual
Instant wall time for native execution.
