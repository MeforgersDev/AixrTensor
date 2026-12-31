# aixr-runtime-capi

Native asynchronous CPU runtime C ABI using the existing AixrTensor runtime,
worker queue, actual host staging and real graph executor. This is separate
from the synchronous graph C ABI; it delegates all job execution and
cancellation to the native runtime, rather than starting a simulated job
system in the ABI.

```sh
cargo test -p aixr-runtime-capi
cargo test -p aixr-runtime-capi --release
cargo clippy -p aixr-runtime-capi --all-targets -- -D warnings
crates/aixr-runtime-capi/tests/run_c_harness.sh debug
crates/aixr-runtime-capi/tests/run_c_harness.sh release
```

The Linux C11 harness compiles against the public header `include/aixr_async.h`
and links the actual Rust shared object. Optional `ORT_HOME` enables a native
independent ONNX Runtime RunAsync callback comparison; ORT is never introduced
as a dependency or dispatch backend.

## Ownership and execution

```c
#include "aixr_async.h"
#include <assert.h>
#include <string.h>
int main(void) {
    const char *graph = "{\"version\":1,\"inputs\":[{\"id\":\"A\",\"shape\":[2],\"dtype\":\"f32\",\"data\":[1,2]}],"
        "\"nodes\":[{\"id\":\"B\",\"op\":\"neg\",\"inputs\":[\"A\"]}],\"outputs\":[\"B\"]}";
    aixr_async_runtime_t r = {0};
    aixr_async_session_t s = {0};
    aixr_async_job_t j = {0};
    aixr_async_result_t result = {0};
    aixr_async_job_info_t status = {0};
    assert(aixr_async_runtime_create(NULL,&r) == AIXR_ASYNC_OK);
    assert(aixr_async_session_open(r,&s) == AIXR_ASYNC_OK);
    assert(aixr_async_submit(r,s,AIXR_ASYNC_CPU,(const uint8_t *)graph,strlen(graph),
        AIXR_ASYNC_NONE,NULL,0,&j) == AIXR_ASYNC_OK);
    assert(aixr_async_job_wait(r,s,j,10000,&status) == AIXR_ASYNC_OK);
    assert(status.phase == AIXR_ASYNC_SUCCEEDED);
    assert(aixr_async_job_take_result(r,s,j,&result) == AIXR_ASYNC_OK);
    assert(aixr_async_job_release(r,s,j) == AIXR_ASYNC_OK);
    assert(aixr_async_session_close(r,s) == AIXR_ASYNC_OK);
    assert(aixr_async_runtime_destroy(r) == AIXR_ASYNC_OK);
    float out[2]; size_t n = 0;
    assert(aixr_async_result_read_f32(result,0,out,2,&n) == AIXR_ASYNC_OK);
    assert(n==2 && out[0]==-1.f && out[1]==-2.f);
    assert(aixr_async_result_release(result) == AIXR_ASYNC_OK);
}
```

- Runtime/session/job/result are distinct opaque monotonic integer struct
  tokens; no raw Rust allocations are exposed. Job owner is checked against
  session; stale, wrong-kind and cross-session handles return errors.
- Submission parses bounded graph JSON plus explicit NONE/JSON/SafeTensors
  external tensor input set synchronously and transfers owned parsed data
  to the actual native runtime. Native runtime stages actual host inputs,
  reserves graph admission, preallocates outputs and queues work. Caller
  may release source byte buffers immediately after successful submit.
  Graph JSON may contain inline weights; other weights can be passed as
  external tensors with the same explicit format. No external file path
  or executable graph content is accepted by this ABI.
- Only explicit native CPU device selector is registered. No GPU/provider
  selection, software Vulkan, or silent fallback is exposed here.
- Poll and wait query native queued/running/succeeded/failed/cancelled
  state. Wait timeout does not cancel. Cancel removes actual queued jobs;
  running cancellation is cooperative at native graph-execution boundaries,
  not preemptive kernel termination. No bridge gate is held during wait,
  so other C threads can cancel or close a session. Closing a session
  invalidates its job tokens and requests native cancellation. Runtime
  destruction joins workers, so it can wait for actual running work to end.
- On success, taking a result once clones actual owning pooled output
  handles, not copies of device or process memory. Native outputs remain
  in the native event until terminal job release or session close.
  The independent result retains actual immutable host backing and a
  runtime keepalive for correct storage accounting. Result remains readable
  after job/session/runtime destruction. Releasing the result drops its
  owners; other consumers may still retain a native owner until job release.
  Job release is permitted only when terminal and relinquishes native
  outputs before forgetting native event; cancelled/failed jobs have no
  result. An output taken from one job cannot be taken twice.
- Output order follows declared graph outputs even though the native map
  may have sorted names. The C interface copies port names, shapes, exact
  F32/F64 values from checked little-endian pooled bytes, and actual CPU
  node names/backend/operation/timing scope and host elapsed time.
  Command failures have numeric and thread-local text diagnostics; a
  terminal failed job reports its own failure code/text distinct from
  poll/wait transport status. Timeout leaves caller output unchanged.
- Config bounds host pool bytes, workers, global/per-session inflight,
  sessions/events/outputs, graph/input/header bytes, logical elements and
  scalar work. The bridge caps global registered runtime/closing-worker
  descriptors (8), owned result handles (256) and retained output
  capacities for these result handles (512 MiB). Host-pool metrics come
  from actual runtime memory pool. Admission estimates, parser/kernel
  temporary memory, metadata, RSS, allocations outside the host pool,
  and unrelated process memory are not a hard physical RAM cap.
- Foreign buffers must actually be valid and appropriately initialized
  for their declared range, and writable outputs must not overlap. The
  ABI checks pointer nullity, alignment, length/address arithmetic and
  count bounds, not arbitrary foreign pointer provenance. Fallible C
  boundaries contain Rust unwind; process abort or invalid foreign
  memory cannot be recovered.
- No external callbacks or cross-language asynchronous borrowed buffers
  are used. Native runtime backend errors are surfaced as terminal failed
  phases; the new C harness exercises actual terminal success/cancel,
  malformed submissions and resource failures, not a manufactured native
  worker execution failure.

See [REFERENCE_COMPARISON.md](REFERENCE_COMPARISON.md) for the inspected
source contract and independent numerical comparison. This does not establish
ONNX Runtime API compatibility, cancellation semantics equivalence, provider
coverage or physical GPU performance.

## Native typed asynchronous extension

The additive `aixr_async_typed_*` entry points use the same Runtime and
bounded dispatcher as floating jobs. They open native typed graph sessions,
copy exact typed inputs, return job tokens immediately, expose polling,
waiting, cancellation, diagnostics, one-time typed result transfer and
explicit release. Outputs preserve F32/F64/I32/I64/U8/Bool, including I64
values greater than 2^53. Global session, event, admission and retained result
quotas remain bounded; typed result charge is logical storage, not RSS.
The optional native C ORT harness verifies four actual RunAsync jobs against
independent integer/Bool golden values. Typed GPU execution is not exposed.
