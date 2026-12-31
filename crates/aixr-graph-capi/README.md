# aixr-graph-capi

Native, synchronous CPU graph C ABI. It calls the actual AixrTensor graph
validator and native execution implementation; no Python, external tensor
framework, code execution from graph files, automatic provider fallback, or
GPU claim.

```sh
cargo test -p aixr-graph-capi
cargo test -p aixr-graph-capi --release
cargo clippy -p aixr-graph-capi --all-targets -- -D warnings
crates/aixr-graph-capi/tests/run_c_harness.sh debug
crates/aixr-graph-capi/tests/run_c_harness.sh release
```

The independent C11 harness links the produced shared library using the
public `include/aixr_graph.h` header. Optional `ORT_HOME` enables the
same native graph output fixture against a separately installed official
ONNX Runtime CPU C library; it is never a dependency of graph dispatch.

## Usage

Pass graph JSON bytes and their exact length to session creation. Weights
are explicit `NONE`, `JSON` or `SAFETENSORS` tensor sets. A graph can
declare inline values, immutable external weights set at session creation,
and required runtime inputs. Unknown, duplicate/conflicting and mismatched
weight declarations fail validation. Query required input metadata (not
inline/weight declarations) before execution.

Run synchronously with `AIXR_GRAPH_NATIVE_CPU`, passing a bounded input
tensor set using explicit format and length. Runtime data cannot override
immutable session weights. The underlying native graph executor validates
declarations and produces actual results. A successful result owns its
outputs and operator trace independently of the session and caller
buffers. Read output names/shapes/dtypes by declaration index, exact typed
F32/F64 copies, JSON or SafeTensors bytes, and actual CPU trace JSON.

```c
#include "aixr_graph.h"
#include <assert.h>
#include <string.h>
int main(void) {
    const char *graph = "{\"version\":1,\"inputs\":[{\"id\":\"A\",\"shape\":[2],\"dtype\":\"f32\",\"data\":[1,2]}],"
        "\"nodes\":[{\"id\":\"B\",\"op\":\"neg\",\"inputs\":[\"A\"]}],\"outputs\":[\"B\"]}";
    aixr_graph_session_t session = {0};
    aixr_graph_result_t result = {0};
    assert(aixr_graph_session_create((const uint8_t *)graph,strlen(graph),
        AIXR_GRAPH_FORMAT_NONE,NULL,0,NULL,&session) == AIXR_GRAPH_OK);
    assert(aixr_graph_session_run(session,AIXR_GRAPH_NATIVE_CPU,
        AIXR_GRAPH_FORMAT_NONE,NULL,0,&result) == AIXR_GRAPH_OK);
    assert(aixr_graph_session_release(session) == AIXR_GRAPH_OK);
    float out[2]; size_t n = 0;
    assert(aixr_graph_result_read_f32(result,0,out,2,&n) == AIXR_GRAPH_OK);
    assert(n==2 && out[0]==-1.f && out[1]==-2.f);
    assert(aixr_graph_result_release(result) == AIXR_GRAPH_OK);
}
```

## Resource/FFI contract

- Distinct opaque session and result struct tokens backed by monotonic,
  disjoint integer token spaces, never Rust addresses. Invalid/stale or
  wrong-kind tokens are rejected. Registry snapshots keep data alive for
  an operation that acquired a token before concurrent release; a session
  release does not abort a run already in progress.
- Input slices are used only synchronously while parsing. All graph and
  tensor data kept by the session or result is owned. Caller can release
  original buffers after return. Result metadata/serialized/typed outputs
  are copied into caller-provided writable buffers. There are no borrowed
  internal tensor pointers, callbacks, or raw foreign storage ownership.
- Configurable downward limits for graph/input/header byte counts, tensor
  count, node count, rank/dimensions, logical elements and scalar-work
  estimate. Defaults derive from graph Limits and cannot be increased
  through this ABI. Predicted logical result bytes checked before native
  execution; output/trace JSON serialization stops on configured byte
  limit instead of collecting unlimited responses. SafeTensors uses
  the existing validated encoder/parser.
- At most 64 registered sessions, 256 registered results and 8 simultaneous
  session-create/result-run permits. Registry charge bounded to 512 MiB of
  **logical/serialized accounting estimates**: graph JSON length, external
  weight input length and logical tensor bytes, result logical bytes and
  serialized trace. These are not physical RAM, native kernel scratch or
  process RSS caps; Rust parser/core/serialization temporaries and in-flight
  owned snapshots after handle release are outside registered-data charge.
  Per-call byte/element/work limits and operation count still apply.
- Status codes distinguish null, alignment/invalid argument, stale handle,
  parse/validation, limit, unsupported device, execution, dtype, bounds,
  insufficient output capacity, overflow and panic. Thread-local last error
  is copied into a caller-owned buffer; getters do not overwrite the last
  error. Successful ordinary calls clear it. A failed operation leaves
  output handles unmodified; too-small array output updates required count
  only. Names/error text include NUL; serialized bytes do not.
- Foreign pointer null, alignment, length, address and isize overflow are
  checked. A portable C ABI cannot prove that an arbitrary non-null address
  is valid, initialized, readable or writable. Caller must meet the
  explicit lifetime, range and non-overlap contract in the header.
- Panic containment uses Rust unwind catch at fallible ABI boundaries.
  Abort-mode/process OOM/invalid foreign memory cannot be recovered.
  No GPU, ONNX model loading through this ABI, async cancellation/submission,
  provider registration, graph training or binary compatibility with ORT.

## Reference scope

See [REFERENCE_COMPARISON.md](REFERENCE_COMPARISON.md) for the exact
upstream ONNX Runtime C session API reference and optional executable
numerical comparison. It is a functionality/correctness fixture, not a
performance or API parity claim.
