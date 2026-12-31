# Persistent strict Vulkan graph sessions

The optional Vulkan feature now exposes VulkanGraphSession, a single native
VulkanBackend context with retained pipeline cache and serialized exclusive
graph jobs. The existing one-shot APIs use the same internal execution path.
No backend clone or queue access is returned to callers. Sharing the session
through Arc is supported; its mutex spans preflight, uploads, native dispatch
and final readback, including per-job counter snapshots. A job never executes
on CPU.

## Identity and failure behavior

Open with SessionSelector::Uuid (unique stable Vulkan device UUID) or
SessionSelector::ExpectedUuid (require ordinal and UUID on the same
enumeration handle). The UUID is verified again against backend metadata.
Physical GPU policy is default; software requires explicit opt-in.
A terminal device health failure or invalid/saturated counter snapshot
marks the session terminal, clears retained cache handles and rejects
further jobs. Poisoned locks reject use; a fresh session is required.
Recoverable graph or execution failures produce failed outcomes and
partial actual counters, no output set; later jobs can proceed if the
backend reports healthy. No automatic recreation, retries or fallback.
The device-loss branch is not deliberately induced by integration tests.

CancellationToken is cooperative. A queued/pre-cancelled job is admitted
with a sequence ID and zero device work; a running job checks cancellation
at boundaries before input upload, node dispatch, output download and
return. A submitted synchronous operation is not interrupted. Cancelled
jobs return no outputs and report partial actual counters; immutable
cached resources may remain. There is no guarantee of real-time
cancellation or fairness among competing callers.

## Resident inputs and counter interpretation

Optional cache retains **only inline** F32 inputs, keyed by input ID with
an exact bit-by-bit comparison of actual F32 upload values. External
activations are always uploaded. Changed inline data invalidates the
old entry. Equal flattened bit patterns can safely reuse a resident
buffer even if the logical shape declaration changes; the current graph
validator and shape-specific command determine interpretation. Cache
limits bound resident logical device bytes and retained host exact-bit
key allocation capacity separately, with an independent entry bound.
Least recently used job ID then lexicographic ID selects evictions;
entries referenced by the current job remain alive up to their last
consumer through native Buffer handles. The cache cap is not a total
GPU allocation or free-memory budget. Masks and graph outputs are not
cached across jobs. Intermediate graph buffers stay resident within a
job and are released after final use.

Each completed RunReport's Vulkan counters are **per-job** deltas.
SessionJob additionally exposes before/after and checked delta snapshots,
including native validation-flag readback bytes. Failed/cancelled jobs
carry these independently of RunReport. SessionStatistics reports
cumulative counters and job counts. Saturated/regressed counters
are not silently subtracted. Mask uploads count in tensor-upload bytes
and separately in the graph run report. Host wait time is not a
hardware timestamp. Software adapter verification is not physical
GPU qualification or speed evidence.

## Usage

The session CLI takes a 32-character device UUID (from aixr devices --json),
cache byte cap, entry cap, optional software permission, then one or more
native graphs with inline inputs. Each job prints JSON including independent
F64 reference verification, followed by the cumulative session snapshot.
Library callers can supply independent external TensorSet inputs for
each job.

    cargo run -p aixr-graph --features vulkan -- devices --json
    cargo run -p aixr-graph --features vulkan --bin aixr-session -- UUID 1048576 64 --allow-software-vulkan crates/aixr-graph/fixtures/matmul_bias_relu.axt.json crates/aixr-graph/fixtures/matmul_bias_relu.axt.json

CLI exit 2 signals invalid/failed/cancelled execution; exit 3 numerical
disagreement. No outputs are fabricated for a failed job. Explicit
adapter-dependent tests run with:

    AIXR_VULKAN_TEST_DEVICE=0 AIXR_VULKAN_TEST_ALLOW_SOFTWARE=1 cargo test -p aixr-graph --features vulkan --test vulkan_session -- --include-ignored --nocapture --test-threads=1
