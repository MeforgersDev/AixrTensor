# Native hybrid recurrent/attention state

## Source-backed scope

Pinned MIT llama.cpp commit `7b4e98e2c4df963fdcaed2dacd6cbd200a3d1ed1`:
* `src/models/jamba.cpp` graph selects recurrent versus attention.
* `src/models/mamba-base.cpp` `build_mamba_layer` uses causal SSM convolution,
  input-conditioned delta/B/C, `ggml_ssm_scan`, state writeback and skip.
* `ggml/src/ggml-cpu/ops.cpp:10182+` `ggml_compute_forward_ssm_scan_f32`;
  public `ggml/include/ggml.h` SSM scan constructor.
* `src/llama-model.cpp` `create_memory` and
  `src/llama-memory-recurrent.cpp` `seq_rm/seq_cp/state_write/state_read`
  motivate independent mixed state lifetime and checkpoint ownership.

The implementation is independent native Rust. It is a typed explicit
hybrid CPU model, not a general Jamba/Mamba/Qwen checkpoint loader.
It does not copy competitor model code, expose external runtime bindings
as computation, or silently substitute ordinary attention for recurrence.

## Actual model

`aixr_compact_decoder::hybrid::HybridModel` checks a declared F32 token
embedding/output projection and a mixed ordered layer specification.
Attention is native causal multi-head softmax over resident native paged
K/V. Selective recurrence uses fixed per-channel convolution ring,
SiLU, input-conditioned delta/B/C, nonpositive channel/state decay,
stable softplus, selective scan, skip and output projection.
Every layer has an explicit residual. Unsupported layer declarations,
positive decays, wrong tensor dimensions and nonfinite parameters fail.

The recurrent update matches the bounded Mamba-1 mathematical
primitive with shared B/C and channel/state-dependent decay:

* tau = softplus(delta)
* state'[channel,j] = exp(tau[channel] A[channel,j]) state[channel,j]
  + tau[channel] x[channel] B[j]
* y[channel] = sum_j state'[channel,j] C[j].

The model also has a separate depthwise causal convolution and
input-conditioned projections. No claim of exact full Jamba graph
equivalence (e.g. omitted family-specific MoE, norms, gate/FFN).

Two state ownership types remain distinct:
* Fixed convolution and recurrent buffers are deeply cloned on a fork;
  their size does not grow with context.
* Attention layers use the existing native immutable full pages and
  copy-on-write tail pages. All retained page bytes and logical visible
  bytes are separately charged. The cap is per-session retained backing,
  not a process-global allocation budget; transactional candidates and
  temporary computation can coexist with the original during append.

Append computes in a forked transaction and commits only on completion.
Cancellation at token/layer boundaries, invalid token, computation,
state or output bounds, nonfinite values and checkpoint failure preserve
the original bitwise state. Rewind is explicit to a prior native
checkpoint: recurrence is not assumed invertible from attention KV.
Checkpoints contain the model fingerprint, position, convolution ring,
fixed recurrence values, interleaved actual visible KV, and SHA-256.
The checksum detects corruption, not adversarial forgery; snapshot import
assumes caller trusts finite numerical contents. Restore validates exact
geometry, expected length, bounds, checksum, finite values, and exact
model identity before committing.

## Actual independent verification

`cargo test --locked -p aixr-compact-decoder --test hybrid -- --nocapture`

Two 4-layer models exercise different recurrent/attention orders,
width 6, vocabulary 13, two attention heads and recurrent state widths
3 and 4 with kernel lengths 3 and 2. Test sequences 51 tokens, across
23-token shared prefix and 29-token independent branch extensions.
An independently implemented time-major F64 model retains history
rather than reusing the native convolution ring or paged attention.
7,358 logits compared, maximum absolute error 2.159791112621e-7.
Native full/chunked/step, branch/checkpoint restore and checkpoint rewind
are bit-identical. Eight concurrent divergent branches per model
retain exact independent F64 outputs, 20 cancellation points preserve
original checkpoint bytes; concurrent cancelled/successful forks are
isolated. Actual signed state and future checkpoint rejection,
cross-model hash mismatch, malformed/corrupt/nonfinite state and
memory/work cap rollback verified.

At 23 tokens per sequence the fixed recurrent storage is 288 B,
attention pages 3,072 B actual backing / 2,208 B visible payload;
the serialized checkpoint is 2,576 B. At 51 tokens recurrent storage
remains 288 B, attention backing grows to 6,144 B, visible 4,896 B.
Forks share the two full attention pages and initially the two tail
pages; extension copies tails, not the full prefix. Checkpoint restore
allocates new pages and state directly, without token replay.

`crates/aixr-compact-decoder/tests/reference/run_hybrid_ssm_reference.sh`
links the actual separately built pinned GGML CPU library. It executes
native `ggml_ssm_scan` graphs on the same inputs and starting states as
the Rust primitive, for 64 combinations of widths 1/3/7/16,
state dimensions 1/3/17/33 and token counts 1/2/9/32. Compares output
and final state to GGML native execution and independent F64 math:
10,584 scalar values, maximum absolute GGML error 7.629394531250e-6,
F64 error 6.966002580100e-6. Input delta includes ±25 to exercise
stable softplus. No competitor computation in the native runtime.

MX02 bounded hybrid state criteria are satisfied by the actual native
typed-model layer execution, full/step/branch/checkpoint math,
separate recurrent and paged KV ownership and guarded transactions.
General external checkpoint loaders, other recurrent architectures,
device-resident hybrid execution, trained-model quality and production
performance remain separately unqualified.
