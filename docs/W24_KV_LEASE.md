# Native split prefill/decode (MODEL-X08)

The pinned comparative source is SGLang
[disaggregation](https://github.com/sgl-project/sglang/tree/abbcf5762ee10c11da9638f923966f2fe22978ed/python/sglang/srt/disaggregation)
(Apache-2.0): prefill and decode workers separate request compute and exchange
KV data. This implementation is an independent CPU native, loopback,
one-shot lease transport, not SGLang interoperability.

The decode process loads its own model and opens a loopback listener. A
prefill process executes a native prompt, optionally generates some tokens,
and connects. The receiver's authenticated CREDIT frame contains the
model identity and maximum incoming checkpoint bytes. Before serializing KV
the sender applies the advertised credit to the checkpoint allocator. Frames
are length-bounded, ordered and authenticated using HMAC-SHA256 over a domain,
externally-provisioned per-request lease ID, frame type, length and payload.
Both workers require a shared 32-byte secret and a fresh unique lease ID;
neither is written to stdout. This is trusted local IPC, not a remote
encryption or general session-authentication service.

The receiver verifies and restores native KV/logits/token history/PRNG state
without replay, then acknowledges PREPARED with the payload digest. The
sender consumes and drops its session and snapshot before sending COMMIT.
No caller-visible decode session is returned until authenticated COMMIT with
matching digest. Disconnect/timeout/malformed frames drop prepared state.
Ambiguous handoff fails closed: the consumed source is never retried;
availability may be lost on crash, but there is no automatic duplicate
decode or fallback. TCP and bounded credit provide backpressure. This is
not durable cross-process consensus or remote GPU/RDMA/direct-device copies.

Run in two terminals with the same fresh cryptographically provisioned
32-byte hex `AIXR_KV_SECRET` and fresh `AIXR_KV_LEASE`:

    cargo run -p aixr-text-session --bin aixr-kv-lease -- decode MODEL.gguf llama 127.0.0.1:9000
    cargo run -p aixr-text-session --bin aixr-kv-lease -- prefill MODEL.gguf llama 127.0.0.1:9000 PROMPT 19 8 0

Receiver exits after one lease; a fresh receiver is required for the next.
CLI emits diagnostic JSON for exact native continuation. It supports the
explicit CPU model families in its source. Current admission cap is the
engine's default native checkpoint cap, not an unlimited context/queue.
No external service or Python runtime required.

Focused conformance: four distinct prompt/seed/prestep configurations across
eight separate worker processes, 8,372 actual native snapshot bytes and 2,072
bit-exact initial/final logit comparisons against uninterrupted execution,
exact initial PRNG state/generated tokens/final native snapshot SHA256.
Three protocol tests reject wrong phase, secret, lease, tampering, oversized
frame, and disconnect. No hardware transfer benchmark or remote transport.
Additional focused negative integration cases: insufficient receiver credit,
different exact model, mismatched secret, pre-cancelled session all reject
without returning any receiver-owned session. An independently generated
Node crypto HMAC-SHA256 vector matches the frame MAC exactly.
