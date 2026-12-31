#ifndef AIXR_TEXT_H
#define AIXR_TEXT_H
#define AIXR_TEXT_ABI_VERSION 3
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* ABI v3 (v1 and v2 entry points remain ABI compatible). Caller promises valid aligned readable/writable extents,
 * nonoverlapping outputs, and no concurrent mutation. No returned borrowed
 * pointers. All model/input data is copied before the call returns. */
typedef uint64_t aixr_text_handle;
typedef int32_t aixr_text_code;
enum {
    AIXR_TEXT_OK=0, AIXR_TEXT_INVALID=1, AIXR_TEXT_LIMIT=2,
    AIXR_TEXT_NOT_FOUND=3, AIXR_TEXT_WRONG_KIND=4, AIXR_TEXT_BUSY=5,
    AIXR_TEXT_BUFFER_TOO_SMALL=6, AIXR_TEXT_NATIVE=7, AIXR_TEXT_INTERNAL=8
};
enum { AIXR_TEXT_LITERAL=0, AIXR_TEXT_REJECT=1, AIXR_TEXT_RECOGNIZE=2 };
enum { AIXR_TEXT_RUNNING=0, AIXR_TEXT_EOS=1, AIXR_TEXT_TOKEN_LIMIT=2,
       AIXR_TEXT_BYTE_LIMIT=3, AIXR_TEXT_CANCELLED=4 };
enum { AIXR_TEXT_GREEDY=0, AIXR_TEXT_SAMPLE=1 };
typedef struct {
    uint64_t max_model_bytes, max_sessions, max_prompt_tokens,
        max_generated_tokens, max_generated_bytes, max_checkpoint_bytes,
        max_cache_elements, max_dot_terms;
} aixr_text_limits;
typedef struct {
    uint32_t mode;
    double temperature;
    uint64_t top_k; /* zero disables top-k */
    double top_p;
    uint64_t seed;
} aixr_text_sampling;
typedef struct {
    double temperature; uint64_t top_k; double top_p, min_p;
    uint64_t min_keep, last_n;
    double repeat_penalty, frequency_penalty, presence_penalty; uint64_t seed;
} aixr_text_advanced_sampling;
/* Chain: recent prompt+generated penalties then temperature, top-k, min-p,
 * top-p, native PRNG draw. Additive v3 APIs; zero top_k disables it. */
aixr_text_code aixr_text_session_start_text_advanced(aixr_text_handle model,const uint8_t *text,size_t len,uint32_t special,uint64_t max_new,uint64_t max_bytes,const aixr_text_advanced_sampling *sampling,aixr_text_handle *out);
aixr_text_code aixr_text_session_start_tokens_advanced(aixr_text_handle model,const uint32_t *tokens,size_t count,uint64_t max_new,uint64_t max_bytes,const aixr_text_advanced_sampling *sampling,aixr_text_handle *out);
/* Explicit per-model aggregate reservations. Defaults remain bounded. */
typedef struct {
    uint64_t max_reserved_cache_bytes, max_reserved_dot_terms;
} aixr_text_queue_limits;
typedef struct {
    aixr_text_handle session;
    uint32_t has_sequence, has_token, token, status;
    aixr_text_code result;
} aixr_text_tick;
typedef struct {
    uint64_t live_sequences, running_sequences, reserved_cache_bytes,
        reserved_dot_terms, live_cache_bytes;
} aixr_text_usage;
aixr_text_code aixr_text_default_queue_limits(aixr_text_queue_limits *out);
aixr_text_code aixr_text_model_open_scheduled(const uint8_t *bytes,size_t len,const aixr_text_limits *limits,const aixr_text_queue_limits *queue,aixr_text_handle *out);
enum { AIXR_TEXT_FAMILY_CUSTOM=0, AIXR_TEXT_FAMILY_LLAMA_SPM=1, AIXR_TEXT_FAMILY_LLAMA_BPE=2, AIXR_TEXT_FAMILY_QWEN2_BPE=3, AIXR_TEXT_FAMILY_QWEN3_BPE=4, AIXR_TEXT_FAMILY_GEMMA_SPM=5, AIXR_TEXT_FAMILY_GEMMA_SPM_FP16_GELU=6 };
/* Explicit family selection; no fallback to another model/tokenizer dialect. */
aixr_text_code aixr_text_model_open_family(const uint8_t *bytes,size_t len,uint32_t family,const aixr_text_limits *limits,const aixr_text_queue_limits *queue,aixr_text_handle *out);
/* One native generation step from the FIFO runnable queue. Empty queue:
 * has_sequence=0. Per-sequence errors appear in result (session cancelled);
 * other sessions remain runnable. Cancel takes effect between calls.
 * Explicit session_step leaves the FIFO position unchanged unless stopped. */
aixr_text_code aixr_text_model_tick(aixr_text_handle model,aixr_text_tick *out);
/* Current logical KV payload and conservative reservations. Reservations
 * are held until explicit session release, including stopped sessions. */
aixr_text_code aixr_text_model_usage(aixr_text_handle model,aixr_text_usage *out);
aixr_text_code aixr_text_default_limits(aixr_text_limits *out);
aixr_text_code aixr_text_model_open(const uint8_t *bytes,size_t len,const aixr_text_limits *limits,aixr_text_handle *out);
aixr_text_code aixr_text_model_release(aixr_text_handle model);
aixr_text_code aixr_text_session_start_text(aixr_text_handle model,const uint8_t *text,size_t len,uint32_t special,uint64_t max_new,uint64_t max_bytes,const aixr_text_sampling *sampling,aixr_text_handle *out);
aixr_text_code aixr_text_session_start_tokens(aixr_text_handle model,const uint32_t *tokens,size_t count,uint64_t max_new,uint64_t max_bytes,const aixr_text_sampling *sampling,aixr_text_handle *out);
aixr_text_code aixr_text_session_restore(aixr_text_handle model,const uint8_t *data,size_t len,aixr_text_handle *out);
aixr_text_code aixr_text_session_release(aixr_text_handle session);
aixr_text_code aixr_text_session_cancel(aixr_text_handle session);
aixr_text_code aixr_text_session_step(aixr_text_handle session,uint32_t *has_token,uint32_t *token);
aixr_text_code aixr_text_session_status(aixr_text_handle session,uint32_t *out);
/* Query by passing NULL,0. Required receives element count (bytes for u8).
 * BUFFER_TOO_SMALL writes only required, not a partial output.
 * Re-query after a generation step or other concurrent session operation. */
aixr_text_code aixr_text_session_tokens(aixr_text_handle session,uint32_t *out,size_t cap,size_t *required);
aixr_text_code aixr_text_session_logits(aixr_text_handle session,float *out,size_t cap,size_t *required);
aixr_text_code aixr_text_session_bytes(aixr_text_handle session,uint8_t *out,size_t cap,size_t *required);
aixr_text_code aixr_text_session_checkpoint(aixr_text_handle session,uint8_t *out,size_t cap,size_t *required);
/* Native snapshots: trust/authenticate the source independently. Legacy restore
 * still replays and verifies history. Native restore does not execute prefill. */
aixr_text_code aixr_text_session_checkpoint_native(aixr_text_handle session,uint8_t *out,size_t cap,size_t *required);
aixr_text_code aixr_text_session_restore_native(aixr_text_handle model,const uint8_t *data,size_t len,aixr_text_handle *out);
/* Native tokenizer without a decoder session. model_specials and strip_prefix: 0/1.
 * Decode policy: 0 render, 1 skip, 2 reject. Returns raw bytes, not NUL-terminated. */
aixr_text_code aixr_text_model_tokenize(aixr_text_handle model,const uint8_t *text,size_t len,uint32_t special,uint32_t model_specials,uint32_t *out,size_t cap,size_t *required);
aixr_text_code aixr_text_model_detokenize(aixr_text_handle model,const uint32_t *tokens,size_t count,uint32_t special,uint32_t strip_prefix,uint8_t *out,size_t cap,size_t *required);
#ifdef __cplusplus
}
#endif
#endif
