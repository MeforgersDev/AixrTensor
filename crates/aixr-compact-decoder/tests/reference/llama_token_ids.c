/* Optional independent native CPU reference for the original GGUF fixture.
 * Link against a separately built, pinned upstream llama.cpp. No upstream
 * implementation is copied into AixrTensor. Use token IDs only. */
#include <llama.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static struct llama_adapter_lora * reference_adapter = NULL;

static int append_token(struct llama_batch_ext *batch, llama_token tok, int32_t pos) {
    int32_t i = llama_batch_ext_add_token(batch, 0, tok);
    if (i < 0) return 1;
    llama_pos p = pos;
    if (!llama_batch_ext_set_pos(batch, i, &p)) return 1;
    if (!llama_batch_ext_set_output_logits(batch, i, true)) return 1;
    return 0;
}

static int print_row(struct llama_context *ctx, const char *kind, int32_t pos,
                     int32_t row, int32_t nvocab) {
    const float *values = llama_get_logits_ith(ctx, row);
    if (!values) return 1;
    printf("%s,%d", kind, (int)pos);
    for (int32_t j = 0; j < nvocab; ++j) {
        if (!isfinite(values[j])) return 1;
        printf(",%.9g", (double)values[j]);
    }
    putchar('\n');
    return 0;
}

static int run(struct llama_model *model, const llama_token *tokens, int32_t n,
               int32_t nvocab, bool full) {
    struct llama_context_params p = llama_context_default_params();
    p.n_ctx = 0;  /* model's declared context */
    p.n_batch = (uint32_t)n;
    p.n_ubatch = (uint32_t)n;
    p.n_seq_max = 1;
    p.n_threads = 1;
    p.n_threads_batch = 1;
    p.embeddings = false;
    p.offload_kqv = false;
    p.op_offload = false;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.type_k = GGML_TYPE_F32;
    p.type_v = GGML_TYPE_F32;
    p.type_act = GGML_TYPE_F32;

    struct llama_context *ctx = llama_init_from_model(model, p);
    if (!ctx) return 1;
    if (reference_adapter) {
        float scale = 1.0f;
        if (llama_set_adapters_lora(ctx, &reference_adapter, 1, &scale) != 0) {
            llama_free(ctx);
            return 1;
        }
    }
    struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
    if (!batch) {
        llama_free(ctx);
        return 1;
    }
    int status = 0;
    if (full) {
        for (int32_t i = 0; i < n && !status; ++i)
            status = append_token(batch, tokens[i], i);
        if (!status && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
            status = 1;
        for (int32_t i = 0; i < n && !status; ++i)
            status = print_row(ctx, "full", i, i, nvocab);
    } else {
        for (int32_t i = 0; i < n && !status; ++i) {
            llama_batch_ext_clear(batch);
            status = append_token(batch, tokens[i], i);
            if (!status && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
                status = 1;
            if (!status) status = print_row(ctx, "step", i, 0, nvocab);
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    return status;
}

int main(int argc, char **argv) {
    enum { max_tokens = 128 };
    if (argc < 3 || argc - 2 > max_tokens) {
        fprintf(stderr, "usage: %s MODEL TOKEN [TOKEN...]\n", argv[0]);
        return 2;
    }
    llama_token tokens[max_tokens];
    int32_t n = argc - 2;
    for (int32_t i = 0; i < n; ++i) {
        errno = 0;
        char *end = NULL;
        long long value = strtoll(argv[i + 2], &end, 10);
        if (errno || end == argv[i + 2] || *end || value < 0 || value > INT32_MAX) return 2;
        tokens[i] = (llama_token)value;
    }
    llama_backend_init();
    struct llama_model_params p = llama_model_default_params();
    p.n_gpu_layers = 0;
    p.check_tensors = true;
    struct llama_model *model = llama_model_load_from_file(argv[1], p);
    if (!model) {
        llama_backend_free();
        return 1;
    }
    const char * adapter_path = getenv("AIXR_REFERENCE_LORA");
    if (adapter_path && !(reference_adapter = llama_adapter_lora_init(model, adapter_path))) {
        llama_model_free(model); llama_backend_free(); return 1;
    }
    int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    int status = vocab <= 0;
    for (int32_t i = 0; i < n && !status; ++i)
        if (tokens[i] >= vocab) status = 1;
    if (!status) status = run(model, tokens, n, vocab, true);
    if (!status) status = run(model, tokens, n, vocab, false);
    if (reference_adapter) llama_adapter_lora_free(reference_adapter);
    llama_model_free(model);
    llama_backend_free();
    if (status) fprintf(stderr, "native llama.cpp comparison failed\n");
    return status;
}
