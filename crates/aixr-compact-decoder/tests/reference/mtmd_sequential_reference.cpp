// Independent one-position-at-a-time external text execution of a prepared
// MTMD image/text input. The original prepared chunks are retained exactly.
// This is test-only reference code, not a native library dependency.
#include "llama.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
struct Reader {
    const std::vector<char> &data;
    size_t offset = 8;
    uint32_t word() {
        require(offset <= data.size() && data.size() - offset >= 4, "truncated input");
        uint32_t v = 0;
        for (unsigned j = 0; j < 4; ++j)
            v |= uint32_t(static_cast<unsigned char>(data[offset++])) << (8*j);
        return v;
    }
    float scalar() {
        uint32_t v = word();
        float out;
        static_assert(sizeof(float) == 4);
        std::memcpy(&out, &v, 4);
        require(std::isfinite(out), "nonfinite media value");
        return out;
    }
};
struct BackendLifetime {
    BackendLifetime() { llama_backend_init(); }
    ~BackendLifetime() { llama_backend_free(); }
};

int main(int argc, char **argv) {
    try {
        require(argc == 4, "usage: model.gguf prepared-batched.bin prepared-sequential.bin");
        std::ifstream in(argv[2], std::ios::binary | std::ios::ate);
        require(bool(in), "open prepared input");
        const auto length = in.tellg();
        require(length >= 20 && length <= (64 << 20), "prepared input size");
        std::vector<char> data(static_cast<size_t>(length));
        in.seekg(0);
        in.read(data.data(), length);
        require(bool(in) && std::memcmp(data.data(), "AXMTMD01", 8) == 0, "prepared input magic");
        Reader reader{data};
        const auto width = reader.word(), vocab = reader.word(), chunks = reader.word();
        require(width == 576 && vocab == 49280 && chunks > 0 && chunks <= 256, "reference model geometry");
        BackendLifetime backend;
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        require(bool(model), "external text model");
        require(llama_model_n_embd_inp(model.get()) == int32_t(width)
                && llama_vocab_n_tokens(llama_model_get_vocab(model.get())) == int32_t(vocab), "model geometry");
        auto p = llama_context_default_params();
        p.n_ctx = 4096; p.n_batch = 256; p.n_ubatch = 256;
        p.n_threads = 2; p.n_threads_batch = 2;
        p.type_k = GGML_TYPE_F32; p.type_v = GGML_TYPE_F32; p.type_act = GGML_TYPE_F32;
        p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        p.offload_kqv = false; p.op_offload = false;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), p), llama_free);
        require(bool(ctx), "external text context");
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        require(bool(batch), "external batch");
        std::vector<float> embedding(width);
        int32_t pos = 0;
        for (uint32_t i = 0; i < chunks; ++i) {
            const auto kind = reader.word(), count = reader.word();
            require(kind <= 1 && count > 0 && count <= 4096u - uint32_t(pos), "chunk bounds");
            for (uint32_t j = 0; j < count; ++j) {
                llama_batch_ext_clear(batch.get());
                int32_t index = -1;
                if (kind == 0) {
                    const auto token = reader.word();
                    require(token < vocab, "token bound");
                    index = llama_batch_ext_add_token(batch.get(), 0, llama_token(token));
                } else {
                    for (float &value : embedding) value = reader.scalar();
                    index = llama_batch_ext_add_embd(batch.get(), 0, {embedding.data(), 1, width});
                }
                require(index == 0, "external sequential batch index");
                llama_pos position = pos++;
                require(llama_batch_ext_set_pos(batch.get(), index, &position), "external position");
                require(llama_batch_ext_set_output_logits(batch.get(), index, true), "external logits selection");
                require(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "external sequential decode");
            }
        }
        const size_t end = reader.offset;
        require(data.size() - end == size_t(vocab) * 4, "original logits length");
        for (uint32_t i = 0; i < vocab; ++i) (void)reader.scalar();
        const float *logits = llama_get_logits_ith(ctx.get(), -1);
        require(logits != nullptr, "missing sequential logits");
        std::ofstream out(argv[3], std::ios::binary | std::ios::trunc);
        require(bool(out), "open sequential output");
        out.write(data.data(), static_cast<std::streamsize>(end));
        for (uint32_t i = 0; i < vocab; ++i) {
            require(std::isfinite(logits[i]), "nonfinite logits");
            uint32_t bits; std::memcpy(&bits, &logits[i], 4);
            for (unsigned j = 0; j < 4; ++j) out.put(char(bits >> (8*j)));
        }
        require(bool(out), "write sequential output");
        std::cerr << "actual external sequential positions " << pos << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "sequential reference: " << e.what() << '\n';
        return 1;
    }
}
