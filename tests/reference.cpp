// Offline oracle only. Build against llama.cpp bb4caa754.
#include <llama.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    const bool tokenize_only = argc == 4 && std::string(argv[3]) == "--tokenize-only";
    const bool fp32 = (argc == 5 || argc == 6) && std::string(argv[3]) == "--fp32-logits";
    const int steps = fp32 && argc == 6 ? std::stoi(argv[5]) : 16;
    if (steps < 1 || steps > 16) return 1;
    const bool save = fp32 || (argc == 5 && std::string(argv[3]) == "--logits");
    if (argc != 3 && !tokenize_only && !save) return 1;
    std::ofstream output;
    if (save) output.open(argv[4], std::ios::binary);
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = tokenize_only;
    params.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], params);
    if (!model) return 2;
    const auto *vocab = llama_model_get_vocab(model);
    llama_chat_message messages[] = {
        {"system", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"user", argv[2]},
    };
    char text[8192];
    int len = llama_chat_apply_template(llama_model_chat_template(model, nullptr),
                                        messages, 2, true, text, sizeof(text));
    if (len <= 0 || len >= int(sizeof(text))) return 3;
    std::cout.write(text, len);
    std::vector<llama_token> ids(512);
    int count = llama_tokenize(vocab, text, len, ids.data(), ids.size(), false, true);
    if (count <= 0 || count > 512 - steps) return 4;
    std::cout << "IDS";
    for (int i = 0; i < count; i++) std::cout << ' ' << ids[i];
    std::cout << '\n';
    if (tokenize_only) {
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    auto options = llama_context_default_params();
    options.n_ctx = 512;
    if (fp32) {
        options.type_k = options.type_v = GGML_TYPE_F32;
        options.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    auto *ctx = llama_init_from_model(model, options);
    if (!ctx) return 5;
    for (int step = 0; step < steps; step++) {
        // Re-evaluate the entire prefix without reusing any previous KV.
        llama_memory_clear(llama_get_memory(ctx), true);
        auto batch = llama_batch_get_one(ids.data(), count);
        llama_token token = -1;
        if (llama_decode(ctx, batch) != 0) return 6;
        auto *logits = llama_get_logits_ith(ctx, -1);
        if (save && !output.write(reinterpret_cast<char *>(logits),
                                  llama_vocab_n_tokens(vocab) * sizeof(float))) return 8;
        float best = -INFINITY, second = -INFINITY;
        for (int i = 0; i < llama_vocab_n_tokens(vocab); i++) {
            float x = logits[i];
            if (!std::isfinite(x)) return 7;
            if (x > best) {
                second = best;
                best = x;
                token = i;
            } else second = std::max(second, x);
        }
        std::cout << token << ' ' << best - second << '\n';
        if (llama_vocab_is_eog(vocab, token)) break;
        ids[count++] = token;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
