// Offline oracle only. Build against llama.cpp bb4caa754.
#include <llama.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>

// Qwen2.5-3B in bb4caa754. Observe the cache inputs after bias and
// reshape for V and after RoPE for K. Both are [128, 2, tokens] on CPU.
struct FinalKV {
    std::vector<float> keys, values;

    static bool observe(ggml_tensor *t, bool ask, void *data) {
        const bool key = t->op == GGML_OP_ROPE && std::string(t->name) == "Kcur-35";
        const bool value = t->op == GGML_OP_RESHAPE && std::string(t->name) == "Vcur-35";
        if (ask) return key || value;
        auto &kv = *static_cast<FinalKV *>(data);
        auto &out = key ? kv.keys : kv.values;
        if (t->type != GGML_TYPE_F32 || t->ne[0] != 128 || t->ne[1] != 2 || t->ne[2] != 512 ||
            t->ne[3] != 1 || t->nb[0] != 4 || t->nb[1] != 512 || t->nb[2] != 1024 || !out.empty()) return false;
        auto *start = static_cast<const float *>(t->data);
        out.assign(start, start + 512 * 256);
        return true;
    }
};

static bool save_kv(llama_model *model, const char *path) {
    std::vector<llama_token> ids(512);
    for (auto &id : ids) if (!(std::cin >> id)) return false;
    FinalKV kv;
    auto options = llama_context_default_params();
    options.n_ctx = options.n_batch = options.n_ubatch = ids.size();
    options.type_k = options.type_v = GGML_TYPE_F32;
    options.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    options.offload_kqv = options.op_offload = false;
    options.cb_eval = FinalKV::observe;
    options.cb_eval_user_data = &kv;
    auto *ctx = llama_init_from_model(model, options);
    if (!ctx) return false;
    const int result = llama_decode(ctx, llama_batch_get_one(ids.data(), ids.size()));
    llama_free(ctx);
    if (result || kv.keys.empty() || kv.values.empty()) return false;
    std::ofstream output(path, std::ios::binary);
    for (const auto *part : {&kv.keys, &kv.values})
        output.write(reinterpret_cast<const char *>(part->data()), part->size() * sizeof(float));
    output.close();
    return output.good();
}

int main(int argc, char **argv) {
    const bool kv = argc == 4 && std::string(argv[2]) == "--fp32-kv";
    const bool tokenize_only = argc == 4 && std::string(argv[3]) == "--tokenize-only";
    const bool continuation = argc == 7 && std::string(argv[6]) == "--continue";
    const bool cached = argc == 6 && std::string(argv[3]) == "--cached-logits";
    const bool long_logits = cached || ((argc == 6 || continuation) && std::string(argv[3]) == "--long-logits");
    const int capacity = long_logits ? 8192 : 512;
    const bool fp32 = long_logits || ((argc == 5 || argc == 6) && std::string(argv[3]) == "--fp32-logits");
    const int steps = fp32 && argc >= 6 ? std::stoi(argv[5]) : 16;
    if (steps < 1 || steps > (cached ? 256 : 16)) return 1;
    const bool save = fp32 || (argc == 5 && std::string(argv[3]) == "--logits");
    if (argc != 3 && !tokenize_only && !save && !kv) return 1;
    std::ofstream output;
    if (save) output.open(argv[4], std::ios::binary);
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = tokenize_only;
    params.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[1], params);
    if (!model) return 2;
    if (kv) {
        const bool ok = save_kv(model, argv[3]);
        llama_model_free(model);
        llama_backend_free();
        return ok ? 0 : 9;
    }
    const auto *vocab = llama_model_get_vocab(model);
    llama_chat_message messages[] = {
        {"system", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"user", argv[2]},
    };
    // The tokenization oracle also checks the long incident logs. Keep the
    // original 512-position logits and KV controls independent of that limit.
    std::vector<char> text(std::string(argv[2]).size() + 1024);
    int len = llama_chat_apply_template(llama_model_chat_template(model, nullptr),
                                        messages, 2, true, text.data(), text.size());
    if (len <= 0 || len >= int(text.size())) return 3;
    std::cout.write(text.data(), len);
    std::vector<llama_token> ids(tokenize_only ? 8192 : capacity);
    int count = llama_tokenize(vocab, text.data(), len, ids.data(), ids.size(), false, true);
    if (count <= 0 || (!tokenize_only && count > capacity - steps)) return 4;
    if (continuation) {
        llama_token id;
        while (std::cin >> id) {
            if (id < 0 || id >= llama_vocab_n_tokens(vocab) || count >= capacity - steps) return 4;
            ids[count++] = id;
        }
        if (!std::cin.eof()) return 4;
    }
    std::cout << "IDS";
    for (int i = 0; i < count; i++) std::cout << ' ' << ids[i];
    std::cout << '\n';
    if (tokenize_only) {
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    auto options = llama_context_default_params();
    options.n_ctx = capacity;
    if (long_logits) options.n_batch = capacity;
    if (fp32) {
        options.type_k = options.type_v = GGML_TYPE_F32;
        options.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    auto *ctx = llama_init_from_model(model, options);
    if (!ctx) return 5;
    for (int step = 0; step < steps; step++) {
        // Preserve two independent full-prefix checks before extending
        // the second evaluation with up to 254 FP32 cached steps.
        const bool append = cached && step >= 2;
        if (!append) llama_memory_clear(llama_get_memory(ctx), true);
        auto batch = append ? llama_batch_get_one(ids.data() + count - 1, 1)
                            : llama_batch_get_one(ids.data(), count);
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
