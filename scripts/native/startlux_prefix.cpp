// In-memory StartLux readout for llama.cpp. Only the instructor-owned token
// prefix crosses score calls. Each call creates and destroys a private context
// so neither recurrent state nor attention state from a writer can survive it.
#include <ggml-backend.h>
#include <llama.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#ifdef _WIN32
#define STARTLUX_API extern "C" __declspec(dllexport)
#else
#define STARTLUX_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
using Batch = std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>;

struct Engine {
    Model model{nullptr, llama_model_free};
    int32_t context_size = 0;
    int32_t vocabulary = 0;
    std::mutex mutex;
    std::vector<llama_token> prefix;
    std::vector<uint8_t> snapshot;

    void clear() {
        std::vector<llama_token>().swap(prefix);
        std::vector<uint8_t>().swap(snapshot);
    }
};

void quiet_log(ggml_log_level, const char *, void *) {}

bool decode_range(llama_context *ctx, llama_batch_ext *batch, const llama_token *tokens,
                  int32_t begin, int32_t end, bool read_last_logit) {
    const auto limit = static_cast<int32_t>(llama_n_batch(ctx));
    for (int32_t first = begin; first < end;) {
        const int32_t stop = std::min(end, first + limit);
        llama_batch_ext_clear(batch);
        for (int32_t pos = first; pos < stop; ++pos) {
            const int32_t row = llama_batch_ext_add_token(batch, 0, tokens[pos]);
            if (row < 0 || !llama_batch_ext_set_pos(batch, row, &pos) ||
                !llama_batch_ext_set_output_logits(batch, row, read_last_logit && pos == end - 1)) {
                return false;
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            return false;
        }
        first = stop;
    }
    return llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == end - 1;
}

void snapshot_prefix(Engine &engine, llama_context *ctx, const llama_token *ids, int32_t prefix_len) {
    // All allocations are local until a complete, instructor-only snapshot
    // exists. Avoid retaining an unbounded second copy on small machines.
    constexpr size_t max_snapshot_bytes = 512ULL * 1024 * 1024;
    llama_synchronize(ctx);
    const size_t size = llama_state_seq_get_size(ctx, 0);
    if (size == 0 || size > max_snapshot_bytes) {
        return;
    }
    std::vector<uint8_t> saved(size);
    if (llama_state_seq_get_data(ctx, saved.data(), saved.size(), 0) != saved.size()) {
        return;
    }
    std::vector<llama_token> key(ids, ids + prefix_len);
    engine.snapshot.swap(saved);
    engine.prefix.swap(key);
}

bool read_letters(llama_context *ctx, int32_t vocabulary, const int32_t *letters,
                  int32_t count, float *logprobs) {
    const float *logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        return false;
    }
    const float maximum = *std::max_element(logits, logits + vocabulary);
    if (!std::isfinite(maximum)) {
        return false;
    }
    double sum = 0;
    for (int32_t id = 0; id < vocabulary; ++id) {
        sum += std::exp(static_cast<double>(logits[id]) - maximum);
    }
    const double normalizer = maximum + std::log(sum);
    if (!std::isfinite(normalizer)) {
        return false;
    }
    for (int32_t i = 0; i < count; ++i) {
        logprobs[i] = static_cast<float>(logits[letters[i]] - normalizer);
        if (!std::isfinite(logprobs[i])) {
            return false;
        }
    }
    return true;
}

} // namespace

STARTLUX_API void *startlux_open(const char *model_path, int32_t context_size) noexcept {
    if (!model_path || !*model_path || context_size < 256 || context_size > 65536) {
        return nullptr;
    }
    try {
        static std::once_flag initialize;
        std::call_once(initialize, [] {
            llama_log_set(quiet_log, nullptr);
            ggml_backend_load_all();
            llama_backend_init();
        });
        auto engine = std::make_unique<Engine>();
        auto params = llama_model_default_params();
        params.n_gpu_layers = 99;  // same offload setting as the bundled server
        params.progress_callback = [](float, void *) { return true; };
        engine->model.reset(llama_model_load_from_file(model_path, params));
        if (!engine->model) {
            return nullptr;
        }
        engine->context_size = context_size;
        engine->vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(engine->model.get()));
        return engine->vocabulary > 0 ? engine.release() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

STARTLUX_API int32_t startlux_score(void *handle, const int32_t *ids, int32_t n_ids,
                                    int32_t prefix_len, const int32_t *letters, int32_t n_letters,
                                    float *logprobs, int32_t *reused) noexcept {
    auto *engine = static_cast<Engine *>(handle);
    if (!engine || !ids || !letters || !logprobs || !reused || n_ids < 1 ||
        n_ids >= engine->context_size || prefix_len < 0 || prefix_len >= n_ids ||
        n_letters < 2 || n_letters > engine->vocabulary) {
        return 1;
    }
    *reused = 0;
    try {
        std::lock_guard<std::mutex> lock(engine->mutex);
        const auto valid_id = [engine](int32_t id) { return id >= 0 && id < engine->vocabulary; };
        if (!std::all_of(ids, ids + n_ids, valid_id) || !std::all_of(letters, letters + n_letters, valid_id)) {
            return 1;
        }
        auto params = llama_context_default_params();
        params.n_ctx = engine->context_size;
        params.n_batch = std::min(engine->context_size, 2048);
        params.n_ubatch = std::min(engine->context_size, 512);
        params.n_seq_max = 1;
        Context ctx(llama_init_from_model(engine->model.get(), params), llama_free);
        if (!ctx || llama_n_ctx_seq(ctx.get()) < static_cast<uint32_t>(n_ids)) {
            return 2;
        }
        Batch batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        if (!batch) {
            return 2;
        }
        // Snapshot only after a complete logical prefill batch. Splitting the
        // final partial batch differently from a plain decode can select a
        // different GPU kernel and change borderline option probabilities.
        const int32_t batch_width = static_cast<int32_t>(llama_n_batch(ctx.get()));
        if (batch_width < 1) {
            return 2;
        }
        prefix_len -= prefix_len % batch_width;
        const bool hit = prefix_len > 0 && engine->prefix.size() == static_cast<size_t>(prefix_len) &&
                         std::equal(engine->prefix.begin(), engine->prefix.end(), ids);
        if (hit) {
            const size_t restored = llama_state_seq_set_data(ctx.get(), engine->snapshot.data(),
                                                             engine->snapshot.size(), 0);
            if (restored != engine->snapshot.size() ||
                llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) != prefix_len - 1) {
                engine->clear();
                return 3;
            }
            *reused = prefix_len;
        } else if (prefix_len > 0) {
            engine->clear();
            if (!decode_range(ctx.get(), batch.get(), ids, 0, prefix_len, false)) {
                return 4;
            }
            try {
                snapshot_prefix(*engine, ctx.get(), ids, prefix_len);
            } catch (const std::bad_alloc &) {
                // If optional snapshot memory is unavailable, continue the
                // complete evaluation without holding an instructor checkpoint.
            }
        }
        if (!decode_range(ctx.get(), batch.get(), ids, prefix_len, n_ids, true)) {
            return 4;
        }
        return read_letters(ctx.get(), engine->vocabulary, letters, n_letters, logprobs) ? 0 : 5;
    } catch (...) {
        return 6;
    }
}

STARTLUX_API void startlux_clear(void *handle) {
    if (handle) {
        auto *engine = static_cast<Engine *>(handle);
        std::lock_guard<std::mutex> lock(engine->mutex);
        engine->clear();
    }
}

STARTLUX_API int32_t startlux_cached_tokens(void *handle) {
    if (!handle) {
        return 0;
    }
    auto *engine = static_cast<Engine *>(handle);
    std::lock_guard<std::mutex> lock(engine->mutex);
    return static_cast<int32_t>(engine->prefix.size());
}

STARTLUX_API void startlux_close(void *handle) {
    delete static_cast<Engine *>(handle);
}
