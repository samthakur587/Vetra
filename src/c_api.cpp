#include "llm/llm.h"

#include <new>

#include "runtime/session.h"
#include "util/logging.h"

struct llm_engine {
    llm::Session session;
};

extern "C" {

llm_engine* llm_create(const llm_config* config) {
    if (!config || !config->model_path) {
        LLM_LOG_ERROR("llm_create: null config or model_path");
        return nullptr;
    }
    llm_engine* engine = new (std::nothrow) llm_engine();
    if (!engine) {
        LLM_LOG_ERROR("llm_create: allocation failed");
        return nullptr;
    }
    llm::Status st = engine->session.init(*config);
    if (!st.ok()) {
        LLM_LOG_ERROR("llm_create failed (%d): %s", static_cast<int>(st.code),
                      st.message.c_str());
        delete engine;
        return nullptr;
    }
    return engine;
}

int llm_generate(llm_engine* engine,
                 const char* messages_json,
                 const llm_params* params,
                 llm_token_cb cb,
                 void* user) {
    if (!engine || !messages_json) {
        return LLM_ERR_INVALID_ARG;
    }
    llm_params effective{};
    if (params) {
        effective = *params;
    } else {
        effective.max_new_tokens = 128;
        effective.temperature = 0.0f;
        effective.top_k = 0;
        effective.top_p = 1.0f;
        effective.repetition_penalty = 1.0f;
        effective.seed = 0;
    }
    llm::Status st = engine->session.generate(messages_json, effective, cb, user);
    if (!st.ok() && st.code != LLM_ERR_CANCELLED) {
        LLM_LOG_ERROR("llm_generate failed (%d): %s", static_cast<int>(st.code),
                      st.message.c_str());
    }
    return static_cast<int>(st.code);
}

int llm_run_benchmark(llm_engine* engine,
                      int32_t prefill_tokens,
                      int32_t decode_tokens,
                      llm_bench_progress_cb progress_cb,
                      void* user,
                      llm_stats* out_stats) {
    if (!engine) return LLM_ERR_INVALID_ARG;
    llm::Status st = engine->session.run_benchmark(prefill_tokens, decode_tokens, progress_cb,
                                                   user, out_stats);
    if (!st.ok() && st.code != LLM_ERR_CANCELLED) {
        LLM_LOG_ERROR("llm_run_benchmark failed (%d): %s", static_cast<int>(st.code),
                      st.message.c_str());
    }
    return static_cast<int>(st.code);
}

void llm_cancel(llm_engine* engine) {
    if (!engine) return;
    engine->session.cancel();
}

void llm_get_stats(llm_engine* engine, llm_stats* stats) {
    if (!engine || !stats) return;
    engine->session.get_stats(stats);
}

void llm_get_runtime_info(llm_engine* engine, llm_runtime_info* info) {
    if (!engine || !info) return;
    engine->session.get_runtime_info(info);
}

void llm_destroy(llm_engine* engine) {
    delete engine;
}

}  // extern "C"
