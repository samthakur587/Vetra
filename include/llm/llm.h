#ifndef LLM_ENGINE_LLM_H
#define LLM_ENGINE_LLM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct llm_engine llm_engine;

typedef enum llm_status {
    LLM_OK = 0,
    LLM_ERR_INVALID_ARG = -1,
    LLM_ERR_IO = -2,
    LLM_ERR_FORMAT = -3,
    LLM_ERR_UNSUPPORTED = -4,
    LLM_ERR_OOM = -5,
    LLM_ERR_CANCELLED = -6,
    LLM_ERR_CONTEXT_FULL = -7,
    LLM_ERR_INTERNAL = -8
} llm_status;

typedef enum llm_backend {
    LLM_BACKEND_AUTO = 0,
    LLM_BACKEND_CPU_REF = 1,
    LLM_BACKEND_CPU = 2,
    LLM_BACKEND_VULKAN = 3,
    LLM_BACKEND_METAL = 4
} llm_backend;

typedef struct llm_config {
    const char* model_path;
    int32_t n_threads;   /* 0 = auto */
    int32_t max_ctx;     /* 0 = model default (capped conservatively) */
    int32_t backend;     /* llm_backend */
} llm_config;

typedef struct llm_params {
    int32_t max_new_tokens;
    float temperature;        /* <= 0.0f means greedy */
    int32_t top_k;            /* <= 0 disables */
    float top_p;              /* <= 0 or >= 1 disables */
    float repetition_penalty; /* 1.0f disables */
    uint64_t seed;
} llm_params;

typedef struct llm_stats {
    double ttft_ms;
    double prefill_tok_per_sec;
    double decode_tok_per_sec;
    int32_t prompt_tokens;
    int32_t generated_tokens;
    uint64_t rss_bytes;
} llm_stats;

typedef struct llm_runtime_info {
    int32_t resolved_backend;   /* actual llm_backend in use */
    int32_t active_threads;     /* active CPU worker threads */
    int32_t logical_cores;      /* total logical CPU cores */
    int32_t big_cores;          /* detected performance cores */
    uint64_t gpu_memory_bytes;  /* Vulkan GPU weight+KV allocation (0 if CPU) */
    char device_name[128];      /* e.g. "ARM NEON + SDOT" or "Mali-G57 MC2" */
} llm_runtime_info;

/* Callback receives UTF-8 text piece (not necessarily NUL-terminated).
 * Return 0 to continue generation, non-zero to stop early. */
typedef int (*llm_token_cb)(const char* text, size_t len, void* user);

/* Callback for synthetic prefill+decode benchmark progress.
 * phase: 0 = prefilling, 1 = decoding. Return 0 to continue, non-zero to stop. */
typedef int (*llm_bench_progress_cb)(int32_t phase,
                                     int32_t completed_tokens,
                                     int32_t total_tokens,
                                     double live_tok_per_sec,
                                     void* user);

llm_engine* llm_create(const llm_config* config);

int llm_generate(llm_engine* engine,
                 const char* messages_json,
                 const llm_params* params,
                 llm_token_cb cb,
                 void* user);

int llm_run_benchmark(llm_engine* engine,
                      int32_t prefill_tokens,
                      int32_t decode_tokens,
                      llm_bench_progress_cb progress_cb,
                      void* user,
                      llm_stats* out_stats);

void llm_cancel(llm_engine* engine);

void llm_get_stats(llm_engine* engine, llm_stats* stats);

void llm_get_runtime_info(llm_engine* engine, llm_runtime_info* info);

void llm_destroy(llm_engine* engine);

#ifdef __cplusplus
}
#endif

#endif /* LLM_ENGINE_LLM_H */
