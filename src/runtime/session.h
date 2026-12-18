#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "backends/cpu/threadpool.h"
#include "llm/llm.h"
#include "model/arch_spec.h"
#include "model/decoder.h"
#include "model/weights_loader.h"
#include "runtime/arena.h"
#include "runtime/kv_cache.h"
#include "runtime/sampler.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"
#include "util/status.h"

namespace llm {

#if defined(LLM_HAS_VULKAN)
namespace vk {
class VulkanBackend;
}
#endif

// Owns model weights, generic decoder, tokenizer, chat template, ThreadPool, preallocated KV cache & Arena.
class Session {
public:
    Session();
    ~Session();

    Status init(const llm_config& config, int kv_dtype_override = -1);

    // Public chat generation entry point (matches llm_generate C API).
    Status generate(std::string_view messages_json,
                    const llm_params& params,
                    llm_token_cb cb,
                    void* user);

    // Low-level generation directly from token IDs (used by CLI, bench, & golden parity tests).
    // Performs ZERO heap allocations inside the decode loop when out_generated_ids is pre-reserved or null.
    Status generate_tokens(const std::vector<int32_t>& prompt_tokens,
                           const llm_params& params,
                           llm_token_cb cb,
                           void* user,
                           std::vector<int32_t>* out_generated_ids = nullptr);

    // Single prefill forward pass returning final-position logits and optional layer hook.
    Status forward_prefill(const std::vector<int32_t>& prompt_tokens,
                           std::vector<float>* out_logits,
                           LayerDebugHook debug_hook = nullptr,
                           void* debug_user = nullptr);

    // Single-token decode step (zero heap allocations; assumes prefill already ran).
    Status decode_one_token(int32_t token_id, int32_t pos, float* out_logits_or_null = nullptr);

    // Run prefill only (no decode); prepares kv_cache_ and internal logits_ for decode_one_token().
    Status prefill_only(const int32_t* token_ids, int32_t seq_len);

    // Run exact synthetic prefill + decode benchmark (ignores EOS, supports cancellation & live progress).
    Status run_benchmark(int32_t prefill_tokens,
                         int32_t decode_tokens,
                         llm_bench_progress_cb progress_cb,
                         void* user,
                         llm_stats* out_stats);

    // Current logits buffer [vocab_size] from the most recent prefill/decode step.
    const float* last_logits() const { return logits_.data(); }

    void cancel();
    void get_stats(llm_stats* out) const;
    void get_runtime_info(llm_runtime_info* out) const;

    const ArchSpec& arch_spec() const { return spec_; }
    const WeightsLoader& weights() const { return weights_; }
    const Tokenizer* tokenizer() const { return tokenizer_.get(); }
    const ChatTemplate& chat_template() const { return chat_template_; }
    bool has_chat_template() const { return has_chat_template_; }
    int32_t max_ctx() const { return max_ctx_; }
    int32_t resolved_backend() const { return backend_; }
    int32_t num_threads() const { return pool_.num_threads(); }
    KvDType kv_dtype() const { return kv_cache_.dtype(); }
    size_t kv_cache_bytes() const;
    size_t arena_bytes() const { return arena_.capacity(); }

private:
    bool is_eos(int32_t tok) const;
    int32_t kv_cur_len() const;
    void set_kv_cur_len(int32_t len);
    void reset_kv_cache();
    Status run_decoder(const int32_t* token_ids,
                       int32_t seq_len,
                       int32_t pos_offset,
                       LayerDebugHook debug_hook,
                       void* debug_user);

    WeightsLoader weights_;
    ArchSpec spec_;
    Decoder decoder_;
#if defined(LLM_HAS_VULKAN)
    std::unique_ptr<vk::VulkanBackend> vk_backend_;
#endif
    std::unique_ptr<Tokenizer> tokenizer_;
    ChatTemplate chat_template_;
    bool has_chat_template_ = false;

    int32_t backend_ = LLM_BACKEND_CPU;
    int32_t max_ctx_ = 0;
    int32_t prefill_chunk_size_ = 256;
    ThreadPool pool_;
    KvCache kv_cache_;
    Arena arena_;
    std::vector<float> logits_;
    Sampler sampler_;

    // Preallocated decode-loop scratch buffers (zero heap allocations in decode)
    std::vector<int32_t> history_;
    std::vector<int32_t> kv_tokens_;  // Token IDs currently stored in kv_cache_ (prefix cache)
    StreamingDetokenizer detok_;
    std::string piece_buf_;

    std::atomic<bool> cancelled_{false};
    mutable std::mutex stats_mu_;
    llm_stats stats_{};
};

}  // namespace llm
