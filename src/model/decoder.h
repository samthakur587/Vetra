#pragma once

#include <cstdint>
#include <vector>

#include "backends/cpu/threadpool.h"
#include "model/arch_spec.h"
#include "model/weights_loader.h"
#include "runtime/arena.h"
#include "runtime/kv_cache.h"
#include "util/status.h"

namespace llm {

// Optional debug hook invoked after each transformer layer (layer_idx = 0..n_layers-1),
// and with layer_idx = -1 after embedding lookup, and layer_idx = n_layers after final norm.
using LayerDebugHook = void (*)(int32_t layer_idx,
                                const float* hidden,
                                int32_t seq_len,
                                int32_t hidden_size,
                                void* user);

// Generic config-driven decoder-only transformer driven purely by ArchSpec.
class Decoder {
public:
    Status init(const ArchSpec& spec, const WeightsLoader& weights);

    // Compute required scratch arena size in bytes for given max_seq_len, max_ctx, and n_threads.
    size_t required_arena_bytes(int32_t max_seq_len,
                                int32_t max_ctx,
                                int32_t n_threads = 1) const;

    // Scalar FP32 reference forward pass (Phase 1 oracle).
    Status forward(const int32_t* token_ids,
                   int32_t seq_len,
                   int32_t pos_offset,
                   KvCache* kv_cache,
                   Arena* arena,
                   float* logits_out,
                   LayerDebugHook debug_hook = nullptr,
                   void* debug_user = nullptr) const;

    // Optimized CPU backend forward pass (Phase 2: INT4/INT8 NEON/AVX2, fused ops, FP16/INT8 KV,
    // big-core pinned ThreadPool, zero heap allocations).
    Status forward_cpu(const int32_t* token_ids,
                       int32_t seq_len,
                       int32_t pos_offset,
                       KvCache* kv_cache,
                       Arena* arena,
                       ThreadPool* pool,
                       float* logits_out,
                       LayerDebugHook debug_hook = nullptr,
                       void* debug_user = nullptr) const;

    const ArchSpec& spec() const { return spec_; }

    static void precompute_inv_freq(const ArchSpec& spec, double theta, std::vector<double>* out);

private:
    struct LayerWeights {
        const TensorView* attn_norm_w = nullptr;
        const TensorView* attn_norm_b = nullptr;
        const TensorView* q_w = nullptr;
        const TensorView* q_b = nullptr;
        const TensorView* k_w = nullptr;
        const TensorView* k_b = nullptr;
        const TensorView* v_w = nullptr;
        const TensorView* v_b = nullptr;
        const TensorView* o_w = nullptr;
        const TensorView* o_b = nullptr;
        const TensorView* q_norm_w = nullptr;
        const TensorView* k_norm_w = nullptr;
        const TensorView* post_attn_norm_w = nullptr;
        const TensorView* post_attn_norm_b = nullptr;

        const TensorView* ffn_norm_w = nullptr;
        const TensorView* ffn_norm_b = nullptr;
        const TensorView* ffn_gate_w = nullptr;
        const TensorView* ffn_gate_b = nullptr;
        const TensorView* ffn_up_w = nullptr;
        const TensorView* ffn_up_b = nullptr;
        const TensorView* ffn_down_w = nullptr;
        const TensorView* ffn_down_b = nullptr;
        const TensorView* post_ffn_norm_w = nullptr;
        const TensorView* post_ffn_norm_b = nullptr;
    };

    void apply_norm(const float* x,
                    const TensorView& weight,
                    const TensorView* bias,
                    int32_t seq_len,
                    int32_t dim,
                    float eps,
                    float* out,
                    bool fast_cpu = false) const;

    ArchSpec spec_;
    const TensorView* tok_emb_w_ = nullptr;
    const TensorView* final_norm_w_ = nullptr;
    const TensorView* final_norm_b_ = nullptr;
    const TensorView* lm_head_w_ = nullptr;
    std::vector<LayerWeights> layers_;
    std::vector<double> inv_freq_global_;
    std::vector<double> inv_freq_local_;
};

}  // namespace llm
