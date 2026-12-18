#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llm {

enum class NormType {
    RMSNorm = 0,
    LayerNorm = 1,
};

enum class RopeLayout {
    Neox = 0,         // half-rotate: (x[i], x[i + rotary_dim/2])
    Interleaved = 1,  // adjacent pairs: (x[2*i], x[2*i + 1])
};

enum class RopeScalingType {
    None = 0,
    Linear = 1,
    Ntk = 2,
    Yarn = 3,
    Llama3 = 4,
};

enum class FfnKind {
    SwiGLU = 0,
    GeGLU = 1,
    MLP = 2,
};

enum class Activation {
    SiLU = 0,
    GELU = 1,
    GELU_Tanh = 2,
    ReLU = 3,
};

enum class LayerType {
    Global = 0,
    Local = 1,
};

// Pure data specification for a generic decoder-only transformer.
// All family differences live here as data, never as model_type if-statements in core runtime.
struct ArchSpec {
    // Identity & core dimensions
    std::string model_type;
    int32_t vocab_size = 0;
    int32_t hidden_size = 0;
    int32_t n_layers = 0;
    int32_t max_position_embeddings = 0;

    // Normalization
    NormType norm_type = NormType::RMSNorm;
    float norm_eps = 1e-6f;
    float norm_weight_offset = 0.0f;  // 0.0 for standard, 1.0 for Gemma (1 + w)
    bool sandwich_norm = false;       // true for pre + post attn/ffn norms

    // Attention
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;             // explicit (not always hidden_size / n_heads)
    bool qkv_bias = false;
    bool o_bias = false;
    bool qk_norm = false;
    float qk_norm_eps = 1e-6f;
    float attn_scale = 0.0f;          // 0.0 => 1 / sqrt(head_dim)
    float attn_logit_softcap = 0.0f;  // 0.0 => disabled
    int32_t sliding_window = 0;       // 0 => full causal; > 0 => window on Local layers

    // RoPE
    RopeLayout rope_layout = RopeLayout::Neox;
    float rope_partial_rotary_factor = 1.0f;
    RopeScalingType rope_scaling_type = RopeScalingType::None;
    float rope_scaling_factor = 1.0f;
    float rope_scaling_low_freq_factor = 1.0f;
    float rope_scaling_high_freq_factor = 4.0f;
    int32_t rope_scaling_orig_max_pos = 8192;
    double rope_theta_global = 10000.0;
    double rope_theta_local = 0.0;    // 0.0 => use rope_theta_global

    // FFN
    FfnKind ffn_kind = FfnKind::SwiGLU;
    Activation ffn_activation = Activation::SiLU;
    int32_t intermediate_size = 0;
    bool ffn_bias = false;

    // Embeddings & output head
    bool tie_word_embeddings = false;
    float embedding_scale = 1.0f;
    float final_logit_softcap = 0.0f;  // 0.0 => disabled

    // Per-layer pattern (length n_layers). Uniform = all Global.
    std::vector<LayerType> layer_types;

    // Special token IDs from model config
    int32_t bos_token_id = -1;
    std::vector<int32_t> eos_token_ids;

    int32_t rotary_dim() const {
        int32_t d = static_cast<int32_t>(static_cast<float>(head_dim) * rope_partial_rotary_factor);
        return (d / 2) * 2;
    }

    double layer_rope_theta(int32_t layer_idx) const {
        if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_types.size() &&
            layer_types[static_cast<size_t>(layer_idx)] == LayerType::Local &&
            rope_theta_local > 0.0) {
            return rope_theta_local;
        }
        return rope_theta_global;
    }

    int32_t layer_sliding_window(int32_t layer_idx) const {
        if (sliding_window <= 0) return 0;
        if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_types.size() &&
            layer_types[static_cast<size_t>(layer_idx)] == LayerType::Local) {
            return sliding_window;
        }
        return 0;
    }
};

}  // namespace llm
