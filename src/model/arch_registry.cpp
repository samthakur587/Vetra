#include "model/arch_registry.h"

#include <cmath>
#include <string>

namespace llm {

namespace {

struct ArchEntry {
    const char* model_type;
    ArchDefaultFn fill_defaults;
};

constexpr ArchEntry kRegistry[] = {
    {"qwen2", &fill_qwen2_arch_defaults},
    {"qwen3", &fill_qwen3_arch_defaults},
};

bool parse_norm_type(std::string_view s, NormType* out) {
    if (s == "rmsnorm") { *out = NormType::RMSNorm; return true; }
    if (s == "layernorm") { *out = NormType::LayerNorm; return true; }
    return false;
}

bool parse_rope_layout(std::string_view s, RopeLayout* out) {
    if (s == "neox") { *out = RopeLayout::Neox; return true; }
    if (s == "interleaved") { *out = RopeLayout::Interleaved; return true; }
    return false;
}

bool parse_rope_scaling_type(std::string_view s, RopeScalingType* out) {
    if (s == "none" || s.empty()) { *out = RopeScalingType::None; return true; }
    if (s == "linear") { *out = RopeScalingType::Linear; return true; }
    if (s == "ntk") { *out = RopeScalingType::Ntk; return true; }
    if (s == "yarn") { *out = RopeScalingType::Yarn; return true; }
    if (s == "llama3") { *out = RopeScalingType::Llama3; return true; }
    return false;
}

bool parse_ffn_kind(std::string_view s, FfnKind* out) {
    if (s == "swiglu") { *out = FfnKind::SwiGLU; return true; }
    if (s == "geglu") { *out = FfnKind::GeGLU; return true; }
    if (s == "mlp") { *out = FfnKind::MLP; return true; }
    return false;
}

bool parse_activation(std::string_view s, Activation* out) {
    if (s == "silu") { *out = Activation::SiLU; return true; }
    if (s == "gelu") { *out = Activation::GELU; return true; }
    if (s == "gelu_tanh") { *out = Activation::GELU_Tanh; return true; }
    if (s == "relu") { *out = Activation::ReLU; return true; }
    return false;
}

bool parse_layer_type(std::string_view s, LayerType* out) {
    if (s == "global") { *out = LayerType::Global; return true; }
    if (s == "local") { *out = LayerType::Local; return true; }
    return false;
}

}  // namespace

Status get_arch_defaults(std::string_view model_type, ArchSpec* out) {
    if (!out) return Status::Error(LLM_ERR_INVALID_ARG, "null ArchSpec output");
    for (const auto& entry : kRegistry) {
        if (model_type == entry.model_type) {
            *out = ArchSpec{};
            entry.fill_defaults(out);
            return Status::Ok();
        }
    }
    return Status::Error(LLM_ERR_UNSUPPORTED,
                         "unsupported model_type: " + std::string(model_type));
}

Status arch_spec_from_json(const JsonValue& json, ArchSpec* out) {
    if (!out || !json.is_object()) {
        return Status::Error(LLM_ERR_FORMAT, "arch_spec must be a JSON object");
    }

    const JsonValue* mt = json.find("model_type");
    if (!mt || !mt->is_string()) {
        return Status::Error(LLM_ERR_FORMAT, "arch_spec missing model_type");
    }

    Status st = get_arch_defaults(mt->as_string(), out);
    if (!st.ok()) return st;
    out->model_type = mt->as_string();

    auto read_i32 = [&](const char* key, int32_t& dst) {
        if (const JsonValue* v = json.find(key); v && v->is_number()) {
            dst = static_cast<int32_t>(v->as_int());
        }
    };
    auto read_f32 = [&](const char* key, float& dst) {
        if (const JsonValue* v = json.find(key); v && v->is_number()) {
            dst = static_cast<float>(v->as_double());
        }
    };
    auto read_f64 = [&](const char* key, double& dst) {
        if (const JsonValue* v = json.find(key); v && v->is_number()) {
            dst = v->as_double();
        }
    };
    auto read_bool = [&](const char* key, bool& dst) {
        if (const JsonValue* v = json.find(key); v && v->is_bool()) {
            dst = v->as_bool();
        }
    };

    read_i32("vocab_size", out->vocab_size);
    read_i32("hidden_size", out->hidden_size);
    read_i32("n_layers", out->n_layers);
    read_i32("max_position_embeddings", out->max_position_embeddings);

    if (const JsonValue* v = json.find("norm_type"); v && v->is_string()) {
        if (!parse_norm_type(v->as_string(), &out->norm_type)) {
            return Status::Error(LLM_ERR_FORMAT, "unknown norm_type: " + v->as_string());
        }
    }
    read_f32("norm_eps", out->norm_eps);
    read_f32("norm_weight_offset", out->norm_weight_offset);
    read_bool("sandwich_norm", out->sandwich_norm);

    read_i32("n_heads", out->n_heads);
    read_i32("n_kv_heads", out->n_kv_heads);
    read_i32("head_dim", out->head_dim);
    read_bool("qkv_bias", out->qkv_bias);
    read_bool("o_bias", out->o_bias);
    read_bool("qk_norm", out->qk_norm);
    out->qk_norm_eps = out->norm_eps;
    read_f32("qk_norm_eps", out->qk_norm_eps);
    read_f32("attn_scale", out->attn_scale);
    read_f32("attn_logit_softcap", out->attn_logit_softcap);
    read_i32("sliding_window", out->sliding_window);

    if (const JsonValue* v = json.find("rope_layout"); v && v->is_string()) {
        if (!parse_rope_layout(v->as_string(), &out->rope_layout)) {
            return Status::Error(LLM_ERR_FORMAT, "unknown rope_layout: " + v->as_string());
        }
    }
    read_f32("rope_partial_rotary_factor", out->rope_partial_rotary_factor);
    if (const JsonValue* v = json.find("rope_scaling_type"); v && v->is_string()) {
        if (!parse_rope_scaling_type(v->as_string(), &out->rope_scaling_type)) {
            return Status::Error(LLM_ERR_FORMAT, "unknown rope_scaling_type: " + v->as_string());
        }
    }
    read_f32("rope_scaling_factor", out->rope_scaling_factor);
    read_f32("rope_scaling_low_freq_factor", out->rope_scaling_low_freq_factor);
    read_f32("rope_scaling_high_freq_factor", out->rope_scaling_high_freq_factor);
    read_i32("rope_scaling_orig_max_pos", out->rope_scaling_orig_max_pos);
    read_f64("rope_theta_global", out->rope_theta_global);
    read_f64("rope_theta_local", out->rope_theta_local);

    if (const JsonValue* v = json.find("ffn_kind"); v && v->is_string()) {
        if (!parse_ffn_kind(v->as_string(), &out->ffn_kind)) {
            return Status::Error(LLM_ERR_FORMAT, "unknown ffn_kind: " + v->as_string());
        }
    }
    if (const JsonValue* v = json.find("ffn_activation"); v && v->is_string()) {
        if (!parse_activation(v->as_string(), &out->ffn_activation)) {
            return Status::Error(LLM_ERR_FORMAT, "unknown ffn_activation: " + v->as_string());
        }
    }
    read_i32("intermediate_size", out->intermediate_size);
    read_bool("ffn_bias", out->ffn_bias);

    read_bool("tie_word_embeddings", out->tie_word_embeddings);
    read_f32("embedding_scale", out->embedding_scale);
    read_f32("final_logit_softcap", out->final_logit_softcap);

    if (const JsonValue* lt = json.find("layer_types"); lt && lt->is_array()) {
        out->layer_types.clear();
        out->layer_types.reserve(lt->as_array().size());
        for (const auto& elem : lt->as_array()) {
            LayerType t = LayerType::Global;
            if (!elem.is_string() || !parse_layer_type(elem.as_string(), &t)) {
                return Status::Error(LLM_ERR_FORMAT, "invalid layer_types element");
            }
            out->layer_types.push_back(t);
        }
    } else if (out->n_layers > 0) {
        out->layer_types.assign(static_cast<size_t>(out->n_layers), LayerType::Global);
    }

    read_i32("bos_token_id", out->bos_token_id);
    if (const JsonValue* eos = json.find("eos_token_ids"); eos && eos->is_array()) {
        out->eos_token_ids.clear();
        for (const auto& elem : eos->as_array()) {
            if (elem.is_number()) {
                out->eos_token_ids.push_back(static_cast<int32_t>(elem.as_int()));
            }
        }
    }

    if (out->head_dim <= 0 && out->n_heads > 0 && out->hidden_size > 0) {
        out->head_dim = out->hidden_size / out->n_heads;
    }

    return validate_arch_spec(*out);
}

Status validate_arch_spec(const ArchSpec& spec) {
    if (spec.vocab_size <= 0) return Status::Error(LLM_ERR_FORMAT, "vocab_size must be > 0");
    if (spec.hidden_size <= 0) return Status::Error(LLM_ERR_FORMAT, "hidden_size must be > 0");
    if (spec.n_layers <= 0) return Status::Error(LLM_ERR_FORMAT, "n_layers must be > 0");
    if (spec.n_heads <= 0) return Status::Error(LLM_ERR_FORMAT, "n_heads must be > 0");
    if (spec.n_kv_heads <= 0) return Status::Error(LLM_ERR_FORMAT, "n_kv_heads must be > 0");
    if (spec.n_heads % spec.n_kv_heads != 0) {
        return Status::Error(LLM_ERR_FORMAT, "n_heads must be divisible by n_kv_heads");
    }
    if (spec.head_dim <= 0 || (spec.head_dim % 2) != 0) {
        return Status::Error(LLM_ERR_FORMAT, "head_dim must be positive and even");
    }
    if (spec.intermediate_size <= 0) {
        return Status::Error(LLM_ERR_FORMAT, "intermediate_size must be > 0");
    }
    if (spec.max_position_embeddings <= 0) {
        return Status::Error(LLM_ERR_FORMAT, "max_position_embeddings must be > 0");
    }
    if (!spec.layer_types.empty() &&
        static_cast<int32_t>(spec.layer_types.size()) != spec.n_layers) {
        return Status::Error(LLM_ERR_FORMAT, "layer_types length must equal n_layers");
    }
    if (spec.rope_partial_rotary_factor <= 0.0f || spec.rope_partial_rotary_factor > 1.0f) {
        return Status::Error(LLM_ERR_FORMAT, "rope_partial_rotary_factor must be in (0, 1]");
    }
    if (spec.rope_theta_global <= 0.0 || !std::isfinite(spec.rope_theta_global)) {
        return Status::Error(LLM_ERR_FORMAT, "rope_theta_global must be positive and finite");
    }
    return Status::Ok();
}

}  // namespace llm
