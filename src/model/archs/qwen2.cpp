#include "model/arch_registry.h"

namespace llm {

// Qwen2 family architectural defaults. All dimensions and hyperparameters come
// from .llmpk metadata (originating from HF config.json), never hardcoded here.
void fill_qwen2_arch_defaults(ArchSpec* spec) {
    spec->model_type = "qwen2";
    spec->norm_type = NormType::RMSNorm;
    spec->norm_weight_offset = 0.0f;
    spec->sandwich_norm = false;

    spec->qkv_bias = true;
    spec->o_bias = false;
    spec->qk_norm = false;
    spec->attn_scale = 0.0f;
    spec->attn_logit_softcap = 0.0f;

    spec->rope_layout = RopeLayout::Neox;
    spec->rope_partial_rotary_factor = 1.0f;
    spec->rope_scaling_type = RopeScalingType::None;

    spec->ffn_kind = FfnKind::SwiGLU;
    spec->ffn_activation = Activation::SiLU;
    spec->ffn_bias = false;

    spec->embedding_scale = 1.0f;
    spec->final_logit_softcap = 0.0f;
}

}  // namespace llm
