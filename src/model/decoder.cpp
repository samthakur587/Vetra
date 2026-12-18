#include "model/decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "backends/cpu/cpu_kernels.h"
#include "ops/ops.h"
#include "ops/quant_types.h"

namespace llm {

namespace {

const TensorView* require_tensor(const WeightsLoader& w, const std::string& name, Status* err) {
    const TensorView* tv = w.find_tensor(name);
    if (!tv && err && err->ok()) {
        *err = Status::Error(LLM_ERR_FORMAT, "missing required tensor: " + name);
    }
    return tv;
}

inline bool needs_q8_act(const TensorView* tv) {
    return tv && (tv->dtype == DType::INT4_G32 || tv->dtype == DType::INT8);
}

}  // namespace

void Decoder::precompute_inv_freq(const ArchSpec& spec, double theta, std::vector<double>* out) {
    const int32_t rdim = spec.rotary_dim();
    const int32_t half = rdim / 2;
    out->assign(static_cast<size_t>(half > 0 ? half : 0), 0.0);
    if (half <= 0) return;

    double eff_theta = theta;
    if (spec.rope_scaling_type == RopeScalingType::Ntk && spec.rope_scaling_factor > 1.0f) {
        double exp = static_cast<double>(rdim) / static_cast<double>(rdim - 2);
        eff_theta = theta * std::pow(static_cast<double>(spec.rope_scaling_factor), exp);
    }

    constexpr double kPi = 3.14159265358979323846;
    for (int32_t i = 0; i < half; ++i) {
        double freq = 1.0 / std::pow(eff_theta, static_cast<double>(2 * i) / static_cast<double>(rdim));
        if (spec.rope_scaling_type == RopeScalingType::Linear && spec.rope_scaling_factor > 0.0f) {
            freq /= static_cast<double>(spec.rope_scaling_factor);
        } else if (spec.rope_scaling_type == RopeScalingType::Llama3 &&
                   spec.rope_scaling_factor > 0.0f) {
            double wavelen = 2.0 * kPi / freq;
            double low_wl = static_cast<double>(spec.rope_scaling_orig_max_pos) /
                            static_cast<double>(spec.rope_scaling_low_freq_factor);
            double high_wl = static_cast<double>(spec.rope_scaling_orig_max_pos) /
                             static_cast<double>(spec.rope_scaling_high_freq_factor);
            if (wavelen > low_wl) {
                freq /= static_cast<double>(spec.rope_scaling_factor);
            } else if (wavelen >= high_wl) {
                double smooth = (static_cast<double>(spec.rope_scaling_orig_max_pos) / wavelen -
                                 static_cast<double>(spec.rope_scaling_low_freq_factor)) /
                                (static_cast<double>(spec.rope_scaling_high_freq_factor) -
                                 static_cast<double>(spec.rope_scaling_low_freq_factor));
                freq = (1.0 - smooth) * (freq / static_cast<double>(spec.rope_scaling_factor)) +
                       smooth * freq;
            }
        }
        (*out)[static_cast<size_t>(i)] = freq;
    }
}

Status Decoder::init(const ArchSpec& spec, const WeightsLoader& weights) {
    spec_ = spec;
    Status err = Status::Ok();

    tok_emb_w_ = require_tensor(weights, "tok_emb.weight", &err);
    final_norm_w_ = require_tensor(weights, "final_norm.weight", &err);
    if (spec_.norm_type == NormType::LayerNorm) {
        final_norm_b_ = weights.find_tensor("final_norm.bias");
    } else {
        final_norm_b_ = nullptr;
    }

    if (spec_.tie_word_embeddings) {
        lm_head_w_ = tok_emb_w_;
    } else {
        lm_head_w_ = require_tensor(weights, "lm_head.weight", &err);
    }

    layers_.clear();
    layers_.resize(static_cast<size_t>(spec_.n_layers));

    for (int32_t i = 0; i < spec_.n_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        LayerWeights& lw = layers_[static_cast<size_t>(i)];

        lw.attn_norm_w = require_tensor(weights, p + "attn_norm.weight", &err);
        if (spec_.norm_type == NormType::LayerNorm) {
            lw.attn_norm_b = weights.find_tensor(p + "attn_norm.bias");
        }

        lw.q_w = require_tensor(weights, p + "attn.q.weight", &err);
        lw.k_w = require_tensor(weights, p + "attn.k.weight", &err);
        lw.v_w = require_tensor(weights, p + "attn.v.weight", &err);
        lw.o_w = require_tensor(weights, p + "attn.o.weight", &err);

        if (spec_.qkv_bias) {
            lw.q_b = require_tensor(weights, p + "attn.q.bias", &err);
            lw.k_b = require_tensor(weights, p + "attn.k.bias", &err);
            lw.v_b = require_tensor(weights, p + "attn.v.bias", &err);
        }
        if (spec_.o_bias) {
            lw.o_b = require_tensor(weights, p + "attn.o.bias", &err);
        }
        if (spec_.qk_norm) {
            lw.q_norm_w = require_tensor(weights, p + "attn.q_norm.weight", &err);
            lw.k_norm_w = require_tensor(weights, p + "attn.k_norm.weight", &err);
        }
        if (spec_.sandwich_norm) {
            lw.post_attn_norm_w = require_tensor(weights, p + "post_attn_norm.weight", &err);
            if (spec_.norm_type == NormType::LayerNorm) {
                lw.post_attn_norm_b = weights.find_tensor(p + "post_attn_norm.bias");
            }
        }

        lw.ffn_norm_w = require_tensor(weights, p + "ffn_norm.weight", &err);
        if (spec_.norm_type == NormType::LayerNorm) {
            lw.ffn_norm_b = weights.find_tensor(p + "ffn_norm.bias");
        }

        if (spec_.ffn_kind == FfnKind::SwiGLU || spec_.ffn_kind == FfnKind::GeGLU) {
            lw.ffn_gate_w = require_tensor(weights, p + "ffn.gate.weight", &err);
            if (spec_.ffn_bias) {
                lw.ffn_gate_b = require_tensor(weights, p + "ffn.gate.bias", &err);
            }
        }
        lw.ffn_up_w = require_tensor(weights, p + "ffn.up.weight", &err);
        lw.ffn_down_w = require_tensor(weights, p + "ffn.down.weight", &err);
        if (spec_.ffn_bias) {
            lw.ffn_up_b = require_tensor(weights, p + "ffn.up.bias", &err);
            lw.ffn_down_b = require_tensor(weights, p + "ffn.down.bias", &err);
        }

        if (spec_.sandwich_norm) {
            lw.post_ffn_norm_w = require_tensor(weights, p + "post_ffn_norm.weight", &err);
            if (spec_.norm_type == NormType::LayerNorm) {
                lw.post_ffn_norm_b = weights.find_tensor(p + "post_ffn_norm.bias");
            }
        }

        if (!err.ok()) return err;
    }

    precompute_inv_freq(spec_, spec_.rope_theta_global, &inv_freq_global_);
    double local_theta = (spec_.rope_theta_local > 0.0) ? spec_.rope_theta_local
                                                        : spec_.rope_theta_global;
    precompute_inv_freq(spec_, local_theta, &inv_freq_local_);

    return err;
}

size_t Decoder::required_arena_bytes(int32_t max_seq_len,
                                     int32_t max_ctx,
                                     int32_t n_threads) const {
    const size_t s = static_cast<size_t>(max_seq_len);
    const size_t h = static_cast<size_t>(spec_.hidden_size);
    const size_t q_dim = static_cast<size_t>(spec_.n_heads) * static_cast<size_t>(spec_.head_dim);
    const size_t kv_dim =
        static_cast<size_t>(spec_.n_kv_heads) * static_cast<size_t>(spec_.head_dim);
    const size_t inter = static_cast<size_t>(spec_.intermediate_size);
    const size_t nt = static_cast<size_t>(n_threads > 0 ? n_threads : 1);

    size_t floats = 0;
    floats += s * h;       // hidden
    floats += s * h;       // norm_buf
    floats += s * q_dim;   // q
    floats += s * kv_dim;  // k_tmp (used when KvCache is FP16/INT8)
    floats += s * kv_dim;  // v_tmp
    floats += s * q_dim;   // attn_out
    floats += s * h;       // proj_out
    floats += s * inter;   // ffn_gate
    floats += s * inter;   // ffn_up
    floats += nt * static_cast<size_t>(max_ctx);  // per-thread attn scores scratch

    // Dynamic INT8 activation scratch buffer for largest in_dim (max of h, q_dim, inter)
    const size_t max_in_dim = std::max(h, std::max(q_dim, inter));
    const size_t q8_blocks = s * ((max_in_dim + kQuantGroupSize - 1) / kQuantGroupSize);
    const size_t q8_bytes = q8_blocks * sizeof(Q8ActBlock32);

    return floats * sizeof(float) + q8_bytes + 8192;
}

void Decoder::apply_norm(const float* x,
                         const TensorView& weight,
                         const TensorView* bias,
                         int32_t seq_len,
                         int32_t dim,
                         float eps,
                         float* out,
                         bool fast_cpu) const {
    if (spec_.norm_type == NormType::RMSNorm) {
        if (fast_cpu) {
            cpu::rmsnorm_cpu(x, weight, seq_len, dim, eps, spec_.norm_weight_offset, out);
        } else {
            ops::rmsnorm_ref(x, weight, seq_len, dim, eps, spec_.norm_weight_offset, out);
        }
    } else {
        ops::layernorm_ref(x, weight, bias, seq_len, dim, eps, spec_.norm_weight_offset, out);
    }
}

Status Decoder::forward(const int32_t* token_ids,
                        int32_t seq_len,
                        int32_t pos_offset,
                        KvCache* kv_cache,
                        Arena* arena,
                        float* logits_out,
                        LayerDebugHook debug_hook,
                        void* debug_user) const {
    if (!token_ids || seq_len <= 0 || !kv_cache || !arena || !logits_out) {
        return Status::Error(LLM_ERR_INVALID_ARG, "invalid forward arguments");
    }
    if (kv_cache->dtype() != KvDType::FP32) {
        return Status::Error(LLM_ERR_INVALID_ARG, "scalar reference forward requires FP32 KvCache");
    }
    if (pos_offset < 0 || pos_offset + seq_len > kv_cache->max_ctx()) {
        return Status::Error(LLM_ERR_CONTEXT_FULL, "sequence exceeds KV cache capacity");
    }
    for (int32_t t = 0; t < seq_len; ++t) {
        if (token_ids[t] < 0 || token_ids[t] >= spec_.vocab_size) {
            return Status::Error(LLM_ERR_INVALID_ARG, "token_id out of vocab range");
        }
    }

    arena->reset();

    const int32_t h = spec_.hidden_size;
    const int32_t q_dim = spec_.n_heads * spec_.head_dim;
    const int32_t kv_dim = spec_.n_kv_heads * spec_.head_dim;
    const int32_t inter = spec_.intermediate_size;

    float* hidden = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(h));
    float* norm_buf = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(h));
    float* q_buf = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(q_dim));
    float* attn_out =
        arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(q_dim));
    float* proj_out = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(h));
    float* ffn_gate =
        arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(inter));
    float* ffn_up = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(inter));
    float* scores = arena->alloc<float>(static_cast<size_t>(pos_offset + seq_len));

    if (!hidden || !norm_buf || !q_buf || !attn_out || !proj_out || !ffn_gate || !ffn_up ||
        !scores) {
        return Status::Error(LLM_ERR_OOM, "scratch arena exhausted during forward");
    }

    // 1. Token embeddings
    ops::embedding_lookup_ref(*tok_emb_w_, token_ids, seq_len, h, spec_.embedding_scale, hidden);
    if (debug_hook) debug_hook(-1, hidden, seq_len, h, debug_user);

    // 2. Transformer layers
    for (int32_t layer = 0; layer < spec_.n_layers; ++layer) {
        const LayerWeights& lw = layers_[static_cast<size_t>(layer)];

        // Pre-attention norm
        apply_norm(hidden, *lw.attn_norm_w, lw.attn_norm_b, seq_len, h, spec_.norm_eps, norm_buf);

        // Q, K, V projections (K and V written directly into FP32 KV cache at pos_offset)
        float* k_dst = kv_cache->k_at(layer, pos_offset);
        float* v_dst = kv_cache->v_at(layer, pos_offset);

        ops::linear_ref(norm_buf, *lw.q_w, lw.q_b, seq_len, h, q_dim, q_buf);
        ops::linear_ref(norm_buf, *lw.k_w, lw.k_b, seq_len, h, kv_dim, k_dst);
        ops::linear_ref(norm_buf, *lw.v_w, lw.v_b, seq_len, h, kv_dim, v_dst);

        if (spec_.qk_norm) {
            ops::rmsnorm_ref(q_buf, *lw.q_norm_w, seq_len * spec_.n_heads, spec_.head_dim,
                             spec_.qk_norm_eps, spec_.norm_weight_offset, q_buf);
            ops::rmsnorm_ref(k_dst, *lw.k_norm_w, seq_len * spec_.n_kv_heads, spec_.head_dim,
                             spec_.qk_norm_eps, spec_.norm_weight_offset, k_dst);
        }

        const double theta = spec_.layer_rope_theta(layer);
        ops::rope_ref(q_buf, seq_len, spec_.n_heads, spec_.head_dim, pos_offset, spec_, theta);
        ops::rope_ref(k_dst, seq_len, spec_.n_kv_heads, spec_.head_dim, pos_offset, spec_, theta);

        const int32_t window = spec_.layer_sliding_window(layer);
        ops::gqa_attention_ref(q_buf, kv_cache->k_layer(layer), kv_cache->v_layer(layer), seq_len,
                               pos_offset, spec_.n_heads, spec_.n_kv_heads, spec_.head_dim,
                               spec_.attn_scale, window, spec_.attn_logit_softcap, scores,
                               attn_out);

        ops::linear_ref(attn_out, *lw.o_w, lw.o_b, seq_len, q_dim, h, proj_out);

        if (spec_.sandwich_norm) {
            apply_norm(proj_out, *lw.post_attn_norm_w, lw.post_attn_norm_b, seq_len, h,
                       spec_.norm_eps, proj_out);
        }

        ops::add_inplace_ref(hidden, proj_out, seq_len * h);

        // Pre-FFN norm
        apply_norm(hidden, *lw.ffn_norm_w, lw.ffn_norm_b, seq_len, h, spec_.norm_eps, norm_buf);

        if (spec_.ffn_kind == FfnKind::SwiGLU || spec_.ffn_kind == FfnKind::GeGLU) {
            ops::linear_ref(norm_buf, *lw.ffn_gate_w, lw.ffn_gate_b, seq_len, h, inter, ffn_gate);
            ops::linear_ref(norm_buf, *lw.ffn_up_w, lw.ffn_up_b, seq_len, h, inter, ffn_up);
            ops::gated_activation_ref(ffn_gate, ffn_up, seq_len * inter, spec_.ffn_activation,
                                      ffn_gate);
            ops::linear_ref(ffn_gate, *lw.ffn_down_w, lw.ffn_down_b, seq_len, inter, h, proj_out);
        } else {
            ops::linear_ref(norm_buf, *lw.ffn_up_w, lw.ffn_up_b, seq_len, h, inter, ffn_up);
            ops::activation_ref(ffn_up, seq_len * inter, spec_.ffn_activation, ffn_up);
            ops::linear_ref(ffn_up, *lw.ffn_down_w, lw.ffn_down_b, seq_len, inter, h, proj_out);
        }

        if (spec_.sandwich_norm) {
            apply_norm(proj_out, *lw.post_ffn_norm_w, lw.post_ffn_norm_b, seq_len, h,
                       spec_.norm_eps, proj_out);
        }

        ops::add_inplace_ref(hidden, proj_out, seq_len * h);

        if (debug_hook) debug_hook(layer, hidden, seq_len, h, debug_user);
    }

    kv_cache->set_cur_len(pos_offset + seq_len);

    // 3. Final norm + lm_head ONLY for the last token position!
    const float* last_hidden =
        hidden + static_cast<size_t>(seq_len - 1) * static_cast<size_t>(h);
    apply_norm(last_hidden, *final_norm_w_, final_norm_b_, 1, h, spec_.norm_eps, norm_buf);
    if (debug_hook) debug_hook(spec_.n_layers, norm_buf, 1, h, debug_user);

    ops::linear_ref(norm_buf, *lm_head_w_, nullptr, 1, h, spec_.vocab_size, logits_out);
    if (spec_.final_logit_softcap > 0.0f) {
        ops::softcap_inplace_ref(logits_out, spec_.vocab_size, spec_.final_logit_softcap);
    }

    return Status::Ok();
}

Status Decoder::forward_cpu(const int32_t* token_ids,
                            int32_t seq_len,
                            int32_t pos_offset,
                            KvCache* kv_cache,
                            Arena* arena,
                            ThreadPool* pool,
                            float* logits_out,
                            LayerDebugHook debug_hook,
                            void* debug_user) const {
    if (!token_ids || seq_len <= 0 || !kv_cache || !arena || !logits_out) {
        return Status::Error(LLM_ERR_INVALID_ARG, "invalid forward_cpu arguments");
    }
    if (pos_offset < 0 || pos_offset + seq_len > kv_cache->max_ctx()) {
        return Status::Error(LLM_ERR_CONTEXT_FULL, "sequence exceeds KV cache capacity");
    }
    for (int32_t t = 0; t < seq_len; ++t) {
        if (token_ids[t] < 0 || token_ids[t] >= spec_.vocab_size) {
            return Status::Error(LLM_ERR_INVALID_ARG, "token_id out of vocab range");
        }
    }

    arena->reset();

    const int32_t h = spec_.hidden_size;
    const int32_t q_dim = spec_.n_heads * spec_.head_dim;
    const int32_t kv_dim = spec_.n_kv_heads * spec_.head_dim;
    const int32_t inter = spec_.intermediate_size;
    const int32_t n_threads = (pool && pool->num_threads() > 0) ? pool->num_threads() : 1;
    const int32_t max_in_dim = std::max(h, std::max(q_dim, inter));
    const size_t q8_count = static_cast<size_t>(seq_len) *
                            static_cast<size_t>((max_in_dim + kQuantGroupSize - 1) / kQuantGroupSize);

    float* hidden = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(h));
    float* norm_buf = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(h));
    float* q_buf = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(q_dim));
    float* k_tmp = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(kv_dim));
    float* v_tmp = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(kv_dim));
    float* attn_out =
        arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(q_dim));
    float* proj_out = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(h));
    float* ffn_gate =
        arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(inter));
    float* ffn_up = arena->alloc<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(inter));
    float* scores = arena->alloc<float>(static_cast<size_t>(n_threads) *
                                        static_cast<size_t>(pos_offset + seq_len));
    auto* x_q8 = arena->alloc<Q8ActBlock32>(q8_count);

    if (!hidden || !norm_buf || !q_buf || !k_tmp || !v_tmp || !attn_out || !proj_out ||
        !ffn_gate || !ffn_up || !scores || !x_q8) {
        return Status::Error(LLM_ERR_OOM, "scratch arena exhausted during forward_cpu");
    }

    // 1. Token embeddings
    ops::embedding_lookup_ref(*tok_emb_w_, token_ids, seq_len, h, spec_.embedding_scale, hidden);
    if (debug_hook) debug_hook(-1, hidden, seq_len, h, debug_user);

    // 2. Transformer layers
    for (int32_t layer = 0; layer < spec_.n_layers; ++layer) {
        const LayerWeights& lw = layers_[static_cast<size_t>(layer)];

        // Pre-attention norm
        apply_norm(hidden, *lw.attn_norm_w, lw.attn_norm_b, seq_len, h, spec_.norm_eps, norm_buf,
                   /*fast_cpu=*/true);

        // Quantize norm_buf ONCE and reuse across Q, K, V projections
        const Q8ActBlock32* qkv_act = nullptr;
        if (needs_q8_act(lw.q_w) || needs_q8_act(lw.k_w) || needs_q8_act(lw.v_w)) {
            cpu::quantize_activations_q8(norm_buf, seq_len, h, x_q8);
            qkv_act = x_q8;
        }

        cpu::linear_qkv_cpu(norm_buf, qkv_act, *lw.q_w, lw.q_b, *lw.k_w, lw.k_b, *lw.v_w, lw.v_b,
                            seq_len, h, q_dim, kv_dim, q_buf, k_tmp, v_tmp, pool);

        if (spec_.qk_norm) {
            cpu::rmsnorm_cpu(q_buf, *lw.q_norm_w, seq_len * spec_.n_heads, spec_.head_dim,
                             spec_.qk_norm_eps, spec_.norm_weight_offset, q_buf);
            cpu::rmsnorm_cpu(k_tmp, *lw.k_norm_w, seq_len * spec_.n_kv_heads, spec_.head_dim,
                             spec_.qk_norm_eps, spec_.norm_weight_offset, k_tmp);
        }

        // Fused RoPE + KV cache write (FP16 / INT8 / FP32)
        const bool is_local =
            (static_cast<size_t>(layer) < spec_.layer_types.size() &&
             spec_.layer_types[static_cast<size_t>(layer)] == LayerType::Local);
        const double* inv_freq =
            is_local ? inv_freq_local_.data() : inv_freq_global_.data();
        cpu::rope_and_kv_write_cpu(q_buf, k_tmp, v_tmp, seq_len, pos_offset, layer, spec_,
                                   inv_freq, kv_cache);

        // Specialized GQA Attention
        const int32_t window = spec_.layer_sliding_window(layer);
        cpu::gqa_attention_cpu(q_buf, *kv_cache, layer, seq_len, pos_offset, spec_.n_heads,
                               spec_.n_kv_heads, spec_.head_dim, spec_.attn_scale, window,
                               spec_.attn_logit_softcap, scores, attn_out, pool);

        // Output projection
        const Q8ActBlock32* o_act = nullptr;
        if (needs_q8_act(lw.o_w)) {
            cpu::quantize_activations_q8(attn_out, seq_len, q_dim, x_q8);
            o_act = x_q8;
        }
        cpu::linear_cpu(attn_out, o_act, *lw.o_w, lw.o_b, seq_len, q_dim, h, proj_out, pool);

        if (spec_.sandwich_norm) {
            apply_norm(proj_out, *lw.post_attn_norm_w, lw.post_attn_norm_b, seq_len, h,
                       spec_.norm_eps, proj_out, /*fast_cpu=*/true);
        }

        cpu::add_inplace_cpu(hidden, proj_out, seq_len * h);

        // Pre-FFN norm
        apply_norm(hidden, *lw.ffn_norm_w, lw.ffn_norm_b, seq_len, h, spec_.norm_eps, norm_buf,
                   /*fast_cpu=*/true);

        const Q8ActBlock32* ffn_act = nullptr;
        if (needs_q8_act(lw.ffn_up_w) || needs_q8_act(lw.ffn_gate_w)) {
            cpu::quantize_activations_q8(norm_buf, seq_len, h, x_q8);
            ffn_act = x_q8;
        }

        if (spec_.ffn_kind == FfnKind::SwiGLU || spec_.ffn_kind == FfnKind::GeGLU) {
            cpu::linear_gated_ffn_cpu(norm_buf, ffn_act, *lw.ffn_gate_w, lw.ffn_gate_b,
                                      *lw.ffn_up_w, lw.ffn_up_b, seq_len, h, inter,
                                      spec_.ffn_activation, ffn_gate, ffn_up, pool);
            const Q8ActBlock32* down_act = nullptr;
            if (needs_q8_act(lw.ffn_down_w)) {
                cpu::quantize_activations_q8(ffn_gate, seq_len, inter, x_q8);
                down_act = x_q8;
            }
            cpu::linear_cpu(ffn_gate, down_act, *lw.ffn_down_w, lw.ffn_down_b, seq_len, inter, h,
                            proj_out, pool);
        } else {
            cpu::linear_cpu(norm_buf, ffn_act, *lw.ffn_up_w, lw.ffn_up_b, seq_len, h, inter,
                            ffn_up, pool);
            ops::activation_ref(ffn_up, seq_len * inter, spec_.ffn_activation, ffn_up);
            const Q8ActBlock32* down_act = nullptr;
            if (needs_q8_act(lw.ffn_down_w)) {
                cpu::quantize_activations_q8(ffn_up, seq_len, inter, x_q8);
                down_act = x_q8;
            }
            cpu::linear_cpu(ffn_up, down_act, *lw.ffn_down_w, lw.ffn_down_b, seq_len, inter, h,
                            proj_out, pool);
        }

        if (spec_.sandwich_norm) {
            apply_norm(proj_out, *lw.post_ffn_norm_w, lw.post_ffn_norm_b, seq_len, h,
                       spec_.norm_eps, proj_out, /*fast_cpu=*/true);
        }

        cpu::add_inplace_cpu(hidden, proj_out, seq_len * h);

        if (debug_hook) debug_hook(layer, hidden, seq_len, h, debug_user);
    }

    kv_cache->set_cur_len(pos_offset + seq_len);

    // 3. Final norm + lm_head ONLY for the last token position!
    const float* last_hidden =
        hidden + static_cast<size_t>(seq_len - 1) * static_cast<size_t>(h);
    apply_norm(last_hidden, *final_norm_w_, final_norm_b_, 1, h, spec_.norm_eps, norm_buf,
               /*fast_cpu=*/true);
    if (debug_hook) debug_hook(spec_.n_layers, norm_buf, 1, h, debug_user);

    const Q8ActBlock32* head_act = nullptr;
    if (needs_q8_act(lm_head_w_)) {
        cpu::quantize_activations_q8(norm_buf, 1, h, x_q8);
        head_act = x_q8;
    }
    cpu::linear_cpu(norm_buf, head_act, *lm_head_w_, nullptr, 1, h, spec_.vocab_size, logits_out,
                    pool);
    if (spec_.final_logit_softcap > 0.0f) {
        ops::softcap_inplace_ref(logits_out, spec_.vocab_size, spec_.final_logit_softcap);
    }

    return Status::Ok();
}

}  // namespace llm
