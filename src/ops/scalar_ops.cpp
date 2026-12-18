#include "ops/ops.h"
#include "ops/quant_types.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace llm {
namespace ops {

namespace {

inline float read_elem(const TensorView& tv, size_t idx) {
    switch (tv.dtype) {
        case DType::FP32: {
            float v = 0.0f;
            std::memcpy(&v, tv.data + idx * 4, 4);
            return v;
        }
        case DType::FP16: {
            uint16_t h = 0;
            std::memcpy(&h, tv.data + idx * 2, 2);
            return fp16_to_fp32(h);
        }
        case DType::BF16: {
            uint16_t b = 0;
            std::memcpy(&b, tv.data + idx * 2, 2);
            return bf16_to_fp32(b);
        }
        default:
            return 0.0f;
    }
}

inline float eval_activation(float x, Activation act) {
    switch (act) {
        case Activation::SiLU:
            return x / (1.0f + std::exp(-x));
        case Activation::GELU:
            return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
        case Activation::GELU_Tanh: {
            constexpr float kSqrt2OverPi = 0.79788456080286535588f;
            float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
            return 0.5f * x * (1.0f + std::tanh(inner));
        }
        case Activation::ReLU:
            return x > 0.0f ? x : 0.0f;
    }
    return x;
}

}  // namespace

void embedding_lookup_ref(const TensorView& table,
                          const int32_t* token_ids,
                          int32_t seq_len,
                          int32_t hidden_size,
                          float scale,
                          float* out) {
    if (table.dtype == DType::INT8) {
        const auto* blocks = reinterpret_cast<const Q8Block1x32*>(table.data);
        const size_t n_groups = static_cast<size_t>(hidden_size) / kQuantGroupSize;
        for (int32_t t = 0; t < seq_len; ++t) {
            const Q8Block1x32* row = blocks + static_cast<size_t>(token_ids[t]) * n_groups;
            float* dst = out + static_cast<size_t>(t) * static_cast<size_t>(hidden_size);
            for (size_t g = 0; g < n_groups; ++g) {
                const float s = fp16_to_fp32(row[g].scale) * scale;
                float* d = dst + g * kQuantGroupSize;
                for (int32_t j = 0; j < kQuantGroupSize; ++j) {
                    d[j] = static_cast<float>(row[g].qs[j]) * s;
                }
            }
        }
        return;
    }
    if (table.dtype == DType::INT4_G32) {
        const auto* blocks = reinterpret_cast<const Q4Block4x32*>(table.data);
        const size_t n_groups = static_cast<size_t>(hidden_size) / kQuantGroupSize;
        for (int32_t t = 0; t < seq_len; ++t) {
            const size_t rb = static_cast<size_t>(token_ids[t]) / 4u;
            const size_t r = static_cast<size_t>(token_ids[t]) % 4u;
            const Q4Block4x32* row_blk = blocks + rb * n_groups;
            float* dst = out + static_cast<size_t>(t) * static_cast<size_t>(hidden_size);
            for (size_t g = 0; g < n_groups; ++g) {
                const float s = fp16_to_fp32(row_blk[g].scales[r]) * scale;
                const uint8_t* q = row_blk[g].qs[r];
                float* d = dst + g * kQuantGroupSize;
                for (int32_t j = 0; j < 16; ++j) {
                    int lo = static_cast<int>(q[j] & 0x0Fu) - 8;
                    int hi = static_cast<int>(q[j] >> 4) - 8;
                    d[j] = static_cast<float>(lo) * s;
                    d[j + 16] = static_cast<float>(hi) * s;
                }
            }
        }
        return;
    }
    for (int32_t t = 0; t < seq_len; ++t) {
        size_t row_off = static_cast<size_t>(token_ids[t]) * static_cast<size_t>(hidden_size);
        float* dst = out + static_cast<size_t>(t) * static_cast<size_t>(hidden_size);
        for (int32_t i = 0; i < hidden_size; ++i) {
            dst[i] = read_elem(table, row_off + static_cast<size_t>(i)) * scale;
        }
    }
}

void rmsnorm_ref(const float* x,
                 const TensorView& weight,
                 int32_t seq_len,
                 int32_t dim,
                 float eps,
                 float weight_offset,
                 float* out) {
    for (int32_t t = 0; t < seq_len; ++t) {
        const float* src = x + static_cast<size_t>(t) * static_cast<size_t>(dim);
        float* dst = out + static_cast<size_t>(t) * static_cast<size_t>(dim);
        float sum_sq = 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            sum_sq += src[i] * src[i];
        }
        float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
        for (int32_t i = 0; i < dim; ++i) {
            float w = read_elem(weight, static_cast<size_t>(i)) + weight_offset;
            dst[i] = src[i] * inv_rms * w;
        }
    }
}

void layernorm_ref(const float* x,
                   const TensorView& weight,
                   const TensorView* bias,
                   int32_t seq_len,
                   int32_t dim,
                   float eps,
                   float weight_offset,
                   float* out) {
    for (int32_t t = 0; t < seq_len; ++t) {
        const float* src = x + static_cast<size_t>(t) * static_cast<size_t>(dim);
        float* dst = out + static_cast<size_t>(t) * static_cast<size_t>(dim);
        float mean = 0.0f;
        for (int32_t i = 0; i < dim; ++i) mean += src[i];
        mean /= static_cast<float>(dim);

        float var = 0.0f;
        for (int32_t i = 0; i < dim; ++i) {
            float d = src[i] - mean;
            var += d * d;
        }
        var /= static_cast<float>(dim);
        float inv_std = 1.0f / std::sqrt(var + eps);
        for (int32_t i = 0; i < dim; ++i) {
            float w = read_elem(weight, static_cast<size_t>(i)) + weight_offset;
            float b = bias ? read_elem(*bias, static_cast<size_t>(i)) : 0.0f;
            dst[i] = (src[i] - mean) * inv_std * w + b;
        }
    }
}

void linear_ref(const float* x,
                const TensorView& weight,
                const TensorView* bias,
                int32_t seq_len,
                int32_t in_dim,
                int32_t out_dim,
                float* out) {
    // Fast-path typed loops for FP32, FP16, BF16 weights to keep scalar reference clean & fast.
    for (int32_t t = 0; t < seq_len; ++t) {
        const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(in_dim);
        float* yt = out + static_cast<size_t>(t) * static_cast<size_t>(out_dim);

        if (weight.dtype == DType::FP32) {
            const auto* w_all = reinterpret_cast<const float*>(weight.data);
            for (int32_t o = 0; o < out_dim; ++o) {
                const float* w_row = w_all + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
                float acc = bias ? read_elem(*bias, static_cast<size_t>(o)) : 0.0f;
                for (int32_t k = 0; k < in_dim; ++k) {
                    acc += xt[k] * w_row[k];
                }
                yt[o] = acc;
            }
        } else if (weight.dtype == DType::FP16) {
            const auto* w_all = reinterpret_cast<const uint16_t*>(weight.data);
            for (int32_t o = 0; o < out_dim; ++o) {
                const uint16_t* w_row =
                    w_all + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
                float acc = bias ? read_elem(*bias, static_cast<size_t>(o)) : 0.0f;
                for (int32_t k = 0; k < in_dim; ++k) {
                    acc += xt[k] * fp16_to_fp32(w_row[k]);
                }
                yt[o] = acc;
            }
        } else if (weight.dtype == DType::BF16) {
            const auto* w_all = reinterpret_cast<const uint16_t*>(weight.data);
            for (int32_t o = 0; o < out_dim; ++o) {
                const uint16_t* w_row =
                    w_all + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
                float acc = bias ? read_elem(*bias, static_cast<size_t>(o)) : 0.0f;
                for (int32_t k = 0; k < in_dim; ++k) {
                    acc += xt[k] * bf16_to_fp32(w_row[k]);
                }
                yt[o] = acc;
            }
        } else if (weight.dtype == DType::INT4_G32) {
            const auto* blocks = reinterpret_cast<const Q4Block4x32*>(weight.data);
            const int32_t n_groups = in_dim / kQuantGroupSize;
            const int32_t row_blocks = (out_dim + 3) / 4;
            for (int32_t rb = 0; rb < row_blocks; ++rb) {
                const Q4Block4x32* row_blk =
                    blocks + static_cast<size_t>(rb) * static_cast<size_t>(n_groups);
                for (int32_t r = 0; r < 4; ++r) {
                    const int32_t o = rb * 4 + r;
                    if (o >= out_dim) break;
                    float acc = bias ? read_elem(*bias, static_cast<size_t>(o)) : 0.0f;
                    for (int32_t g = 0; g < n_groups; ++g) {
                        const float s = fp16_to_fp32(row_blk[g].scales[r]);
                        const uint8_t* q = row_blk[g].qs[r];
                        const float* xg = xt + static_cast<size_t>(g) * kQuantGroupSize;
                        float gsum = 0.0f;
                        for (int32_t j = 0; j < 16; ++j) {
                            const int lo = static_cast<int>(q[j] & 0x0Fu) - 8;
                            const int hi = static_cast<int>(q[j] >> 4) - 8;
                            gsum += xg[j] * static_cast<float>(lo) +
                                    xg[j + 16] * static_cast<float>(hi);
                        }
                        acc += gsum * s;
                    }
                    yt[o] = acc;
                }
            }
        } else if (weight.dtype == DType::INT8) {
            const auto* blocks = reinterpret_cast<const Q8Block1x32*>(weight.data);
            const int32_t n_groups = in_dim / kQuantGroupSize;
            for (int32_t o = 0; o < out_dim; ++o) {
                const Q8Block1x32* row_blk =
                    blocks + static_cast<size_t>(o) * static_cast<size_t>(n_groups);
                float acc = bias ? read_elem(*bias, static_cast<size_t>(o)) : 0.0f;
                for (int32_t g = 0; g < n_groups; ++g) {
                    const float s = fp16_to_fp32(row_blk[g].scale);
                    const int8_t* q = row_blk[g].qs;
                    const float* xg = xt + static_cast<size_t>(g) * kQuantGroupSize;
                    float gsum = 0.0f;
                    for (int32_t j = 0; j < kQuantGroupSize; ++j) {
                        gsum += xg[j] * static_cast<float>(q[j]);
                    }
                    acc += gsum * s;
                }
                yt[o] = acc;
            }
        }
    }
}

void rope_ref(float* x,
              int32_t seq_len,
              int32_t n_heads,
              int32_t head_dim,
              int32_t pos_offset,
              const ArchSpec& spec,
              double rope_theta) {
    const int32_t rdim = spec.rotary_dim();
    const int32_t half = rdim / 2;
    if (half <= 0) return;

    // Precompute inverse frequencies for this call.
    double eff_theta = rope_theta;
    if (spec.rope_scaling_type == RopeScalingType::Ntk && spec.rope_scaling_factor > 1.0f) {
        double exp = static_cast<double>(rdim) / static_cast<double>(rdim - 2);
        eff_theta = rope_theta * std::pow(static_cast<double>(spec.rope_scaling_factor), exp);
    }

    constexpr double kPi = 3.14159265358979323846;
    // Zero heap allocations in decode: stack buffer covers head_dim up to 1024.
    double inv_freq_stack[512];
    std::vector<double> inv_freq_heap;
    double* inv_freq = inv_freq_stack;
    if (half > 512) {
        inv_freq_heap.resize(static_cast<size_t>(half));
        inv_freq = inv_freq_heap.data();
    }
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
        inv_freq[static_cast<size_t>(i)] = freq;
    }

    for (int32_t t = 0; t < seq_len; ++t) {
        double pos = static_cast<double>(pos_offset + t);
        for (int32_t h = 0; h < n_heads; ++h) {
            float* vec = x + (static_cast<size_t>(t) * static_cast<size_t>(n_heads) +
                              static_cast<size_t>(h)) *
                                 static_cast<size_t>(head_dim);
            if (spec.rope_layout == RopeLayout::Neox) {
                for (int32_t i = 0; i < half; ++i) {
                    double angle = pos * inv_freq[static_cast<size_t>(i)];
                    float c = static_cast<float>(std::cos(angle));
                    float s = static_cast<float>(std::sin(angle));
                    float x0 = vec[i];
                    float x1 = vec[i + half];
                    vec[i] = x0 * c - x1 * s;
                    vec[i + half] = x1 * c + x0 * s;
                }
            } else {
                for (int32_t i = 0; i < half; ++i) {
                    double angle = pos * inv_freq[static_cast<size_t>(i)];
                    float c = static_cast<float>(std::cos(angle));
                    float s = static_cast<float>(std::sin(angle));
                    float x0 = vec[2 * i];
                    float x1 = vec[2 * i + 1];
                    vec[2 * i] = x0 * c - x1 * s;
                    vec[2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

void gqa_attention_ref(const float* q,
                       const float* k_cache,
                       const float* v_cache,
                       int32_t seq_len,
                       int32_t pos_offset,
                       int32_t n_heads,
                       int32_t n_kv_heads,
                       int32_t head_dim,
                       float scale,
                       int32_t sliding_window,
                       float attn_logit_softcap,
                       float* scores_scratch,
                       float* out) {
    const int32_t heads_per_kv = n_heads / n_kv_heads;
    const float inv_scale =
        (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));

    for (int32_t t = 0; t < seq_len; ++t) {
        const int32_t q_pos = pos_offset + t;
        const int32_t k_start =
            (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
        const int32_t k_end = q_pos + 1;  // causal: attend to [k_start, q_pos]

        for (int32_t h = 0; h < n_heads; ++h) {
            const int32_t kv_h = h / heads_per_kv;
            const float* q_vec =
                q + (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                        static_cast<size_t>(head_dim);
            float* o_vec =
                out +
                (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                    static_cast<size_t>(head_dim);

            float max_score = -std::numeric_limits<float>::infinity();
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                const float* k_vec =
                    k_cache + (static_cast<size_t>(k_pos) * static_cast<size_t>(n_kv_heads) +
                               static_cast<size_t>(kv_h)) *
                                  static_cast<size_t>(head_dim);
                float dot = 0.0f;
                for (int32_t d = 0; d < head_dim; ++d) {
                    dot += q_vec[d] * k_vec[d];
                }
                float score = dot * inv_scale;
                if (attn_logit_softcap > 0.0f) {
                    score = attn_logit_softcap * std::tanh(score / attn_logit_softcap);
                }
                scores_scratch[k_pos] = score;
                if (score > max_score) max_score = score;
            }

            float sum_exp = 0.0f;
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                float p = std::exp(scores_scratch[k_pos] - max_score);
                scores_scratch[k_pos] = p;
                sum_exp += p;
            }
            float inv_sum = 1.0f / sum_exp;

            std::fill(o_vec, o_vec + head_dim, 0.0f);
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                float w = scores_scratch[k_pos] * inv_sum;
                const float* v_vec =
                    v_cache + (static_cast<size_t>(k_pos) * static_cast<size_t>(n_kv_heads) +
                               static_cast<size_t>(kv_h)) *
                                  static_cast<size_t>(head_dim);
                for (int32_t d = 0; d < head_dim; ++d) {
                    o_vec[d] += w * v_vec[d];
                }
            }
        }
    }
}

void activation_ref(const float* x, int32_t n, Activation act, float* out) {
    for (int32_t i = 0; i < n; ++i) {
        out[i] = eval_activation(x[i], act);
    }
}

void gated_activation_ref(const float* gate,
                          const float* up,
                          int32_t n,
                          Activation act,
                          float* out) {
    for (int32_t i = 0; i < n; ++i) {
        out[i] = eval_activation(gate[i], act) * up[i];
    }
}

void add_inplace_ref(float* dst, const float* src, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        dst[i] += src[i];
    }
}

void softcap_inplace_ref(float* x, int32_t n, float cap) {
    if (cap <= 0.0f) return;
    for (int32_t i = 0; i < n; ++i) {
        x[i] = cap * std::tanh(x[i] / cap);
    }
}

}  // namespace ops
}  // namespace llm
