#pragma once

#include <cstdint>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__F16C__)
#include <immintrin.h>
#endif

#include "model/arch_spec.h"
#include "model/weights_loader.h"

namespace llm {
namespace ops {

// Exact IEEE-754 float16 <-> float32 and bfloat16 -> float32 conversions (inline + hardware fast path).
inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 f16;
    std::memcpy(&f16, &h, sizeof(f16));
    return static_cast<float>(f16);
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

inline uint16_t fp32_to_fp16(float f) {
#if defined(__aarch64__)
    __fp16 f16 = static_cast<__fp16>(f);
    uint16_t h = 0;
    std::memcpy(&h, &f16, sizeof(h));
    return h;
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT));
#else
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        uint16_t nan_mant = (mant != 0) ? static_cast<uint16_t>((mant >> 13) | 1u) : 0u;
        return static_cast<uint16_t>(sign | 0x7C00u | nan_mant);
    }
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        int shift = 14 - exp;
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_mant & 1u))) {
            ++half_mant;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
        if (half_mant == 0x0400u) {
            half_mant = 0;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
#endif
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Embedding lookup: out[t, :] = scale * table[token_ids[t], :]
// Layout: table is row-major [vocab_size, hidden_size], out is [seq_len, hidden_size].
void embedding_lookup_ref(const TensorView& table,
                          const int32_t* token_ids,
                          int32_t seq_len,
                          int32_t hidden_size,
                          float scale,
                          float* out);

// RMSNorm: out[t, i] = (x[t, i] / sqrt(mean(x^2) + eps)) * (weight[i] + weight_offset)
// Layout: x and out are row-major [seq_len, dim], weight is [dim].
void rmsnorm_ref(const float* x,
                 const TensorView& weight,
                 int32_t seq_len,
                 int32_t dim,
                 float eps,
                 float weight_offset,
                 float* out);

// LayerNorm: out[t, i] = ((x[t, i] - mean) / sqrt(var + eps)) * (weight[i] + weight_offset) + bias[i]
// Layout: x and out are row-major [seq_len, dim], weight is [dim], optional bias is [dim].
void layernorm_ref(const float* x,
                   const TensorView& weight,
                   const TensorView* bias,
                   int32_t seq_len,
                   int32_t dim,
                   float eps,
                   float weight_offset,
                   float* out);

// Linear projection: out[t, o] = sum_k x[t, k] * weight[o, k] + (bias ? bias[o] : 0)
// Layout: x is [seq_len, in_dim], weight is row-major [out_dim, in_dim], out is [seq_len, out_dim].
void linear_ref(const float* x,
                const TensorView& weight,
                const TensorView* bias,
                int32_t seq_len,
                int32_t in_dim,
                int32_t out_dim,
                float* out);

// In-place Rotary Position Embedding on tensor of shape [seq_len, n_heads, head_dim].
// Applies rotation to the first rotary_dim = floor(head_dim * partial_rotary_factor / 2) * 2 dims.
void rope_ref(float* x,
              int32_t seq_len,
              int32_t n_heads,
              int32_t head_dim,
              int32_t pos_offset,
              const ArchSpec& spec,
              double rope_theta);

// GQA causal attention reading K/V from a contiguous fp32 KV cache slice:
// k_cache, v_cache: [total_seq, n_kv_heads, head_dim]
// q: [seq_len, n_heads, head_dim] (representing positions pos_offset .. pos_offset + seq_len - 1)
// out: [seq_len, n_heads, head_dim]
// scores_scratch: buffer of at least (pos_offset + seq_len) floats.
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
                       float* out);

// Elementwise activation: out[i] = act(x[i])
void activation_ref(const float* x, int32_t n, Activation act, float* out);

// Gated FFN elementwise: out[i] = act(gate[i]) * up[i]
void gated_activation_ref(const float* gate,
                          const float* up,
                          int32_t n,
                          Activation act,
                          float* out);

// Residual add: dst[i] += src[i]
void add_inplace_ref(float* dst, const float* src, int32_t n);

// Softcap: x[i] = cap * tanh(x[i] / cap) (no-op if cap <= 0)
void softcap_inplace_ref(float* x, int32_t n, float cap);

}  // namespace ops
}  // namespace llm
