#pragma once

#include <cstdint>

#include "backends/cpu/threadpool.h"
#include "model/arch_spec.h"
#include "model/weights_loader.h"
#include "ops/quant_types.h"
#include "runtime/kv_cache.h"

namespace llm {
namespace cpu {

// Dynamically quantize FP32 activations [seq_len, in_dim] (in_dim % 32 == 0) into
// Q8ActBlock32 blocks [seq_len, in_dim / 32] in a preallocated Arena buffer.
void quantize_activations_q8(const float* x,
                             int32_t seq_len,
                             int32_t in_dim,
                             Q8ActBlock32* out);

// Optimized CPU linear projection supporting INT4_G32 (Q4Block4x32), INT8 (Q8Block1x32),
// FP16, BF16, and FP32 weights.
// - Decode (seq_len == 1): bandwidth-optimized matvec (ARM NEON vdotq_s32 / AVX2 / scalar).
// - Prefill (seq_len > 1): compute-optimized 4x4 tiled GEMM (ARM i8mm vmmlaq_s32 / dotprod / AVX2).
void linear_cpu(const float* x,
                const Q8ActBlock32* x_q8,
                const TensorView& weight,
                const TensorView* bias,
                int32_t seq_len,
                int32_t in_dim,
                int32_t out_dim,
                float* out,
                ThreadPool* pool);

// Fused Q/K/V projection in a single ThreadPool dispatch (cuts 3 barriers -> 1 per layer).
void linear_qkv_cpu(const float* x,
                    const Q8ActBlock32* x_q8,
                    const TensorView& q_w,
                    const TensorView* q_b,
                    const TensorView& k_w,
                    const TensorView* k_b,
                    const TensorView& v_w,
                    const TensorView* v_b,
                    int32_t seq_len,
                    int32_t in_dim,
                    int32_t q_dim,
                    int32_t kv_dim,
                    float* q_out,
                    float* k_out,
                    float* v_out,
                    ThreadPool* pool);

// Fused SwiGLU/GeGLU gate + up + act(gate)*up in a single ThreadPool dispatch
// (cuts 2-3 barriers -> 1 per layer and keeps gate/up intermediates hot in L1 cache).
void linear_gated_ffn_cpu(const float* x,
                          const Q8ActBlock32* x_q8,
                          const TensorView& gate_w,
                          const TensorView* gate_b,
                          const TensorView& up_w,
                          const TensorView* up_b,
                          int32_t seq_len,
                          int32_t in_dim,
                          int32_t inter_dim,
                          Activation act,
                          float* out,
                          float* up_scratch,
                          ThreadPool* pool);

// Vectorized residual add: dst[i] += src[i]
void add_inplace_cpu(float* dst, const float* src, int32_t n);

// Fused vectorized RMSNorm: out[t, i] = (x[t, i] / sqrt(mean(x^2) + eps)) * (w[i] + offset)
void rmsnorm_cpu(const float* x,
                 const TensorView& weight,
                 int32_t seq_len,
                 int32_t dim,
                 float eps,
                 float weight_offset,
                 float* out);

// Fused RoPE on Q & K using precomputed inv_freq[rotary_dim / 2] + direct KV cache write
// (supports FP32, FP16, and INT8 KvCache). Zero heap allocations.
void rope_and_kv_write_cpu(float* q,
                           float* k,
                           const float* v,
                           int32_t seq_len,
                           int32_t pos_offset,
                           int32_t layer_idx,
                           const ArchSpec& spec,
                           const double* inv_freq,
                           KvCache* kv_cache);

// Fused gated activation: out[i] = act(gate[i]) * up[i], parallelized for prefill.
void gated_activation_cpu(const float* gate,
                          const float* up,
                          int32_t n,
                          Activation act,
                          float* out,
                          ThreadPool* pool);

// Specialized decode (seq_len == 1) and prefill (seq_len > 1) GQA causal attention
// reading K/V directly from KvCache (FP32, FP16, or INT8).
// scores_scratch must have at least (n_threads * (pos_offset + seq_len)) floats.
void gqa_attention_cpu(const float* q,
                       const KvCache& kv_cache,
                       int32_t layer_idx,
                       int32_t seq_len,
                       int32_t pos_offset,
                       int32_t n_heads,
                       int32_t n_kv_heads,
                       int32_t head_dim,
                       float scale,
                       int32_t sliding_window,
                       float attn_logit_softcap,
                       float* scores_scratch,
                       float* out,
                       ThreadPool* pool);

// Runtime-dispatched ARM64 dotprod/i8mm helpers (defined in neon_i8mm.cpp on aarch64).
#if defined(__aarch64__)
void q4_matvec_aarch64_dotprod(const Q8ActBlock32* x_q8,
                               const Q4Block4x32* blocks,
                               const TensorView* bias,
                               int32_t in_dim,
                               int32_t out_dim,
                               int32_t rb_begin,
                               int32_t rb_end,
                               float* out);

void q4_gemm_aarch64_dotprod(const Q8ActBlock32* x_q8,
                             const Q4Block4x32* blocks,
                             const TensorView* bias,
                             int32_t seq_len,
                             int32_t in_dim,
                             int32_t out_dim,
                             int32_t rb_begin,
                             int32_t rb_end,
                             float* out);

void q4_gemm_aarch64_i8mm(const Q8ActBlock32* x_q8,
                          const Q4Block4x32* blocks,
                          const TensorView* bias,
                          int32_t seq_len,
                          int32_t in_dim,
                          int32_t out_dim,
                          int32_t rb_begin,
                          int32_t rb_end,
                          float* out);

void q8_matvec_aarch64_dotprod(const Q8ActBlock32* x_q8,
                               const Q8Block1x32* blocks,
                               const TensorView* bias,
                               int32_t in_dim,
                               int32_t o_begin,
                               int32_t o_end,
                               float* out);

void q8_gemm_aarch64_dotprod(const Q8ActBlock32* x_q8,
                             const Q8Block1x32* blocks,
                             const TensorView* bias,
                             int32_t seq_len,
                             int32_t in_dim,
                             int32_t out_dim,
                             int32_t o_begin,
                             int32_t o_end,
                             float* out);
#endif

}  // namespace cpu
}  // namespace llm
