#include "backends/cpu/cpu_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "ops/ops.h"
#include "util/cpu_features.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llm {
namespace cpu {

namespace {

inline float read_bias(const TensorView* bias, int32_t o) {
    if (!bias) return 0.0f;
    switch (bias->dtype) {
        case DType::FP32: {
            float v = 0.0f;
            std::memcpy(&v, bias->data + static_cast<size_t>(o) * 4, 4);
            return v;
        }
        case DType::FP16: {
            uint16_t h = 0;
            std::memcpy(&h, bias->data + static_cast<size_t>(o) * 2, 2);
            return ops::fp16_to_fp32(h);
        }
        case DType::BF16: {
            uint16_t b = 0;
            std::memcpy(&b, bias->data + static_cast<size_t>(o) * 2, 2);
            return ops::bf16_to_fp32(b);
        }
        default:
            return 0.0f;
    }
}

inline float eval_act(float x, Activation act) {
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

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
// Fast AVX2 dot product of 32 int8 weights and 32 int8 activations.
inline int32_t avx2_dot_i8x32(const __m256i w_s8, const __m256i a_s8) {
    __m256i aw = _mm256_abs_epi8(w_s8);
    __m256i sa = _mm256_sign_epi8(a_s8, w_s8);
    __m256i prod16 = _mm256_maddubs_epi16(aw, sa);
    __m256i ones = _mm256_set1_epi16(1);
    __m256i sum32 = _mm256_madd_epi16(prod16, ones);
    __m128i lo = _mm256_castsi256_si128(sum32);
    __m128i hi = _mm256_extracti128_si256(sum32, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// Unpack 16 bytes (32 nibbles: low=0..15, high=16..31, biased by +8) into signed int8x32.
inline __m256i avx2_unpack_q4_row(const uint8_t* qs16) {
    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs16));
    __m128i mask = _mm_set1_epi8(0x0F);
    __m128i bias = _mm_set1_epi8(8);
    __m128i lo = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
    __m128i hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);
    return _mm256_set_m128i(hi, lo);
}

inline float avx2_hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

// Portable / baseline integer dot product over 32 signed int8 weights & activations.
inline int32_t dot_i8x32_portable(const int8_t* w, const int8_t* a) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
    return avx2_dot_i8x32(wv, av);
#elif defined(__aarch64__)
    int8x16_t w0 = vld1q_s8(w);
    int8x16_t w1 = vld1q_s8(w + 16);
    int8x16_t a0 = vld1q_s8(a);
    int8x16_t a1 = vld1q_s8(a + 16);
    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(a0));
    int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(a0));
    int16x8_t p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(a1));
    int16x8_t p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(a1));
    int32x4_t acc = vpaddlq_s16(p0);
    acc = vpadalq_s16(acc, p1);
    acc = vpadalq_s16(acc, p2);
    acc = vpadalq_s16(acc, p3);
    return vaddvq_s32(acc);
#else
    int32_t sum = 0;
    for (int i = 0; i < 32; ++i) {
        sum += static_cast<int32_t>(w[i]) * static_cast<int32_t>(a[i]);
    }
    return sum;
#endif
}

// Compute 32-element dot product of packed Q4 nibbles (qs16) with Q8ActBlock32 (a).
inline int32_t dot_q4_q8_32(const uint8_t* qs16, const int8_t* a32) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    __m256i wv = avx2_unpack_q4_row(qs16);
    __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a32));
    return avx2_dot_i8x32(wv, av);
#elif defined(__aarch64__)
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t bias = vdupq_n_s8(8);
    uint8x16_t raw = vld1q_u8(qs16);
    int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask)), bias);
    int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), bias);
    int8x16_t a_lo = vld1q_s8(a32);
    int8x16_t a_hi = vld1q_s8(a32 + 16);
    int16x8_t p0 = vmull_s8(vget_low_s8(w_lo), vget_low_s8(a_lo));
    int16x8_t p1 = vmull_s8(vget_high_s8(w_lo), vget_high_s8(a_lo));
    int16x8_t p2 = vmull_s8(vget_low_s8(w_hi), vget_low_s8(a_hi));
    int16x8_t p3 = vmull_s8(vget_high_s8(w_hi), vget_high_s8(a_hi));
    int32x4_t acc = vpaddlq_s16(p0);
    acc = vpadalq_s16(acc, p1);
    acc = vpadalq_s16(acc, p2);
    acc = vpadalq_s16(acc, p3);
    return vaddvq_s32(acc);
#else
    int32_t sum = 0;
    for (int j = 0; j < 16; ++j) {
        int32_t w_lo = static_cast<int32_t>(qs16[j] & 0x0Fu) - 8;
        int32_t w_hi = static_cast<int32_t>(qs16[j] >> 4) - 8;
        sum += w_lo * static_cast<int32_t>(a32[j]) + w_hi * static_cast<int32_t>(a32[j + 16]);
    }
    return sum;
#endif
}

// Decode (seq_len == 1) INT4 matvec worker over row blocks [rb_begin, rb_end).
void q4_matvec_range(const Q8ActBlock32* x_q8,
                     const Q4Block4x32* blocks,
                     const TensorView* bias,
                     int32_t in_dim,
                     int32_t out_dim,
                     int32_t rb_begin,
                     int32_t rb_end,
                     float* out,
                     bool use_arm_dotprod) {
#if defined(__aarch64__)
    if (use_arm_dotprod) {
        q4_matvec_aarch64_dotprod(x_q8, blocks, bias, in_dim, out_dim, rb_begin, rb_end, out);
        return;
    }
#else
    (void)use_arm_dotprod;
#endif
    const int32_t n_groups = in_dim / kQuantGroupSize;
    for (int32_t rb = rb_begin; rb < rb_end; ++rb) {
        const Q4Block4x32* row_blk =
            blocks + static_cast<size_t>(rb) * static_cast<size_t>(n_groups);
        float acc0 = (rb * 4 + 0 < out_dim) ? read_bias(bias, rb * 4 + 0) : 0.0f;
        float acc1 = (rb * 4 + 1 < out_dim) ? read_bias(bias, rb * 4 + 1) : 0.0f;
        float acc2 = (rb * 4 + 2 < out_dim) ? read_bias(bias, rb * 4 + 2) : 0.0f;
        float acc3 = (rb * 4 + 3 < out_dim) ? read_bias(bias, rb * 4 + 3) : 0.0f;

        for (int32_t g = 0; g < n_groups; ++g) {
            const Q4Block4x32& blk = row_blk[g];
            const float asc = x_q8[g].scale;
            const int8_t* aq = x_q8[g].qs;

            const int32_t d0 = dot_q4_q8_32(blk.qs[0], aq);
            const int32_t d1 = dot_q4_q8_32(blk.qs[1], aq);
            const int32_t d2 = dot_q4_q8_32(blk.qs[2], aq);
            const int32_t d3 = dot_q4_q8_32(blk.qs[3], aq);

            acc0 += static_cast<float>(d0) * (ops::fp16_to_fp32(blk.scales[0]) * asc);
            acc1 += static_cast<float>(d1) * (ops::fp16_to_fp32(blk.scales[1]) * asc);
            acc2 += static_cast<float>(d2) * (ops::fp16_to_fp32(blk.scales[2]) * asc);
            acc3 += static_cast<float>(d3) * (ops::fp16_to_fp32(blk.scales[3]) * asc);
        }

        const int32_t o = rb * 4;
        if (o + 0 < out_dim) out[o + 0] = acc0;
        if (o + 1 < out_dim) out[o + 1] = acc1;
        if (o + 2 < out_dim) out[o + 2] = acc2;
        if (o + 3 < out_dim) out[o + 3] = acc3;
    }
}

// Prefill (seq_len > 1) INT4 4x4 tiled GEMM worker over row blocks [rb_begin, rb_end).
void q4_gemm_range(const Q8ActBlock32* x_q8,
                   const Q4Block4x32* blocks,
                   const TensorView* bias,
                   int32_t seq_len,
                   int32_t in_dim,
                   int32_t out_dim,
                   int32_t rb_begin,
                   int32_t rb_end,
                   float* out,
                   bool use_arm_dotprod,
                   bool use_arm_i8mm) {
#if defined(__aarch64__)
    if (use_arm_i8mm && seq_len >= 2) {
        q4_gemm_aarch64_i8mm(x_q8, blocks, bias, seq_len, in_dim, out_dim, rb_begin, rb_end, out);
        return;
    }
    if (use_arm_dotprod) {
        q4_gemm_aarch64_dotprod(x_q8, blocks, bias, seq_len, in_dim, out_dim, rb_begin, rb_end,
                                out);
        return;
    }
#else
    (void)use_arm_dotprod;
    (void)use_arm_i8mm;
#endif
    const int32_t n_groups = in_dim / kQuantGroupSize;
    for (int32_t rb = rb_begin; rb < rb_end; ++rb) {
        const Q4Block4x32* row_blk =
            blocks + static_cast<size_t>(rb) * static_cast<size_t>(n_groups);
        const int32_t o0 = rb * 4;
        float bvals[4] = {
            (o0 + 0 < out_dim) ? read_bias(bias, o0 + 0) : 0.0f,
            (o0 + 1 < out_dim) ? read_bias(bias, o0 + 1) : 0.0f,
            (o0 + 2 < out_dim) ? read_bias(bias, o0 + 2) : 0.0f,
            (o0 + 3 < out_dim) ? read_bias(bias, o0 + 3) : 0.0f,
        };

        for (int32_t t0 = 0; t0 < seq_len; t0 += 4) {
            const int32_t mt = std::min(4, seq_len - t0);
            float acc[4][4];
            for (int32_t m = 0; m < mt; ++m) {
                for (int32_t r = 0; r < 4; ++r) acc[m][r] = bvals[r];
            }

            const Q8ActBlock32* xm[4] = {
                x_q8 + static_cast<size_t>(t0 + 0) * n_groups,
                x_q8 + static_cast<size_t>(t0 + (mt > 1 ? 1 : 0)) * n_groups,
                x_q8 + static_cast<size_t>(t0 + (mt > 2 ? 2 : 0)) * n_groups,
                x_q8 + static_cast<size_t>(t0 + (mt > 3 ? 3 : 0)) * n_groups,
            };

            for (int32_t g = 0; g < n_groups; ++g) {
                const Q4Block4x32& blk = row_blk[g];
                const float ws[4] = {
                    ops::fp16_to_fp32(blk.scales[0]),
                    ops::fp16_to_fp32(blk.scales[1]),
                    ops::fp16_to_fp32(blk.scales[2]),
                    ops::fp16_to_fp32(blk.scales[3]),
                };
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
                const __m256i w0 = avx2_unpack_q4_row(blk.qs[0]);
                const __m256i w1 = avx2_unpack_q4_row(blk.qs[1]);
                const __m256i w2 = avx2_unpack_q4_row(blk.qs[2]);
                const __m256i w3 = avx2_unpack_q4_row(blk.qs[3]);
                for (int32_t m = 0; m < mt; ++m) {
                    const float asc = xm[m][g].scale;
                    const __m256i av =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xm[m][g].qs));
                    acc[m][0] += static_cast<float>(avx2_dot_i8x32(w0, av)) * (ws[0] * asc);
                    acc[m][1] += static_cast<float>(avx2_dot_i8x32(w1, av)) * (ws[1] * asc);
                    acc[m][2] += static_cast<float>(avx2_dot_i8x32(w2, av)) * (ws[2] * asc);
                    acc[m][3] += static_cast<float>(avx2_dot_i8x32(w3, av)) * (ws[3] * asc);
                }
#else
                for (int32_t m = 0; m < mt; ++m) {
                    const float asc = xm[m][g].scale;
                    const int8_t* aq = xm[m][g].qs;
                    for (int32_t r = 0; r < 4; ++r) {
                        acc[m][r] +=
                            static_cast<float>(dot_q4_q8_32(blk.qs[r], aq)) * (ws[r] * asc);
                    }
                }
#endif
            }

            for (int32_t m = 0; m < mt; ++m) {
                float* yt = out + static_cast<size_t>(t0 + m) * static_cast<size_t>(out_dim);
                for (int32_t r = 0; r < 4; ++r) {
                    if (o0 + r < out_dim) yt[o0 + r] = acc[m][r];
                }
            }
        }
    }
}

void q8_linear_range(const Q8ActBlock32* x_q8,
                     const Q8Block1x32* blocks,
                     const TensorView* bias,
                     int32_t seq_len,
                     int32_t in_dim,
                     int32_t out_dim,
                     int32_t o_begin,
                     int32_t o_end,
                     float* out,
                     bool use_arm_dotprod) {
#if defined(__aarch64__)
    if (use_arm_dotprod) {
        if (seq_len == 1) {
            q8_matvec_aarch64_dotprod(x_q8, blocks, bias, in_dim, o_begin, o_end, out);
        } else {
            q8_gemm_aarch64_dotprod(x_q8, blocks, bias, seq_len, in_dim, out_dim, o_begin, o_end,
                                    out);
        }
        return;
    }
#else
    (void)use_arm_dotprod;
#endif
    const int32_t n_groups = in_dim / kQuantGroupSize;
    for (int32_t o = o_begin; o < o_end; ++o) {
        const Q8Block1x32* w_row = blocks + static_cast<size_t>(o) * static_cast<size_t>(n_groups);
        const float b = read_bias(bias, o);
        for (int32_t t = 0; t < seq_len; ++t) {
            const Q8ActBlock32* xt = x_q8 + static_cast<size_t>(t) * static_cast<size_t>(n_groups);
            float acc = b;
            for (int32_t g = 0; g < n_groups; ++g) {
                int32_t d = dot_i8x32_portable(w_row[g].qs, xt[g].qs);
                acc += static_cast<float>(d) * (ops::fp16_to_fp32(w_row[g].scale) * xt[g].scale);
            }
            out[static_cast<size_t>(t) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] =
                acc;
        }
    }
}

inline float dot_f32_f32(const float* a, const float* b, int32_t n) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = avx2_hsum_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#elif defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

inline float dot_f32_f16(const float* a, const uint16_t* b, int32_t n) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__F16C__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 vb0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        __m256 vb1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i + 8)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), vb0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), vb1, acc1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 vb = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), vb, acc0);
    }
    float sum = avx2_hsum_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * ops::fp16_to_fp32(b[i]);
    return sum;
#elif defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t bh = vld1q_u16(b + i);
        float32x4_t vb0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(bh)));
        float32x4_t vb1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(bh)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vb0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vb1);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t vb = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b + i)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vb);
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * ops::fp16_to_fp32(b[i]);
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += a[i] * ops::fp16_to_fp32(b[i]);
    return sum;
#endif
}

inline void axpy_f16_to_f32(float w, const uint16_t* v, float* dst, int32_t n) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__F16C__)
    __m256 vw = _mm256_set1_ps(w);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i));
        __m256 vv = _mm256_cvtph_ps(vh);
        __m256 vd = _mm256_loadu_ps(dst + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, vv, vd));
    }
    for (; i < n; ++i) dst[i] += w * ops::fp16_to_fp32(v[i]);
#elif defined(__aarch64__)
    float32x4_t vw = vdupq_n_f32(w);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t vh = vld1q_u16(v + i);
        float32x4_t vv0 = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(vh)));
        float32x4_t vv1 = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(vh)));
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vv0));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vw, vv1));
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t vv = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v + i)));
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vv));
    }
    for (; i < n; ++i) dst[i] += w * ops::fp16_to_fp32(v[i]);
#else
    for (int32_t i = 0; i < n; ++i) dst[i] += w * ops::fp16_to_fp32(v[i]);
#endif
}

inline void axpy_f32_to_f32(float w, const float* v, float* dst, int32_t n) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    __m256 vw = _mm256_set1_ps(w);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(v + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += w * v[i];
#elif defined(__aarch64__)
    float32x4_t vw = vdupq_n_f32(w);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(v + i)));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vw, vld1q_f32(v + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vld1q_f32(v + i)));
    }
    for (; i < n; ++i) dst[i] += w * v[i];
#else
    for (int32_t i = 0; i < n; ++i) dst[i] += w * v[i];
#endif
}

inline float dot_f32_i8(const float* a, const int8_t* b, int32_t n) {
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        int16x8_t b16 = vmovl_s8(vld1_s8(b + i));
        float32x4_t vb0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b16)));
        float32x4_t vb1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(b16)));
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vb0);
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vb1);
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * static_cast<float>(b[i]);
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += a[i] * static_cast<float>(b[i]);
    return sum;
#endif
}

inline void axpy_i8_to_f32(float w, const int8_t* v, float* dst, int32_t n) {
#if defined(__aarch64__)
    float32x4_t vw = vdupq_n_f32(w);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        int16x8_t v16 = vmovl_s8(vld1_s8(v + i));
        float32x4_t vv0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16)));
        float32x4_t vv1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16)));
        vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vw, vv0));
        vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vw, vv1));
    }
    for (; i < n; ++i) dst[i] += w * static_cast<float>(v[i]);
#else
    for (int32_t i = 0; i < n; ++i) dst[i] += w * static_cast<float>(v[i]);
#endif
}

// 4-row unrolled FP16 matvec for fast FP16 model decode on ARM64 / x86_64.
void fp16_matvec_range(const float* x,
                       const uint16_t* w_all,
                       const TensorView* bias,
                       int32_t in_dim,
                       int32_t o_begin,
                       int32_t o_end,
                       float* out) {
    int32_t o = o_begin;
#if defined(__aarch64__)
    for (; o + 3 < o_end; o += 4) {
        const uint16_t* r0 = w_all + static_cast<size_t>(o + 0) * static_cast<size_t>(in_dim);
        const uint16_t* r1 = r0 + in_dim;
        const uint16_t* r2 = r1 + in_dim;
        const uint16_t* r3 = r2 + in_dim;

        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);

        int32_t k = 0;
        for (; k + 8 <= in_dim; k += 8) {
            float32x4_t x0 = vld1q_f32(x + k);
            float32x4_t x1 = vld1q_f32(x + k + 4);

            uint16x8_t w0 = vld1q_u16(r0 + k);
            a0 = vfmaq_f32(a0, x0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w0))));
            a0 = vfmaq_f32(a0, x1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w0))));

            uint16x8_t w1 = vld1q_u16(r1 + k);
            a1 = vfmaq_f32(a1, x0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w1))));
            a1 = vfmaq_f32(a1, x1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w1))));

            uint16x8_t w2 = vld1q_u16(r2 + k);
            a2 = vfmaq_f32(a2, x0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w2))));
            a2 = vfmaq_f32(a2, x1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w2))));

            uint16x8_t w3 = vld1q_u16(r3 + k);
            a3 = vfmaq_f32(a3, x0, vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w3))));
            a3 = vfmaq_f32(a3, x1, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w3))));
        }

        float s0 = read_bias(bias, o + 0) + vaddvq_f32(a0);
        float s1 = read_bias(bias, o + 1) + vaddvq_f32(a1);
        float s2 = read_bias(bias, o + 2) + vaddvq_f32(a2);
        float s3 = read_bias(bias, o + 3) + vaddvq_f32(a3);
        for (; k < in_dim; ++k) {
            const float xk = x[k];
            s0 += xk * ops::fp16_to_fp32(r0[k]);
            s1 += xk * ops::fp16_to_fp32(r1[k]);
            s2 += xk * ops::fp16_to_fp32(r2[k]);
            s3 += xk * ops::fp16_to_fp32(r3[k]);
        }
        out[o + 0] = s0;
        out[o + 1] = s1;
        out[o + 2] = s2;
        out[o + 3] = s3;
    }
#endif
    for (; o < o_end; ++o) {
        const uint16_t* w_row = w_all + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
        out[o] = read_bias(bias, o) + dot_f32_f16(x, w_row, in_dim);
    }
}

// Execute a single linear projection over row-block range [rb_begin, rb_end) where each rb = 4 rows.
void linear_range_rb(const float* x,
                     const Q8ActBlock32* x_q8,
                     const TensorView& weight,
                     const TensorView* bias,
                     int32_t seq_len,
                     int32_t in_dim,
                     int32_t out_dim,
                     int32_t rb_begin,
                     int32_t rb_end,
                     float* out,
                     bool use_arm_dotprod,
                     bool use_arm_i8mm) {
    if (rb_begin >= rb_end) return;

    if (weight.dtype == DType::INT4_G32 && x_q8 != nullptr) {
        const auto* blocks = reinterpret_cast<const Q4Block4x32*>(weight.data);
        if (seq_len == 1) {
            q4_matvec_range(x_q8, blocks, bias, in_dim, out_dim, rb_begin, rb_end, out,
                            use_arm_dotprod);
        } else {
            q4_gemm_range(x_q8, blocks, bias, seq_len, in_dim, out_dim, rb_begin, rb_end, out,
                          use_arm_dotprod, use_arm_i8mm);
        }
        return;
    }

    const int32_t o_begin = rb_begin * 4;
    const int32_t o_end = std::min(out_dim, rb_end * 4);
    if (o_begin >= o_end) return;

    if (weight.dtype == DType::INT8 && x_q8 != nullptr) {
        const auto* blocks = reinterpret_cast<const Q8Block1x32*>(weight.data);
        q8_linear_range(x_q8, blocks, bias, seq_len, in_dim, out_dim, o_begin, o_end, out,
                        use_arm_dotprod);
        return;
    }

    if (weight.dtype == DType::FP16) {
        const auto* w_all = reinterpret_cast<const uint16_t*>(weight.data);
        if (seq_len == 1) {
            fp16_matvec_range(x, w_all, bias, in_dim, o_begin, o_end, out);
        } else {
            for (int32_t t = 0; t < seq_len; ++t) {
                const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(in_dim);
                float* yt = out + static_cast<size_t>(t) * static_cast<size_t>(out_dim);
                fp16_matvec_range(xt, w_all, bias, in_dim, o_begin, o_end, yt);
            }
        }
    } else if (weight.dtype == DType::FP32) {
        const auto* w_all = reinterpret_cast<const float*>(weight.data);
        for (int32_t t = 0; t < seq_len; ++t) {
            const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(in_dim);
            float* yt = out + static_cast<size_t>(t) * static_cast<size_t>(out_dim);
            for (int32_t o = o_begin; o < o_end; ++o) {
                const float* w_row = w_all + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
                yt[o] = read_bias(bias, o) + dot_f32_f32(xt, w_row, in_dim);
            }
        }
    } else {
        const auto* w_all = reinterpret_cast<const uint16_t*>(weight.data);
        for (int32_t t = 0; t < seq_len; ++t) {
            const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(in_dim);
            float* yt = out + static_cast<size_t>(t) * static_cast<size_t>(out_dim);
            for (int32_t o = o_begin; o < o_end; ++o) {
                const uint16_t* w_row =
                    w_all + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
                float acc = read_bias(bias, o);
                for (int32_t k = 0; k < in_dim; ++k) {
                    acc += xt[k] * ops::bf16_to_fp32(w_row[k]);
                }
                yt[o] = acc;
            }
        }
    }
}

}  // namespace

void quantize_activations_q8(const float* x,
                             int32_t seq_len,
                             int32_t in_dim,
                             Q8ActBlock32* out) {
    const int32_t n_groups = in_dim / kQuantGroupSize;
    for (int32_t t = 0; t < seq_len; ++t) {
        const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(in_dim);
        Q8ActBlock32* dst = out + static_cast<size_t>(t) * static_cast<size_t>(n_groups);
        for (int32_t g = 0; g < n_groups; ++g) {
            const float* xg = xt + static_cast<size_t>(g) * kQuantGroupSize;
#if defined(__aarch64__)
            float32x4_t m0 = vabsq_f32(vld1q_f32(xg + 0));
            float32x4_t m1 = vabsq_f32(vld1q_f32(xg + 4));
            float32x4_t m2 = vabsq_f32(vld1q_f32(xg + 8));
            float32x4_t m3 = vabsq_f32(vld1q_f32(xg + 12));
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xg + 16)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xg + 20)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xg + 24)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xg + 28)));
            float max_abs = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
            const float scale = max_abs / 127.0f;
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            dst[g].scale = scale;

            float32x4_t vinv = vdupq_n_f32(inv);
            int8x16_t vmin = vdupq_n_s8(-127);
            int8x16_t vmax = vdupq_n_s8(127);

            auto quant16 = [&](const float* src16, int8_t* dst16) -> int32_t {
                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src16 + 0), vinv));
                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src16 + 4), vinv));
                int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src16 + 8), vinv));
                int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src16 + 12), vinv));
                int16x8_t p0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                int16x8_t p1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                int8x16_t packed = vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1));
                packed = vmaxq_s8(vmin, vminq_s8(vmax, packed));
                vst1q_s8(dst16, packed);
                return static_cast<int32_t>(vaddlvq_s8(packed));
            };
            const int32_t s_lo = quant16(xg + 0, dst[g].qs + 0);
            const int32_t s_hi = quant16(xg + 16, dst[g].qs + 16);
            dst[g].sum_q8 = (s_lo + s_hi) * 8;
#else
            float max_abs = 0.0f;
            for (int32_t j = 0; j < kQuantGroupSize; ++j) {
                float a = std::fabs(xg[j]);
                if (a > max_abs) max_abs = a;
            }
            const float scale = max_abs / 127.0f;
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            dst[g].scale = scale;
            int32_t sum_q = 0;
            for (int32_t j = 0; j < kQuantGroupSize; ++j) {
                int32_t q = static_cast<int32_t>(std::lrintf(xg[j] * inv));
                q = std::max(-127, std::min(127, q));
                dst[g].qs[j] = static_cast<int8_t>(q);
                sum_q += q;
            }
            dst[g].sum_q8 = sum_q * 8;
#endif
        }
    }
}

void linear_cpu(const float* x,
                const Q8ActBlock32* x_q8,
                const TensorView& weight,
                const TensorView* bias,
                int32_t seq_len,
                int32_t in_dim,
                int32_t out_dim,
                float* out,
                ThreadPool* pool) {
    const CpuFeatures& feat = detect_cpu_features();
    const bool use_dp = feat.arm_dotprod;
    const bool use_i8mm = feat.arm_i8mm;
    const int32_t row_blocks = (out_dim + 3) / 4;

    auto work = [&](int32_t, int32_t rb_b, int32_t rb_e) {
        linear_range_rb(x, x_q8, weight, bias, seq_len, in_dim, out_dim, rb_b, rb_e, out, use_dp,
                        use_i8mm);
    };
    if (pool && pool->num_threads() > 1) {
        pool->parallel_for_lambda(0, row_blocks, 4, work);
    } else {
        work(0, 0, row_blocks);
    }
}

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
                    ThreadPool* pool) {
    const CpuFeatures& feat = detect_cpu_features();
    const bool use_dp = feat.arm_dotprod;
    const bool use_i8mm = feat.arm_i8mm;

    const int32_t q_rb = (q_dim + 3) / 4;
    const int32_t k_rb = (kv_dim + 3) / 4;
    const int32_t v_rb = (kv_dim + 3) / 4;
    const int32_t total_rb = q_rb + k_rb + v_rb;

    auto work = [&](int32_t, int32_t b, int32_t e) {
        if (b < q_rb) {
            linear_range_rb(x, x_q8, q_w, q_b, seq_len, in_dim, q_dim, b, std::min(e, q_rb), q_out,
                            use_dp, use_i8mm);
        }
        const int32_t k_end_off = q_rb + k_rb;
        if (e > q_rb && b < k_end_off) {
            linear_range_rb(x, x_q8, k_w, k_b, seq_len, in_dim, kv_dim, std::max(b, q_rb) - q_rb,
                            std::min(e, k_end_off) - q_rb, k_out, use_dp, use_i8mm);
        }
        if (e > k_end_off) {
            linear_range_rb(x, x_q8, v_w, v_b, seq_len, in_dim, kv_dim,
                            std::max(b, k_end_off) - k_end_off, e - k_end_off, v_out, use_dp,
                            use_i8mm);
        }
    };

    if (pool && pool->num_threads() > 1) {
        pool->parallel_for_lambda(0, total_rb, 4, work);
    } else {
        work(0, 0, total_rb);
    }
}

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
                          ThreadPool* pool) {
    const CpuFeatures& feat = detect_cpu_features();
    const bool use_dp = feat.arm_dotprod;
    const bool use_i8mm = feat.arm_i8mm;
    const int32_t total_rb = (inter_dim + 3) / 4;

    auto work = [&](int32_t, int32_t rb_b, int32_t rb_e) {
        linear_range_rb(x, x_q8, gate_w, gate_b, seq_len, in_dim, inter_dim, rb_b, rb_e, out,
                        use_dp, use_i8mm);
        linear_range_rb(x, x_q8, up_w, up_b, seq_len, in_dim, inter_dim, rb_b, rb_e, up_scratch,
                        use_dp, use_i8mm);

        const int32_t o_b = rb_b * 4;
        const int32_t o_e = std::min(inter_dim, rb_e * 4);
        for (int32_t t = 0; t < seq_len; ++t) {
            float* gt = out + static_cast<size_t>(t) * static_cast<size_t>(inter_dim);
            const float* ut = up_scratch + static_cast<size_t>(t) * static_cast<size_t>(inter_dim);
            if (act == Activation::SiLU) {
                for (int32_t o = o_b; o < o_e; ++o) {
                    const float g = gt[o];
                    gt[o] = (g / (1.0f + std::exp(-g))) * ut[o];
                }
            } else {
                for (int32_t o = o_b; o < o_e; ++o) {
                    gt[o] = eval_act(gt[o], act) * ut[o];
                }
            }
        }
    };

    if (pool && pool->num_threads() > 1) {
        pool->parallel_for_lambda(0, total_rb, 4, work);
    } else {
        work(0, 0, total_rb);
    }
}

void add_inplace_cpu(float* dst, const float* src, int32_t n) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
#elif defined(__aarch64__)
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
#else
    for (int32_t i = 0; i < n; ++i) dst[i] += src[i];
#endif
}

void rmsnorm_cpu(const float* x,
                 const TensorView& weight,
                 int32_t seq_len,
                 int32_t dim,
                 float eps,
                 float weight_offset,
                 float* out) {
    if (weight.dtype != DType::FP32) {
        ops::rmsnorm_ref(x, weight, seq_len, dim, eps, weight_offset, out);
        return;
    }
    const auto* w = reinterpret_cast<const float*>(weight.data);
    for (int32_t t = 0; t < seq_len; ++t) {
        const float* src = x + static_cast<size_t>(t) * static_cast<size_t>(dim);
        float* dst = out + static_cast<size_t>(t) * static_cast<size_t>(dim);
        const float sum_sq = dot_f32_f32(src, src, dim);
        const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
        __m256 vinv = _mm256_set1_ps(inv_rms);
        __m256 voff = _mm256_set1_ps(weight_offset);
        int32_t i = 0;
        for (; i + 8 <= dim; i += 8) {
            __m256 vx = _mm256_loadu_ps(src + i);
            __m256 vw = _mm256_add_ps(_mm256_loadu_ps(w + i), voff);
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
        for (; i < dim; ++i) dst[i] = src[i] * inv_rms * (w[i] + weight_offset);
#elif defined(__aarch64__)
        float32x4_t vinv = vdupq_n_f32(inv_rms);
        float32x4_t voff = vdupq_n_f32(weight_offset);
        int32_t i = 0;
        for (; i + 4 <= dim; i += 4) {
            float32x4_t vx = vld1q_f32(src + i);
            float32x4_t vw = vaddq_f32(vld1q_f32(w + i), voff);
            vst1q_f32(dst + i, vmulq_f32(vmulq_f32(vx, vinv), vw));
        }
        for (; i < dim; ++i) dst[i] = src[i] * inv_rms * (w[i] + weight_offset);
#else
        for (int32_t i = 0; i < dim; ++i) {
            dst[i] = src[i] * inv_rms * (w[i] + weight_offset);
        }
#endif
    }
}

void rope_and_kv_write_cpu(float* q,
                           float* k,
                           const float* v,
                           int32_t seq_len,
                           int32_t pos_offset,
                           int32_t layer_idx,
                           const ArchSpec& spec,
                           const double* inv_freq,
                           KvCache* kv_cache) {
    const int32_t rdim = spec.rotary_dim();
    const int32_t half = rdim / 2;
    const int32_t head_dim = spec.head_dim;

    // Precompute cos/sin per token on stack (head_dim <= 1024 -> zero heap allocs).
    float cos_buf[512];
    float sin_buf[512];

    for (int32_t t = 0; t < seq_len; ++t) {
        const double pos = static_cast<double>(pos_offset + t);
        for (int32_t i = 0; i < half; ++i) {
            const double angle = pos * inv_freq[i];
            cos_buf[i] = static_cast<float>(std::cos(angle));
            sin_buf[i] = static_cast<float>(std::sin(angle));
        }

        auto rotate_heads = [&](float* base, int32_t n_heads) {
            for (int32_t h = 0; h < n_heads; ++h) {
                float* vec = base + (static_cast<size_t>(t) * static_cast<size_t>(n_heads) +
                                     static_cast<size_t>(h)) *
                                        static_cast<size_t>(head_dim);
                if (spec.rope_layout == RopeLayout::Neox) {
                    int32_t i = 0;
#if defined(__aarch64__)
                    for (; i + 4 <= half; i += 4) {
                        float32x4_t x0 = vld1q_f32(vec + i);
                        float32x4_t x1 = vld1q_f32(vec + i + half);
                        float32x4_t c = vld1q_f32(cos_buf + i);
                        float32x4_t s = vld1q_f32(sin_buf + i);
                        vst1q_f32(vec + i, vfmsq_f32(vmulq_f32(x0, c), x1, s));
                        vst1q_f32(vec + i + half, vfmaq_f32(vmulq_f32(x1, c), x0, s));
                    }
#endif
                    for (; i < half; ++i) {
                        float x0 = vec[i];
                        float x1 = vec[i + half];
                        float c = cos_buf[i];
                        float s = sin_buf[i];
                        vec[i] = x0 * c - x1 * s;
                        vec[i + half] = x1 * c + x0 * s;
                    }
                } else {
                    for (int32_t i = 0; i < half; ++i) {
                        float x0 = vec[2 * i];
                        float x1 = vec[2 * i + 1];
                        float c = cos_buf[i];
                        float s = sin_buf[i];
                        vec[2 * i] = x0 * c - x1 * s;
                        vec[2 * i + 1] = x0 * s + x1 * c;
                    }
                }
            }
        };

        rotate_heads(q, spec.n_heads);
        rotate_heads(k, spec.n_kv_heads);
    }

    kv_cache->write_kv(layer_idx, pos_offset, seq_len, k, v);
}

void gated_activation_cpu(const float* gate,
                          const float* up,
                          int32_t n,
                          Activation act,
                          float* out,
                          ThreadPool* pool) {
    auto work = [&](int32_t, int32_t b, int32_t e) {
        if (act == Activation::SiLU) {
            for (int32_t i = b; i < e; ++i) {
                float g = gate[i];
                out[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
        } else {
            for (int32_t i = b; i < e; ++i) {
                out[i] = eval_act(gate[i], act) * up[i];
            }
        }
    };
    if (pool && pool->num_threads() > 1 && n >= 8192) {
        pool->parallel_for_lambda(0, n, 2048, work);
    } else {
        work(0, 0, n);
    }
}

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
                       ThreadPool* pool) {
    const int32_t heads_per_kv = n_heads / n_kv_heads;
    const float inv_scale =
        (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    const int32_t max_len = pos_offset + seq_len;
    const KvDType kv_dtype = kv_cache.dtype();

    auto attend_one = [&](int32_t tid, int32_t t, int32_t h) {
        const int32_t q_pos = pos_offset + t;
        const int32_t k_start =
            (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
        const int32_t k_end = q_pos + 1;
        const int32_t kv_h = h / heads_per_kv;

        const float* q_vec =
            q + (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                    static_cast<size_t>(head_dim);
        float* o_vec =
            out +
            (static_cast<size_t>(t) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
                static_cast<size_t>(head_dim);
        float* scores = scores_scratch + static_cast<size_t>(tid) * static_cast<size_t>(max_len);

        float max_score = -std::numeric_limits<float>::infinity();
        if (kv_dtype == KvDType::FP16) {
            const uint16_t* k_layer = kv_cache.k_layer_f16(layer_idx);
            const uint16_t* v_layer = kv_cache.v_layer_f16(layer_idx);
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                const uint16_t* k_vec =
                    k_layer + (static_cast<size_t>(k_pos) * static_cast<size_t>(n_kv_heads) +
                               static_cast<size_t>(kv_h)) *
                                  static_cast<size_t>(head_dim);
                float score = dot_f32_f16(q_vec, k_vec, head_dim) * inv_scale;
                if (attn_logit_softcap > 0.0f) {
                    score = attn_logit_softcap * std::tanh(score / attn_logit_softcap);
                }
                scores[k_pos] = score;
                if (score > max_score) max_score = score;
            }
            float sum_exp = 0.0f;
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                float p = std::exp(scores[k_pos] - max_score);
                scores[k_pos] = p;
                sum_exp += p;
            }
            const float inv_sum = 1.0f / sum_exp;
            std::fill(o_vec, o_vec + head_dim, 0.0f);
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                const float w = scores[k_pos] * inv_sum;
                const uint16_t* v_vec =
                    v_layer + (static_cast<size_t>(k_pos) * static_cast<size_t>(n_kv_heads) +
                               static_cast<size_t>(kv_h)) *
                                  static_cast<size_t>(head_dim);
                axpy_f16_to_f32(w, v_vec, o_vec, head_dim);
            }
        } else if (kv_dtype == KvDType::INT8) {
            const int8_t* k_layer = kv_cache.k_layer_i8(layer_idx);
            const int8_t* v_layer = kv_cache.v_layer_i8(layer_idx);
            const uint16_t* k_sc = kv_cache.k_scales_layer(layer_idx);
            const uint16_t* v_sc = kv_cache.v_scales_layer(layer_idx);
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                const size_t sc_idx =
                    static_cast<size_t>(k_pos) * static_cast<size_t>(n_kv_heads) +
                    static_cast<size_t>(kv_h);
                const float ks = ops::fp16_to_fp32(k_sc[sc_idx]);
                const int8_t* k_vec = k_layer + sc_idx * static_cast<size_t>(head_dim);
                float score = dot_f32_i8(q_vec, k_vec, head_dim) * ks * inv_scale;
                if (attn_logit_softcap > 0.0f) {
                    score = attn_logit_softcap * std::tanh(score / attn_logit_softcap);
                }
                scores[k_pos] = score;
                if (score > max_score) max_score = score;
            }
            float sum_exp = 0.0f;
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                float p = std::exp(scores[k_pos] - max_score);
                scores[k_pos] = p;
                sum_exp += p;
            }
            const float inv_sum = 1.0f / sum_exp;
            std::fill(o_vec, o_vec + head_dim, 0.0f);
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                const size_t sc_idx =
                    static_cast<size_t>(k_pos) * static_cast<size_t>(n_kv_heads) +
                    static_cast<size_t>(kv_h);
                const float w = scores[k_pos] * inv_sum * ops::fp16_to_fp32(v_sc[sc_idx]);
                const int8_t* v_vec = v_layer + sc_idx * static_cast<size_t>(head_dim);
                axpy_i8_to_f32(w, v_vec, o_vec, head_dim);
            }
        } else {
            const float* k_layer = kv_cache.k_layer(layer_idx);
            const float* v_layer = kv_cache.v_layer(layer_idx);
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                const float* k_vec =
                    k_layer + (static_cast<size_t>(k_pos) * static_cast<size_t>(n_kv_heads) +
                               static_cast<size_t>(kv_h)) *
                                  static_cast<size_t>(head_dim);
                float score = dot_f32_f32(q_vec, k_vec, head_dim) * inv_scale;
                if (attn_logit_softcap > 0.0f) {
                    score = attn_logit_softcap * std::tanh(score / attn_logit_softcap);
                }
                scores[k_pos] = score;
                if (score > max_score) max_score = score;
            }
            float sum_exp = 0.0f;
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                float p = std::exp(scores[k_pos] - max_score);
                scores[k_pos] = p;
                sum_exp += p;
            }
            const float inv_sum = 1.0f / sum_exp;
            std::fill(o_vec, o_vec + head_dim, 0.0f);
            for (int32_t k_pos = k_start; k_pos < k_end; ++k_pos) {
                const float w = scores[k_pos] * inv_sum;
                const float* v_vec =
                    v_layer + (static_cast<size_t>(k_pos) * static_cast<size_t>(n_kv_heads) +
                               static_cast<size_t>(kv_h)) *
                                  static_cast<size_t>(head_dim);
                axpy_f32_to_f32(w, v_vec, o_vec, head_dim);
            }
        }
    };

    const int32_t total_jobs = seq_len * n_heads;
    auto work = [&](int32_t tid, int32_t jb, int32_t je) {
        for (int32_t j = jb; j < je; ++j) {
            attend_one(tid, j / n_heads, j % n_heads);
        }
    };

    if (pool && pool->num_threads() > 1 && total_jobs >= 4) {
        pool->parallel_for_lambda(0, total_jobs, 1, work);
    } else {
        work(0, 0, total_jobs);
    }
}

}  // namespace cpu
}  // namespace llm
