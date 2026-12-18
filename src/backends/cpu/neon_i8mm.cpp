// ARM64 NEON dotprod (vdotq_s32) and i8mm (vmmlaq_s32) kernels.
// Compiled on aarch64 targets with `-march=armv8.2-a+dotprod+i8mm` and dispatched ONLY
// after runtime feature checks (`detect_cpu_features().arm_dotprod / arm_i8mm`).

#if defined(__aarch64__)

#include "backends/cpu/cpu_kernels.h"

#include <algorithm>
#include <arm_neon.h>
#include <cstring>

#include "ops/ops.h"

namespace llm {
namespace cpu {

namespace {

inline float read_bias_neon(const TensorView* bias, int32_t o) {
    if (!bias) return 0.0f;
    if (bias->dtype == DType::FP32) {
        float v = 0.0f;
        std::memcpy(&v, bias->data + static_cast<size_t>(o) * 4, 4);
        return v;
    }
    if (bias->dtype == DType::FP16) {
        uint16_t h = 0;
        std::memcpy(&h, bias->data + static_cast<size_t>(o) * 2, 2);
        return ops::fp16_to_fp32(h);
    }
    if (bias->dtype == DType::BF16) {
        uint16_t b = 0;
        std::memcpy(&b, bias->data + static_cast<size_t>(o) * 2, 2);
        return ops::bf16_to_fp32(b);
    }
    return 0.0f;
}

inline float32x4_t load_bias4_neon(const TensorView* bias, int32_t o0, int32_t out_dim) {
    if (!bias) return vdupq_n_f32(0.0f);
    if (o0 + 4 <= out_dim && bias->dtype == DType::FP32) {
        return vld1q_f32(reinterpret_cast<const float*>(bias->data) + o0);
    }
    if (o0 + 4 <= out_dim && bias->dtype == DType::FP16) {
        uint16x4_t bh = vld1_u16(reinterpret_cast<const uint16_t*>(bias->data) + o0);
        return vcvt_f32_f16(vreinterpret_f16_u16(bh));
    }
    float tmp[4] = {
        (o0 + 0 < out_dim) ? read_bias_neon(bias, o0 + 0) : 0.0f,
        (o0 + 1 < out_dim) ? read_bias_neon(bias, o0 + 1) : 0.0f,
        (o0 + 2 < out_dim) ? read_bias_neon(bias, o0 + 2) : 0.0f,
        (o0 + 3 < out_dim) ? read_bias_neon(bias, o0 + 3) : 0.0f,
    };
    return vld1q_f32(tmp);
}

inline void store_out4_neon(float* out, int32_t o0, int32_t out_dim, float32x4_t v) {
    if (o0 + 4 <= out_dim) {
        vst1q_f32(out + o0, v);
    } else {
        float tmp[4];
        vst1q_f32(tmp, v);
        for (int r = 0; r < 4 && o0 + r < out_dim; ++r) {
            out[o0 + r] = tmp[r];
        }
    }
}

// Compute 4-row dot product of a Q4Block4x32 with (a_lo, a_hi) using unsigned nibble identity:
//   sum((u - 8) * a) = sum(u * a) - 8 * sum(a)
// Saves 8 vsubq_s8 instructions per block and avoids horizontal addv stalls via vpaddq_s32.
inline int32x4_t q4_block4_sdot(const Q4Block4x32& blk,
                                int8x16_t a_lo,
                                int8x16_t a_hi,
                                uint8x16_t mask,
                                int32x4_t bias_corr) {
    const int32x4_t zero = vdupq_n_s32(0);

    uint8x16_t r0 = vld1q_u8(blk.qs[0]);
    uint8x16_t r1 = vld1q_u8(blk.qs[1]);
    uint8x16_t r2 = vld1q_u8(blk.qs[2]);
    uint8x16_t r3 = vld1q_u8(blk.qs[3]);

    int32x4_t d0 = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(r0, mask)), a_lo);
    d0 = vdotq_s32(d0, vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), a_hi);

    int32x4_t d1 = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(r1, mask)), a_lo);
    d1 = vdotq_s32(d1, vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), a_hi);

    int32x4_t d2 = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(r2, mask)), a_lo);
    d2 = vdotq_s32(d2, vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)), a_hi);

    int32x4_t d3 = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(r3, mask)), a_lo);
    d3 = vdotq_s32(d3, vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)), a_hi);

    int32x4_t p01 = vpaddq_s32(d0, d1);
    int32x4_t p23 = vpaddq_s32(d2, d3);
    return vsubq_s32(vpaddq_s32(p01, p23), bias_corr);
}

}  // namespace

// Decode (seq_len == 1) INT4 matvec using ARMv8.2 dotprod (`vdotq_s32`) + hardware `vcvt_f32_f16`.
// Unrolled 2 row-blocks (8 output rows) at a time to halve activation loads and saturate
// memory-level parallelism with zero function calls and zero NEON register spills.
void q4_matvec_aarch64_dotprod(const Q8ActBlock32* x_q8,
                               const Q4Block4x32* blocks,
                               const TensorView* bias,
                               int32_t in_dim,
                               int32_t out_dim,
                               int32_t rb_begin,
                               int32_t rb_end,
                               float* out) {
    const int32_t n_groups = in_dim / kQuantGroupSize;
    const uint8x16_t mask = vdupq_n_u8(0x0F);

    int32_t rb = rb_begin;
    // Main 8-row (2 row-block) unrolled loop
    for (; rb + 1 < rb_end; rb += 2) {
        const Q4Block4x32* row_blk0 =
            blocks + static_cast<size_t>(rb) * static_cast<size_t>(n_groups);
        const Q4Block4x32* row_blk1 = row_blk0 + n_groups;
        const int32_t o0 = rb * 4;
        const int32_t o1 = o0 + 4;

        float32x4_t acc0 = load_bias4_neon(bias, o0, out_dim);
        float32x4_t acc1 = load_bias4_neon(bias, o1, out_dim);

        for (int32_t g = 0; g < n_groups; ++g) {
            __builtin_prefetch(row_blk0 + g + 4, 0, 0);
            __builtin_prefetch(row_blk1 + g + 4, 0, 0);

            const float asc = x_q8[g].scale;
            const int8x16_t a_lo = vld1q_s8(x_q8[g].qs);
            const int8x16_t a_hi = vld1q_s8(x_q8[g].qs + 16);
            const int32x4_t bias_corr = vdupq_n_s32(x_q8[g].sum_q8);

            const Q4Block4x32& b0 = row_blk0[g];
            const int32x4_t dots0 = q4_block4_sdot(b0, a_lo, a_hi, mask, bias_corr);
            const float32x4_t ws0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b0.scales)));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(dots0), vmulq_n_f32(ws0, asc));

            const Q4Block4x32& b1 = row_blk1[g];
            const int32x4_t dots1 = q4_block4_sdot(b1, a_lo, a_hi, mask, bias_corr);
            const float32x4_t ws1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(b1.scales)));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(dots1), vmulq_n_f32(ws1, asc));
        }

        store_out4_neon(out, o0, out_dim, acc0);
        store_out4_neon(out, o1, out_dim, acc1);
    }

    // Tail 4-row block
    for (; rb < rb_end; ++rb) {
        const Q4Block4x32* row_blk =
            blocks + static_cast<size_t>(rb) * static_cast<size_t>(n_groups);
        const int32_t o0 = rb * 4;
        float32x4_t acc = load_bias4_neon(bias, o0, out_dim);

        for (int32_t g = 0; g < n_groups; ++g) {
            __builtin_prefetch(row_blk + g + 4, 0, 0);
            const float asc = x_q8[g].scale;
            const int8x16_t a_lo = vld1q_s8(x_q8[g].qs);
            const int8x16_t a_hi = vld1q_s8(x_q8[g].qs + 16);
            const int32x4_t bias_corr = vdupq_n_s32(x_q8[g].sum_q8);

            const Q4Block4x32& blk = row_blk[g];
            const int32x4_t dots = q4_block4_sdot(blk, a_lo, a_hi, mask, bias_corr);
            const float32x4_t ws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(blk.scales)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(dots), vmulq_n_f32(ws, asc));
        }

        store_out4_neon(out, o0, out_dim, acc);
    }
}

// Prefill GEMM using ARMv8.2 dotprod (`vdotq_s32`) for devices with dotprod but without i8mm.
// Unpacks each Q4Block4x32 once and reuses it across 4 tokens.
void q4_gemm_aarch64_dotprod(const Q8ActBlock32* x_q8,
                             const Q4Block4x32* blocks,
                             const TensorView* bias,
                             int32_t seq_len,
                             int32_t in_dim,
                             int32_t out_dim,
                             int32_t rb_begin,
                             int32_t rb_end,
                             float* out) {
    const int32_t n_groups = in_dim / kQuantGroupSize;
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int32x4_t zero = vdupq_n_s32(0);

    for (int32_t rb = rb_begin; rb < rb_end; ++rb) {
        const Q4Block4x32* row_blk =
            blocks + static_cast<size_t>(rb) * static_cast<size_t>(n_groups);
        const int32_t o0 = rb * 4;
        const float32x4_t bvec = load_bias4_neon(bias, o0, out_dim);

        for (int32_t t0 = 0; t0 < seq_len; t0 += 4) {
            const int32_t mt = std::min(4, seq_len - t0);
            float32x4_t acc[4] = {bvec, bvec, bvec, bvec};
            const Q8ActBlock32* xm[4] = {
                x_q8 + static_cast<size_t>(t0 + 0) * n_groups,
                x_q8 + static_cast<size_t>(t0 + (mt > 1 ? 1 : 0)) * n_groups,
                x_q8 + static_cast<size_t>(t0 + (mt > 2 ? 2 : 0)) * n_groups,
                x_q8 + static_cast<size_t>(t0 + (mt > 3 ? 3 : 0)) * n_groups,
            };

            for (int32_t g = 0; g < n_groups; ++g) {
                __builtin_prefetch(row_blk + g + 4, 0, 0);
                const Q4Block4x32& blk = row_blk[g];
                const float32x4_t ws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(blk.scales)));

                uint8x16_t r0 = vld1q_u8(blk.qs[0]);
                uint8x16_t r1 = vld1q_u8(blk.qs[1]);
                uint8x16_t r2 = vld1q_u8(blk.qs[2]);
                uint8x16_t r3 = vld1q_u8(blk.qs[3]);

                int8x16_t w0_lo = vreinterpretq_s8_u8(vandq_u8(r0, mask));
                int8x16_t w0_hi = vreinterpretq_s8_u8(vshrq_n_u8(r0, 4));
                int8x16_t w1_lo = vreinterpretq_s8_u8(vandq_u8(r1, mask));
                int8x16_t w1_hi = vreinterpretq_s8_u8(vshrq_n_u8(r1, 4));
                int8x16_t w2_lo = vreinterpretq_s8_u8(vandq_u8(r2, mask));
                int8x16_t w2_hi = vreinterpretq_s8_u8(vshrq_n_u8(r2, 4));
                int8x16_t w3_lo = vreinterpretq_s8_u8(vandq_u8(r3, mask));
                int8x16_t w3_hi = vreinterpretq_s8_u8(vshrq_n_u8(r3, 4));

                for (int32_t m = 0; m < mt; ++m) {
                    const float asc = xm[m][g].scale;
                    const int8x16_t a_lo = vld1q_s8(xm[m][g].qs);
                    const int8x16_t a_hi = vld1q_s8(xm[m][g].qs + 16);
                    const int32x4_t bias_corr = vdupq_n_s32(xm[m][g].sum_q8);

                    int32x4_t d0 = vdotq_s32(vdotq_s32(zero, w0_lo, a_lo), w0_hi, a_hi);
                    int32x4_t d1 = vdotq_s32(vdotq_s32(zero, w1_lo, a_lo), w1_hi, a_hi);
                    int32x4_t d2 = vdotq_s32(vdotq_s32(zero, w2_lo, a_lo), w2_hi, a_hi);
                    int32x4_t d3 = vdotq_s32(vdotq_s32(zero, w3_lo, a_lo), w3_hi, a_hi);

                    int32x4_t dots =
                        vsubq_s32(vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3)), bias_corr);
                    acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(dots), vmulq_n_f32(ws, asc));
                }
            }

            for (int32_t m = 0; m < mt; ++m) {
                float* yt = out + static_cast<size_t>(t0 + m) * static_cast<size_t>(out_dim);
                store_out4_neon(yt, o0, out_dim, acc[m]);
            }
        }
    }
}

// Prefill GEMM using ARMv8.6 i8mm `vmmlaq_s32` (2x8 * 8x2 = 2x2 int32 tile per instruction).
// Processes 2 tokens x 4 output rows per tile across K-groups of 32 with hardware FP16 scales.
void q4_gemm_aarch64_i8mm(const Q8ActBlock32* x_q8,
                          const Q4Block4x32* blocks,
                          const TensorView* bias,
                          int32_t seq_len,
                          int32_t in_dim,
                          int32_t out_dim,
                          int32_t rb_begin,
                          int32_t rb_end,
                          float* out) {
    const int32_t n_groups = in_dim / kQuantGroupSize;
    const uint8x16_t mask = vdupq_n_u8(0x0F);

    for (int32_t rb = rb_begin; rb < rb_end; ++rb) {
        const Q4Block4x32* row_blk =
            blocks + static_cast<size_t>(rb) * static_cast<size_t>(n_groups);
        const int32_t o0 = rb * 4;
        const float32x4_t bvec = load_bias4_neon(bias, o0, out_dim);
        const float32x2_t b_lo = vget_low_f32(bvec);
        const float32x2_t b_hi = vget_high_f32(bvec);

        int32_t t = 0;
        for (; t + 1 < seq_len; t += 2) {
            const Q8ActBlock32* x0 = x_q8 + static_cast<size_t>(t + 0) * n_groups;
            const Q8ActBlock32* x1 = x_q8 + static_cast<size_t>(t + 1) * n_groups;

            // acc_p0 holds [t0*r0, t0*r1, t1*r0, t1*r1]
            // acc_p1 holds [t0*r2, t0*r3, t1*r2, t1*r3]
            float32x4_t acc_p0 = vcombine_f32(b_lo, b_lo);
            float32x4_t acc_p1 = vcombine_f32(b_hi, b_hi);

            for (int32_t g = 0; g < n_groups; ++g) {
                __builtin_prefetch(row_blk + g + 4, 0, 0);
                const Q4Block4x32& blk = row_blk[g];
                const float32x4_t ws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(blk.scales)));
                const float s0 = x0[g].scale;
                const float s1 = x1[g].scale;

                const int8x16_t a0_lo = vld1q_s8(x0[g].qs);
                const int8x16_t a0_hi = vld1q_s8(x0[g].qs + 16);
                const int8x16_t a1_lo = vld1q_s8(x1[g].qs);
                const int8x16_t a1_hi = vld1q_s8(x1[g].qs + 16);

                const int32x4_t bias_corr =
                    vcombine_s32(vdup_n_s32(x0[g].sum_q8), vdup_n_s32(x1[g].sum_q8));

                // Build 2x8 activation chunks for k=[0..7], [8..15], [16..23], [24..31]
                int8x16_t a_k0 = vcombine_s8(vget_low_s8(a0_lo), vget_low_s8(a1_lo));
                int8x16_t a_k1 = vcombine_s8(vget_high_s8(a0_lo), vget_high_s8(a1_lo));
                int8x16_t a_k2 = vcombine_s8(vget_low_s8(a0_hi), vget_low_s8(a1_hi));
                int8x16_t a_k3 = vcombine_s8(vget_high_s8(a0_hi), vget_high_s8(a1_hi));

                auto run_pair = [&](int r0, int r1, float32x2_t ws_pair, float32x4_t& acc) {
                    uint8x16_t raw0 = vld1q_u8(blk.qs[r0]);
                    uint8x16_t raw1 = vld1q_u8(blk.qs[r1]);
                    int8x16_t w0_lo = vreinterpretq_s8_u8(vandq_u8(raw0, mask));
                    int8x16_t w0_hi = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                    int8x16_t w1_lo = vreinterpretq_s8_u8(vandq_u8(raw1, mask));
                    int8x16_t w1_hi = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));

                    int8x16_t b_k0 = vcombine_s8(vget_low_s8(w0_lo), vget_low_s8(w1_lo));
                    int8x16_t b_k1 = vcombine_s8(vget_high_s8(w0_lo), vget_high_s8(w1_lo));
                    int8x16_t b_k2 = vcombine_s8(vget_low_s8(w0_hi), vget_low_s8(w1_hi));
                    int8x16_t b_k3 = vcombine_s8(vget_high_s8(w0_hi), vget_high_s8(w1_hi));

                    int32x4_t c = vdupq_n_s32(0);
                    c = vmmlaq_s32(c, a_k0, b_k0);
                    c = vmmlaq_s32(c, a_k1, b_k1);
                    c = vmmlaq_s32(c, a_k2, b_k2);
                    c = vmmlaq_s32(c, a_k3, b_k3);
                    c = vsubq_s32(c, bias_corr);

                    float32x4_t scale4 =
                        vcombine_f32(vmul_n_f32(ws_pair, s0), vmul_n_f32(ws_pair, s1));
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(c), scale4);
                };

                run_pair(0, 1, vget_low_f32(ws), acc_p0);
                run_pair(2, 3, vget_high_f32(ws), acc_p1);
            }

            float32x4_t y0_vec = vcombine_f32(vget_low_f32(acc_p0), vget_low_f32(acc_p1));
            float32x4_t y1_vec = vcombine_f32(vget_high_f32(acc_p0), vget_high_f32(acc_p1));
            float* y0 = out + static_cast<size_t>(t + 0) * static_cast<size_t>(out_dim);
            float* y1 = out + static_cast<size_t>(t + 1) * static_cast<size_t>(out_dim);
            store_out4_neon(y0, o0, out_dim, y0_vec);
            store_out4_neon(y1, o0, out_dim, y1_vec);
        }

        // Tail token if seq_len is odd
        if (t < seq_len) {
            q4_matvec_aarch64_dotprod(x_q8 + static_cast<size_t>(t) * n_groups, blocks, bias,
                                      in_dim, out_dim, rb, rb + 1,
                                      out + static_cast<size_t>(t) * static_cast<size_t>(out_dim));
        }
    }
}

// Decode (seq_len == 1) INT8 matvec using ARMv8.2 dotprod (`vdotq_s32`) + hardware `vcvt_f32_f16`.
// Unrolled 4 output rows at a time to reuse activations 4x and eliminate scalar FMA dependency chains.
void q8_matvec_aarch64_dotprod(const Q8ActBlock32* x_q8,
                               const Q8Block1x32* blocks,
                               const TensorView* bias,
                               int32_t in_dim,
                               int32_t o_begin,
                               int32_t o_end,
                               float* out) {
    const int32_t n_groups = in_dim / kQuantGroupSize;
    const int32x4_t zero = vdupq_n_s32(0);

    int32_t o = o_begin;
    for (; o + 3 < o_end; o += 4) {
        const Q8Block1x32* r0 = blocks + static_cast<size_t>(o + 0) * static_cast<size_t>(n_groups);
        const Q8Block1x32* r1 = r0 + n_groups;
        const Q8Block1x32* r2 = r1 + n_groups;
        const Q8Block1x32* r3 = r2 + n_groups;

        float32x4_t acc = load_bias4_neon(bias, o, o_end);

        for (int32_t g = 0; g < n_groups; ++g) {
            __builtin_prefetch(r0 + g + 4, 0, 0);
            __builtin_prefetch(r1 + g + 4, 0, 0);
            __builtin_prefetch(r2 + g + 4, 0, 0);
            __builtin_prefetch(r3 + g + 4, 0, 0);

            const float asc = x_q8[g].scale;
            const int8x16_t a0 = vld1q_s8(x_q8[g].qs);
            const int8x16_t a1 = vld1q_s8(x_q8[g].qs + 16);

            int32x4_t d0 = vdotq_s32(vdotq_s32(zero, vld1q_s8(r0[g].qs), a0),
                                     vld1q_s8(r0[g].qs + 16), a1);
            int32x4_t d1 = vdotq_s32(vdotq_s32(zero, vld1q_s8(r1[g].qs), a0),
                                     vld1q_s8(r1[g].qs + 16), a1);
            int32x4_t d2 = vdotq_s32(vdotq_s32(zero, vld1q_s8(r2[g].qs), a0),
                                     vld1q_s8(r2[g].qs + 16), a1);
            int32x4_t d3 = vdotq_s32(vdotq_s32(zero, vld1q_s8(r3[g].qs), a0),
                                     vld1q_s8(r3[g].qs + 16), a1);

            int32x4_t dots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            uint16_t sc4[4] = {r0[g].scale, r1[g].scale, r2[g].scale, r3[g].scale};
            float32x4_t ws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(sc4)));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(dots), vmulq_n_f32(ws, asc));
        }

        vst1q_f32(out + o, acc);
    }

    for (; o < o_end; ++o) {
        const Q8Block1x32* w_row = blocks + static_cast<size_t>(o) * static_cast<size_t>(n_groups);
        float acc = read_bias_neon(bias, o);
        for (int32_t g = 0; g < n_groups; ++g) {
            int8x16_t w0 = vld1q_s8(w_row[g].qs);
            int8x16_t w1 = vld1q_s8(w_row[g].qs + 16);
            int8x16_t a0 = vld1q_s8(x_q8[g].qs);
            int8x16_t a1 = vld1q_s8(x_q8[g].qs + 16);
            int32x4_t dot = vdotq_s32(vdotq_s32(zero, w0, a0), w1, a1);
            acc += static_cast<float>(vaddvq_s32(dot)) *
                   (ops::fp16_to_fp32(w_row[g].scale) * x_q8[g].scale);
        }
        out[o] = acc;
    }
}

// Prefill (seq_len > 1) INT8 tiled GEMM using ARMv8.2 dotprod (`vdotq_s32`).
// Reuses each 4-row weight block across up to 4 tokens simultaneously.
void q8_gemm_aarch64_dotprod(const Q8ActBlock32* x_q8,
                             const Q8Block1x32* blocks,
                             const TensorView* bias,
                             int32_t seq_len,
                             int32_t in_dim,
                             int32_t out_dim,
                             int32_t o_begin,
                             int32_t o_end,
                             float* out) {
    const int32_t n_groups = in_dim / kQuantGroupSize;
    const int32x4_t zero = vdupq_n_s32(0);

    int32_t o = o_begin;
    for (; o + 3 < o_end; o += 4) {
        const Q8Block1x32* r0 = blocks + static_cast<size_t>(o + 0) * static_cast<size_t>(n_groups);
        const Q8Block1x32* r1 = r0 + n_groups;
        const Q8Block1x32* r2 = r1 + n_groups;
        const Q8Block1x32* r3 = r2 + n_groups;
        const float32x4_t bvec = load_bias4_neon(bias, o, out_dim);

        for (int32_t t0 = 0; t0 < seq_len; t0 += 4) {
            const int32_t mt = std::min(4, seq_len - t0);
            float32x4_t acc[4] = {bvec, bvec, bvec, bvec};
            const Q8ActBlock32* xm[4] = {
                x_q8 + static_cast<size_t>(t0 + 0) * n_groups,
                x_q8 + static_cast<size_t>(t0 + (mt > 1 ? 1 : 0)) * n_groups,
                x_q8 + static_cast<size_t>(t0 + (mt > 2 ? 2 : 0)) * n_groups,
                x_q8 + static_cast<size_t>(t0 + (mt > 3 ? 3 : 0)) * n_groups,
            };

            for (int32_t g = 0; g < n_groups; ++g) {
                int8x16_t w0_0 = vld1q_s8(r0[g].qs);
                int8x16_t w0_1 = vld1q_s8(r0[g].qs + 16);
                int8x16_t w1_0 = vld1q_s8(r1[g].qs);
                int8x16_t w1_1 = vld1q_s8(r1[g].qs + 16);
                int8x16_t w2_0 = vld1q_s8(r2[g].qs);
                int8x16_t w2_1 = vld1q_s8(r2[g].qs + 16);
                int8x16_t w3_0 = vld1q_s8(r3[g].qs);
                int8x16_t w3_1 = vld1q_s8(r3[g].qs + 16);

                uint16_t sc4[4] = {r0[g].scale, r1[g].scale, r2[g].scale, r3[g].scale};
                float32x4_t ws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(sc4)));

                for (int32_t m = 0; m < mt; ++m) {
                    const float asc = xm[m][g].scale;
                    int8x16_t a0 = vld1q_s8(xm[m][g].qs);
                    int8x16_t a1 = vld1q_s8(xm[m][g].qs + 16);

                    int32x4_t d0 = vdotq_s32(vdotq_s32(zero, w0_0, a0), w0_1, a1);
                    int32x4_t d1 = vdotq_s32(vdotq_s32(zero, w1_0, a0), w1_1, a1);
                    int32x4_t d2 = vdotq_s32(vdotq_s32(zero, w2_0, a0), w2_1, a1);
                    int32x4_t d3 = vdotq_s32(vdotq_s32(zero, w3_0, a0), w3_1, a1);

                    int32x4_t dots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    acc[m] = vfmaq_f32(acc[m], vcvtq_f32_s32(dots), vmulq_n_f32(ws, asc));
                }
            }

            for (int32_t m = 0; m < mt; ++m) {
                float* yt = out + static_cast<size_t>(t0 + m) * static_cast<size_t>(out_dim);
                vst1q_f32(yt + o, acc[m]);
            }
        }
    }

    for (; o < o_end; ++o) {
        const Q8Block1x32* w_row = blocks + static_cast<size_t>(o) * static_cast<size_t>(n_groups);
        const float b = read_bias_neon(bias, o);
        for (int32_t t = 0; t < seq_len; ++t) {
            const Q8ActBlock32* xt = x_q8 + static_cast<size_t>(t) * n_groups;
            float acc = b;
            for (int32_t g = 0; g < n_groups; ++g) {
                int32x4_t dot = vdotq_s32(vdotq_s32(zero, vld1q_s8(w_row[g].qs), vld1q_s8(xt[g].qs)),
                                          vld1q_s8(w_row[g].qs + 16), vld1q_s8(xt[g].qs + 16));
                acc += static_cast<float>(vaddvq_s32(dot)) *
                       (ops::fp16_to_fp32(w_row[g].scale) * xt[g].scale);
            }
            out[static_cast<size_t>(t) * static_cast<size_t>(out_dim) + static_cast<size_t>(o)] =
                acc;
        }
    }
}

}  // namespace cpu
}  // namespace llm

#endif  // defined(__aarch64__)
