#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "model/arch_spec.h"
#include "ops/ops.h"

namespace llm {
namespace {

TensorView make_fp32_view(const std::vector<float>& buf, uint64_t d0, uint64_t d1 = 0) {
    TensorView tv;
    tv.dtype = DType::FP32;
    tv.ndim = (d1 > 0) ? 2u : 1u;
    tv.shape[0] = d0;
    tv.shape[1] = d1;
    tv.data = reinterpret_cast<const uint8_t*>(buf.data());
    tv.size_bytes = buf.size() * sizeof(float);
    return tv;
}

TensorView make_fp16_view(const std::vector<uint16_t>& buf, uint64_t d0, uint64_t d1 = 0) {
    TensorView tv;
    tv.dtype = DType::FP16;
    tv.ndim = (d1 > 0) ? 2u : 1u;
    tv.shape[0] = d0;
    tv.shape[1] = d1;
    tv.data = reinterpret_cast<const uint8_t*>(buf.data());
    tv.size_bytes = buf.size() * sizeof(uint16_t);
    return tv;
}

TensorView make_bf16_view(const std::vector<uint16_t>& buf, uint64_t d0, uint64_t d1 = 0) {
    TensorView tv;
    tv.dtype = DType::BF16;
    tv.ndim = (d1 > 0) ? 2u : 1u;
    tv.shape[0] = d0;
    tv.shape[1] = d1;
    tv.data = reinterpret_cast<const uint8_t*>(buf.data());
    tv.size_bytes = buf.size() * sizeof(uint16_t);
    return tv;
}

uint16_t fp32_to_bf16_trunc(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    return static_cast<uint16_t>(bits >> 16);
}

TEST(OpsTest, Fp16AndBf16Conversions) {
    const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.25f, -65504.0f, 1e-4f, 6.103515625e-5f};
    for (float v : vals) {
        uint16_t h = ops::fp32_to_fp16(v);
        float rt = ops::fp16_to_fp32(h);
        if (std::fabs(v) >= 1e-3f) {
            EXPECT_NEAR(rt, v, std::fabs(v) * 1e-3f + 1e-6f);
        } else {
            EXPECT_NEAR(rt, v, 1e-5f);
        }
    }
    // Inf and NaN
    EXPECT_TRUE(std::isinf(ops::fp16_to_fp32(0x7C00u)));
    EXPECT_TRUE(std::isnan(ops::fp16_to_fp32(0x7E00u)));
    // Subnormal
    EXPECT_GT(ops::fp16_to_fp32(0x0001u), 0.0f);
    // BF16
    EXPECT_NEAR(ops::bf16_to_fp32(fp32_to_bf16_trunc(2.5f)), 2.5f, 1e-6f);
    EXPECT_NEAR(ops::bf16_to_fp32(fp32_to_bf16_trunc(-0.75f)), -0.75f, 1e-6f);
}

TEST(OpsTest, EmbeddingLookupWithScale) {
    std::vector<float> table = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
    };
    TensorView tv = make_fp32_view(table, 3, 3);
    int32_t ids[2] = {2, 0};
    float out[6] = {};
    ops::embedding_lookup_ref(tv, ids, 2, 3, 2.0f, out);
    EXPECT_FLOAT_EQ(out[0], 14.0f);
    EXPECT_FLOAT_EQ(out[1], 16.0f);
    EXPECT_FLOAT_EQ(out[2], 18.0f);
    EXPECT_FLOAT_EQ(out[3], 2.0f);
    EXPECT_FLOAT_EQ(out[4], 4.0f);
    EXPECT_FLOAT_EQ(out[5], 6.0f);
}

TEST(OpsTest, RmsNormStandardAndGemmaOffset) {
    std::vector<float> x = {3.0f, 4.0f};
    std::vector<float> w = {0.5f, 1.5f};
    TensorView wv = make_fp32_view(w, 2);
    float out[2] = {};

    // rms = sqrt((9+16)/2 + 1e-6) = sqrt(12.5 + 1e-6)
    float inv_rms = 1.0f / std::sqrt(12.5f + 1e-6f);
    ops::rmsnorm_ref(x.data(), wv, 1, 2, 1e-6f, 0.0f, out);
    EXPECT_NEAR(out[0], 3.0f * inv_rms * 0.5f, 1e-6f);
    EXPECT_NEAR(out[1], 4.0f * inv_rms * 1.5f, 1e-6f);

    // Gemma 1 + w offset
    ops::rmsnorm_ref(x.data(), wv, 1, 2, 1e-6f, 1.0f, out);
    EXPECT_NEAR(out[0], 3.0f * inv_rms * 1.5f, 1e-6f);
    EXPECT_NEAR(out[1], 4.0f * inv_rms * 2.5f, 1e-6f);
}

TEST(OpsTest, LayerNormWithBias) {
    std::vector<float> x = {1.0f, 3.0f, 5.0f, 7.0f};
    std::vector<float> w = {2.0f, 2.0f, 2.0f, 2.0f};
    std::vector<float> b = {0.5f, -0.5f, 0.5f, -0.5f};
    TensorView wv = make_fp32_view(w, 4);
    TensorView bv = make_fp32_view(b, 4);
    float out[4] = {};
    ops::layernorm_ref(x.data(), wv, &bv, 1, 4, 1e-5f, 0.0f, out);
    // mean=4, var=((9+1+1+9)/4)=5
    float inv_std = 1.0f / std::sqrt(5.0f + 1e-5f);
    EXPECT_NEAR(out[0], (1.0f - 4.0f) * inv_std * 2.0f + 0.5f, 1e-5f);
    EXPECT_NEAR(out[1], (3.0f - 4.0f) * inv_std * 2.0f - 0.5f, 1e-5f);
    EXPECT_NEAR(out[2], (5.0f - 4.0f) * inv_std * 2.0f + 0.5f, 1e-5f);
    EXPECT_NEAR(out[3], (7.0f - 4.0f) * inv_std * 2.0f - 0.5f, 1e-5f);
}

TEST(OpsTest, LinearFp32Fp16Bf16WithBias) {
    std::vector<float> x = {1.0f, 2.0f, 3.0f, -1.0f, 0.5f, 2.0f};  // [2, 3]
    std::vector<float> w = {0.5f, -1.0f, 2.0f, 1.5f, 0.25f, -0.5f};  // [2, 3]
    std::vector<float> bias = {0.1f, -0.2f};

    std::vector<uint16_t> w_fp16(w.size());
    std::vector<uint16_t> w_bf16(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        w_fp16[i] = ops::fp32_to_fp16(w[i]);
        w_bf16[i] = fp32_to_bf16_trunc(w[i]);
    }

    TensorView tv32 = make_fp32_view(w, 2, 3);
    TensorView tv16 = make_fp16_view(w_fp16, 2, 3);
    TensorView tvbf = make_bf16_view(w_bf16, 2, 3);
    TensorView bv = make_fp32_view(bias, 2);

    float out32[4] = {}, out16[4] = {}, outbf[4] = {};
    ops::linear_ref(x.data(), tv32, &bv, 2, 3, 2, out32);
    ops::linear_ref(x.data(), tv16, &bv, 2, 3, 2, out16);
    ops::linear_ref(x.data(), tvbf, &bv, 2, 3, 2, outbf);

    EXPECT_NEAR(out32[0], 4.6f, 1e-5f);
    EXPECT_NEAR(out32[1], 0.3f, 1e-5f);
    EXPECT_NEAR(out32[2], 3.1f, 1e-5f);
    EXPECT_NEAR(out32[3], -2.575f, 1e-5f);

    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(out16[i], out32[i], 1e-4f);
        EXPECT_NEAR(outbf[i], out32[i], 1e-4f);
    }
}

TEST(OpsTest, RopeNeoxAndInterleavedPreserveNorm) {
    ArchSpec spec;
    spec.head_dim = 8;
    spec.rope_layout = RopeLayout::Neox;
    spec.rope_partial_rotary_factor = 1.0f;
    spec.rope_scaling_type = RopeScalingType::None;

    std::vector<float> orig = {1.0f, -2.0f, 0.5f, 3.0f, -1.5f, 2.25f, 0.75f, -0.5f};
    std::vector<float> neox = orig;
    ops::rope_ref(neox.data(), 1, 1, 8, 5, spec, 10000.0);

    float n0 = 0.0f, n1 = 0.0f;
    for (size_t i = 0; i < orig.size(); ++i) {
        n0 += orig[i] * orig[i];
        n1 += neox[i] * neox[i];
    }
    EXPECT_NEAR(n0, n1, 1e-4f);

    // At pos=0, RoPE must be identity
    std::vector<float> pos0 = orig;
    ops::rope_ref(pos0.data(), 1, 1, 8, 0, spec, 10000.0);
    for (size_t i = 0; i < orig.size(); ++i) {
        EXPECT_NEAR(pos0[i], orig[i], 1e-6f);
    }

    // Interleaved layout also preserves norm
    spec.rope_layout = RopeLayout::Interleaved;
    std::vector<float> inter = orig;
    ops::rope_ref(inter.data(), 1, 1, 8, 5, spec, 10000.0);
    float n2 = 0.0f;
    for (float v : inter) n2 += v * v;
    EXPECT_NEAR(n0, n2, 1e-4f);
}

TEST(OpsTest, GqaCausalAttentionAndSlidingWindow) {
    // 2 query heads sharing 1 KV head, seq_len=3, head_dim=2
    const std::vector<float> q = {
        1.0f, 0.0f,  0.0f, 1.0f,
        1.0f, 0.0f,  0.0f, 1.0f,
        1.0f, 0.0f,  0.0f, 1.0f,
    };
    const std::vector<float> k = {
        1.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 1.0f,
    };
    const std::vector<float> v = {
        10.0f, 0.0f,
        0.0f, 20.0f,
        30.0f, 40.0f,
    };
    std::vector<float> scores(3, 0.0f);
    std::vector<float> out(12, 0.0f);

    ops::gqa_attention_ref(q.data(), k.data(), v.data(), 3, 0, 2, 1, 2, 0.0f, 0, 0.0f,
                           scores.data(), out.data());

    // Position 0 can only attend to position 0 -> output equals v[0] = (10, 0) for both heads
    EXPECT_NEAR(out[0], 10.0f, 1e-5f);
    EXPECT_NEAR(out[1], 0.0f, 1e-5f);
    EXPECT_NEAR(out[2], 10.0f, 1e-5f);
    EXPECT_NEAR(out[3], 0.0f, 1e-5f);

    // With sliding_window = 1, position 2 can ONLY attend to position 2 -> v[2] = (30, 40)
    ops::gqa_attention_ref(q.data(), k.data(), v.data(), 3, 0, 2, 1, 2, 0.0f, 1, 0.0f,
                           scores.data(), out.data());
    EXPECT_NEAR(out[8], 30.0f, 1e-5f);
    EXPECT_NEAR(out[9], 40.0f, 1e-5f);
    EXPECT_NEAR(out[10], 30.0f, 1e-5f);
    EXPECT_NEAR(out[11], 40.0f, 1e-5f);
}

TEST(OpsTest, ActivationsAndSoftcap) {
    float gate[3] = {0.0f, 1.0f, -1.0f};
    float up[3] = {2.0f, 3.0f, 4.0f};
    float out[3] = {};

    ops::gated_activation_ref(gate, up, 3, Activation::SiLU, out);
    EXPECT_NEAR(out[0], 0.0f, 1e-6f);
    EXPECT_NEAR(out[1], (1.0f / (1.0f + std::exp(-1.0f))) * 3.0f, 1e-6f);
    EXPECT_NEAR(out[2], (-1.0f / (1.0f + std::exp(1.0f))) * 4.0f, 1e-6f);

    float sc[2] = {30.0f, -60.0f};
    ops::softcap_inplace_ref(sc, 2, 30.0f);
    EXPECT_NEAR(sc[0], 30.0f * std::tanh(1.0f), 1e-5f);
    EXPECT_NEAR(sc[1], 30.0f * std::tanh(-2.0f), 1e-5f);
}

}  // namespace
}  // namespace llm
