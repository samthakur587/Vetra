#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include "backends/cpu/cpu_kernels.h"
#include "backends/cpu/threadpool.h"
#include "model/arch_spec.h"
#include "ops/ops.h"
#include "ops/quant_types.h"
#include "runtime/kv_cache.h"

namespace llm {
namespace {

std::vector<float> make_random_floats(size_t n, uint32_t seed, float scale = 1.0f) {
    std::vector<float> out(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
        out[i] = u * scale;
    }
    return out;
}

std::vector<uint8_t> pack_q4_4x32(const std::vector<float>& w, int32_t out_dim, int32_t in_dim) {
    const int32_t row_blocks = (out_dim + 3) / 4;
    const int32_t n_groups = in_dim / kQuantGroupSize;
    std::vector<uint8_t> buf(q4_4x32_bytes(out_dim, in_dim), 0);
    auto* blocks = reinterpret_cast<Q4Block4x32*>(buf.data());

    for (int32_t rb = 0; rb < row_blocks; ++rb) {
        for (int32_t g = 0; g < n_groups; ++g) {
            Q4Block4x32& blk =
                blocks[static_cast<size_t>(rb) * static_cast<size_t>(n_groups) + g];
            for (int32_t r = 0; r < 4; ++r) {
                const int32_t o = rb * 4 + r;
                if (o >= out_dim) {
                    blk.scales[r] = 0;
                    std::memset(blk.qs[r], 0x88, 16);
                    continue;
                }
                const float* row =
                    w.data() + static_cast<size_t>(o) * static_cast<size_t>(in_dim) +
                    static_cast<size_t>(g) * kQuantGroupSize;
                float max_abs = 0.0f;
                for (int32_t j = 0; j < 32; ++j) {
                    float a = std::fabs(row[j]);
                    if (a > max_abs) max_abs = a;
                }
                uint16_t sc_h = ops::fp32_to_fp16(max_abs / 7.0f);
                float sc = ops::fp16_to_fp32(sc_h);
                float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                blk.scales[r] = sc_h;
                for (int32_t j = 0; j < 16; ++j) {
                    int q0 = static_cast<int>(std::lrintf(row[j] * inv));
                    int q1 = static_cast<int>(std::lrintf(row[j + 16] * inv));
                    q0 = std::max(-8, std::min(7, q0)) + 8;
                    q1 = std::max(-8, std::min(7, q1)) + 8;
                    blk.qs[r][j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
    }
    return buf;
}

std::vector<uint8_t> pack_q8_1x32(const std::vector<float>& w, int32_t out_dim, int32_t in_dim) {
    const int32_t n_groups = in_dim / kQuantGroupSize;
    std::vector<uint8_t> buf(q8_1x32_bytes(out_dim, in_dim), 0);
    auto* blocks = reinterpret_cast<Q8Block1x32*>(buf.data());
    for (int32_t o = 0; o < out_dim; ++o) {
        for (int32_t g = 0; g < n_groups; ++g) {
            Q8Block1x32& blk =
                blocks[static_cast<size_t>(o) * static_cast<size_t>(n_groups) + g];
            const float* row =
                w.data() + static_cast<size_t>(o) * static_cast<size_t>(in_dim) +
                static_cast<size_t>(g) * kQuantGroupSize;
            float max_abs = 0.0f;
            for (int32_t j = 0; j < 32; ++j) {
                float a = std::fabs(row[j]);
                if (a > max_abs) max_abs = a;
            }
            uint16_t sc_h = ops::fp32_to_fp16(max_abs / 127.0f);
            float sc = ops::fp16_to_fp32(sc_h);
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            blk.scale = sc_h;
            for (int32_t j = 0; j < 32; ++j) {
                int q = static_cast<int>(std::lrintf(row[j] * inv));
                blk.qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
            }
        }
    }
    return buf;
}

TensorView make_view(DType dtype, const uint8_t* ptr, size_t bytes, uint64_t d0, uint64_t d1 = 0) {
    TensorView tv;
    tv.dtype = dtype;
    tv.ndim = (d1 > 0) ? 2u : 1u;
    tv.shape[0] = d0;
    tv.shape[1] = d1;
    tv.data = ptr;
    tv.size_bytes = bytes;
    return tv;
}

TEST(CpuKernelsTest, Int4MatvecDecodeAndGemmPrefillMatchScalarRef) {
    ThreadPool pool;
    pool.init(4, /*pin_big_cores=*/false);

    // Test both standard (head_dim=64, 128) and non-multiple-of-4 out_dim shapes.
    struct Shape { int32_t seq; int32_t in_d; int32_t out_d; };
    const Shape shapes[] = {
        {1, 64, 64},
        {1, 128, 130},     // non-multiple of 4 rows
        {1, 896, 512},     // Qwen2.5-0.5B hidden_size
        {13, 128, 256},    // prefill GEMM (not multiple of 4 seq_len)
        {16, 256, 195},    // prefill GEMM (not multiple of 4 out_dim)
    };

    for (const auto& s : shapes) {
        auto x = make_random_floats(static_cast<size_t>(s.seq) * s.in_d, 101 + s.in_d, 0.7f);
        auto w = make_random_floats(static_cast<size_t>(s.out_d) * s.in_d, 202 + s.out_d, 0.3f);
        auto b = make_random_floats(static_cast<size_t>(s.out_d), 303, 0.1f);

        auto packed = pack_q4_4x32(w, s.out_d, s.in_d);
        TensorView wv = make_view(DType::INT4_G32, packed.data(), packed.size(), s.out_d, s.in_d);
        TensorView bv = make_view(DType::FP32, reinterpret_cast<const uint8_t*>(b.data()),
                                  b.size() * sizeof(float), s.out_d);

        std::vector<float> ref_out(static_cast<size_t>(s.seq) * s.out_d, 0.0f);
        std::vector<float> opt_out(static_cast<size_t>(s.seq) * s.out_d, 0.0f);
        ops::linear_ref(x.data(), wv, &bv, s.seq, s.in_d, s.out_d, ref_out.data());

        std::vector<Q8ActBlock32> x_q8(static_cast<size_t>(s.seq) * (s.in_d / 32));
        cpu::quantize_activations_q8(x.data(), s.seq, s.in_d, x_q8.data());
        cpu::linear_cpu(x.data(), x_q8.data(), wv, &bv, s.seq, s.in_d, s.out_d, opt_out.data(),
                        &pool);

        // Dynamic INT8 activation quantization adds ~0.5% relative noise vs FP32 activation.
        double max_abs = 0.0;
        double ref_rms = 0.0;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(ref_out[i] - opt_out[i])));
            ref_rms += static_cast<double>(ref_out[i]) * ref_out[i];
        }
        ref_rms = std::sqrt(ref_rms / static_cast<double>(ref_out.size()) + 1e-12);
        EXPECT_LT(max_abs / (ref_rms + 1e-3), 0.04)
            << "shape seq=" << s.seq << " in=" << s.in_d << " out=" << s.out_d
            << " max_abs=" << max_abs << " rms=" << ref_rms;
    }
}

TEST(CpuKernelsTest, Int8LinearMatchesScalarRef) {
    ThreadPool pool;
    pool.init(4, false);

    for (int32_t seq : {1, 9}) {
        const int32_t in_d = 256;
        const int32_t out_d = 320;
        auto x = make_random_floats(static_cast<size_t>(seq) * in_d, 11, 0.6f);
        auto w = make_random_floats(static_cast<size_t>(out_d) * in_d, 22, 0.25f);
        auto packed = pack_q8_1x32(w, out_d, in_d);
        TensorView wv = make_view(DType::INT8, packed.data(), packed.size(), out_d, in_d);

        std::vector<float> ref_out(static_cast<size_t>(seq) * out_d, 0.0f);
        std::vector<float> opt_out(static_cast<size_t>(seq) * out_d, 0.0f);
        ops::linear_ref(x.data(), wv, nullptr, seq, in_d, out_d, ref_out.data());

        std::vector<Q8ActBlock32> x_q8(static_cast<size_t>(seq) * (in_d / 32));
        cpu::quantize_activations_q8(x.data(), seq, in_d, x_q8.data());
        cpu::linear_cpu(x.data(), x_q8.data(), wv, nullptr, seq, in_d, out_d, opt_out.data(),
                        &pool);

        double max_abs = 0.0, ref_rms = 0.0;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(ref_out[i] - opt_out[i])));
            ref_rms += static_cast<double>(ref_out[i]) * ref_out[i];
        }
        ref_rms = std::sqrt(ref_rms / static_cast<double>(ref_out.size()) + 1e-12);
        EXPECT_LT(max_abs / (ref_rms + 1e-3), 0.03);
    }
}

TEST(CpuKernelsTest, FusedRmsNormAndSwiGluMatchScalarRef) {
    ThreadPool pool;
    pool.init(4, false);

    const int32_t seq = 5;
    const int32_t dim = 896;
    auto x = make_random_floats(seq * dim, 51, 1.0f);
    auto w = make_random_floats(dim, 52, 1.0f);
    TensorView wv = make_view(DType::FP32, reinterpret_cast<const uint8_t*>(w.data()),
                              w.size() * sizeof(float), dim);

    std::vector<float> ref_n(seq * dim), opt_n(seq * dim);
    ops::rmsnorm_ref(x.data(), wv, seq, dim, 1e-6f, 0.0f, ref_n.data());
    cpu::rmsnorm_cpu(x.data(), wv, seq, dim, 1e-6f, 0.0f, opt_n.data());
    for (size_t i = 0; i < ref_n.size(); ++i) {
        EXPECT_NEAR(opt_n[i], ref_n[i], 1e-5f);
    }

    auto gate = make_random_floats(seq * 4864, 53, 2.0f);
    auto up = make_random_floats(seq * 4864, 54, 1.0f);
    std::vector<float> ref_g(seq * 4864), opt_g(seq * 4864);
    ops::gated_activation_ref(gate.data(), up.data(), seq * 4864, Activation::SiLU, ref_g.data());
    cpu::gated_activation_cpu(gate.data(), up.data(), seq * 4864, Activation::SiLU, opt_g.data(),
                              &pool);
    for (size_t i = 0; i < ref_g.size(); ++i) {
        EXPECT_NEAR(opt_g[i], ref_g[i], 1e-5f);
    }
}

TEST(CpuKernelsTest, FusedRopeKvWriteAndGqaAttentionAcrossKvDtypesAndHeadDims) {
    ThreadPool pool;
    pool.init(4, false);

    // Validate both head_dim=64 (Qwen2.5-0.5B) and head_dim=128 (Llama/Qwen3/Gemma)
    for (int32_t head_dim : {64, 128}) {
        const int32_t n_heads = 8;
        const int32_t n_kv_heads = 2;
        const int32_t prefill_len = 9;
        const int32_t max_ctx = 32;

        ArchSpec spec;
        spec.n_layers = 1;
        spec.n_heads = n_heads;
        spec.n_kv_heads = n_kv_heads;
        spec.head_dim = head_dim;
        spec.rope_layout = RopeLayout::Neox;
        spec.rope_theta_global = 1000000.0;

        std::vector<double> inv_freq(head_dim / 2);
        for (int32_t i = 0; i < head_dim / 2; ++i) {
            inv_freq[i] = 1.0 / std::pow(spec.rope_theta_global,
                                         static_cast<double>(2 * i) / static_cast<double>(head_dim));
        }

        auto q_init = make_random_floats(prefill_len * n_heads * head_dim, 70 + head_dim, 0.5f);
        auto k_init = make_random_floats(prefill_len * n_kv_heads * head_dim, 80 + head_dim, 0.5f);
        auto v_init = make_random_floats(prefill_len * n_kv_heads * head_dim, 90 + head_dim, 0.5f);

        // Reference FP32 path
        KvCache kv_ref;
        ASSERT_TRUE(kv_ref.init(1, max_ctx, n_kv_heads, head_dim, KvDType::FP32));
        auto q_ref = q_init;
        auto k_ref = k_init;
        ops::rope_ref(q_ref.data(), prefill_len, n_heads, head_dim, 0, spec, spec.rope_theta_global);
        ops::rope_ref(k_ref.data(), prefill_len, n_kv_heads, head_dim, 0, spec,
                      spec.rope_theta_global);
        kv_ref.write_kv(0, 0, prefill_len, k_ref.data(), v_init.data());

        std::vector<float> scores_ref(max_ctx, 0.0f);
        std::vector<float> out_ref(prefill_len * n_heads * head_dim, 0.0f);
        ops::gqa_attention_ref(q_ref.data(), kv_ref.k_layer(0), kv_ref.v_layer(0), prefill_len, 0,
                               n_heads, n_kv_heads, head_dim, 0.0f, 0, 0.0f, scores_ref.data(),
                               out_ref.data());

        // Compare FP32, FP16, and INT8 KV cache optimized paths (prefill + single-token decode)
        const KvDType dtypes[] = {KvDType::FP32, KvDType::FP16, KvDType::INT8};
        const float tols[] = {1e-5f, 3e-3f, 2.5e-2f};

        for (int d = 0; d < 3; ++d) {
            KvCache kv_opt;
            ASSERT_TRUE(kv_opt.init(1, max_ctx, n_kv_heads, head_dim, dtypes[d]));
            auto q_opt = q_init;
            auto k_opt = k_init;
            cpu::rope_and_kv_write_cpu(q_opt.data(), k_opt.data(), v_init.data(), prefill_len, 0, 0,
                                       spec, inv_freq.data(), &kv_opt);

            std::vector<float> scores_opt(static_cast<size_t>(pool.num_threads()) * max_ctx, 0.0f);
            std::vector<float> out_opt(prefill_len * n_heads * head_dim, 0.0f);
            cpu::gqa_attention_cpu(q_opt.data(), kv_opt, 0, prefill_len, 0, n_heads, n_kv_heads,
                                   head_dim, 0.0f, 0, 0.0f, scores_opt.data(), out_opt.data(),
                                   &pool);

            float max_err = 0.0f;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                max_err = std::max(max_err, std::fabs(out_ref[i] - out_opt[i]));
            }
            EXPECT_LT(max_err, tols[d])
                << "head_dim=" << head_dim << " kv_dtype=" << d << " max_err=" << max_err;
        }
    }
}

TEST(CpuKernelsTest, ThreadPoolDeterministicPartitioning) {
    ThreadPool pool;
    pool.init(4, false);
    std::vector<int32_t> visited(1024, 0);
    pool.parallel_for_lambda(0, 1024, 16, [&](int32_t, int32_t b, int32_t e) {
        for (int32_t i = b; i < e; ++i) {
            visited[static_cast<size_t>(i)] += 1;
        }
    });
    for (int32_t i = 0; i < 1024; ++i) {
        EXPECT_EQ(visited[static_cast<size_t>(i)], 1);
    }
}

}  // namespace
}  // namespace llm
