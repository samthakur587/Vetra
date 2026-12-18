#include "runtime/kv_cache.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "ops/ops.h"

namespace llm {

bool KvCache::init(int32_t n_layers,
                   int32_t max_ctx,
                   int32_t n_kv_heads,
                   int32_t head_dim,
                   KvDType dtype) {
    if (n_layers <= 0 || max_ctx <= 0 || n_kv_heads <= 0 || head_dim <= 0) return false;
    dtype_ = dtype;
    n_layers_ = n_layers;
    max_ctx_ = max_ctx;
    n_kv_heads_ = n_kv_heads;
    head_dim_ = head_dim;
    cur_len_ = 0;
    token_stride_ = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim);
    layer_stride_ = static_cast<size_t>(max_ctx) * token_stride_;
    scale_layer_stride_ = static_cast<size_t>(max_ctx) * static_cast<size_t>(n_kv_heads);

    k_f32_.clear();
    v_f32_.clear();
    k_f16_.clear();
    v_f16_.clear();
    k_i8_.clear();
    v_i8_.clear();
    k_scales_.clear();
    v_scales_.clear();

    const size_t total = static_cast<size_t>(n_layers) * layer_stride_;
    if (dtype == KvDType::FP32) {
        k_f32_.assign(total, 0.0f);
        v_f32_.assign(total, 0.0f);
    } else if (dtype == KvDType::FP16) {
        k_f16_.assign(total, 0u);
        v_f16_.assign(total, 0u);
    } else {
        k_i8_.assign(total, 0);
        v_i8_.assign(total, 0);
        const size_t total_scales = static_cast<size_t>(n_layers) * scale_layer_stride_;
        k_scales_.assign(total_scales, 0u);
        v_scales_.assign(total_scales, 0u);
    }
    return true;
}

size_t KvCache::bytes_allocated() const {
    return (k_f32_.size() + v_f32_.size()) * sizeof(float) +
           (k_f16_.size() + v_f16_.size()) * sizeof(uint16_t) +
           (k_i8_.size() + v_i8_.size()) * sizeof(int8_t) +
           (k_scales_.size() + v_scales_.size()) * sizeof(uint16_t);
}

void KvCache::write_kv(int32_t layer,
                       int32_t pos_offset,
                       int32_t seq_len,
                       const float* k_src,
                       const float* v_src) {
    const size_t count = static_cast<size_t>(seq_len) * token_stride_;
    if (dtype_ == KvDType::FP32) {
        std::memcpy(k_at(layer, pos_offset), k_src, count * sizeof(float));
        std::memcpy(v_at(layer, pos_offset), v_src, count * sizeof(float));
    } else if (dtype_ == KvDType::FP16) {
        uint16_t* kd = k_at_f16(layer, pos_offset);
        uint16_t* vd = v_at_f16(layer, pos_offset);
        size_t i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= count; i += 4) {
            vst1_u16(kd + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(k_src + i))));
            vst1_u16(vd + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(v_src + i))));
        }
#endif
        for (; i < count; ++i) {
            kd[i] = ops::fp32_to_fp16(k_src[i]);
            vd[i] = ops::fp32_to_fp16(v_src[i]);
        }
    } else {
        auto quant_slice = [&](const float* src, int8_t* dst, uint16_t* scales_layer) {
            for (int32_t t = 0; t < seq_len; ++t) {
                const int32_t pos = pos_offset + t;
                for (int32_t h = 0; h < n_kv_heads_; ++h) {
                    const size_t src_off =
                        (static_cast<size_t>(t) * static_cast<size_t>(n_kv_heads_) +
                         static_cast<size_t>(h)) *
                        static_cast<size_t>(head_dim_);
                    const size_t dst_off =
                        (static_cast<size_t>(pos) * static_cast<size_t>(n_kv_heads_) +
                         static_cast<size_t>(h)) *
                        static_cast<size_t>(head_dim_);
                    const float* s = src + src_off;
                    int8_t* d = dst + dst_off;

                    float max_abs = 0.0f;
                    for (int32_t i = 0; i < head_dim_; ++i) {
                        float a = std::fabs(s[i]);
                        if (a > max_abs) max_abs = a;
                    }
                    uint16_t sc_h = ops::fp32_to_fp16(max_abs / 127.0f);
                    float sc = ops::fp16_to_fp32(sc_h);
                    scales_layer[static_cast<size_t>(pos) * static_cast<size_t>(n_kv_heads_) +
                                 static_cast<size_t>(h)] = sc_h;
                    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    for (int32_t i = 0; i < head_dim_; ++i) {
                        int32_t q = static_cast<int32_t>(std::lrintf(s[i] * inv_sc));
                        d[i] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
                    }
                }
            }
        };
        quant_slice(k_src, k_layer_i8(layer), k_scales_layer(layer));
        quant_slice(v_src, v_layer_i8(layer), v_scales_layer(layer));
    }
}

}  // namespace llm
