#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace llm {

enum class KvDType {
    FP32 = 0,
    FP16 = 1,  // Default for Phase 2 mobile CPU backend (50% memory vs FP32)
    INT8 = 2,  // Symmetric per-head-token int8 + fp16 scale (25% memory vs FP32)
};

// Preallocated KV cache sized once at session creation (zero heap allocation in decode).
// Layout per layer: [max_ctx, n_kv_heads, head_dim] contiguous in the selected KvDType.
// For INT8 mode, per-(pos, kv_head) scales live in k_scales_/v_scales_ [n_layers, max_ctx, n_kv_heads].
class KvCache {
public:
    bool init(int32_t n_layers,
              int32_t max_ctx,
              int32_t n_kv_heads,
              int32_t head_dim,
              KvDType dtype = KvDType::FP32);
    void reset() { cur_len_ = 0; }

    KvDType dtype() const { return dtype_; }
    int32_t n_layers() const { return n_layers_; }
    int32_t max_ctx() const { return max_ctx_; }
    int32_t n_kv_heads() const { return n_kv_heads_; }
    int32_t head_dim() const { return head_dim_; }
    int32_t cur_len() const { return cur_len_; }
    void set_cur_len(int32_t len) { cur_len_ = len; }
    size_t bytes_allocated() const;

    // FP32 accessors
    float* k_layer(int32_t layer) {
        return k_f32_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    float* v_layer(int32_t layer) {
        return v_f32_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    const float* k_layer(int32_t layer) const {
        return k_f32_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    const float* v_layer(int32_t layer) const {
        return v_f32_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    float* k_at(int32_t layer, int32_t pos) {
        return k_layer(layer) + static_cast<size_t>(pos) * token_stride_;
    }
    float* v_at(int32_t layer, int32_t pos) {
        return v_layer(layer) + static_cast<size_t>(pos) * token_stride_;
    }

    // FP16 accessors
    uint16_t* k_layer_f16(int32_t layer) {
        return k_f16_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    uint16_t* v_layer_f16(int32_t layer) {
        return v_f16_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    const uint16_t* k_layer_f16(int32_t layer) const {
        return k_f16_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    const uint16_t* v_layer_f16(int32_t layer) const {
        return v_f16_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    uint16_t* k_at_f16(int32_t layer, int32_t pos) {
        return k_layer_f16(layer) + static_cast<size_t>(pos) * token_stride_;
    }
    uint16_t* v_at_f16(int32_t layer, int32_t pos) {
        return v_layer_f16(layer) + static_cast<size_t>(pos) * token_stride_;
    }

    // INT8 accessors + per-(pos, kv_head) FP16 scale
    int8_t* k_layer_i8(int32_t layer) {
        return k_i8_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    int8_t* v_layer_i8(int32_t layer) {
        return v_i8_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    const int8_t* k_layer_i8(int32_t layer) const {
        return k_i8_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    const int8_t* v_layer_i8(int32_t layer) const {
        return v_i8_.data() + static_cast<size_t>(layer) * layer_stride_;
    }
    uint16_t* k_scales_layer(int32_t layer) {
        return k_scales_.data() + static_cast<size_t>(layer) * scale_layer_stride_;
    }
    uint16_t* v_scales_layer(int32_t layer) {
        return v_scales_.data() + static_cast<size_t>(layer) * scale_layer_stride_;
    }
    const uint16_t* k_scales_layer(int32_t layer) const {
        return k_scales_.data() + static_cast<size_t>(layer) * scale_layer_stride_;
    }
    const uint16_t* v_scales_layer(int32_t layer) const {
        return v_scales_.data() + static_cast<size_t>(layer) * scale_layer_stride_;
    }

    // Helper: write a contiguous FP32 [seq_len, n_kv_heads, head_dim] K/V slice into cache at pos_offset.
    void write_kv(int32_t layer, int32_t pos_offset, int32_t seq_len,
                  const float* k_src, const float* v_src);

private:
    KvDType dtype_ = KvDType::FP32;
    int32_t n_layers_ = 0;
    int32_t max_ctx_ = 0;
    int32_t n_kv_heads_ = 0;
    int32_t head_dim_ = 0;
    int32_t cur_len_ = 0;
    size_t token_stride_ = 0;
    size_t layer_stride_ = 0;
    size_t scale_layer_stride_ = 0;

    std::vector<float> k_f32_;
    std::vector<float> v_f32_;
    std::vector<uint16_t> k_f16_;
    std::vector<uint16_t> v_f16_;
    std::vector<int8_t> k_i8_;
    std::vector<int8_t> v_i8_;
    std::vector<uint16_t> k_scales_;
    std::vector<uint16_t> v_scales_;
};

}  // namespace llm
