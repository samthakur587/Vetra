#pragma once

#include <cstddef>
#include <cstdint>

namespace llm {

constexpr int32_t kQuantGroupSize = 32;

// Offline-packed symmetric INT4 weight block (weight_layout_version = 2).
// Matrix shape [out_dim, in_dim] with in_dim % 32 == 0 is stored as
// [ceil(out_dim / 4), in_dim / 32] contiguous Q4Block4x32 blocks.
//
// Memory layout per block covering output rows [4*rb .. 4*rb+3] and k [32*g .. 32*g+31]:
//   scales[r]   : IEEE-754 fp16 symmetric scale for row r (padded out-of-bounds rows = 0)
//   qs[r][j]    : for j in 0..15:
//                   low  nibble (qs[r][j] & 0x0F) = q[r, 32*g + j]      + 8  (range 0..15)
//                   high nibble (qs[r][j] >> 4)   = q[r, 32*g + j + 16] + 8  (range 0..15)
//   dequant(w)  : ((int)nibble - 8) * fp16_to_fp32(scales[r])
//
// Rationale:
//   On ARM64 NEON, one 128-bit vld1q_u8 loads all 32 nibbles of a row's group.
//   Mask/shift + bias subtraction yields two contiguous int8x16_t vectors aligned directly
//   with dynamic int8 activations [0..15] and [16..31] for vdotq_s32 (dotprod) and
//   vmmlaq_s32 (i8mm) with zero shuffles. Packing 4 rows together keeps L1 streaming
//   optimal for both batch=1 decode matvec and 4x4 tiled prefill GEMM.
struct Q4Block4x32 {
    uint16_t scales[4];
    uint8_t qs[4][16];
};
static_assert(sizeof(Q4Block4x32) == 72, "Q4Block4x32 must be 72 bytes");

// Row-major symmetric INT8 weight block (group size 32, fp16 scale).
// Used for embedding / lm_head weights where both O(1) row lookup and fast
// vdotq_s32 matvec are required without blowing up perplexity on small models.
// Matrix shape [out_dim, in_dim] (in_dim % 32 == 0) is stored as
// [out_dim, in_dim / 32] contiguous Q8Block1x32 blocks.
struct Q8Block1x32 {
    uint16_t scale;
    int8_t qs[32];
};
static_assert(sizeof(Q8Block1x32) == 34, "Q8Block1x32 must be 34 bytes");

// In-memory dynamically quantized FP32 -> INT8 activation group (size 32).
// Allocated inside the preallocated Arena (zero heap allocation in decode).
struct Q8ActBlock32 {
    float scale;
    int32_t sum_q8;  // Precomputed sum(qs[0..31]) * 8 for fast Q4 unsigned-nibble bias correction
    int8_t qs[32];
};
static_assert(sizeof(Q8ActBlock32) == 40, "Q8ActBlock32 must be 40 bytes");

inline size_t q4_4x32_bytes(int64_t out_dim, int64_t in_dim) {
    const int64_t row_blocks = (out_dim + 3) / 4;
    const int64_t k_groups = in_dim / kQuantGroupSize;
    return static_cast<size_t>(row_blocks) * static_cast<size_t>(k_groups) * sizeof(Q4Block4x32);
}

inline size_t q8_1x32_bytes(int64_t out_dim, int64_t in_dim) {
    const int64_t k_groups = in_dim / kQuantGroupSize;
    return static_cast<size_t>(out_dim) * static_cast<size_t>(k_groups) * sizeof(Q8Block1x32);
}

}  // namespace llm
