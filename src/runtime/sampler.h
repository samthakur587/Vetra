#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "llm/llm.h"

namespace llm {

class Sampler {
public:
    explicit Sampler(uint64_t seed = 0) : rng_state_(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    // Preallocate scratch buffers once at session creation (zero heap allocation in decode).
    void init(int32_t vocab_size) {
        work_.resize(static_cast<size_t>(vocab_size > 0 ? vocab_size : 0));
        cand_.reserve(static_cast<size_t>(vocab_size > 0 ? vocab_size : 0));
    }

    void reset(uint64_t seed) { rng_state_ = seed ? seed : 0x9E3779B97F4A7C15ULL; }

    // Select next token ID from logits[0..vocab_size-1].
    int32_t sample(const float* logits,
                   int32_t vocab_size,
                   const llm_params& params,
                   const std::vector<int32_t>& history);

private:
    float next_uniform();
    uint64_t rng_state_;
    std::vector<float> work_;
    std::vector<std::pair<float, int32_t>> cand_;
};

}  // namespace llm
