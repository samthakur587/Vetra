#include "runtime/sampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace llm {

float Sampler::next_uniform() {
    // xorshift64*
    uint64_t x = rng_state_;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state_ = x;
    uint64_t r = x * 0x2545F4914F6CDD1DULL;
    return static_cast<float>((r >> 40) & 0xFFFFFFu) / static_cast<float>(1u << 24);
}

int32_t Sampler::sample(const float* logits,
                        int32_t vocab_size,
                        const llm_params& params,
                        const std::vector<int32_t>& history) {
    if (vocab_size <= 0 || !logits) return 0;

    const bool has_rep_penalty =
        (params.repetition_penalty > 0.0f && params.repetition_penalty != 1.0f && !history.empty());

    // Fast path: greedy without repetition penalty (exact argmax matching PyTorch, zero alloc).
    if (params.temperature <= 0.0f && !has_rep_penalty) {
        int32_t best_id = 0;
        float best_val = logits[0];
        for (int32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return best_id;
    }

    const float* src = logits;
    if (has_rep_penalty) {
        if (work_.size() < static_cast<size_t>(vocab_size)) {
            work_.resize(static_cast<size_t>(vocab_size));
        }
        std::memcpy(work_.data(), logits, static_cast<size_t>(vocab_size) * sizeof(float));
        const float rp = params.repetition_penalty;
        for (int32_t tok : history) {
            if (tok >= 0 && tok < vocab_size) {
                if (work_[static_cast<size_t>(tok)] > 0.0f) {
                    work_[static_cast<size_t>(tok)] /= rp;
                } else {
                    work_[static_cast<size_t>(tok)] *= rp;
                }
            }
        }
        src = work_.data();
    }

    if (params.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = src[0];
        for (int32_t i = 1; i < vocab_size; ++i) {
            if (src[i] > best_val) {
                best_val = src[i];
                best_id = i;
            }
        }
        return best_id;
    }

    const float inv_temp = 1.0f / params.temperature;
    const int32_t k = (params.top_k > 0 && params.top_k < vocab_size) ? params.top_k : vocab_size;

    cand_.clear();
    if (cand_.capacity() < static_cast<size_t>(k)) {
        cand_.reserve(static_cast<size_t>(k));
    }

    if (k < vocab_size && k <= 256) {
        // Fast O(V) streaming min-heap top-k selection (zero extra allocs, L1-cache friendly).
        // Avoids writing & partitioning 151,936 pairs (~1.2 MB) every token.
        auto min_cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first > b.first;
        };
        for (int32_t i = 0; i < k; ++i) {
            cand_.emplace_back(src[i], i);
        }
        std::make_heap(cand_.begin(), cand_.end(), min_cmp);
        float thresh = cand_.front().first;
        for (int32_t i = k; i < vocab_size; ++i) {
            const float v = src[i];
            if (v > thresh) {
                std::pop_heap(cand_.begin(), cand_.end(), min_cmp);
                cand_.back() = {v, i};
                std::push_heap(cand_.begin(), cand_.end(), min_cmp);
                thresh = cand_.front().first;
            }
        }
        for (auto& c : cand_) c.first *= inv_temp;
    } else {
        if (cand_.capacity() < static_cast<size_t>(vocab_size)) {
            cand_.reserve(static_cast<size_t>(vocab_size));
        }
        for (int32_t i = 0; i < vocab_size; ++i) {
            cand_.emplace_back(src[i] * inv_temp, i);
        }
        if (k < vocab_size) {
            std::nth_element(cand_.begin(), cand_.begin() + k, cand_.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cand_.resize(static_cast<size_t>(k));
        }
    }

    std::sort(cand_.begin(), cand_.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    float max_l = cand_[0].first;
    float sum = 0.0f;
    for (auto& c : cand_) {
        c.first = std::exp(c.first - max_l);
        sum += c.first;
    }
    for (auto& c : cand_) c.first /= sum;

    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        float cum = 0.0f;
        size_t keep = 1;
        for (size_t i = 0; i < cand_.size(); ++i) {
            cum += cand_[i].first;
            keep = i + 1;
            if (cum >= params.top_p) break;
        }
        cand_.resize(keep);
        float renorm = 0.0f;
        for (const auto& c : cand_) renorm += c.first;
        for (auto& c : cand_) c.first /= renorm;
    }

    float r = next_uniform();
    float cum = 0.0f;
    for (const auto& c : cand_) {
        cum += c.first;
        if (r <= cum) return c.second;
    }
    return cand_.back().second;
}

}  // namespace llm
