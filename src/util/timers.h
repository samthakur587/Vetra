#pragma once

#include <chrono>
#include <cstdint>

namespace llm {

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  clock::now().time_since_epoch())
                  .count();
    return static_cast<double>(ns) * 1e-6;
}

uint64_t get_rss_bytes();

}  // namespace llm
