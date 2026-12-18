#pragma once

#include <cstdint>
#include <vector>

namespace llm {

struct CpuFeatures {
    // ARM64 features
    bool arm_neon = false;
    bool arm_dotprod = false;
    bool arm_i8mm = false;
    bool arm_fp16 = false;

    // x86_64 host features
    bool x86_avx2 = false;
    bool x86_fma = false;
    bool x86_f16c = false;

    // Topology
    int32_t logical_cores = 1;
    int32_t big_core_count = 1;
    bool topology_known = false;
    bool is_heterogeneous = false;
    // CPU IDs ordered from fastest (highest max_freq / capacity) to slowest.
    std::vector<int32_t> cores_by_speed;
};

// Cached process-wide CPU feature & topology detection.
const CpuFeatures& detect_cpu_features();

}  // namespace llm
