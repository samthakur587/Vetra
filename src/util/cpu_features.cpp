#include "util/cpu_features.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <utility>

#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#ifndef HWCAP_FPHP
#define HWCAP_FPHP (1UL << 9)
#endif
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#elif defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#endif

namespace llm {

namespace {

#if defined(__linux__)
int64_t read_sysfs_int64(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) return 0;
    long long val = 0;
    int rc = std::fscanf(f, "%lld", &val);
    std::fclose(f);
    return (rc == 1 && val > 0) ? static_cast<int64_t>(val) : 0;
}

int64_t read_cpu_max_freq_khz(int32_t cpu_id) {
    char path[128];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu_id);
    int64_t freq = read_sysfs_int64(path);
    if (freq > 0) return freq;

    // Fallback: Android SELinux often blocks cpuinfo_max_freq while allowing scaling_max_freq.
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_max_freq", cpu_id);
    return read_sysfs_int64(path);
}

int64_t read_cpu_capacity(int32_t cpu_id) {
    char path[128];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu_id);
    return read_sysfs_int64(path);
}

#if defined(__aarch64__)
int64_t arm_part_perf_score(uint32_t part) {
    switch (part) {
        // Prime / X-series / Oryon
        case 0xd44:  // Cortex-X1
        case 0xd48:  // Cortex-X2
        case 0xd4e:  // Cortex-X3
        case 0xd82:  // Cortex-X4
        case 0xd85:  // Cortex-X925
        case 0x001:  // Qualcomm Oryon
        case 0x002:  // Qualcomm Oryon
            return 1000;
        // Performance / Big Cortex-A7xx & Neoverse
        case 0xd0b:  // Cortex-A76
        case 0xd0c:  // Neoverse-N1
        case 0xd0d:  // Cortex-A77
        case 0xd41:  // Cortex-A78
        case 0xd47:  // Cortex-A710
        case 0xd49:  // Neoverse-N2
        case 0xd4d:  // Cortex-A715
        case 0xd4f:  // Neoverse-V2
        case 0xd81:  // Cortex-A720
        case 0xd87:  // Cortex-A725
        case 0x802:  // Kryo 385 Gold
        case 0x804:  // Kryo 485 Gold
            return 750;
        // Efficiency / LITTLE Cortex-A5xx
        case 0xd03:  // Cortex-A53
        case 0xd05:  // Cortex-A55
        case 0xd46:  // Cortex-A510
        case 0xd80:  // Cortex-A520
        case 0x803:  // Kryo 385 Silver
        case 0x805:  // Kryo 485 Silver
            return 300;
        default:
            return 0;
    }
}

bool read_proc_cpuinfo_scores(int32_t logical_cores, std::vector<int64_t>* scores_out) {
    FILE* f = std::fopen("/proc/cpuinfo", "r");
    if (!f) return false;
    scores_out->assign(static_cast<size_t>(logical_cores), 0);
    char line[256];
    int32_t cur_cpu = -1;
    bool any_score = false;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "processor", 9) == 0) {
            const char* colon = std::strchr(line, ':');
            if (colon) cur_cpu = std::atoi(colon + 1);
        } else if (std::strncmp(line, "CPU part", 8) == 0 && cur_cpu >= 0 &&
                   cur_cpu < logical_cores) {
            const char* colon = std::strchr(line, ':');
            if (colon) {
                unsigned long part = std::strtoul(colon + 1, nullptr, 0);
                int64_t sc = arm_part_perf_score(static_cast<uint32_t>(part));
                if (sc > 0) {
                    (*scores_out)[static_cast<size_t>(cur_cpu)] = sc;
                    any_score = true;
                }
            }
        }
    }
    std::fclose(f);
    return any_score;
}
#endif
#endif

CpuFeatures probe_cpu_features() {
    CpuFeatures f;

    unsigned int hc = std::thread::hardware_concurrency();
    f.logical_cores = (hc > 0) ? static_cast<int32_t>(hc) : 1;

#if defined(__aarch64__)
    f.arm_neon = true;
#if defined(__linux__)
    unsigned long hwcap = ::getauxval(AT_HWCAP);
    unsigned long hwcap2 = ::getauxval(AT_HWCAP2);
    f.arm_dotprod = (hwcap & HWCAP_ASIMDDP) != 0;
    f.arm_fp16 = (hwcap & HWCAP_FPHP) != 0;
    f.arm_i8mm = (hwcap2 & HWCAP2_I8MM) != 0;
#elif defined(__APPLE__)
    auto sysctl_flag = [](const char* name) -> bool {
        int val = 0;
        size_t sz = sizeof(val);
        return (::sysctlbyname(name, &val, &sz, nullptr, 0) == 0) && (val != 0);
    };
    f.arm_dotprod = sysctl_flag("hw.optional.arm.FEAT_DotProd");
    f.arm_i8mm = sysctl_flag("hw.optional.arm.FEAT_I8MM");
    f.arm_fp16 = sysctl_flag("hw.optional.arm.FEAT_FP16");
#endif
#elif defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    f.x86_avx2 = __builtin_cpu_supports("avx2") != 0;
    f.x86_fma = __builtin_cpu_supports("fma") != 0;
    f.x86_f16c = __builtin_cpu_supports("f16c") != 0;
#endif
#endif

    // Probe per-core performance scores on Linux/Android (with SELinux-resilient fallbacks):
    // 1) cpufreq (cpuinfo_max_freq / scaling_max_freq)
    // 2) EAS cpu_capacity
    // 3) /proc/cpuinfo ARM CPU part hierarchy
    std::vector<int64_t> scores(static_cast<size_t>(f.logical_cores), 0);
    bool is_freq_source = false;

#if defined(__linux__)
    int32_t freq_valid = 0;
    for (int32_t i = 0; i < f.logical_cores; ++i) {
        int64_t freq = read_cpu_max_freq_khz(i);
        if (freq > 0) {
            scores[static_cast<size_t>(i)] = freq;
            ++freq_valid;
        }
    }
    if (freq_valid == f.logical_cores) {
        is_freq_source = true;
    } else {
        // Fallback to cpu_capacity (typically readable even when cpufreq is blocked by SELinux).
        int32_t cap_valid = 0;
        std::vector<int64_t> caps(static_cast<size_t>(f.logical_cores), 0);
        for (int32_t i = 0; i < f.logical_cores; ++i) {
            int64_t cap = read_cpu_capacity(i);
            if (cap > 0) {
                caps[static_cast<size_t>(i)] = cap;
                ++cap_valid;
            }
        }
        if (cap_valid == f.logical_cores) {
            scores = std::move(caps);
        }
#if defined(__aarch64__)
        else {
            std::vector<int64_t> part_scores;
            if (read_proc_cpuinfo_scores(f.logical_cores, &part_scores)) {
                scores = std::move(part_scores);
            }
        }
#endif
    }
#endif

    int64_t max_score = 0;
    int64_t min_score = 0;
    int32_t valid_scores = 0;
    std::vector<std::pair<int64_t, int32_t>> ranked;
    ranked.reserve(static_cast<size_t>(f.logical_cores));
    for (int32_t i = 0; i < f.logical_cores; ++i) {
        int64_t sc = scores[static_cast<size_t>(i)];
        if (sc > 0) {
            ++valid_scores;
            if (sc > max_score) max_score = sc;
            if (min_score == 0 || sc < min_score) min_score = sc;
        }
        ranked.emplace_back(sc, i);
    }

    // Sort descending by performance score, tie-break by higher core ID on ARM64
    // (where big/prime cores are conventionally higher-numbered) or lower on desktop.
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
#if defined(__aarch64__)
        return a.second > b.second;
#else
        return a.second < b.second;
#endif
    });

    f.cores_by_speed.reserve(ranked.size());
    const int64_t hetero_gap = is_freq_source ? 100000 : 50;
    const bool is_heterogeneous =
        (valid_scores == f.logical_cores && max_score > 0 && min_score > 0 &&
         max_score > min_score + hetero_gap);
    f.topology_known = (valid_scores == f.logical_cores);
    f.is_heterogeneous = is_heterogeneous;

    // Use 1/3 threshold above LITTLE cluster so tri-cluster 1+3+4 SoCs include all big + prime cores.
    const int64_t big_threshold = is_heterogeneous ? (min_score + (max_score - min_score) / 3) : 0;
    int32_t big_count = 0;
    for (const auto& entry : ranked) {
        f.cores_by_speed.push_back(entry.second);
        if (is_heterogeneous && entry.first >= big_threshold) {
            ++big_count;
        }
    }

    if (is_heterogeneous && big_count > 0) {
        f.big_core_count = big_count;
    } else {
        int32_t half = std::max(1, f.logical_cores / 2);
        f.big_core_count = std::min(half, 8);
    }

    return f;
}

}  // namespace

const CpuFeatures& detect_cpu_features() {
    static const CpuFeatures features = probe_cpu_features();
    return features;
}

}  // namespace llm
