#include "backends/cpu/threadpool.h"

#include <algorithm>
#include <cstring>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__aarch64__)
#define LLM_CPU_PAUSE() __asm__ __volatile__("yield" ::: "memory")
#elif defined(__x86_64__) || defined(_M_X64)
#define LLM_CPU_PAUSE() __asm__ __volatile__("pause" ::: "memory")
#else
#define LLM_CPU_PAUSE() std::this_thread::yield()
#endif

#include "util/cpu_features.h"

namespace llm {

namespace {

// On ARM64, `yield` is typically a 1-cycle hint; 40k iterations on Android (~30-60 us) keeps
// workers warm across intra-token gaps without starving the UI/RenderThread or heating big cores.
#if defined(__ANDROID__)
constexpr int32_t kSpinIters = 40000;
#elif defined(__aarch64__)
constexpr int32_t kSpinIters = 250000;
#else
constexpr int32_t kSpinIters = 20000;
#endif

void set_current_thread_affinity(const std::vector<int32_t>& cpus) {
#if defined(__linux__)
    if (cpus.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int32_t cpu_id : cpus) {
        if (cpu_id >= 0 && cpu_id < CPU_SETSIZE) {
            CPU_SET(cpu_id, &set);
        }
    }
    (void)::sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpus;
#endif
}

}  // namespace

ThreadPool::~ThreadPool() {
    shutdown();
}

void ThreadPool::init(int32_t n_threads, bool pin_big_cores) {
    shutdown();

    const CpuFeatures& cpu = detect_cpu_features();
    int32_t auto_threads = cpu.big_core_count;
#if defined(__ANDROID__)
    // On 2-big + 6-little Android SoCs (e.g., Dimensity 6100+, Snapdragon 4/6 series),
    // 4 dynamic work-stealing threads (2 big + 2 little) keep throughput high even while
    // Android's UI/RenderThread shares the 2 big cores, leaving 4 cores free for system work.
    if (cpu.big_core_count <= 2 && cpu.logical_cores >= 6) {
        auto_threads = 4;
    }
#endif
    int32_t target = (n_threads > 0) ? n_threads : auto_threads;
    target = std::max(1, std::min(target, cpu.logical_cores));

    n_threads_ = target;
    cluster_cpus_.clear();
    stop_.store(false, std::memory_order_release);
    epoch_.store(0, std::memory_order_release);
    remaining_.store(0, std::memory_order_release);
    parked_.store(0, std::memory_order_release);

    if (n_threads_ <= 1) {
        return;
    }

    // Only apply CPU affinity when topology was genuinely discovered!
    // Never blindly pin to cpu0..cpu3 if SELinux blocked sysfs (on Android cpu0..3 are LITTLE cores).
    const bool can_pin = pin_big_cores && cpu.topology_known && !cpu.cores_by_speed.empty();
    if (can_pin) {
        const size_t mask_count =
            std::min(cpu.cores_by_speed.size(),
                     static_cast<size_t>(std::max(n_threads_, cpu.big_core_count)));
        cluster_cpus_.assign(cpu.cores_by_speed.begin(),
                             cpu.cores_by_speed.begin() + static_cast<std::ptrdiff_t>(mask_count));
    }

    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int32_t i = 1; i < n_threads_; ++i) {
#if defined(__ANDROID__)
        // On Android big.LITTLE, bind workers to the fast cluster mask rather than a single
        // rigid core so EAS can route around UI/SurfaceFlinger interrupts and thermal throttling.
        workers_.emplace_back(&ThreadPool::worker_loop, this, i, cluster_cpus_);
#else
        std::vector<int32_t> single_cpu;
        if (can_pin && static_cast<size_t>(i) < cpu.cores_by_speed.size()) {
            single_cpu.push_back(cpu.cores_by_speed[static_cast<size_t>(i)]);
        }
        workers_.emplace_back(&ThreadPool::worker_loop, this, i, std::move(single_cpu));
#endif
    }

#if !defined(__ANDROID__)
    // Avoid permanently pinning caller's Dispatchers.IO thread on Android (ScopedCallerAffinity handles it).
    if (can_pin && !cpu.cores_by_speed.empty()) {
        set_current_thread_affinity({cpu.cores_by_speed[0]});
    }
#endif
}

ThreadPool::ScopedCallerAffinity::ScopedCallerAffinity(const ThreadPool& pool) {
#if defined(__ANDROID__) && defined(__linux__)
    static_assert(sizeof(cpu_set_t) <= sizeof(prev_mask_), "cpu_set_t exceeds prev_mask_ buffer");
    if (pool.cluster_cpus_.empty()) return;
    cpu_set_t prev;
    CPU_ZERO(&prev);
    if (::sched_getaffinity(0, sizeof(prev), &prev) == 0) {
        std::memcpy(prev_mask_, &prev, sizeof(prev));
        active_ = true;
    }
    set_current_thread_affinity(pool.cluster_cpus_);
#else
    (void)pool;
#endif
}

ThreadPool::ScopedCallerAffinity::~ScopedCallerAffinity() {
#if defined(__ANDROID__) && defined(__linux__)
    if (active_) {
        cpu_set_t prev;
        std::memcpy(&prev, prev_mask_, sizeof(prev));
        (void)::sched_setaffinity(0, sizeof(prev), &prev);
    }
#endif
}

void ThreadPool::shutdown() {
    if (workers_.empty()) {
        n_threads_ = 1;
        return;
    }
    {
        std::lock_guard<std::mutex> lock(wake_mu_);
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_acq_rel);
    }
    wake_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    workers_.clear();
    n_threads_ = 1;
}

void ThreadPool::execute_chunk(int32_t tid) {
    if (tid >= cur_active_threads_) return;
    const int32_t end = cur_end_;
    const int32_t chunk = cur_chunk_;
    while (true) {
        const int32_t start = next_idx_.fetch_add(chunk, std::memory_order_relaxed);
        if (start >= end) break;
        const int32_t stop = std::min(start + chunk, end);
        cur_fn_(tid, start, stop, cur_ctx_);
    }
}

void ThreadPool::worker_loop(int32_t worker_idx, const std::vector<int32_t>& affinity_cpus) {
#if defined(__linux__)
    (void)::pthread_setname_np(::pthread_self(), "MEngineWorker");
#endif
    if (!affinity_cpus.empty()) {
        set_current_thread_affinity(affinity_cpus);
    }

    uint64_t seen_epoch = 0;
    while (true) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        for (int32_t s = 0; s < kSpinIters && cur == seen_epoch; ++s) {
            LLM_CPU_PAUSE();
            cur = epoch_.load(std::memory_order_acquire);
        }

        if (cur == seen_epoch) {
            std::unique_lock<std::mutex> lock(wake_mu_);
            parked_.fetch_add(1, std::memory_order_seq_cst);
            wake_cv_.wait(lock, [&]() {
                return epoch_.load(std::memory_order_seq_cst) != seen_epoch ||
                       stop_.load(std::memory_order_seq_cst);
            });
            parked_.fetch_sub(1, std::memory_order_seq_cst);
            cur = epoch_.load(std::memory_order_acquire);
        }

        if (stop_.load(std::memory_order_acquire)) {
            return;
        }

        seen_epoch = cur;
        execute_chunk(worker_idx);
        remaining_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void ThreadPool::parallel_for(int32_t begin, int32_t end, int32_t grain, RangeFn fn, void* ctx) {
    const int32_t total = end - begin;
    if (total <= 0 || !fn) return;

    const int32_t min_grain = std::max(1, grain);
    const int32_t max_useful = std::max(1, (total + min_grain - 1) / min_grain);
    const int32_t active = std::min(n_threads_, max_useful);

    if (active <= 1 || workers_.empty()) {
        fn(0, begin, end, ctx);
        return;
    }

    cur_fn_ = fn;
    cur_ctx_ = ctx;
    cur_begin_ = begin;
    cur_end_ = end;
    cur_active_threads_ = active;

    // Dynamic work-stealing chunk size: ~4 chunks per active thread (at least min_grain, rounded
    // to an even number when >= 2 so 2x-unrolled row-block kernels stay aligned). Keeps atomic
    // contention tiny while letting Prime cores absorb extra work on heterogeneous big.LITTLE SoCs.
    int32_t chunk = std::max(min_grain, total / (active * 4));
    if (chunk >= 2 && (chunk & 1)) {
        ++chunk;
    }
    cur_chunk_ = chunk;
    next_idx_.store(begin, std::memory_order_relaxed);

    const int32_t n_workers = static_cast<int32_t>(workers_.size());
    remaining_.store(n_workers, std::memory_order_release);

    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (parked_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lock(wake_mu_);
        wake_cv_.notify_all();
    }

    // Main thread executes chunk 0.
    execute_chunk(0);

    // Wait for all workers to finish their chunk (spin-wait; jobs are short compute bursts).
    while (remaining_.load(std::memory_order_acquire) > 0) {
        LLM_CPU_PAUSE();
    }
}

}  // namespace llm
