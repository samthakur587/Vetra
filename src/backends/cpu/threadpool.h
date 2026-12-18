#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace llm {

// Deterministic, zero-allocation-per-dispatch CPU threadpool designed for mobile LLM inference.
// - Pins workers to big cores when topology is known (avoiding LITTLE-core trapping under SELinux).
// - Uses spin-then-park wakeup tuned to bridge intra-token gaps without futex sleeps while
//   parking cleanly between turns to save power/thermals.
// - Never oversubscribes: calling thread executes chunk 0; (n_threads - 1) workers run chunks 1..N-1.
class ThreadPool {
public:
    ThreadPool() = default;
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Initialize with n_threads (<= 0 => auto big-core count). pin_big_cores pins on Linux/Android.
    void init(int32_t n_threads, bool pin_big_cores = true);
    void shutdown();

    int32_t num_threads() const { return n_threads_; }

    // RAII guard that temporarily binds the calling thread (tid 0) to the pool's fast core
    // cluster during generation on Android and restores its previous affinity mask on exit.
    class ScopedCallerAffinity {
    public:
        explicit ScopedCallerAffinity(const ThreadPool& pool);
        ~ScopedCallerAffinity();
        ScopedCallerAffinity(const ScopedCallerAffinity&) = delete;
        ScopedCallerAffinity& operator=(const ScopedCallerAffinity&) = delete;

    private:
        bool active_ = false;
        alignas(8) uint8_t prev_mask_[128]{};
    };

    // Function signature: fn(thread_idx, range_begin, range_end, ctx)
    using RangeFn = void (*)(int32_t tid, int32_t begin, int32_t end, void* ctx);

    // Deterministic static partitioning over [begin, end). Zero heap allocations.
    void parallel_for(int32_t begin, int32_t end, int32_t grain, RangeFn fn, void* ctx);

    // Convenience typed wrapper (still zero heap allocations: passes &lambda as void*).
    template <typename Fn>
    void parallel_for_lambda(int32_t begin, int32_t end, int32_t grain, const Fn& fn) {
        auto thunk = [](int32_t tid, int32_t b, int32_t e, void* p) {
            (*static_cast<const Fn*>(p))(tid, b, e);
        };
        parallel_for(begin, end, grain, thunk, const_cast<void*>(static_cast<const void*>(&fn)));
    }

private:
    void worker_loop(int32_t worker_idx, const std::vector<int32_t>& affinity_cpus);
    void execute_chunk(int32_t tid);

    int32_t n_threads_ = 1;
    std::vector<int32_t> cluster_cpus_;
    std::vector<std::thread> workers_;

    // Current job state (read-only by workers once epoch_ advances).
    RangeFn cur_fn_ = nullptr;
    void* cur_ctx_ = nullptr;
    int32_t cur_begin_ = 0;
    int32_t cur_end_ = 0;
    int32_t cur_chunk_ = 1;
    int32_t cur_active_threads_ = 1;

    // Cache-line separate hot atomics to prevent false sharing across big cores.
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int32_t> next_idx_{0};
    alignas(64) std::atomic<int32_t> remaining_{0};
    alignas(64) std::atomic<int32_t> parked_{0};
    alignas(64) std::atomic<bool> stop_{false};

    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
};

}  // namespace llm
