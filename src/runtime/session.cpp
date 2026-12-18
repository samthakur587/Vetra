#include "runtime/session.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#endif

#include "model/arch_registry.h"
#include "util/cpu_features.h"
#include "util/logging.h"
#include "util/timers.h"

#if defined(LLM_HAS_VULKAN)
#include "backends/vulkan/vk_backend.h"
#endif

namespace llm {

Session::Session() = default;
Session::~Session() = default;

uint64_t get_rss_bytes() {
#if defined(__linux__)
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (!f) return 0;
    unsigned long size_pages = 0;
    unsigned long rss_pages = 0;
    int rc = std::fscanf(f, "%lu %lu", &size_pages, &rss_pages);
    std::fclose(f);
    if (rc != 2) return 0;
    long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size <= 0) page_size = 4096;
    return static_cast<uint64_t>(rss_pages) * static_cast<uint64_t>(page_size);
#elif defined(__APPLE__)
    mach_task_basic_info info {};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<uint64_t>(info.resident_size);
    }
    return 0;
#else
    return 0;
#endif
}

Status Session::init(const llm_config& config, int kv_dtype_override) {
    if (!config.model_path || config.model_path[0] == '\0') {
        return Status::Error(LLM_ERR_INVALID_ARG, "model_path must not be empty");
    }

    Status st = weights_.open(config.model_path);
    if (!st.ok()) return st;

    const JsonValue& meta = weights_.metadata();
    const JsonValue* arch_v = meta.find("arch_spec");
    if (!arch_v) {
        return Status::Error(LLM_ERR_FORMAT, ".llmpk metadata missing 'arch_spec'");
    }
    st = arch_spec_from_json(*arch_v, &spec_);
    if (!st.ok()) return st;

    st = decoder_.init(spec_, weights_);
    if (!st.ok()) return st;

    const JsonValue* tok_v = meta.find("tokenizer");
    if (!tok_v) {
        return Status::Error(LLM_ERR_FORMAT, ".llmpk metadata missing 'tokenizer'");
    }
    st = create_tokenizer_from_json(*tok_v, &tokenizer_);
    if (!st.ok()) return st;

    has_chat_template_ = false;
    if (const JsonValue* ct_v = meta.find("chat_template"); ct_v && ct_v->is_object()) {
        st = chat_template_.init_from_json(*ct_v);
        if (!st.ok()) return st;
        has_chat_template_ = true;
    }

    // Cap default context length conservatively when caller passes max_ctx == 0
    constexpr int32_t kDefaultMaxCtx = 4096;
    int32_t requested_ctx = (config.max_ctx > 0) ? config.max_ctx : kDefaultMaxCtx;
    max_ctx_ = std::min(requested_ctx, spec_.max_position_embeddings);
    if (max_ctx_ <= 0) {
        return Status::Error(LLM_ERR_INVALID_ARG, "resolved max_ctx must be > 0");
    }
    prefill_chunk_size_ = std::min(max_ctx_, 256);

    // Resolve backend:
    // - AUTO tries hardware Vulkan Mobile GPU first (when compiled with LLM_HAS_VULKAN),
    //   then falls back seamlessly to the optimized NEON/AVX2 CPU backend.
    // - Explicit VULKAN requires Vulkan (allowing software Vulkan devices like Lavapipe for tests).
#if defined(LLM_HAS_VULKAN)
    vk_backend_.reset();
#endif

    if (config.backend == LLM_BACKEND_CPU_REF) {
        backend_ = LLM_BACKEND_CPU_REF;
    } else if (config.backend == LLM_BACKEND_CPU) {
        backend_ = LLM_BACKEND_CPU;
    } else if (config.backend == LLM_BACKEND_VULKAN) {
#if defined(LLM_HAS_VULKAN)
        auto vk_dev = std::make_unique<vk::VulkanBackend>();
        Status vk_st = vk_dev->init(spec_, weights_, max_ctx_, prefill_chunk_size_,
                                    /*allow_software_gpu=*/true);
        if (!vk_st.ok()) return vk_st;
        vk_backend_ = std::move(vk_dev);
        backend_ = LLM_BACKEND_VULKAN;
#else
        return Status::Error(LLM_ERR_UNSUPPORTED, "Vulkan backend not compiled in");
#endif
    } else if (config.backend == LLM_BACKEND_AUTO) {
        backend_ = LLM_BACKEND_CPU;
#if defined(LLM_HAS_VULKAN) && !defined(__ANDROID__)
        auto vk_dev = std::make_unique<vk::VulkanBackend>();
        Status vk_st = vk_dev->init(spec_, weights_, max_ctx_, prefill_chunk_size_,
                                    /*allow_software_gpu=*/false);
        if (vk_st.ok()) {
            vk_backend_ = std::move(vk_dev);
            backend_ = LLM_BACKEND_VULKAN;
        } else {
            LLM_LOG_INFO("Vulkan auto-probe skipped (%s); using optimized CPU backend",
                         vk_st.message.c_str());
        }
#endif
    } else {
        return Status::Error(LLM_ERR_UNSUPPORTED, "requested backend not yet enabled");
    }

    // Initialize deterministic big-core pinned threadpool & CPU KV/Arena only when on CPU.
    KvDType kv_dt = (backend_ == LLM_BACKEND_CPU_REF) ? KvDType::FP32 : KvDType::FP16;
    if (backend_ == LLM_BACKEND_VULKAN) {
        pool_.init(1, /*pin_big_cores=*/false);
    } else {
        if (backend_ == LLM_BACKEND_CPU) {
            pool_.init(config.n_threads, /*pin_big_cores=*/true);
            if (kv_dtype_override >= 0) {
                kv_dt = static_cast<KvDType>(kv_dtype_override);
            } else if (const char* env_kv = std::getenv("MENGINE_KV_DTYPE")) {
                if (std::strcmp(env_kv, "int8") == 0) kv_dt = KvDType::INT8;
                else if (std::strcmp(env_kv, "fp32") == 0) kv_dt = KvDType::FP32;
                else if (std::strcmp(env_kv, "fp16") == 0) kv_dt = KvDType::FP16;
            }
        } else {
            pool_.init(1, /*pin_big_cores=*/false);
        }

        if (!kv_cache_.init(spec_.n_layers, max_ctx_, spec_.n_kv_heads, spec_.head_dim, kv_dt)) {
            return Status::Error(LLM_ERR_OOM, "failed to preallocate KV cache");
        }

        size_t arena_bytes =
            decoder_.required_arena_bytes(prefill_chunk_size_, max_ctx_, pool_.num_threads());
        if (!arena_.init(arena_bytes)) {
            return Status::Error(LLM_ERR_OOM, "failed to preallocate scratch arena");
        }
    }

    logits_.assign(static_cast<size_t>(spec_.vocab_size), 0.0f);
    sampler_.init(spec_.vocab_size);
    history_.reserve(static_cast<size_t>(max_ctx_));
    kv_tokens_.reserve(static_cast<size_t>(max_ctx_));
    detok_.init(tokenizer_.get(), /*skip_special_tokens=*/true);
    piece_buf_.reserve(256);

    const CpuFeatures& cpu = detect_cpu_features();
    const char* kv_str =
        (kv_dt == KvDType::FP32) ? "fp32" : (kv_dt == KvDType::FP16 ? "fp16" : "int8");
    const char* backend_name =
        (backend_ == LLM_BACKEND_VULKAN)
            ? "vulkan"
            : (backend_ == LLM_BACKEND_CPU ? "cpu" : "cpu_ref");
    LLM_LOG_INFO("Loaded %s (layout=v%u, backend=%s, threads=%d/%d big=%d topo=%d, "
                 "isa=dp:%d/i8mm:%d/avx2:%d, kv=%s %.1f MiB, arena=%.1f MiB, max_ctx=%d)",
                 spec_.model_type.c_str(), weights_.weight_layout_version(),
                 backend_name, pool_.num_threads(),
                 cpu.logical_cores, cpu.big_core_count, cpu.topology_known ? 1 : 0,
                 cpu.arm_dotprod ? 1 : 0, cpu.arm_i8mm ? 1 : 0, cpu.x86_avx2 ? 1 : 0, kv_str,
                 static_cast<double>(kv_cache_bytes()) / (1024.0 * 1024.0),
                 static_cast<double>(arena_.capacity()) / (1024.0 * 1024.0), max_ctx_);
    return Status::Ok();
}

size_t Session::kv_cache_bytes() const {
#if defined(LLM_HAS_VULKAN)
    if (backend_ == LLM_BACKEND_VULKAN && vk_backend_) {
        return vk_backend_->kv_bytes();
    }
#endif
    return kv_cache_.bytes_allocated();
}

int32_t Session::kv_cur_len() const {
#if defined(LLM_HAS_VULKAN)
    if (backend_ == LLM_BACKEND_VULKAN && vk_backend_) {
        return vk_backend_->kv_cur_len();
    }
#endif
    return kv_cache_.cur_len();
}

void Session::set_kv_cur_len(int32_t len) {
#if defined(LLM_HAS_VULKAN)
    if (backend_ == LLM_BACKEND_VULKAN && vk_backend_) {
        vk_backend_->set_kv_cur_len(len);
        return;
    }
#endif
    kv_cache_.set_cur_len(len);
}

void Session::reset_kv_cache() {
#if defined(LLM_HAS_VULKAN)
    if (backend_ == LLM_BACKEND_VULKAN && vk_backend_) {
        vk_backend_->reset_kv();
        return;
    }
#endif
    kv_cache_.reset();
}

bool Session::is_eos(int32_t tok) const {
    if (tokenizer_ && tokenizer_->is_eos_token(tok)) return true;
    for (int32_t id : spec_.eos_token_ids) {
        if (id == tok) return true;
    }
    return false;
}

void Session::get_runtime_info(llm_runtime_info* out) const {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    const CpuFeatures& cpu = detect_cpu_features();
    out->resolved_backend = backend_;
    out->active_threads = pool_.num_threads();
    out->logical_cores = cpu.logical_cores;
    out->big_cores = cpu.big_core_count;

    std::string dev;
#if defined(LLM_HAS_VULKAN)
    if (backend_ == LLM_BACKEND_VULKAN && vk_backend_) {
        out->gpu_memory_bytes =
            static_cast<uint64_t>(vk_backend_->weight_bytes() + vk_backend_->kv_bytes());
        dev = vk_backend_->device_name();
    } else
#endif
    if (backend_ == LLM_BACKEND_CPU) {
        if (cpu.arm_i8mm) {
            dev = "ARM NEON + I8MM";
        } else if (cpu.arm_dotprod) {
            dev = "ARM NEON + SDOT";
        } else if (cpu.arm_neon) {
            dev = "ARM NEON";
        } else if (cpu.x86_avx2) {
            dev = "x86 AVX2";
        } else {
            dev = "CPU";
        }
    } else {
        dev = "CPU Scalar Ref";
    }

    if (!dev.empty()) {
        const size_t n = std::min(dev.size(), sizeof(out->device_name) - 1);
        std::memcpy(out->device_name, dev.data(), n);
        out->device_name[n] = '\0';
    }
}

void Session::cancel() {
    cancelled_.store(true, std::memory_order_release);
}

void Session::get_stats(llm_stats* out) const {
    if (!out) return;
    std::lock_guard<std::mutex> lock(stats_mu_);
    *out = stats_;
    out->rss_bytes = get_rss_bytes();
}

Status Session::run_decoder(const int32_t* token_ids,
                            int32_t seq_len,
                            int32_t pos_offset,
                            LayerDebugHook debug_hook,
                            void* debug_user) {
#if defined(LLM_HAS_VULKAN)
    if (backend_ == LLM_BACKEND_VULKAN && vk_backend_) {
        if (debug_hook) {
            return Status::Error(LLM_ERR_UNSUPPORTED,
                                 "vulkan backend does not support layer debug hooks");
        }
        return vk_backend_->forward(token_ids, seq_len, pos_offset, logits_.data());
    }
#endif
    if (backend_ == LLM_BACKEND_CPU) {
        return decoder_.forward_cpu(token_ids, seq_len, pos_offset, &kv_cache_, &arena_, &pool_,
                                    logits_.data(), debug_hook, debug_user);
    }
    return decoder_.forward(token_ids, seq_len, pos_offset, &kv_cache_, &arena_, logits_.data(),
                            debug_hook, debug_user);
}

Status Session::prefill_only(const int32_t* token_ids, int32_t seq_len) {
    if (!token_ids || seq_len <= 0) {
        return Status::Error(LLM_ERR_INVALID_ARG, "prompt_tokens must not be empty");
    }
    if (seq_len > max_ctx_) {
        return Status::Error(LLM_ERR_CONTEXT_FULL, "prompt exceeds max_ctx");
    }
    reset_kv_cache();
    kv_tokens_.clear();
    int32_t pos = 0;
    while (pos < seq_len) {
        int32_t chunk = std::min(prefill_chunk_size_, seq_len - pos);
        Status st = run_decoder(token_ids + pos, chunk, pos, nullptr, nullptr);
        if (!st.ok()) return st;
        pos += chunk;
    }
    kv_tokens_.assign(token_ids, token_ids + seq_len);
    return Status::Ok();
}

Status Session::decode_one_token(int32_t token_id, int32_t pos, float* out_logits_or_null) {
    Status st = run_decoder(&token_id, 1, pos, nullptr, nullptr);
    if (!st.ok()) return st;
    if (pos == static_cast<int32_t>(kv_tokens_.size()) && pos < max_ctx_) {
        kv_tokens_.push_back(token_id);
    } else if (pos >= 0 && pos < static_cast<int32_t>(kv_tokens_.size())) {
        kv_tokens_.resize(static_cast<size_t>(pos));
        kv_tokens_.push_back(token_id);
    }
    if (out_logits_or_null) {
        std::memcpy(out_logits_or_null, logits_.data(),
                    static_cast<size_t>(spec_.vocab_size) * sizeof(float));
    }
    return Status::Ok();
}

Status Session::forward_prefill(const std::vector<int32_t>& prompt_tokens,
                                std::vector<float>* out_logits,
                                LayerDebugHook debug_hook,
                                void* debug_user) {
    if (prompt_tokens.empty()) {
        return Status::Error(LLM_ERR_INVALID_ARG, "prompt_tokens must not be empty");
    }
    if (static_cast<int32_t>(prompt_tokens.size()) > max_ctx_) {
        return Status::Error(LLM_ERR_CONTEXT_FULL, "prompt exceeds max_ctx");
    }

    reset_kv_cache();
    kv_tokens_.clear();
    const int32_t total = static_cast<int32_t>(prompt_tokens.size());
    int32_t pos = 0;
    while (pos < total) {
        int32_t chunk = std::min(prefill_chunk_size_, total - pos);
        Status st = run_decoder(prompt_tokens.data() + pos, chunk, pos, debug_hook, debug_user);
        if (!st.ok()) return st;
        pos += chunk;
    }
    kv_tokens_.assign(prompt_tokens.begin(), prompt_tokens.end());

    if (out_logits) {
        *out_logits = logits_;
    }
    return Status::Ok();
}

Status Session::generate(std::string_view messages_json,
                         const llm_params& params,
                         llm_token_cb cb,
                         void* user) {
    if (!tokenizer_) {
        return Status::Error(LLM_ERR_INTERNAL, "session not initialized");
    }

    std::string prompt;
    if (has_chat_template_) {
        Status st = chat_template_.format_json(messages_json, /*add_generation_prompt=*/true,
                                               &prompt);
        if (!st.ok()) return st;
    } else {
        prompt.assign(messages_json.data(), messages_json.size());
    }

    std::vector<int32_t> prompt_ids = tokenizer_->encode(prompt, /*add_bos=*/true);
    return generate_tokens(prompt_ids, params, cb, user, nullptr);
}

Status Session::generate_tokens(const std::vector<int32_t>& prompt_tokens,
                                const llm_params& params,
                                llm_token_cb cb,
                                void* user,
                                std::vector<int32_t>* out_generated_ids) {
    if (prompt_tokens.empty()) {
        return Status::Error(LLM_ERR_INVALID_ARG, "empty prompt");
    }
    if (static_cast<int32_t>(prompt_tokens.size()) >= max_ctx_) {
        return Status::Error(LLM_ERR_CONTEXT_FULL, "prompt length reaches max_ctx");
    }

    cancelled_.store(false, std::memory_order_release);
    sampler_.reset(params.seed);

    ThreadPool::ScopedCallerAffinity caller_affinity(pool_);

    const int32_t max_new = (params.max_new_tokens > 0) ? params.max_new_tokens : 128;
    const int32_t prompt_len = static_cast<int32_t>(prompt_tokens.size());
    history_.clear();
    history_.insert(history_.end(), prompt_tokens.begin(), prompt_tokens.end());
    if (out_generated_ids) {
        out_generated_ids->clear();
        out_generated_ids->reserve(static_cast<size_t>(max_new));
    }

    // KV Cache Prefix Reuse (Prompt Caching):
    // Reuse already-computed K/V entries for the matching leading prefix of prompt_tokens.
    // Always recompute at least the final prompt token so `logits_` reflects prompt_tokens.back().
    int32_t common = 0;
    const int32_t max_common =
        std::min(prompt_len, std::min(static_cast<int32_t>(kv_tokens_.size()), kv_cur_len()));
    while (common < max_common && kv_tokens_[static_cast<size_t>(common)] ==
                                      prompt_tokens[static_cast<size_t>(common)]) {
        ++common;
    }
    const int32_t prefill_start = (common == prompt_len) ? (prompt_len - 1) : common;
    set_kv_cur_len(prefill_start);
    kv_tokens_.resize(static_cast<size_t>(prefill_start));

    const double t_start = now_ms();

    // 1. Prefill only uncached suffix (chunked to keep scratch arena small)
    int32_t pos = prefill_start;
    while (pos < prompt_len) {
        if (cancelled_.load(std::memory_order_acquire)) {
            return Status::Error(LLM_ERR_CANCELLED, "generation cancelled during prefill");
        }
        int32_t chunk = std::min(prefill_chunk_size_, prompt_len - pos);
        Status st = run_decoder(prompt_tokens.data() + pos, chunk, pos, nullptr, nullptr);
        if (!st.ok()) return st;
        for (int32_t i = 0; i < chunk; ++i) {
            kv_tokens_.push_back(prompt_tokens[static_cast<size_t>(pos + i)]);
        }
        pos += chunk;
    }
    const int32_t prefilled_tokens = prompt_len - prefill_start;

    const double t_after_prefill = now_ms();
    const double ttft_ms = t_after_prefill - t_start;

    // 2. Decode loop (strictly ZERO heap allocations!)
    detok_.reset();
    int32_t generated = 0;
    const double t_decode_start = now_ms();
    bool stopped_by_cb = false;
    bool was_cancelled = false;

    for (int32_t step = 0; step < max_new; ++step) {
        if (cancelled_.load(std::memory_order_acquire)) {
            was_cancelled = true;
            break;
        }

        int32_t next_tok = sampler_.sample(logits_.data(), spec_.vocab_size, params, history_);
        if (is_eos(next_tok)) {
            break;
        }

        if (static_cast<int32_t>(history_.size()) < max_ctx_) {
            history_.push_back(next_tok);
        }
        if (out_generated_ids) out_generated_ids->push_back(next_tok);
        ++generated;

        detok_.push_into(next_tok, &piece_buf_);
        if (!piece_buf_.empty() && cb) {
            if (cb(piece_buf_.data(), piece_buf_.size(), user) != 0) {
                stopped_by_cb = true;
                break;
            }
        }

        if (step + 1 >= max_new) {
            break;
        }
        if (pos >= max_ctx_) {
            break;
        }
        if (cancelled_.load(std::memory_order_acquire)) {
            was_cancelled = true;
            break;
        }

        Status st = run_decoder(&next_tok, 1, pos, nullptr, nullptr);
        if (!st.ok()) return st;
        if (static_cast<int32_t>(kv_tokens_.size()) < max_ctx_) {
            kv_tokens_.push_back(next_tok);
        }
        ++pos;
    }

    if (!was_cancelled && !stopped_by_cb) {
        detok_.flush_into(&piece_buf_);
        if (!piece_buf_.empty() && cb) {
            cb(piece_buf_.data(), piece_buf_.size(), user);
        }
    }

    const double t_end = now_ms();
    const double decode_ms = std::max(0.0, t_end - t_decode_start);

    {
        std::lock_guard<std::mutex> lock(stats_mu_);
        stats_.ttft_ms = ttft_ms;
        stats_.prompt_tokens = prompt_len;
        stats_.generated_tokens = generated;
        stats_.prefill_tok_per_sec =
            (ttft_ms > 0.0) ? (static_cast<double>(prefilled_tokens) / (ttft_ms * 1e-3)) : 0.0;
        int32_t decode_steps = (generated > 1) ? (generated - 1) : 0;
        stats_.decode_tok_per_sec =
            (decode_steps > 0 && decode_ms > 0.0)
                ? (static_cast<double>(decode_steps) / (decode_ms * 1e-3))
                : 0.0;
        stats_.rss_bytes = get_rss_bytes();
    }

    if (was_cancelled) {
        return Status::Error(LLM_ERR_CANCELLED, "generation cancelled");
    }
    return Status::Ok();
}

Status Session::run_benchmark(int32_t prefill_tokens,
                              int32_t decode_tokens,
                              llm_bench_progress_cb progress_cb,
                              void* user,
                              llm_stats* out_stats) {
    if (prefill_tokens <= 0 || decode_tokens <= 0) {
        return Status::Error(LLM_ERR_INVALID_ARG, "prefill_tokens and decode_tokens must be > 0");
    }
    if (prefill_tokens + decode_tokens > max_ctx_) {
        return Status::Error(LLM_ERR_CONTEXT_FULL,
                             "prefill_tokens + decode_tokens exceeds max_ctx");
    }

    cancelled_.store(false, std::memory_order_release);
    ThreadPool::ScopedCallerAffinity caller_affinity(pool_);

    const int32_t vocab = std::max(1, spec_.vocab_size);
    std::vector<int32_t> prompt(static_cast<size_t>(prefill_tokens));
    for (int32_t i = 0; i < prefill_tokens; ++i) {
        prompt[static_cast<size_t>(i)] = (100 + (i % 1000)) % vocab;
    }

    reset_kv_cache();
    kv_tokens_.clear();

    if (progress_cb && progress_cb(0, 0, prefill_tokens, 0.0, user) != 0) {
        reset_kv_cache();
        return Status::Error(LLM_ERR_CANCELLED, "benchmark cancelled");
    }

    const double t_prefill_start = now_ms();
    int32_t pos = 0;
    while (pos < prefill_tokens) {
        if (cancelled_.load(std::memory_order_acquire)) {
            reset_kv_cache();
            return Status::Error(LLM_ERR_CANCELLED, "benchmark cancelled");
        }
        const int32_t chunk = std::min(prefill_chunk_size_, prefill_tokens - pos);
        Status st = run_decoder(prompt.data() + pos, chunk, pos, nullptr, nullptr);
        if (!st.ok()) {
            reset_kv_cache();
            return st;
        }
        pos += chunk;
        if (progress_cb) {
            const double elapsed_ms = std::max(0.1, now_ms() - t_prefill_start);
            const double live_prefill = static_cast<double>(pos) / (elapsed_ms * 1e-3);
            if (progress_cb(0, pos, prefill_tokens, live_prefill, user) != 0) {
                reset_kv_cache();
                return Status::Error(LLM_ERR_CANCELLED, "benchmark cancelled");
            }
        }
    }
    const double t_prefill_end = now_ms();
    const double ttft_ms = std::max(0.01, t_prefill_end - t_prefill_start);
    const double prefill_tps = static_cast<double>(prefill_tokens) / (ttft_ms * 1e-3);

    // Greedy argmax helper (avoids EOS so benchmark always decodes exact decode_tokens).
    auto pick_next = [&]() -> int32_t {
        int32_t best_id = 0;
        float best_val = logits_[0];
        for (int32_t i = 1; i < vocab; ++i) {
            if (logits_[static_cast<size_t>(i)] > best_val) {
                best_val = logits_[static_cast<size_t>(i)];
                best_id = i;
            }
        }
        if (is_eos(best_id)) {
            best_id = (best_id + 1) % vocab;
        }
        return best_id;
    };

    int32_t next_tok = pick_next();
    const double t_decode_start = now_ms();
    int32_t decoded = 0;

    for (int32_t step = 0; step < decode_tokens; ++step) {
        if (cancelled_.load(std::memory_order_acquire)) {
            reset_kv_cache();
            return Status::Error(LLM_ERR_CANCELLED, "benchmark cancelled");
        }
        Status st = run_decoder(&next_tok, 1, pos, nullptr, nullptr);
        if (!st.ok()) {
            reset_kv_cache();
            return st;
        }
        ++pos;
        ++decoded;
        next_tok = pick_next();

        if (progress_cb) {
            const double dt_ms = std::max(0.1, now_ms() - t_decode_start);
            const double live_decode = static_cast<double>(decoded) / (dt_ms * 1e-3);
            if (progress_cb(1, decoded, decode_tokens, live_decode, user) != 0) {
                reset_kv_cache();
                return Status::Error(LLM_ERR_CANCELLED, "benchmark cancelled");
            }
        }
    }

    const double decode_ms = std::max(0.01, now_ms() - t_decode_start);
    const double decode_tps = static_cast<double>(decoded) / (decode_ms * 1e-3);
    const uint64_t rss = get_rss_bytes();

    // Clean KV state so subsequent chat turns start fresh without synthetic benchmark tokens.
    reset_kv_cache();
    kv_tokens_.clear();

    llm_stats st{};
    st.ttft_ms = ttft_ms;
    st.prefill_tok_per_sec = prefill_tps;
    st.decode_tok_per_sec = decode_tps;
    st.prompt_tokens = prefill_tokens;
    st.generated_tokens = decoded;
    st.rss_bytes = rss;

    {
        std::lock_guard<std::mutex> lock(stats_mu_);
        stats_ = st;
    }
    if (out_stats) {
        *out_stats = st;
    }
    return Status::Ok();
}

}  // namespace llm
