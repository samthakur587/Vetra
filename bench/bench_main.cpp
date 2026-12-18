#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "llm/llm.h"
#include "runtime/session.h"
#include "util/cpu_features.h"
#include "util/logging.h"
#include "util/timers.h"

namespace {

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <path.llmpk> [options]\n"
                 "Options:\n"
                 "  --backend <auto|cpu|cpu_ref>     Backend (default: cpu)\n"
                 "  --threads <N>                    Threads (0 = auto big cores)\n"
                 "  --kv-dtype <auto|fp16|int8|fp32> KV cache dtype (default: auto)\n"
                 "  --max-ctx <N>                    Max context length (default: 2048)\n"
                 "  --prompt-len <N>                 Synthetic prefill token count (default: 128)\n"
                 "  --gen-tokens <N>                 Decode tokens per run (default: 64)\n"
                 "  --runs <N>                       Benchmark iterations (default: 3)\n"
                 "  --sustained-sec <S>              Sustained decode duration in seconds (0=off)\n"
                 "  --eval-ppl <text_file>           Evaluate perplexity on UTF-8 text file\n"
                 "  --ppl-max-tokens <N>             Max tokens for perplexity eval (default: 256)\n",
                 prog);
}

int parse_backend(const std::string& s) {
    if (s == "cpu_ref") return LLM_BACKEND_CPU_REF;
    if (s == "cpu") return LLM_BACKEND_CPU;
    if (s == "vulkan") return LLM_BACKEND_VULKAN;
    return LLM_BACKEND_AUTO;
}

int parse_kv_dtype(const std::string& s) {
    if (s == "fp32") return static_cast<int>(llm::KvDType::FP32);
    if (s == "fp16") return static_cast<int>(llm::KvDType::FP16);
    if (s == "int8") return static_cast<int>(llm::KvDType::INT8);
    return -1;
}

double log_softmax_target(const float* logits, int32_t vocab_size, int32_t target) {
    float max_l = logits[0];
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_l));
    }
    return static_cast<double>(logits[target] - max_l) - std::log(sum_exp);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string backend_str = "cpu";
    std::string kv_str = "auto";
    std::string ppl_file;
    int32_t threads = 0;
    int32_t max_ctx = 2048;
    int32_t prompt_len = 128;
    int32_t gen_tokens = 64;
    int32_t runs = 3;
    int32_t sustained_sec = 0;
    int32_t ppl_max_tokens = 256;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        if (a == "--model") { if (!need(model_path)) return 2; }
        else if (a == "--backend") { if (!need(backend_str)) return 2; }
        else if (a == "--kv-dtype") { if (!need(kv_str)) return 2; }
        else if (a == "--eval-ppl") { if (!need(ppl_file)) return 2; }
        else if (a == "--threads") { std::string v; if (!need(v)) return 2; threads = std::atoi(v.c_str()); }
        else if (a == "--max-ctx") { std::string v; if (!need(v)) return 2; max_ctx = std::atoi(v.c_str()); }
        else if (a == "--prompt-len") { std::string v; if (!need(v)) return 2; prompt_len = std::atoi(v.c_str()); }
        else if (a == "--gen-tokens") { std::string v; if (!need(v)) return 2; gen_tokens = std::atoi(v.c_str()); }
        else if (a == "--runs") { std::string v; if (!need(v)) return 2; runs = std::atoi(v.c_str()); }
        else if (a == "--sustained-sec") { std::string v; if (!need(v)) return 2; sustained_sec = std::atoi(v.c_str()); }
        else if (a == "--ppl-max-tokens") { std::string v; if (!need(v)) return 2; ppl_max_tokens = std::atoi(v.c_str()); }
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    llm::set_log_level(llm::LogLevel::Warn);
    const auto& cpu = llm::detect_cpu_features();

    const double t_load0 = llm::now_ms();
    llm_config cfg{};
    cfg.model_path = model_path.c_str();
    cfg.n_threads = threads;
    cfg.max_ctx = max_ctx;
    cfg.backend = parse_backend(backend_str);

    llm::Session session;
    llm::Status st = session.init(cfg, parse_kv_dtype(kv_str));
    if (!st.ok()) {
        std::fprintf(stderr, "Session init failed: %s\n", st.message.c_str());
        return 1;
    }
    const double load_ms = llm::now_ms() - t_load0;

    const char* kv_name = (session.kv_dtype() == llm::KvDType::FP32) ? "fp32"
                        : (session.kv_dtype() == llm::KvDType::FP16) ? "fp16" : "int8";
    std::printf("MEngine Benchmark\n");
    std::printf("  model=%s (arch=%s layout=v%u)\n", model_path.c_str(),
                session.arch_spec().model_type.c_str(), session.weights().weight_layout_version());
    const char* be_name = (session.resolved_backend() == LLM_BACKEND_CPU) ? "cpu"
                        : (session.resolved_backend() == LLM_BACKEND_VULKAN) ? "vulkan" : "cpu_ref";
    std::printf("  backend=%s threads=%d (logical=%d big=%d) kv=%s (%.2f MiB) arena=%.2f MiB\n",
                be_name,
                session.num_threads(), cpu.logical_cores, cpu.big_core_count, kv_name,
                static_cast<double>(session.kv_cache_bytes()) / (1024.0 * 1024.0),
                static_cast<double>(session.arena_bytes()) / (1024.0 * 1024.0));
    std::printf("  cpu_features: avx2=%d fma=%d f16c=%d neon=%d dotprod=%d i8mm=%d\n",
                cpu.x86_avx2 ? 1 : 0, cpu.x86_fma ? 1 : 0, cpu.x86_f16c ? 1 : 0,
                cpu.arm_neon ? 1 : 0, cpu.arm_dotprod ? 1 : 0, cpu.arm_i8mm ? 1 : 0);
    std::printf("  cold_load_ms=%.2f\n", load_ms);

    // Optional Perplexity evaluation mode
    if (!ppl_file.empty()) {
        std::ifstream ifs(ppl_file);
        if (!ifs) {
            std::fprintf(stderr, "Failed to open %s\n", ppl_file.c_str());
            return 1;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        std::vector<int32_t> ids = session.tokenizer()->encode(ss.str(), /*add_bos=*/true);
        if (static_cast<int32_t>(ids.size()) > ppl_max_tokens) {
            ids.resize(static_cast<size_t>(ppl_max_tokens));
        }
        if (ids.size() < 2) {
            std::fprintf(stderr, "PPL text too short (<2 tokens)\n");
            return 1;
        }
        const int32_t vocab = session.arch_spec().vocab_size;
        double total_nll = 0.0;
        const int32_t n_eval = static_cast<int32_t>(ids.size()) - 1;
        const double t0 = llm::now_ms();
        st = session.prefill_only(&ids[0], 1);
        if (!st.ok()) {
            std::fprintf(stderr, "prefill failed: %s\n", st.message.c_str());
            return 1;
        }
        total_nll += -log_softmax_target(session.last_logits(), vocab, ids[1]);
        for (int32_t i = 1; i < n_eval; ++i) {
            st = session.decode_one_token(ids[static_cast<size_t>(i)], i);
            if (!st.ok()) {
                std::fprintf(stderr, "decode failed at %d: %s\n", i, st.message.c_str());
                return 1;
            }
            total_nll += -log_softmax_target(session.last_logits(), vocab,
                                             ids[static_cast<size_t>(i + 1)]);
        }
        const double elapsed_s = (llm::now_ms() - t0) * 1e-3;
        const double mean_nll = total_nll / static_cast<double>(n_eval);
        const double ppl = std::exp(mean_nll);
        std::printf("PPL_RESULT: tokens=%d mean_nll=%.6f ppl=%.6f elapsed_s=%.2f\n", n_eval,
                    mean_nll, ppl, elapsed_s);
        return 0;
    }

    // Standard TTFT / Prefill / Decode throughput benchmark
    std::vector<int32_t> prompt_ids(static_cast<size_t>(prompt_len));
    for (int32_t i = 0; i < prompt_len; ++i) {
        prompt_ids[static_cast<size_t>(i)] = 100 + (i % 1000);
    }

    double sum_ttft = 0.0, sum_prefill = 0.0, sum_decode = 0.0;
    llm_stats last_st{};

    for (int32_t r = 0; r < runs; ++r) {
        const double t0 = llm::now_ms();
        st = session.prefill_only(prompt_ids.data(), prompt_len);
        if (!st.ok()) {
            std::fprintf(stderr, "prefill failed: %s\n", st.message.c_str());
            return 1;
        }
        const double t1 = llm::now_ms();
        int32_t pos = prompt_len;
        int32_t tok = 100;
        for (int32_t g = 0; g < gen_tokens; ++g) {
            st = session.decode_one_token(tok, pos++);
            if (!st.ok()) {
                std::fprintf(stderr, "decode failed: %s\n", st.message.c_str());
                return 1;
            }
            // Argmax next token (non-EOS dummy step)
            const float* lg = session.last_logits();
            int32_t best = 0;
            float best_v = lg[0];
            const int32_t v = session.arch_spec().vocab_size;
            for (int32_t i = 1; i < v; ++i) {
                if (lg[i] > best_v) { best_v = lg[i]; best = i; }
            }
            tok = best;
        }
        const double t2 = llm::now_ms();
        const double ttft_ms = t1 - t0;
        const double prefill_tps = static_cast<double>(prompt_len) / (ttft_ms * 1e-3);
        const double decode_tps = static_cast<double>(gen_tokens) / ((t2 - t1) * 1e-3);
        session.get_stats(&last_st);

        std::printf("  run %d/%d: ttft_ms=%.2f prefill_tok_s=%.2f decode_tok_s=%.2f rss_mb=%.2f\n",
                    r + 1, runs, ttft_ms, prefill_tps, decode_tps,
                    static_cast<double>(last_st.rss_bytes) / (1024.0 * 1024.0));
        sum_ttft += ttft_ms;
        sum_prefill += prefill_tps;
        sum_decode += decode_tps;
    }

    std::printf("BENCH_SUMMARY: avg_ttft_ms=%.2f avg_prefill_tok_s=%.2f avg_decode_tok_s=%.2f "
                "rss_mb=%.2f\n",
                sum_ttft / runs, sum_prefill / runs, sum_decode / runs,
                static_cast<double>(last_st.rss_bytes) / (1024.0 * 1024.0));

    // Optional sustained run
    if (sustained_sec > 0) {
        std::printf("Sustained run (%ds)...\n", sustained_sec);
        const double t_start = llm::now_ms();
        const double t_end_target = t_start + static_cast<double>(sustained_sec) * 1000.0;
        double last_report = t_start;
        int32_t interval_toks = 0;
        int32_t total_toks = 0;

        while (llm::now_ms() < t_end_target) {
            st = session.prefill_only(prompt_ids.data(), std::min(prompt_len, 32));
            if (!st.ok()) return 1;
            int32_t pos = std::min(prompt_len, 32);
            int32_t tok = 100;
            while (pos < std::min(max_ctx, 512) && llm::now_ms() < t_end_target) {
                st = session.decode_one_token(tok, pos++);
                if (!st.ok()) return 1;
                ++interval_toks;
                ++total_toks;
                double now = llm::now_ms();
                if (now - last_report >= 5000.0) {
                    double tps = static_cast<double>(interval_toks) / ((now - last_report) * 1e-3);
                    session.get_stats(&last_st);
                    std::printf("  t=%.1fs  sustained_decode_tok_s=%.2f  rss_mb=%.2f\n",
                                (now - t_start) * 1e-3, tps,
                                static_cast<double>(last_st.rss_bytes) / (1024.0 * 1024.0));
                    interval_toks = 0;
                    last_report = now;
                }
            }
        }
        double total_s = (llm::now_ms() - t_start) * 1e-3;
        std::printf("SUSTAINED_SUMMARY: total_tokens=%d elapsed_s=%.2f avg_tok_s=%.2f\n",
                    total_toks, total_s, static_cast<double>(total_toks) / total_s);
    }

    return 0;
}
