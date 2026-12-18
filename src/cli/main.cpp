#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "llm/llm.h"
#include "runtime/session.h"
#include "tokenizer/unicode_nfc.h"
#include "util/json.h"
#include "util/logging.h"

namespace {

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s --model <path.llmpk> [options]\n"
                 "Options:\n"
                 "  --info                          Validate and print model metadata summary\n"
                 "  --prompt <text>                 Chat user prompt (via public C API)\n"
                 "  --messages-json <json>          Chat messages JSON array (via public C API)\n"
                 "  --raw-prompt <text>             Raw prompt (no chat template)\n"
                 "  --tokens <id1,id2,...>          Comma-separated input token IDs\n"
                 "  --max-tokens <N>                Max tokens to generate (default: 64)\n"
                 "  --max-ctx <N>                   Max context length (default: 2048)\n"
                 "  --backend <auto|cpu|cpu_ref>    Execution backend (default: auto)\n"
                 "  --threads <N>                   Worker threads (0 = auto big cores)\n"
                 "  --kv-dtype <auto|fp16|int8|fp32> KV cache precision (default: auto)\n"
                 "  --temp <F>                      Temperature (default: 0.0 = greedy)\n"
                 "  --top-k <K>                     Top-k sampling (default: 0)\n"
                 "  --top-p <P>                     Top-p sampling (default: 1.0)\n"
                 "  --rep-penalty <R>               Repetition penalty (default: 1.0)\n"
                 "  --seed <U>                      RNG seed (default: 0)\n"
                 "  --print-tokens                  Print generated token IDs as JSON array\n"
                 "  --stats                         Print timing and RSS stats to stderr\n"
                 "  --dump-logits <file.bin>        Run prefill and write fp32 logits to file\n"
                 "  --dump-layers <dir>             Write per-layer last-pos hidden fp32 files\n"
                 "  --tokenize-batch                Read JSON string array from stdin -> JSON id arrays\n"
                 "  --apply-chat-template <json>    Render chat template from messages JSON to stdout\n"
                 "  --detokenize-stream <ids>       Stream token IDs & verify valid UTF-8 chunks\n"
                 "  --quiet                         Suppress info logs\n",
                 prog);
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

bool parse_csv_ids(const std::string& csv, std::vector<int32_t>* out) {
    out->clear();
    if (csv.empty()) return true;
    size_t start = 0;
    while (start <= csv.size()) {
        size_t comma = csv.find(',', start);
        std::string tok = (comma == std::string::npos) ? csv.substr(start)
                                                       : csv.substr(start, comma - start);
        if (!tok.empty()) {
            char* endptr = nullptr;
            long v = std::strtol(tok.c_str(), &endptr, 10);
            if (!endptr || *endptr != '\0') return false;
            out->push_back(static_cast<int32_t>(v));
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return true;
}

int stdout_stream_cb(const char* text, size_t len, void* /*user*/) {
    std::fwrite(text, 1, len, stdout);
    std::fflush(stdout);
    return 0;
}

struct LayerDumpCtx {
    std::string dir;
    int32_t n_layers = 0;
};

void layer_dump_hook(int32_t layer_idx,
                     const float* hidden,
                     int32_t seq_len,
                     int32_t hidden_size,
                     void* user) {
    auto* ctx = static_cast<LayerDumpCtx*>(user);
    std::string fname;
    if (layer_idx == -1) {
        fname = ctx->dir + "/layer_emb.bin";
    } else if (layer_idx == ctx->n_layers) {
        fname = ctx->dir + "/layer_final_norm.bin";
    } else {
        fname = ctx->dir + "/layer_" + std::to_string(layer_idx) + ".bin";
    }
    // Write last token position [hidden_size] fp32
    const float* last =
        hidden + static_cast<size_t>(seq_len - 1) * static_cast<size_t>(hidden_size);
    std::ofstream ofs(fname, std::ios::binary);
    if (ofs) {
        ofs.write(reinterpret_cast<const char*>(last),
                  static_cast<std::streamsize>(static_cast<size_t>(hidden_size) * sizeof(float)));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string prompt;
    std::string messages_json;
    std::string raw_prompt;
    std::string tokens_csv;
    std::string dump_logits_path;
    std::string dump_layers_dir;
    std::string apply_chat_json;
    std::string detok_stream_csv;
    std::string backend_str = "auto";
    std::string kv_dtype_str = "auto";

    bool info_only = false;
    bool print_tokens = false;
    bool show_stats = false;
    bool tokenize_batch = false;
    bool quiet = false;

    int32_t max_ctx = 2048;
    int32_t n_threads = 0;
    llm_params params{};
    params.max_new_tokens = 64;
    params.temperature = 0.0f;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.repetition_penalty = 1.0f;
    params.seed = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
                return false;
            }
            dst = argv[++i];
            return true;
        };

        if (arg == "--model") { if (!need_val(model_path)) return 2; }
        else if (arg == "--prompt") { if (!need_val(prompt)) return 2; }
        else if (arg == "--messages-json") { if (!need_val(messages_json)) return 2; }
        else if (arg == "--raw-prompt") { if (!need_val(raw_prompt)) return 2; }
        else if (arg == "--tokens") { if (!need_val(tokens_csv)) return 2; }
        else if (arg == "--dump-logits") { if (!need_val(dump_logits_path)) return 2; }
        else if (arg == "--dump-layers") { if (!need_val(dump_layers_dir)) return 2; }
        else if (arg == "--apply-chat-template") { if (!need_val(apply_chat_json)) return 2; }
        else if (arg == "--detokenize-stream") { if (!need_val(detok_stream_csv)) return 2; }
        else if (arg == "--backend") { if (!need_val(backend_str)) return 2; }
        else if (arg == "--kv-dtype") { if (!need_val(kv_dtype_str)) return 2; }
        else if (arg == "--threads") {
            std::string v; if (!need_val(v)) return 2;
            n_threads = std::atoi(v.c_str());
        } else if (arg == "--max-tokens") {
            std::string v; if (!need_val(v)) return 2;
            params.max_new_tokens = std::atoi(v.c_str());
        } else if (arg == "--max-ctx") {
            std::string v; if (!need_val(v)) return 2;
            max_ctx = std::atoi(v.c_str());
        } else if (arg == "--temp") {
            std::string v; if (!need_val(v)) return 2;
            params.temperature = static_cast<float>(std::atof(v.c_str()));
        } else if (arg == "--top-k") {
            std::string v; if (!need_val(v)) return 2;
            params.top_k = std::atoi(v.c_str());
        } else if (arg == "--top-p") {
            std::string v; if (!need_val(v)) return 2;
            params.top_p = static_cast<float>(std::atof(v.c_str()));
        } else if (arg == "--rep-penalty") {
            std::string v; if (!need_val(v)) return 2;
            params.repetition_penalty = static_cast<float>(std::atof(v.c_str()));
        } else if (arg == "--seed") {
            std::string v; if (!need_val(v)) return 2;
            params.seed = static_cast<uint64_t>(std::strtoull(v.c_str(), nullptr, 10));
        } else if (arg == "--info") { info_only = true; }
        else if (arg == "--print-tokens") { print_tokens = true; }
        else if (arg == "--stats") { show_stats = true; }
        else if (arg == "--tokenize-batch") { tokenize_batch = true; }
        else if (arg == "--quiet") { quiet = true; }
        else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (quiet) {
        llm::set_log_level(llm::LogLevel::Error);
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    int32_t resolved_backend = LLM_BACKEND_AUTO;
    if (backend_str == "cpu_ref") resolved_backend = LLM_BACKEND_CPU_REF;
    else if (backend_str == "cpu") resolved_backend = LLM_BACKEND_CPU;
    else if (backend_str == "vulkan") resolved_backend = LLM_BACKEND_VULKAN;
    else if (backend_str == "auto") {
        // Default to exact CPU_REF when dumping logits/layers unless caller overrides --backend
        resolved_backend = (!dump_logits_path.empty() || !dump_layers_dir.empty())
                               ? LLM_BACKEND_CPU_REF
                               : LLM_BACKEND_AUTO;
    }

    int kv_override = -1;
    if (kv_dtype_str == "fp32") kv_override = static_cast<int>(llm::KvDType::FP32);
    else if (kv_dtype_str == "fp16") kv_override = static_cast<int>(llm::KvDType::FP16);
    else if (kv_dtype_str == "int8") kv_override = static_cast<int>(llm::KvDType::INT8);

    llm_config cfg{};
    cfg.model_path = model_path.c_str();
    cfg.n_threads = n_threads;
    cfg.max_ctx = max_ctx;
    cfg.backend = resolved_backend;

    // Fast path for public C API chat generation (--prompt or --messages-json without debug flags)
    if ((!prompt.empty() || !messages_json.empty()) && dump_logits_path.empty() &&
        dump_layers_dir.empty() && !print_tokens && kv_override < 0) {
        std::string msg_json = messages_json;
        if (msg_json.empty()) {
            msg_json = "[{\"role\":\"user\",\"content\":" + json_escape(prompt) + "}]";
        }
        llm_engine* eng = llm_create(&cfg);
        if (!eng) return 1;
        int rc = llm_generate(eng, msg_json.c_str(), &params, &stdout_stream_cb, nullptr);
        std::printf("\n");
        if (show_stats) {
            llm_stats st{};
            llm_get_stats(eng, &st);
            std::fprintf(stderr,
                         "stats: prompt_tokens=%d generated_tokens=%d ttft_ms=%.2f "
                         "prefill_tok_s=%.2f decode_tok_s=%.2f rss_mb=%.2f\n",
                         st.prompt_tokens, st.generated_tokens, st.ttft_ms,
                         st.prefill_tok_per_sec, st.decode_tok_per_sec,
                         static_cast<double>(st.rss_bytes) / (1024.0 * 1024.0));
        }
        llm_destroy(eng);
        return (rc == LLM_OK) ? 0 : 1;
    }

    // Internal session path for inspection, tokenizer batch testing, logits dumping & golden tests
    llm::Session session;
    llm::Status st = session.init(cfg, kv_override);
    if (!st.ok()) {
        std::fprintf(stderr, "Session init failed (%d): %s\n", static_cast<int>(st.code),
                     st.message.c_str());
        return 1;
    }

    if (info_only) {
        const auto& s = session.arch_spec();
        std::printf("model_type=%s\n"
                    "format_version=%u\n"
                    "weight_layout_version=%u\n"
                    "tensors=%zu\n"
                    "vocab_size=%d\n"
                    "hidden_size=%d\n"
                    "n_layers=%d\n"
                    "n_heads=%d\n"
                    "n_kv_heads=%d\n"
                    "head_dim=%d\n"
                    "intermediate_size=%d\n"
                    "max_position_embeddings=%d\n"
                    "tie_word_embeddings=%s\n"
                    "has_chat_template=%s\n",
                    s.model_type.c_str(), session.weights().format_version(),
                    session.weights().weight_layout_version(), session.weights().tensor_count(),
                    s.vocab_size, s.hidden_size, s.n_layers, s.n_heads, s.n_kv_heads, s.head_dim,
                    s.intermediate_size, s.max_position_embeddings,
                    s.tie_word_embeddings ? "true" : "false",
                    session.has_chat_template() ? "true" : "false");
        return 0;
    }

    if (tokenize_batch) {
        std::ostringstream ss;
        ss << std::cin.rdbuf();
        std::string input = ss.str();
        llm::JsonValue root;
        st = llm::parse_json(input, &root);
        if (!st.ok() || !root.is_array()) {
            std::fprintf(stderr, "Expected JSON array of strings on stdin\n");
            return 1;
        }
        std::printf("[");
        const auto& arr = root.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) std::printf(",");
            if (!arr[i].is_string()) {
                std::printf("[]");
                continue;
            }
            auto ids = session.tokenizer()->encode(arr[i].as_string(), /*add_bos=*/false);
            std::printf("[");
            for (size_t j = 0; j < ids.size(); ++j) {
                if (j > 0) std::printf(",");
                std::printf("%d", ids[j]);
            }
            std::printf("]");
        }
        std::printf("]\n");
        return 0;
    }

    if (!apply_chat_json.empty()) {
        std::string formatted;
        st = session.chat_template().format_json(apply_chat_json, true, &formatted);
        if (!st.ok()) {
            std::fprintf(stderr, "Chat template error: %s\n", st.message.c_str());
            return 1;
        }
        std::fwrite(formatted.data(), 1, formatted.size(), stdout);
        return 0;
    }

    if (!detok_stream_csv.empty()) {
        std::vector<int32_t> ids;
        if (!parse_csv_ids(detok_stream_csv, &ids)) {
            std::fprintf(stderr, "Invalid token CSV\n");
            return 2;
        }
        llm::StreamingDetokenizer detok(session.tokenizer(), /*skip_special_tokens=*/true);
        std::string full;
        bool all_valid = true;
        for (int32_t id : ids) {
            std::string chunk = detok.push(id);
            if (!llm::unicode::is_valid_utf8(chunk)) {
                all_valid = false;
            }
            full.append(chunk);
        }
        std::string tail = detok.flush();
        if (!llm::unicode::is_valid_utf8(tail)) {
            all_valid = false;
        }
        full.append(tail);
        std::printf("{\"all_chunks_valid_utf8\":%s,\"text\":%s}\n",
                    all_valid ? "true" : "false", json_escape(full).c_str());
        return all_valid ? 0 : 1;
    }

    // Resolve input tokens from --tokens, --raw-prompt, --messages-json, or --prompt
    std::vector<int32_t> input_ids;
    if (!tokens_csv.empty()) {
        if (!parse_csv_ids(tokens_csv, &input_ids)) {
            std::fprintf(stderr, "Invalid --tokens CSV\n");
            return 2;
        }
    } else if (!raw_prompt.empty()) {
        input_ids = session.tokenizer()->encode(raw_prompt, /*add_bos=*/true);
    } else if (!messages_json.empty() || !prompt.empty()) {
        std::string msg_json = messages_json;
        if (msg_json.empty()) {
            msg_json = "[{\"role\":\"user\",\"content\":" + json_escape(prompt) + "}]";
        }
        std::string formatted;
        st = session.chat_template().format_json(msg_json, true, &formatted);
        if (!st.ok()) {
            std::fprintf(stderr, "Chat template error: %s\n", st.message.c_str());
            return 1;
        }
        input_ids = session.tokenizer()->encode(formatted, /*add_bos=*/true);
    } else {
        print_usage(argv[0]);
        return 2;
    }

    // Logits / per-layer dump mode
    if (!dump_logits_path.empty() || !dump_layers_dir.empty()) {
        std::vector<float> logits;
        LayerDumpCtx dump_ctx{dump_layers_dir, session.arch_spec().n_layers};
        llm::LayerDebugHook hook = dump_layers_dir.empty() ? nullptr : &layer_dump_hook;
        st = session.forward_prefill(input_ids, &logits, hook, &dump_ctx);
        if (!st.ok()) {
            std::fprintf(stderr, "forward_prefill failed: %s\n", st.message.c_str());
            return 1;
        }
        if (!dump_logits_path.empty()) {
            std::ofstream ofs(dump_logits_path, std::ios::binary);
            if (!ofs) {
                std::fprintf(stderr, "Failed to open %s for writing\n", dump_logits_path.c_str());
                return 1;
            }
            ofs.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(float)));
        }
        return 0;
    }

    // Generation mode (raw / --tokens / --print-tokens)
    std::vector<int32_t> gen_ids;
    st = session.generate_tokens(input_ids, params,
                                 print_tokens ? nullptr : &stdout_stream_cb, nullptr, &gen_ids);
    if (!st.ok()) {
        std::fprintf(stderr, "Generation failed (%d): %s\n", static_cast<int>(st.code),
                     st.message.c_str());
        return 1;
    }

    if (print_tokens) {
        std::printf("[");
        for (size_t i = 0; i < gen_ids.size(); ++i) {
            if (i > 0) std::printf(",");
            std::printf("%d", gen_ids[i]);
        }
        std::printf("]\n");
    } else {
        std::printf("\n");
    }

    if (show_stats) {
        llm_stats stats{};
        session.get_stats(&stats);
        std::fprintf(stderr,
                     "stats: prompt_tokens=%d generated_tokens=%d ttft_ms=%.2f "
                     "prefill_tok_s=%.2f decode_tok_s=%.2f rss_mb=%.2f\n",
                     stats.prompt_tokens, stats.generated_tokens, stats.ttft_ms,
                     stats.prefill_tok_per_sec, stats.decode_tok_per_sec,
                     static_cast<double>(stats.rss_bytes) / (1024.0 * 1024.0));
    }

    return 0;
}
