#include <gtest/gtest.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <string>
#include <unistd.h>
#include <vector>

#include "llm/llm.h"
#include "ops/ops.h"
#include "ops/quant_types.h"
#include "runtime/session.h"

namespace {

std::atomic<bool> g_track_allocs{false};
std::atomic<uint64_t> g_alloc_count{0};

}  // namespace

// Counting global allocator verifying strictly ZERO heap allocations during the decode loop.
void* operator new(std::size_t sz) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) std::abort();
    return p;
}

void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (sz == 0) sz = 1;
    return std::malloc(sz);
}

void operator delete(void* p) noexcept {
    std::free(p);
}

void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

namespace llm {
namespace {

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}
void write_u32(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
    std::memcpy(buf.data() + off, &v, 4);
}
void write_u64(std::vector<uint8_t>& buf, size_t off, uint64_t v) {
    std::memcpy(buf.data() + off, &v, 8);
}

struct Rec {
    std::string name;
    DType dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

std::string build_tiny_int4_llmpk() {
    // Minimal 2-layer Qwen2 model with INT4_G32 linear weights and INT8 embeddings (in_dim=32)
    const int32_t vocab = 32;
    const int32_t hidden = 32;
    const int32_t n_layers = 2;
    const int32_t n_heads = 2;
    const int32_t n_kv_heads = 1;
    const int32_t head_dim = 16;
    const int32_t inter = 32;

    std::string vocab_json = "[";
    for (int i = 0; i < vocab; ++i) {
        if (i > 0) vocab_json += ",";
        char buf[16];
        std::snprintf(buf, sizeof(buf), "\"t%d\"", i);
        vocab_json += buf;
    }
    vocab_json += "]";

    std::string meta = R"({
        "arch_spec": {
            "model_type": "qwen2",
            "vocab_size": 32,
            "hidden_size": 32,
            "n_layers": 2,
            "max_position_embeddings": 64,
            "norm_type": "rmsnorm",
            "norm_eps": 1e-6,
            "n_heads": 2,
            "n_kv_heads": 1,
            "head_dim": 16,
            "qkv_bias": true,
            "o_bias": false,
            "rope_layout": "neox",
            "rope_theta_global": 10000.0,
            "ffn_kind": "swiglu",
            "ffn_activation": "silu",
            "intermediate_size": 32,
            "tie_word_embeddings": true,
            "eos_token_ids": [31]
        },
        "tokenizer": {
            "type": "byte_bpe",
            "pre_tokenizer": "qwen2",
            "normalize_nfc": false,
            "vocab": )" + vocab_json + R"(,
            "merges": [],
            "added_tokens": [],
            "bos_token_id": -1,
            "eos_token_ids": [31]
        }
    })";

    std::vector<Rec> recs;
    auto add_fp32 = [&](const std::string& name, int32_t dim, float val) {
        std::vector<float> v(static_cast<size_t>(dim), val);
        std::vector<uint8_t> b(v.size() * sizeof(float));
        std::memcpy(b.data(), v.data(), b.size());
        recs.push_back({name, DType::FP32, {static_cast<uint64_t>(dim)}, std::move(b)});
    };
    auto add_q4 = [&](const std::string& name, int32_t out_d, int32_t in_d) {
        std::vector<uint8_t> b(q4_4x32_bytes(out_d, in_d), 0x88);
        auto* blks = reinterpret_cast<Q4Block4x32*>(b.data());
        size_t n = b.size() / sizeof(Q4Block4x32);
        uint16_t sc = ops::fp32_to_fp16(0.02f);
        for (size_t i = 0; i < n; ++i) {
            for (int r = 0; r < 4; ++r) blks[i].scales[r] = sc;
        }
        recs.push_back({name, DType::INT4_G32,
                        {static_cast<uint64_t>(out_d), static_cast<uint64_t>(in_d)},
                        std::move(b)});
    };
    auto add_q8 = [&](const std::string& name, int32_t out_d, int32_t in_d) {
        std::vector<uint8_t> b(q8_1x32_bytes(out_d, in_d), 0);
        auto* blks = reinterpret_cast<Q8Block1x32*>(b.data());
        size_t n = b.size() / sizeof(Q8Block1x32);
        uint16_t sc = ops::fp32_to_fp16(0.01f);
        for (size_t i = 0; i < n; ++i) {
            blks[i].scale = sc;
            for (int j = 0; j < 32; ++j) blks[i].qs[j] = static_cast<int8_t>((i + j) % 13 - 6);
        }
        recs.push_back({name, DType::INT8,
                        {static_cast<uint64_t>(out_d), static_cast<uint64_t>(in_d)},
                        std::move(b)});
    };

    add_q8("tok_emb.weight", vocab, hidden);
    add_fp32("final_norm.weight", hidden, 1.0f);
    for (int32_t l = 0; l < n_layers; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        add_fp32(p + "attn_norm.weight", hidden, 1.0f);
        add_q4(p + "attn.q.weight", n_heads * head_dim, hidden);
        add_fp32(p + "attn.q.bias", n_heads * head_dim, 0.0f);
        add_q4(p + "attn.k.weight", n_kv_heads * head_dim, hidden);
        add_fp32(p + "attn.k.bias", n_kv_heads * head_dim, 0.0f);
        add_q4(p + "attn.v.weight", n_kv_heads * head_dim, hidden);
        add_fp32(p + "attn.v.bias", n_kv_heads * head_dim, 0.0f);
        add_q4(p + "attn.o.weight", hidden, n_heads * head_dim);
        add_fp32(p + "ffn_norm.weight", hidden, 1.0f);
        add_q4(p + "ffn.gate.weight", inter, hidden);
        add_q4(p + "ffn.up.weight", inter, hidden);
        add_q4(p + "ffn.down.weight", hidden, inter);
    }

    const size_t header_size = 64;
    const size_t table_off = align_up(header_size + meta.size(), 8);
    std::vector<uint8_t> table;
    std::vector<size_t> rels;
    size_t rel = 0;
    for (const auto& r : recs) {
        rel = align_up(rel, 64);
        rels.push_back(rel);
        size_t start = table.size();
        size_t pad_name = align_up(r.name.size(), 8);
        table.resize(start + 64 + pad_name, 0);
        write_u32(table, start + 0, static_cast<uint32_t>(r.name.size()));
        write_u32(table, start + 4, static_cast<uint32_t>(r.dtype));
        write_u32(table, start + 8, static_cast<uint32_t>(r.shape.size()));
        for (size_t d = 0; d < r.shape.size(); ++d) {
            write_u64(table, start + 16 + d * 8, r.shape[d]);
        }
        write_u64(table, start + 48, rel);
        write_u64(table, start + 56, r.bytes.size());
        std::memcpy(table.data() + start + 64, r.name.data(), r.name.size());
        rel += r.bytes.size();
    }

    const size_t data_off = align_up(table_off + table.size(), 64);
    std::vector<uint8_t> buf(data_off + rel, 0);
    const uint8_t magic[8] = {'L', 'L', 'M', 'P', 'K', 0, 0, 0};
    std::memcpy(buf.data(), magic, 8);
    write_u32(buf, 8, 1);
    write_u32(buf, 12, 2);
    write_u64(buf, 16, meta.size());
    write_u64(buf, 24, recs.size());
    write_u64(buf, 32, table_off);
    write_u64(buf, 40, data_off);
    std::memcpy(buf.data() + header_size, meta.data(), meta.size());
    std::memcpy(buf.data() + table_off, table.data(), table.size());
    for (size_t i = 0; i < recs.size(); ++i) {
        std::memcpy(buf.data() + data_off + rels[i], recs[i].bytes.data(), recs[i].bytes.size());
    }

    std::string path = "/tmp/test_zero_alloc_" + std::to_string(::getpid()) + ".llmpk";
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    ofs.close();
    return path;
}

TEST(ZeroAllocTest, DecodeLoopPerformsZeroHeapAllocations) {
    std::string path = build_tiny_int4_llmpk();

    llm_config cfg{};
    cfg.model_path = path.c_str();
    cfg.n_threads = 2;
    cfg.max_ctx = 64;
    cfg.backend = LLM_BACKEND_CPU;

    Session session;
    ASSERT_TRUE(session.init(cfg).ok());

    const std::vector<int32_t> prompt = {1, 2, 3, 4};
    llm_params greedy{};
    greedy.max_new_tokens = 12;
    greedy.temperature = 0.0f;
    greedy.repetition_penalty = 1.0f;

    auto noop_cb = [](const char*, size_t, void*) -> int { return 0; };

    // Warm up once before measuring, then assert strictly ZERO allocations across generate_tokens!
    ASSERT_TRUE(session.generate_tokens(prompt, greedy, noop_cb, nullptr, nullptr).ok());

    g_alloc_count.store(0, std::memory_order_seq_cst);
    g_track_allocs.store(true, std::memory_order_seq_cst);
    Status st_greedy = session.generate_tokens(prompt, greedy, noop_cb, nullptr, nullptr);
    g_track_allocs.store(false, std::memory_order_seq_cst);
    uint64_t greedy_allocs = g_alloc_count.load(std::memory_order_seq_cst);

    ASSERT_TRUE(st_greedy.ok()) << st_greedy.message;
    EXPECT_EQ(greedy_allocs, 0u) << "Greedy decode performed heap allocations!";

    // Also verify non-greedy sampling (temperature + top-k + top-p + repetition penalty) = 0 allocs!
    llm_params sample{};
    sample.max_new_tokens = 12;
    sample.temperature = 0.8f;
    sample.top_k = 8;
    sample.top_p = 0.9f;
    sample.repetition_penalty = 1.15f;
    sample.seed = 42;

    g_alloc_count.store(0, std::memory_order_seq_cst);
    g_track_allocs.store(true, std::memory_order_seq_cst);
    Status st_sample = session.generate_tokens(prompt, sample, noop_cb, nullptr, nullptr);
    g_track_allocs.store(false, std::memory_order_seq_cst);
    uint64_t sample_allocs = g_alloc_count.load(std::memory_order_seq_cst);

    ASSERT_TRUE(st_sample.ok()) << st_sample.message;
    EXPECT_EQ(sample_allocs, 0u) << "Sampling decode performed heap allocations!";

    std::remove(path.c_str());
}

}  // namespace
}  // namespace llm
