#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "model/arch_registry.h"
#include "model/decoder.h"
#include "model/weights_loader.h"
#include "runtime/arena.h"
#include "runtime/kv_cache.h"
#include "runtime/sampler.h"
#include "runtime/session.h"

namespace llm {
namespace {

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

struct TensorRec {
    std::string name;
    DType dtype;
    std::vector<uint64_t> shape;
    std::vector<float> values;
};

void write_u32(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
    std::memcpy(buf.data() + off, &v, 4);
}
void write_u64(std::vector<uint8_t>& buf, size_t off, uint64_t v) {
    std::memcpy(buf.data() + off, &v, 8);
}

std::vector<float> deterministic_weights(size_t n, uint32_t seed, float scale = 0.2f) {
    std::vector<float> out(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        float u = static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
        out[i] = u * scale;
    }
    return out;
}

std::string create_tiny_qwen2_llmpk() {
    const int32_t vocab = 16;
    const int32_t hidden = 8;
    const int32_t n_layers = 2;
    const int32_t n_heads = 2;
    const int32_t n_kv_heads = 1;
    const int32_t head_dim = 4;
    const int32_t inter = 12;

    std::string meta = R"({
        "arch_spec": {
            "model_type": "qwen2",
            "vocab_size": 16,
            "hidden_size": 8,
            "n_layers": 2,
            "max_position_embeddings": 128,
            "norm_type": "rmsnorm",
            "norm_eps": 1e-6,
            "n_heads": 2,
            "n_kv_heads": 1,
            "head_dim": 4,
            "qkv_bias": true,
            "o_bias": false,
            "rope_layout": "neox",
            "rope_theta_global": 10000.0,
            "ffn_kind": "swiglu",
            "ffn_activation": "silu",
            "intermediate_size": 12,
            "tie_word_embeddings": true,
            "eos_token_ids": [15]
        },
        "tokenizer": {
            "type": "byte_bpe",
            "pre_tokenizer": "qwen2",
            "normalize_nfc": false,
            "vocab": ["t0","t1","t2","t3","t4","t5","t6","t7","t8","t9","t10","t11","t12","t13","t14","t15"],
            "merges": [],
            "added_tokens": [],
            "bos_token_id": -1,
            "eos_token_ids": [15]
        }
    })";

    std::vector<TensorRec> recs;
    uint32_t seed = 42;
    auto add = [&](const std::string& name, std::vector<uint64_t> shape, float scale = 0.2f) {
        size_t n = 1;
        for (uint64_t d : shape) n *= static_cast<size_t>(d);
        recs.push_back({name, DType::FP32, shape, deterministic_weights(n, seed++, scale)});
    };

    add("tok_emb.weight", {vocab, hidden}, 0.5f);
    add("final_norm.weight", {hidden}, 1.0f);
    for (int32_t l = 0; l < n_layers; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        add(p + "attn_norm.weight", {hidden}, 1.0f);
        add(p + "attn.q.weight", {n_heads * head_dim, hidden});
        add(p + "attn.q.bias", {n_heads * head_dim}, 0.05f);
        add(p + "attn.k.weight", {n_kv_heads * head_dim, hidden});
        add(p + "attn.k.bias", {n_kv_heads * head_dim}, 0.05f);
        add(p + "attn.v.weight", {n_kv_heads * head_dim, hidden});
        add(p + "attn.v.bias", {n_kv_heads * head_dim}, 0.05f);
        add(p + "attn.o.weight", {hidden, n_heads * head_dim});
        add(p + "ffn_norm.weight", {hidden}, 1.0f);
        add(p + "ffn.gate.weight", {inter, hidden});
        add(p + "ffn.up.weight", {inter, hidden});
        add(p + "ffn.down.weight", {hidden, inter});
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
        size_t nbytes = r.values.size() * sizeof(float);
        write_u64(table, start + 48, rel);
        write_u64(table, start + 56, nbytes);
        std::memcpy(table.data() + start + 64, r.name.data(), r.name.size());
        rel += nbytes;
    }

    const size_t data_off = align_up(table_off + table.size(), 64);
    std::vector<uint8_t> buf(data_off + rel, 0);
    const uint8_t magic[8] = {'L', 'L', 'M', 'P', 'K', 0, 0, 0};
    std::memcpy(buf.data(), magic, 8);
    write_u32(buf, 8, 1);
    write_u32(buf, 12, 1);
    write_u64(buf, 16, meta.size());
    write_u64(buf, 24, recs.size());
    write_u64(buf, 32, table_off);
    write_u64(buf, 40, data_off);
    std::memcpy(buf.data() + header_size, meta.data(), meta.size());
    std::memcpy(buf.data() + table_off, table.data(), table.size());
    for (size_t i = 0; i < recs.size(); ++i) {
        std::memcpy(buf.data() + data_off + rels[i], recs[i].values.data(),
                    recs[i].values.size() * sizeof(float));
    }

    std::string path = "/tmp/test_tiny_qwen2_" + std::to_string(::getpid()) + ".llmpk";
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    ofs.close();
    return path;
}

TEST(DecoderTest, PrefillMatchesIncrementalDecodeExactKvCache) {
    std::string path = create_tiny_qwen2_llmpk();
    WeightsLoader weights;
    ASSERT_TRUE(weights.open(path).ok());

    ArchSpec spec;
    ASSERT_TRUE(arch_spec_from_json(*weights.metadata().find("arch_spec"), &spec).ok());

    Decoder decoder;
    ASSERT_TRUE(decoder.init(spec, weights).ok());

    KvCache kv_full, kv_step;
    ASSERT_TRUE(kv_full.init(spec.n_layers, 32, spec.n_kv_heads, spec.head_dim));
    ASSERT_TRUE(kv_step.init(spec.n_layers, 32, spec.n_kv_heads, spec.head_dim));

    Arena arena;
    ASSERT_TRUE(arena.init(decoder.required_arena_bytes(8, 32)));

    const int32_t tokens[5] = {1, 4, 9, 2, 7};
    std::vector<float> logits_full(spec.vocab_size, 0.0f);
    int hook_calls = 0;
    auto hook = [](int32_t, const float*, int32_t, int32_t, void* user) {
        ++(*static_cast<int*>(user));
    };
    ASSERT_TRUE(decoder.forward(tokens, 5, 0, &kv_full, &arena, logits_full.data(), hook,
                                &hook_calls)
                    .ok());
    // Hook called for emb (-1), layer 0, layer 1, final_norm (2) => 4 calls
    EXPECT_EQ(hook_calls, 4);

    // Step-by-step incremental forward must produce identical final-position logits
    std::vector<float> logits_step(spec.vocab_size, 0.0f);
    for (int32_t pos = 0; pos < 5; ++pos) {
        ASSERT_TRUE(
            decoder.forward(&tokens[pos], 1, pos, &kv_step, &arena, logits_step.data()).ok());
    }

    for (int32_t i = 0; i < spec.vocab_size; ++i) {
        EXPECT_NEAR(logits_full[i], logits_step[i], 1e-5f) << "mismatch at vocab index " << i;
    }

    weights.close();
    std::remove(path.c_str());
}

TEST(DecoderTest, SamplerGreedyAndRepetitionPenalty) {
    Sampler sampler(12345);
    std::vector<float> logits = {0.1f, 2.5f, 1.8f, -0.5f};

    llm_params p{};
    p.temperature = 0.0f;
    p.repetition_penalty = 1.0f;
    EXPECT_EQ(sampler.sample(logits.data(), 4, p, {}), 1);

    // Repetition penalty penalizes token 1 (2.5 / 2.0 = 1.25 < 1.8) -> chooses token 2
    p.repetition_penalty = 2.0f;
    EXPECT_EQ(sampler.sample(logits.data(), 4, p, {1}), 2);

    // Stochastic top-k / top-p deterministic under fixed seed
    p.temperature = 0.8f;
    p.top_k = 2;
    p.top_p = 0.9f;
    p.repetition_penalty = 1.0f;
    sampler.reset(999);
    int32_t s1 = sampler.sample(logits.data(), 4, p, {});
    sampler.reset(999);
    int32_t s2 = sampler.sample(logits.data(), 4, p, {});
    EXPECT_EQ(s1, s2);
    EXPECT_TRUE(s1 == 1 || s1 == 2);
}

TEST(DecoderTest, SessionKvPrefixCachingMatchesColdPrefill) {
    std::string path = create_tiny_qwen2_llmpk();

    llm_config cfg{};
    cfg.model_path = path.c_str();
    cfg.n_threads = 2;
    cfg.max_ctx = 128;
    cfg.backend = LLM_BACKEND_CPU;

    Session cached_sess;
    ASSERT_TRUE(cached_sess.init(cfg).ok());

    llm_params p{};
    p.max_new_tokens = 6;
    p.temperature = 0.0f;
    p.repetition_penalty = 1.0f;

    std::vector<int32_t> turn1_prompt = {1, 4, 9, 2, 7};
    std::vector<int32_t> turn1_gen;
    ASSERT_TRUE(cached_sess.generate_tokens(turn1_prompt, p, nullptr, nullptr, &turn1_gen).ok());

    // Turn 2 extends turn 1 prompt + generated tokens + new user suffix (reuses KV prefix!)
    std::vector<int32_t> turn2_prompt = turn1_prompt;
    turn2_prompt.insert(turn2_prompt.end(), turn1_gen.begin(), turn1_gen.end());
    turn2_prompt.push_back(3);
    turn2_prompt.push_back(5);

    std::vector<int32_t> turn2_gen_cached;
    ASSERT_TRUE(
        cached_sess.generate_tokens(turn2_prompt, p, nullptr, nullptr, &turn2_gen_cached).ok());

    // Cold session runs turn2_prompt from scratch
    Session cold_sess;
    ASSERT_TRUE(cold_sess.init(cfg).ok());
    std::vector<int32_t> turn2_gen_cold;
    ASSERT_TRUE(cold_sess.generate_tokens(turn2_prompt, p, nullptr, nullptr, &turn2_gen_cold).ok());

    EXPECT_EQ(turn2_gen_cached, turn2_gen_cold);
    std::remove(path.c_str());
}

#if defined(LLM_HAS_VULKAN)
TEST(DecoderTest, VulkanMatchesCpuRefMultiTileAndIncremental) {
    std::string path = create_tiny_qwen2_llmpk();

    llm_config vk_cfg{};
    vk_cfg.model_path = path.c_str();
    vk_cfg.max_ctx = 128;
    vk_cfg.backend = LLM_BACKEND_VULKAN;

    Session vk_sess;
    Status vk_st = vk_sess.init(vk_cfg);
    if (!vk_st.ok()) {
        std::remove(path.c_str());
        GTEST_SKIP() << "Vulkan device unavailable: " << vk_st.message;
    }

    llm_config ref_cfg{};
    ref_cfg.model_path = path.c_str();
    ref_cfg.max_ctx = 128;
    ref_cfg.backend = LLM_BACKEND_CPU_REF;
    Session ref_sess;
    ASSERT_TRUE(ref_sess.init(ref_cfg).ok());

    // 75 tokens exercises 2 full 64-position FlashAttention tiles (p0=0 and p0=64)
    std::vector<int32_t> long_prompt(75);
    for (size_t i = 0; i < long_prompt.size(); ++i) {
        long_prompt[i] = static_cast<int32_t>((i * 5 + 1) % 14);
    }

    std::vector<float> logits_ref, logits_vk;
    ASSERT_TRUE(ref_sess.forward_prefill(long_prompt, &logits_ref).ok());
    ASSERT_TRUE(vk_sess.forward_prefill(long_prompt, &logits_vk).ok());
    ASSERT_EQ(logits_ref.size(), logits_vk.size());
    for (size_t i = 0; i < logits_ref.size(); ++i) {
        EXPECT_NEAR(logits_vk[i], logits_ref[i], 5e-3f) << "multi-tile prefill mismatch at " << i;
    }

    // Incremental decode step at pos=75 (still multi-tile)
    std::vector<float> step_ref(logits_ref.size()), step_vk(logits_vk.size());
    ASSERT_TRUE(ref_sess.decode_one_token(6, 75, step_ref.data()).ok());
    ASSERT_TRUE(vk_sess.decode_one_token(6, 75, step_vk.data()).ok());
    for (size_t i = 0; i < step_ref.size(); ++i) {
        EXPECT_NEAR(step_vk[i], step_ref[i], 5e-3f) << "multi-tile decode mismatch at " << i;
    }

    // Also verify KV prefix caching on Vulkan matches cold CPU_REF
    llm_params p{};
    p.max_new_tokens = 5;
    p.temperature = 0.0f;
    p.repetition_penalty = 1.0f;
    std::vector<int32_t> ext_prompt = long_prompt;
    ext_prompt.push_back(6);
    ext_prompt.push_back(8);
    std::vector<int32_t> gen_vk, gen_ref;
    ASSERT_TRUE(vk_sess.generate_tokens(ext_prompt, p, nullptr, nullptr, &gen_vk).ok());
    ASSERT_TRUE(ref_sess.generate_tokens(ext_prompt, p, nullptr, nullptr, &gen_ref).ok());
    EXPECT_EQ(gen_vk, gen_ref);

    std::remove(path.c_str());
}
#endif

}  // namespace
}  // namespace llm
