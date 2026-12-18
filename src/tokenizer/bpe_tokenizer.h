#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace llm {

enum class NormalizerKind {
    None = 0,
    NFC = 1,
};

enum class PreTokenizerKind {
    Qwen2 = 0,   // \p{N} single digits
    Llama3 = 1,  // \p{N}{1,3}
    Gpt2 = 2,    // GPT-2 style
};

// Byte-level BPE tokenizer (supports Qwen2/2.5/3, Llama 3.x, SmolLM, GPT-2).
class ByteBpeTokenizer final : public Tokenizer {
public:
    Status init_from_json(const JsonValue& json);

    std::vector<int32_t> encode(std::string_view text, bool add_bos = false) const override;
    std::string decode(const std::vector<int32_t>& ids,
                       bool skip_special_tokens = false) const override;
    bool token_to_bytes(int32_t id,
                        bool skip_special_tokens,
                        std::string* out_bytes) const override;

    bool is_special_token(int32_t id) const override;
    bool is_eos_token(int32_t id) const override;
    int32_t bos_token_id() const override { return bos_token_id_; }
    const std::vector<int32_t>& eos_token_ids() const override { return eos_token_ids_; }
    int32_t vocab_size() const override { return static_cast<int32_t>(id_to_bytes_.size()); }

private:
    struct AddedToken {
        int32_t id = -1;
        std::string content;
        bool special = false;
        bool lstrip = false;
        bool rstrip = false;
        bool single_word = false;
        bool normalized = false;
    };

    struct TrieNode {
        std::vector<std::pair<uint8_t, int32_t>> children;
        int32_t added_idx = -1;
    };

    void init_byte_tables();
    void build_added_trie();
    void encode_segment(std::string_view seg, std::vector<int32_t>& out) const;
    void pretokenize(std::string_view text, std::vector<std::string_view>& chunks) const;
    void bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const;

    NormalizerKind normalizer_ = NormalizerKind::None;
    PreTokenizerKind pre_tokenizer_ = PreTokenizerKind::Qwen2;
    bool add_bos_token_ = false;
    int32_t bos_token_id_ = -1;
    std::vector<int32_t> eos_token_ids_;

    // Byte <-> GPT-2 unicode symbol tables
    std::array<int32_t, 256> byte_to_token_id_{};
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

    // Token ID -> raw decoded bytes (for fast detokenization)
    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t> id_valid_;
    std::unordered_set<int32_t> special_ids_;

    // Token string -> ID (only needed during loading / fallback)
    std::unordered_map<std::string, int32_t> token_to_id_;

    // Merge pair (left_id << 32 | right_id) -> (rank, merged_id)
    struct MergeResult {
        uint32_t rank;
        int32_t merged_id;
    };
    std::unordered_map<uint64_t, MergeResult> merges_;

    // Added tokens and byte-level trie for O(N) leftmost-longest matching
    std::vector<AddedToken> added_tokens_;
    std::vector<TrieNode> added_trie_;
};

}  // namespace llm
