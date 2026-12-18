#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "util/json.h"
#include "util/status.h"

namespace llm {

// Pluggable tokenizer interface (Byte-level BPE first; SentencePiece later).
class Tokenizer {
public:
    virtual ~Tokenizer() = default;

    // Encode UTF-8 text to token IDs.
    // If add_bos is true and tokenizer configures a BOS token, prepends BOS.
    virtual std::vector<int32_t> encode(std::string_view text, bool add_bos = false) const = 0;

    // Decode a sequence of token IDs to UTF-8 text.
    virtual std::string decode(const std::vector<int32_t>& ids,
                               bool skip_special_tokens = false) const = 0;

    // Decode a single token ID to raw bytes (may be an incomplete UTF-8 fragment).
    // Returns false if token_id is invalid or skipped as special.
    virtual bool token_to_bytes(int32_t id,
                                bool skip_special_tokens,
                                std::string* out_bytes) const = 0;

    virtual bool is_special_token(int32_t id) const = 0;
    virtual bool is_eos_token(int32_t id) const = 0;
    virtual int32_t bos_token_id() const = 0;
    virtual const std::vector<int32_t>& eos_token_ids() const = 0;
    virtual int32_t vocab_size() const = 0;
};

// Streaming UTF-8 detokenizer wrapper. Buffers incomplete multi-byte UTF-8
// sequences across token boundaries and NEVER emits partial or invalid UTF-8.
class StreamingDetokenizer {
public:
    explicit StreamingDetokenizer(const Tokenizer* tokenizer = nullptr,
                                  bool skip_special_tokens = true)
        : tokenizer_(tokenizer), skip_special_(skip_special_tokens) {}

    void init(const Tokenizer* tokenizer, bool skip_special_tokens = true) {
        tokenizer_ = tokenizer;
        skip_special_ = skip_special_tokens;
        pending_.reserve(256);
        raw_scratch_.reserve(256);
        pending_.clear();
        raw_scratch_.clear();
    }

    void reset() { pending_.clear(); }

    // Push next generated token ID; returns zero or more complete valid UTF-8 characters.
    std::string push(int32_t token_id);

    // Zero-allocation variant for the decode loop: writes into pre-reserved *out.
    void push_into(int32_t token_id, std::string* out);

    // Flush any trailing incomplete UTF-8 bytes at end of stream (emits U+FFFD if incomplete).
    std::string flush();

    // Zero-allocation variant of flush().
    void flush_into(std::string* out);

private:
    void drain_complete_utf8_into(bool flush_incomplete, std::string* out);

    const Tokenizer* tokenizer_ = nullptr;
    bool skip_special_ = true;
    std::string pending_;
    std::string raw_scratch_;
};

// Factory constructing the appropriate Tokenizer implementation from .llmpk metadata["tokenizer"].
Status create_tokenizer_from_json(const JsonValue& json, std::unique_ptr<Tokenizer>* out);

}  // namespace llm
