#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "tokenizer/chat_template.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/unicode_nfc.h"
#include "util/json.h"

namespace llm {
namespace {

TEST(TokenizerTest, UnicodeNfcAndUtf8Validation) {
    // NFD 'e' + U+0301 combining acute accent -> NFC U+00E9 ('é')
    std::string nfd = "caf\x65\xCC\x81";
    std::string nfc = unicode::normalize_nfc(nfd);
    EXPECT_EQ(nfc, "caf\xC3\xA9");

    // Hangul Jamo L + V -> composed Hangul syllable U+AC00 ('가')
    std::string jamo = "\xE1\x84\x80\xE1\x85\xA1";
    EXPECT_EQ(unicode::normalize_nfc(jamo), "\xEA\xB0\x80");

    // Valid and invalid UTF-8 checks
    EXPECT_TRUE(unicode::is_valid_utf8("Hello \xF0\x9F\x9A\x80 \xE4\xB8\x96\xE7\x95\x8C"));
    EXPECT_FALSE(unicode::is_valid_utf8("\xF0\x9F"));  // truncated 4-byte emoji
    EXPECT_FALSE(unicode::is_valid_utf8("\xFF\xFE"));
}

TEST(TokenizerTest, ByteBpeEncodeDecodeAndStreamingUtf8) {
    // Minimal byte-level BPE metadata with 256 byte tokens + merged token + special token.
    // GPT-2 byte-to-unicode mapping maps bytes 0..32 to U+0100..U+0120, '!'..'~' to themselves,
    // 0xF0 -> U+0124? Let's test ASCII + multi-byte UTF-8 directly via byte-level vocab!
    // Build complete 256-entry GPT-2 byte alphabet in JSON so any UTF-8 byte sequence encodes cleanly.
    std::vector<uint32_t> byte_to_cp(256, 0);
    std::vector<bool> direct(256, false);
    for (int b = 33; b <= 126; ++b) { byte_to_cp[b] = static_cast<uint32_t>(b); direct[b] = true; }
    for (int b = 161; b <= 172; ++b) { byte_to_cp[b] = static_cast<uint32_t>(b); direct[b] = true; }
    for (int b = 174; b <= 255; ++b) { byte_to_cp[b] = static_cast<uint32_t>(b); direct[b] = true; }
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        if (!direct[b]) byte_to_cp[b] = extra++;
    }

    auto escape_json_str = [](const std::string& s) {
        std::string out = "\"";
        for (unsigned char c : s) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else out.push_back(static_cast<char>(c));
        }
        out += "\"";
        return out;
    };

    std::string vocab_json = "[";
    for (int b = 0; b < 256; ++b) {
        if (b > 0) vocab_json += ",";
        std::string sym;
        unicode::append_utf8(sym, byte_to_cp[b]);
        vocab_json += escape_json_str(sym);
    }
    // Token 256: "he", Token 257: "llo", Token 258: "hello", Token 259: "<|im_end|>"
    vocab_json += ",\"he\",\"ll\",\"llo\",\"hello\",\"<|im_end|>\"]";

    std::string meta_str = R"({
        "type": "byte_bpe",
        "pre_tokenizer": "qwen2",
        "normalize_nfc": true,
        "vocab": )" + vocab_json + R"(,
        "merges": ["h e", "l l", "ll o", "he llo"],
        "added_tokens": [
            {"id": 260, "content": "<|im_end|>", "special": true}
        ],
        "bos_token_id": -1,
        "eos_token_ids": [260]
    })";

    JsonValue tok_json;
    ASSERT_TRUE(parse_json(meta_str, &tok_json).ok());
    std::unique_ptr<Tokenizer> tok;
    Status st = create_tokenizer_from_json(tok_json, &tok);
    ASSERT_TRUE(st.ok()) << st.message;

    // "hello<|im_end|>" -> merged token 259 ("hello") + special token 260 ("<|im_end|>")
    auto ids = tok->encode("hello<|im_end|>", false);
    ASSERT_EQ(ids.size(), 2u);
    EXPECT_EQ(ids[0], 259);
    EXPECT_EQ(ids[1], 260);
    EXPECT_TRUE(tok->is_eos_token(260));

    // Streaming detokenizer with 4-byte emoji split across 4 single-byte tokens:
    // 🚀 = F0 9F 9A 80
    std::string emoji = "\xF0\x9F\x9A\x80";
    auto emoji_ids = tok->encode(emoji, false);
    ASSERT_EQ(emoji_ids.size(), 4u);

    StreamingDetokenizer detok(tok.get(), true);
    std::string rebuilt;
    for (size_t i = 0; i < emoji_ids.size(); ++i) {
        std::string chunk = detok.push(emoji_ids[i]);
        EXPECT_TRUE(unicode::is_valid_utf8(chunk));
        if (i < 3) {
            EXPECT_TRUE(chunk.empty());  // must NOT emit partial UTF-8
        } else {
            EXPECT_EQ(chunk, emoji);
        }
        rebuilt += chunk;
    }
    rebuilt += detok.flush();
    EXPECT_EQ(rebuilt, emoji);
}

TEST(TokenizerTest, StructuredChatTemplateMatchesChatMl) {
    const char* tpl_json = R"({
        "format": "chatml",
        "prepend_bos": false,
        "bos_prefix": "",
        "always_add_system": true,
        "default_system_prompt": "You are a helpful assistant.",
        "roles": {
            "system": {"prefix": "<|im_start|>system\n", "suffix": "<|im_end|>\n"},
            "user": {"prefix": "<|im_start|>user\n", "suffix": "<|im_end|>\n"},
            "assistant": {"prefix": "<|im_start|>assistant\n", "suffix": "<|im_end|>\n"}
        },
        "generation_prompt": "<|im_start|>assistant\n"
    })";
    JsonValue j;
    ASSERT_TRUE(parse_json(tpl_json, &j).ok());

    ChatTemplate tpl;
    ASSERT_TRUE(tpl.init_from_json(j).ok());

    std::string rendered;
    ASSERT_TRUE(tpl.format_json(R"([{"role":"user","content":"Hi"}])", true, &rendered).ok());
    EXPECT_EQ(rendered,
              "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
              "<|im_start|>user\nHi<|im_end|>\n"
              "<|im_start|>assistant\n");
}

}  // namespace
}  // namespace llm
