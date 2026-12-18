#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace llm {
namespace unicode {

void append_utf8(std::string& out, uint32_t cp);

// Decode UTF-8 string into Unicode codepoints (invalid bytes map to U+FFFD).
std::vector<uint32_t> utf8_to_codepoints(std::string_view text);

// Encode codepoints to UTF-8 string.
std::string codepoints_to_utf8(const std::vector<uint32_t>& cps);

bool is_letter(uint32_t cp);      // \p{L}
bool is_number(uint32_t cp);      // \p{N}
bool is_whitespace(uint32_t cp);  // \s (Unicode White_Space)

// Unicode Normalization Form C (NFC) on UTF-8 input.
std::string normalize_nfc(std::string_view text);

// Validate whether a byte sequence is completely valid UTF-8 (RFC 3629).
bool is_valid_utf8(std::string_view text);

}  // namespace unicode
}  // namespace llm
