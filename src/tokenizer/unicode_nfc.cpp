#include "tokenizer/unicode_nfc.h"

#include <algorithm>
#include <cstddef>

namespace llm {
namespace unicode {

namespace {

#include "tokenizer/unicode_tables.inc"

constexpr size_t kNumLetterRanges = sizeof(kLetterRanges) / sizeof(kLetterRanges[0]);
constexpr size_t kNumNumberRanges = sizeof(kNumberRanges) / sizeof(kNumberRanges[0]);
constexpr size_t kNumWhitespaceCps = sizeof(kWhitespaceCps) / sizeof(kWhitespaceCps[0]);
constexpr size_t kNumCccEntries = sizeof(kCccEntries) / sizeof(kCccEntries[0]);
constexpr size_t kNumDecompEntries = sizeof(kDecompEntries) / sizeof(kDecompEntries[0]);
constexpr size_t kNumCompEntries = sizeof(kCompEntries) / sizeof(kCompEntries[0]);

// Hangul syllable algorithmic constants (Unicode Standard §3.12)
constexpr uint32_t kHangulSBase = 0xAC00u;
constexpr uint32_t kHangulLBase = 0x1100u;
constexpr uint32_t kHangulVBase = 0x1161u;
constexpr uint32_t kHangulTBase = 0x11A7u;
constexpr uint32_t kHangulLCount = 19u;
constexpr uint32_t kHangulVCount = 21u;
constexpr uint32_t kHangulTCount = 28u;
constexpr uint32_t kHangulNCount = kHangulVCount * kHangulTCount;  // 588
constexpr uint32_t kHangulSCount = kHangulLCount * kHangulNCount;  // 11172

bool in_ranges(const CpRange* ranges, size_t n, uint32_t cp) {
    size_t lo = 0;
    size_t hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cp < ranges[mid].first) {
            hi = mid;
        } else if (cp > ranges[mid].last) {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    return false;
}

uint8_t get_ccc(uint32_t cp) {
    size_t lo = 0;
    size_t hi = kNumCccEntries;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cp < kCccEntries[mid].cp) {
            hi = mid;
        } else if (cp > kCccEntries[mid].cp) {
            lo = mid + 1;
        } else {
            return kCccEntries[mid].ccc;
        }
    }
    return 0;
}

const DecompEntry* find_decomp(uint32_t cp) {
    size_t lo = 0;
    size_t hi = kNumDecompEntries;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cp < kDecompEntries[mid].cp) {
            hi = mid;
        } else if (cp > kDecompEntries[mid].cp) {
            lo = mid + 1;
        } else {
            return &kDecompEntries[mid];
        }
    }
    return nullptr;
}

uint32_t find_primary_composite(uint32_t a, uint32_t b) {
    // Hangul L + V -> LV
    if (a >= kHangulLBase && a < kHangulLBase + kHangulLCount &&
        b >= kHangulVBase && b < kHangulVBase + kHangulVCount) {
        uint32_t l_idx = a - kHangulLBase;
        uint32_t v_idx = b - kHangulVBase;
        return kHangulSBase + (l_idx * kHangulVCount + v_idx) * kHangulTCount;
    }
    // Hangul LV + T -> LVT
    if (a >= kHangulSBase && a < kHangulSBase + kHangulSCount &&
        ((a - kHangulSBase) % kHangulTCount) == 0 &&
        b > kHangulTBase && b < kHangulTBase + kHangulTCount) {
        return a + (b - kHangulTBase);
    }

    uint64_t key = (static_cast<uint64_t>(a) << 32) | b;
    size_t lo = 0;
    size_t hi = kNumCompEntries;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (key < kCompEntries[mid].key) {
            hi = mid;
        } else if (key > kCompEntries[mid].key) {
            lo = mid + 1;
        } else {
            return kCompEntries[mid].composite;
        }
    }
    return 0;
}

void decompose_recursive(uint32_t cp, std::vector<uint32_t>& out) {
    if (cp >= kHangulSBase && cp < kHangulSBase + kHangulSCount) {
        uint32_t s_idx = cp - kHangulSBase;
        uint32_t l = kHangulLBase + s_idx / kHangulNCount;
        uint32_t v = kHangulVBase + (s_idx % kHangulNCount) / kHangulTCount;
        uint32_t t = kHangulTBase + s_idx % kHangulTCount;
        out.push_back(l);
        out.push_back(v);
        if (t != kHangulTBase) out.push_back(t);
        return;
    }
    const DecompEntry* e = find_decomp(cp);
    if (!e) {
        out.push_back(cp);
        return;
    }
    decompose_recursive(e->d0, out);
    if (e->d1 != 0) {
        decompose_recursive(e->d1, out);
    }
}

}  // namespace

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        // Replacement character U+FFFD
        out.append("\xEF\xBF\xBD", 3);
    }
}

std::vector<uint32_t> utf8_to_codepoints(std::string_view text) {
    std::vector<uint32_t> cps;
    cps.reserve(text.size());
    const auto* s = reinterpret_cast<const uint8_t*>(text.data());
    const size_t n = text.size();
    size_t i = 0;

    while (i < n) {
        uint8_t c0 = s[i];
        if (c0 < 0x80u) {
            cps.push_back(c0);
            ++i;
        } else if (c0 >= 0xC2u && c0 <= 0xDFu) {
            if (i + 1 < n && (s[i + 1] & 0xC0u) == 0x80u) {
                uint32_t cp = ((static_cast<uint32_t>(c0) & 0x1Fu) << 6) |
                              (static_cast<uint32_t>(s[i + 1]) & 0x3Fu);
                cps.push_back(cp);
                i += 2;
            } else {
                cps.push_back(0xFFFDu);
                ++i;
            }
        } else if (c0 >= 0xE0u && c0 <= 0xEFu) {
            if (i + 2 < n && (s[i + 1] & 0xC0u) == 0x80u && (s[i + 2] & 0xC0u) == 0x80u) {
                uint32_t cp = ((static_cast<uint32_t>(c0) & 0x0Fu) << 12) |
                              ((static_cast<uint32_t>(s[i + 1]) & 0x3Fu) << 6) |
                              (static_cast<uint32_t>(s[i + 2]) & 0x3Fu);
                if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                    cps.push_back(cp);
                    i += 3;
                    continue;
                }
            }
            cps.push_back(0xFFFDu);
            ++i;
        } else if (c0 >= 0xF0u && c0 <= 0xF4u) {
            if (i + 3 < n && (s[i + 1] & 0xC0u) == 0x80u && (s[i + 2] & 0xC0u) == 0x80u &&
                (s[i + 3] & 0xC0u) == 0x80u) {
                uint32_t cp = ((static_cast<uint32_t>(c0) & 0x07u) << 18) |
                              ((static_cast<uint32_t>(s[i + 1]) & 0x3Fu) << 12) |
                              ((static_cast<uint32_t>(s[i + 2]) & 0x3Fu) << 6) |
                              (static_cast<uint32_t>(s[i + 3]) & 0x3Fu);
                if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                    cps.push_back(cp);
                    i += 4;
                    continue;
                }
            }
            cps.push_back(0xFFFDu);
            ++i;
        } else {
            cps.push_back(0xFFFDu);
            ++i;
        }
    }
    return cps;
}

std::string codepoints_to_utf8(const std::vector<uint32_t>& cps) {
    std::string out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) {
        append_utf8(out, cp);
    }
    return out;
}

bool is_letter(uint32_t cp) {
    if (cp < 0x80u) {
        return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    }
    return in_ranges(kLetterRanges, kNumLetterRanges, cp);
}

bool is_number(uint32_t cp) {
    if (cp < 0x80u) {
        return cp >= '0' && cp <= '9';
    }
    return in_ranges(kNumberRanges, kNumNumberRanges, cp);
}

bool is_whitespace(uint32_t cp) {
    if (cp < 0x80u) {
        return cp == ' ' || (cp >= 0x09u && cp <= 0x0Du);
    }
    return std::binary_search(kWhitespaceCps, kWhitespaceCps + kNumWhitespaceCps, cp);
}

std::string normalize_nfc(std::string_view text) {
    // Fast path: pure ASCII is always already in NFC.
    bool all_ascii = true;
    for (unsigned char c : text) {
        if (c >= 0x80u) {
            all_ascii = false;
            break;
        }
    }
    if (all_ascii) {
        return std::string(text);
    }

    std::vector<uint32_t> cps = utf8_to_codepoints(text);
    if (cps.empty()) return {};

    // 1. Canonical Decomposition (NFD)
    std::vector<uint32_t> buf;
    buf.reserve(cps.size() * 2);
    for (uint32_t cp : cps) {
        decompose_recursive(cp, buf);
    }

    // 2. Canonical Ordering Algorithm (stable sort of combining sequences by CCC)
    for (size_t i = 1; i < buf.size(); ++i) {
        uint8_t ccc = get_ccc(buf[i]);
        if (ccc == 0) continue;
        size_t j = i;
        while (j > 0) {
            uint8_t prev_ccc = get_ccc(buf[j - 1]);
            if (prev_ccc == 0 || prev_ccc <= ccc) break;
            std::swap(buf[j - 1], buf[j]);
            --j;
        }
    }

    // 3. Canonical Composition (NFC)
    size_t starter_idx = static_cast<size_t>(-1);
    uint8_t last_ccc = 0;
    size_t out_len = 0;

    for (size_t i = 0; i < buf.size(); ++i) {
        uint32_t cp = buf[i];
        uint8_t ccc = get_ccc(cp);

        if (starter_idx != static_cast<size_t>(-1) && (last_ccc < ccc || last_ccc == 0)) {
            uint32_t comp = find_primary_composite(buf[starter_idx], cp);
            if (comp != 0) {
                buf[starter_idx] = comp;
                continue;
            }
        }

        if (ccc == 0) {
            starter_idx = out_len;
            last_ccc = 0;
        } else {
            last_ccc = ccc;
        }
        buf[out_len++] = cp;
    }
    buf.resize(out_len);

    return codepoints_to_utf8(buf);
}

bool is_valid_utf8(std::string_view text) {
    const auto* s = reinterpret_cast<const uint8_t*>(text.data());
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        uint8_t c0 = s[i];
        if (c0 < 0x80u) {
            ++i;
        } else if (c0 >= 0xC2u && c0 <= 0xDFu) {
            if (i + 1 >= n || (s[i + 1] & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (c0 == 0xE0u) {
            if (i + 2 >= n || s[i + 1] < 0xA0u || s[i + 1] > 0xBFu ||
                (s[i + 2] & 0xC0u) != 0x80u) {
                return false;
            }
            i += 3;
        } else if ((c0 >= 0xE1u && c0 <= 0xECu) || (c0 >= 0xEEu && c0 <= 0xEFu)) {
            if (i + 2 >= n || (s[i + 1] & 0xC0u) != 0x80u || (s[i + 2] & 0xC0u) != 0x80u) {
                return false;
            }
            i += 3;
        } else if (c0 == 0xEDu) {
            if (i + 2 >= n || s[i + 1] < 0x80u || s[i + 1] > 0x9Fu ||
                (s[i + 2] & 0xC0u) != 0x80u) {
                return false;
            }
            i += 3;
        } else if (c0 == 0xF0u) {
            if (i + 3 >= n || s[i + 1] < 0x90u || s[i + 1] > 0xBFu ||
                (s[i + 2] & 0xC0u) != 0x80u || (s[i + 3] & 0xC0u) != 0x80u) {
                return false;
            }
            i += 4;
        } else if (c0 >= 0xF1u && c0 <= 0xF3u) {
            if (i + 3 >= n || (s[i + 1] & 0xC0u) != 0x80u || (s[i + 2] & 0xC0u) != 0x80u ||
                (s[i + 3] & 0xC0u) != 0x80u) {
                return false;
            }
            i += 4;
        } else if (c0 == 0xF4u) {
            if (i + 3 >= n || s[i + 1] < 0x80u || s[i + 1] > 0x8Fu ||
                (s[i + 2] & 0xC0u) != 0x80u || (s[i + 3] & 0xC0u) != 0x80u) {
                return false;
            }
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

}  // namespace unicode
}  // namespace llm
