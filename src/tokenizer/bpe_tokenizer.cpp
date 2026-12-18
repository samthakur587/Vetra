#include "tokenizer/bpe_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <utility>

#include "tokenizer/unicode_nfc.h"

namespace llm {

namespace {

// Determine expected UTF-8 sequence length from lead byte.
// Returns 0 if byte is not a valid UTF-8 lead byte.
int utf8_seq_len(uint8_t b0) {
    if (b0 < 0x80u) return 1;
    if (b0 >= 0xC2u && b0 <= 0xDFu) return 2;
    if (b0 >= 0xE0u && b0 <= 0xEFu) return 3;
    if (b0 >= 0xF0u && b0 <= 0xF4u) return 4;
    return 0;
}

// Check if byte `b` at position `pos` (1, 2, or 3) is valid for lead byte `b0`.
bool utf8_valid_cont(uint8_t b0, int pos, uint8_t b) {
    if (pos == 1) {
        if (b0 == 0xE0u) return b >= 0xA0u && b <= 0xBFu;
        if (b0 == 0xEDu) return b >= 0x80u && b <= 0x9Fu;
        if (b0 == 0xF0u) return b >= 0x90u && b <= 0xBFu;
        if (b0 == 0xF4u) return b >= 0x80u && b <= 0x8Fu;
    }
    return (b & 0xC0u) == 0x80u;
}

bool is_ascii_letter_ci(uint32_t cp, char lower) {
    return cp == static_cast<uint32_t>(lower) || cp == static_cast<uint32_t>(lower - 'a' + 'A');
}

// Match (?i:'s|'t|'re|'ve|'m|'ll|'d) at codepoint index i.
// Returns number of codepoints consumed (0 if no match).
size_t match_contraction_ci(const std::vector<uint32_t>& cps, size_t i) {
    const size_t n = cps.size();
    if (i + 1 >= n || cps[i] != '\'') return 0;
    uint32_t c1 = cps[i + 1];
    if (is_ascii_letter_ci(c1, 's') || is_ascii_letter_ci(c1, 't') ||
        is_ascii_letter_ci(c1, 'm') || is_ascii_letter_ci(c1, 'd')) {
        return 2;
    }
    if (i + 2 < n) {
        uint32_t c2 = cps[i + 2];
        if ((is_ascii_letter_ci(c1, 'r') && is_ascii_letter_ci(c2, 'e')) ||
            (is_ascii_letter_ci(c1, 'v') && is_ascii_letter_ci(c2, 'e')) ||
            (is_ascii_letter_ci(c1, 'l') && is_ascii_letter_ci(c2, 'l'))) {
            return 3;
        }
    }
    return 0;
}

bool is_word_char_ascii(uint8_t c) {
    return std::isalnum(c) != 0 || c == '_';
}

}  // namespace

std::string StreamingDetokenizer::push(int32_t token_id) {
    std::string out;
    push_into(token_id, &out);
    return out;
}

void StreamingDetokenizer::push_into(int32_t token_id, std::string* out) {
    out->clear();
    if (!tokenizer_) return;
    raw_scratch_.clear();
    if (!tokenizer_->token_to_bytes(token_id, skip_special_, &raw_scratch_)) {
        return;
    }
    pending_.append(raw_scratch_);
    drain_complete_utf8_into(false, out);
}

std::string StreamingDetokenizer::flush() {
    std::string out;
    flush_into(&out);
    return out;
}

void StreamingDetokenizer::flush_into(std::string* out) {
    out->clear();
    drain_complete_utf8_into(true, out);
}

void StreamingDetokenizer::drain_complete_utf8_into(bool flush_incomplete, std::string* out) {
    const auto* s = reinterpret_cast<const uint8_t*>(pending_.data());
    const size_t n = pending_.size();
    size_t i = 0;

    while (i < n) {
        uint8_t b0 = s[i];
        int expected = utf8_seq_len(b0);
        if (expected == 0) {
            // Invalid lead byte -> U+FFFD
            out->append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        if (expected == 1) {
            out->push_back(static_cast<char>(b0));
            ++i;
            continue;
        }

        // Validate available continuation bytes
        bool bad = false;
        int valid_prefix = 1;
        for (int k = 1; k < expected; ++k) {
            if (i + static_cast<size_t>(k) >= n) {
                break;
            }
            if (!utf8_valid_cont(b0, k, s[i + static_cast<size_t>(k)])) {
                bad = true;
                break;
            }
            ++valid_prefix;
        }

        if (bad) {
            // Maximal subpart of ill-formed sequence -> single U+FFFD
            out->append("\xEF\xBF\xBD", 3);
            i += static_cast<size_t>(valid_prefix);
            continue;
        }

        if (valid_prefix < expected) {
            // Valid but incomplete multi-byte UTF-8 sequence at end of buffer!
            if (flush_incomplete) {
                out->append("\xEF\xBF\xBD", 3);
                i = n;
            }
            break;
        }

        // Complete valid UTF-8 sequence
        out->append(pending_.data() + i, static_cast<size_t>(expected));
        i += static_cast<size_t>(expected);
    }

    pending_.erase(0, i);
}

void ByteBpeTokenizer::init_byte_tables() {
    // Exact GPT-2 bytes_to_unicode() bijection
    std::vector<uint32_t> bs;
    for (uint32_t b = 33; b <= 126; ++b) bs.push_back(b);
    for (uint32_t b = 161; b <= 172; ++b) bs.push_back(b);
    for (uint32_t b = 174; b <= 255; ++b) bs.push_back(b);

    std::array<bool, 256> direct{};
    for (uint32_t b : bs) direct[b] = true;

    std::array<uint32_t, 256> b2u{};
    uint32_t next_cp = 256;
    for (uint32_t b = 0; b < 256; ++b) {
        if (direct[b]) {
            b2u[b] = b;
        } else {
            b2u[b] = next_cp++;
        }
    }

    unicode_to_byte_.clear();
    unicode_to_byte_.reserve(256);
    byte_to_token_id_.fill(-1);

    for (uint32_t b = 0; b < 256; ++b) {
        unicode_to_byte_[b2u[b]] = static_cast<uint8_t>(b);
        std::string sym;
        unicode::append_utf8(sym, b2u[b]);
        auto it = token_to_id_.find(sym);
        if (it != token_to_id_.end()) {
            byte_to_token_id_[b] = it->second;
        }
    }
}

void ByteBpeTokenizer::build_added_trie() {
    added_trie_.clear();
    added_trie_.push_back(TrieNode{});
    for (size_t idx = 0; idx < added_tokens_.size(); ++idx) {
        const std::string& content = added_tokens_[idx].content;
        if (content.empty()) continue;
        int32_t node = 0;
        for (unsigned char ch : content) {
            int32_t next = -1;
            for (const auto& edge : added_trie_[static_cast<size_t>(node)].children) {
                if (edge.first == ch) {
                    next = edge.second;
                    break;
                }
            }
            if (next < 0) {
                next = static_cast<int32_t>(added_trie_.size());
                added_trie_[static_cast<size_t>(node)].children.emplace_back(ch, next);
                added_trie_.push_back(TrieNode{});
            }
            node = next;
        }
        added_trie_[static_cast<size_t>(node)].added_idx = static_cast<int32_t>(idx);
    }
}

Status ByteBpeTokenizer::init_from_json(const JsonValue& json) {
    if (!json.is_object()) {
        return Status::Error(LLM_ERR_FORMAT, "tokenizer metadata must be a JSON object");
    }

    // Normalizer
    normalizer_ = NormalizerKind::None;
    if (const JsonValue* norm = json.find("normalizer"); norm && norm->is_string()) {
        if (norm->as_string() == "nfc") {
            normalizer_ = NormalizerKind::NFC;
        } else if (norm->as_string() == "none" || norm->as_string().empty()) {
            normalizer_ = NormalizerKind::None;
        } else {
            return Status::Error(LLM_ERR_UNSUPPORTED,
                                 "unsupported tokenizer normalizer: " + norm->as_string());
        }
    }

    // Pre-tokenizer
    pre_tokenizer_ = PreTokenizerKind::Qwen2;
    if (const JsonValue* pt = json.find("pre_tokenizer"); pt && pt->is_string()) {
        if (pt->as_string() == "qwen2") {
            pre_tokenizer_ = PreTokenizerKind::Qwen2;
        } else if (pt->as_string() == "llama3") {
            pre_tokenizer_ = PreTokenizerKind::Llama3;
        } else if (pt->as_string() == "gpt2") {
            pre_tokenizer_ = PreTokenizerKind::Gpt2;
        } else {
            return Status::Error(LLM_ERR_UNSUPPORTED,
                                 "unsupported pre_tokenizer: " + pt->as_string());
        }
    }

    if (const JsonValue* v = json.find("add_bos_token"); v && v->is_bool()) {
        add_bos_token_ = v->as_bool();
    }
    if (const JsonValue* v = json.find("bos_token_id"); v && v->is_number()) {
        bos_token_id_ = static_cast<int32_t>(v->as_int());
    }
    eos_token_ids_.clear();
    if (const JsonValue* eos = json.find("eos_token_ids"); eos && eos->is_array()) {
        for (const auto& elem : eos->as_array()) {
            if (elem.is_number()) {
                eos_token_ids_.push_back(static_cast<int32_t>(elem.as_int()));
            }
        }
    }

    // Vocab (array of token strings indexed by ID)
    const JsonValue* vocab_v = json.find("vocab");
    if (!vocab_v || !vocab_v->is_array()) {
        return Status::Error(LLM_ERR_FORMAT, "tokenizer missing vocab array");
    }

    const auto& vocab_arr = vocab_v->as_array();
    size_t max_id = vocab_arr.size();

    // Check added_tokens for any IDs beyond vocab_arr.size()
    added_tokens_.clear();
    special_ids_.clear();
    if (const JsonValue* added_v = json.find("added_tokens"); added_v && added_v->is_array()) {
        for (const auto& item : added_v->as_array()) {
            if (!item.is_object()) continue;
            const JsonValue* id_v = item.find("id");
            const JsonValue* content_v = item.find("content");
            if (!id_v || !id_v->is_number() || !content_v || !content_v->is_string()) continue;

            AddedToken tok;
            tok.id = static_cast<int32_t>(id_v->as_int());
            tok.content = content_v->as_string();
            if (const JsonValue* f = item.find("special"); f && f->is_bool()) tok.special = f->as_bool();
            if (const JsonValue* f = item.find("lstrip"); f && f->is_bool()) tok.lstrip = f->as_bool();
            if (const JsonValue* f = item.find("rstrip"); f && f->is_bool()) tok.rstrip = f->as_bool();
            if (const JsonValue* f = item.find("single_word"); f && f->is_bool()) tok.single_word = f->as_bool();
            if (const JsonValue* f = item.find("normalized"); f && f->is_bool()) tok.normalized = f->as_bool();

            if (tok.id >= 0 && static_cast<size_t>(tok.id) + 1 > max_id) {
                max_id = static_cast<size_t>(tok.id) + 1;
            }
            if (tok.special) {
                special_ids_.insert(tok.id);
            }
            added_tokens_.push_back(std::move(tok));
        }
    }

    token_to_id_.clear();
    token_to_id_.reserve(max_id);
    id_to_bytes_.assign(max_id, std::string{});
    id_valid_.assign(max_id, 0);

    // Populate token_to_id from base vocab
    for (size_t id = 0; id < vocab_arr.size(); ++id) {
        if (!vocab_arr[id].is_string()) continue;
        const std::string& tok_str = vocab_arr[id].as_string();
        token_to_id_[tok_str] = static_cast<int32_t>(id);
    }

    init_byte_tables();

    // Decode each base vocab GPT-2 unicode string into its raw byte representation
    for (size_t id = 0; id < vocab_arr.size(); ++id) {
        if (!vocab_arr[id].is_string()) continue;
        const std::string& tok_str = vocab_arr[id].as_string();
        std::vector<uint32_t> cps = unicode::utf8_to_codepoints(tok_str);
        std::string raw;
        raw.reserve(cps.size());
        for (uint32_t cp : cps) {
            auto it = unicode_to_byte_.find(cp);
            if (it != unicode_to_byte_.end()) {
                raw.push_back(static_cast<char>(it->second));
            } else {
                unicode::append_utf8(raw, cp);
            }
        }
        id_to_bytes_[id] = std::move(raw);
        id_valid_[id] = 1;
    }

    // Added tokens store literal UTF-8 content directly
    for (const auto& tok : added_tokens_) {
        if (tok.id >= 0 && static_cast<size_t>(tok.id) < id_to_bytes_.size()) {
            id_to_bytes_[static_cast<size_t>(tok.id)] = tok.content;
            id_valid_[static_cast<size_t>(tok.id)] = 1;
        }
    }

    // Parse BPE merges ("left right") into integer pair -> (rank, merged_id)
    merges_.clear();
    if (const JsonValue* merges_v = json.find("merges"); merges_v && merges_v->is_array()) {
        const auto& marr = merges_v->as_array();
        merges_.reserve(marr.size());
        for (size_t rank = 0; rank < marr.size(); ++rank) {
            std::string left;
            std::string right;
            if (marr[rank].is_string()) {
                const std::string& line = marr[rank].as_string();
                size_t sp = line.find(' ');
                if (sp == std::string::npos) continue;
                left = line.substr(0, sp);
                right = line.substr(sp + 1);
            } else if (marr[rank].is_array() && marr[rank].as_array().size() == 2 &&
                       marr[rank].as_array()[0].is_string() &&
                       marr[rank].as_array()[1].is_string()) {
                left = marr[rank].as_array()[0].as_string();
                right = marr[rank].as_array()[1].as_string();
            } else {
                continue;
            }

            auto it_l = token_to_id_.find(left);
            auto it_r = token_to_id_.find(right);
            auto it_m = token_to_id_.find(left + right);
            if (it_l == token_to_id_.end() || it_r == token_to_id_.end() ||
                it_m == token_to_id_.end()) {
                continue;
            }
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it_l->second)) << 32) |
                           static_cast<uint32_t>(it_r->second);
            merges_[key] = MergeResult{static_cast<uint32_t>(rank), it_m->second};
        }
    }

    build_added_trie();
    return Status::Ok();
}

void ByteBpeTokenizer::pretokenize(std::string_view text,
                                   std::vector<std::string_view>& chunks) const {
    chunks.clear();
    if (text.empty()) return;

    // Decode UTF-8 into codepoints while tracking exact byte offsets for zero-copy slicing.
    std::vector<uint32_t> cps;
    std::vector<size_t> byte_offsets;
    cps.reserve(text.size());
    byte_offsets.reserve(text.size() + 1);

    const auto* s = reinterpret_cast<const uint8_t*>(text.data());
    const size_t nbytes = text.size();
    size_t bi = 0;
    while (bi < nbytes) {
        byte_offsets.push_back(bi);
        uint8_t c0 = s[bi];
        if (c0 < 0x80u) {
            cps.push_back(c0);
            ++bi;
        } else if (c0 >= 0xC2u && c0 <= 0xDFu && bi + 1 < nbytes && (s[bi + 1] & 0xC0u) == 0x80u) {
            cps.push_back(((static_cast<uint32_t>(c0) & 0x1Fu) << 6) |
                          (static_cast<uint32_t>(s[bi + 1]) & 0x3Fu));
            bi += 2;
        } else if (c0 >= 0xE0u && c0 <= 0xEFu && bi + 2 < nbytes && (s[bi + 1] & 0xC0u) == 0x80u &&
                   (s[bi + 2] & 0xC0u) == 0x80u) {
            cps.push_back(((static_cast<uint32_t>(c0) & 0x0Fu) << 12) |
                          ((static_cast<uint32_t>(s[bi + 1]) & 0x3Fu) << 6) |
                          (static_cast<uint32_t>(s[bi + 2]) & 0x3Fu));
            bi += 3;
        } else if (c0 >= 0xF0u && c0 <= 0xF4u && bi + 3 < nbytes && (s[bi + 1] & 0xC0u) == 0x80u &&
                   (s[bi + 2] & 0xC0u) == 0x80u && (s[bi + 3] & 0xC0u) == 0x80u) {
            cps.push_back(((static_cast<uint32_t>(c0) & 0x07u) << 18) |
                          ((static_cast<uint32_t>(s[bi + 1]) & 0x3Fu) << 12) |
                          ((static_cast<uint32_t>(s[bi + 2]) & 0x3Fu) << 6) |
                          (static_cast<uint32_t>(s[bi + 3]) & 0x3Fu));
            bi += 4;
        } else {
            cps.push_back(0xFFFDu);
            ++bi;
        }
    }
    byte_offsets.push_back(nbytes);

    const size_t n = cps.size();
    const size_t max_num_len =
        (pre_tokenizer_ == PreTokenizerKind::Qwen2)
            ? 1
            : ((pre_tokenizer_ == PreTokenizerKind::Llama3) ? 3 : n);

    size_t i = 0;
    while (i < n) {
        size_t end = i;

        // Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (size_t c_len = match_contraction_ci(cps, i); c_len > 0) {
            end = i + c_len;
        }
        // Alt 2: [^\r\n\p{L}\p{N}]?\p{L}+
        else if (unicode::is_letter(cps[i])) {
            end = i + 1;
            while (end < n && unicode::is_letter(cps[end])) ++end;
        } else if (cps[i] != '\r' && cps[i] != '\n' && !unicode::is_number(cps[i]) &&
                   i + 1 < n && unicode::is_letter(cps[i + 1])) {
            end = i + 2;
            while (end < n && unicode::is_letter(cps[end])) ++end;
        }
        // Alt 3: \p{N} (Qwen2) or \p{N}{1,3} (Llama3)
        else if (unicode::is_number(cps[i])) {
            end = i + 1;
            while (end < n && (end - i) < max_num_len && unicode::is_number(cps[end])) ++end;
        }
        // Alt 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        else if ((!unicode::is_whitespace(cps[i]) && !unicode::is_letter(cps[i]) &&
                  !unicode::is_number(cps[i])) ||
                 (cps[i] == ' ' && i + 1 < n && !unicode::is_whitespace(cps[i + 1]) &&
                  !unicode::is_letter(cps[i + 1]) && !unicode::is_number(cps[i + 1]))) {
            size_t j = (cps[i] == ' ') ? (i + 1) : i;
            while (j < n && !unicode::is_whitespace(cps[j]) && !unicode::is_letter(cps[j]) &&
                   !unicode::is_number(cps[j])) {
                ++j;
            }
            while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
            end = j;
        }
        // Alts 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
        else if (unicode::is_whitespace(cps[i])) {
            size_t ws_end = i;
            size_t last_nl = static_cast<size_t>(-1);
            while (ws_end < n && unicode::is_whitespace(cps[ws_end])) {
                if (cps[ws_end] == '\r' || cps[ws_end] == '\n') {
                    last_nl = ws_end;
                }
                ++ws_end;
            }
            if (last_nl != static_cast<size_t>(-1)) {
                // Alt 5: \s*[\r\n]+
                end = last_nl + 1;
            } else if (ws_end == n) {
                // Alt 6: \s+(?!\S) matches to end of string
                end = ws_end;
            } else if (ws_end - i > 1) {
                // Alt 6: \s+(?!\S) backtracks 1 whitespace before \S
                end = ws_end - 1;
            } else {
                // Alt 7: \s+
                end = ws_end;
            }
        } else {
            // Unreachable fallback
            end = i + 1;
        }

        size_t b_start = byte_offsets[i];
        size_t b_end = byte_offsets[end];
        chunks.push_back(text.substr(b_start, b_end - b_start));
        i = end;
    }
}

void ByteBpeTokenizer::bpe_encode_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;

    std::vector<int32_t> symbols;
    symbols.reserve(chunk.size());
    for (unsigned char b : chunk) {
        int32_t tid = byte_to_token_id_[b];
        if (tid >= 0) {
            symbols.push_back(tid);
        }
    }
    if (symbols.size() <= 1) {
        out.insert(out.end(), symbols.begin(), symbols.end());
        return;
    }

    // Standard rank-ordered BPE merge loop (exact GPT-2 / HF tokenizers tie-breaking).
    while (symbols.size() > 1) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        int32_t best_l = -1;
        int32_t best_r = -1;
        int32_t best_merged = -1;

        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            uint64_t key =
                (static_cast<uint64_t>(static_cast<uint32_t>(symbols[i])) << 32) |
                static_cast<uint32_t>(symbols[i + 1]);
            auto it = merges_.find(key);
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_l = symbols[i];
                best_r = symbols[i + 1];
                best_merged = it->second.merged_id;
            }
        }

        if (best_rank == std::numeric_limits<uint32_t>::max()) {
            break;
        }

        size_t write = 0;
        for (size_t i = 0; i < symbols.size();) {
            if (i + 1 < symbols.size() && symbols[i] == best_l && symbols[i + 1] == best_r) {
                symbols[write++] = best_merged;
                i += 2;
            } else {
                symbols[write++] = symbols[i];
                ++i;
            }
        }
        symbols.resize(write);
    }

    out.insert(out.end(), symbols.begin(), symbols.end());
}

void ByteBpeTokenizer::encode_segment(std::string_view seg, std::vector<int32_t>& out) const {
    if (seg.empty()) return;

    std::string normalized;
    std::string_view view = seg;
    if (normalizer_ == NormalizerKind::NFC) {
        normalized = unicode::normalize_nfc(seg);
        view = normalized;
    }

    std::vector<std::string_view> chunks;
    pretokenize(view, chunks);
    for (std::string_view chunk : chunks) {
        bpe_encode_chunk(chunk, out);
    }
}

std::vector<int32_t> ByteBpeTokenizer::encode(std::string_view text, bool add_bos) const {
    std::vector<int32_t> ids;
    if (add_bos && add_bos_token_ && bos_token_id_ >= 0) {
        ids.push_back(bos_token_id_);
    }
    if (text.empty()) return ids;

    if (added_tokens_.empty()) {
        encode_segment(text, ids);
        return ids;
    }

    // Leftmost-longest split on added tokens (matching HF AddedVocabulary behavior).
    size_t seg_start = 0;
    size_t pos = 0;
    const size_t n = text.size();

    while (pos < n) {
        int32_t node = 0;
        int32_t best_added_idx = -1;
        size_t best_match_end = pos;

        size_t scan = pos;
        while (scan < n) {
            uint8_t ch = static_cast<uint8_t>(text[scan]);
            int32_t next = -1;
            for (const auto& edge : added_trie_[static_cast<size_t>(node)].children) {
                if (edge.first == ch) {
                    next = edge.second;
                    break;
                }
            }
            if (next < 0) break;
            node = next;
            ++scan;
            if (added_trie_[static_cast<size_t>(node)].added_idx >= 0) {
                best_added_idx = added_trie_[static_cast<size_t>(node)].added_idx;
                best_match_end = scan;
            }
        }

        if (best_added_idx >= 0) {
            const AddedToken& tok = added_tokens_[static_cast<size_t>(best_added_idx)];
            bool ok = true;
            if (tok.single_word) {
                if (pos > 0 && is_word_char_ascii(static_cast<uint8_t>(text[pos - 1]))) ok = false;
                if (best_match_end < n &&
                    is_word_char_ascii(static_cast<uint8_t>(text[best_match_end]))) {
                    ok = false;
                }
            }
            if (ok) {
                size_t match_start = pos;
                size_t match_end = best_match_end;
                if (tok.lstrip) {
                    while (match_start > seg_start &&
                           std::isspace(static_cast<unsigned char>(text[match_start - 1]))) {
                        --match_start;
                    }
                }
                if (tok.rstrip) {
                    while (match_end < n &&
                           std::isspace(static_cast<unsigned char>(text[match_end]))) {
                        ++match_end;
                    }
                }
                if (match_start > seg_start) {
                    encode_segment(text.substr(seg_start, match_start - seg_start), ids);
                }
                ids.push_back(tok.id);
                pos = match_end;
                seg_start = pos;
                continue;
            }
        }
        ++pos;
    }

    if (seg_start < n) {
        encode_segment(text.substr(seg_start, n - seg_start), ids);
    }
    return ids;
}

bool ByteBpeTokenizer::token_to_bytes(int32_t id,
                                      bool skip_special_tokens,
                                      std::string* out_bytes) const {
    if (!out_bytes || id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return false;
    if (!id_valid_[static_cast<size_t>(id)]) return false;
    if (skip_special_tokens && is_special_token(id)) return false;
    *out_bytes = id_to_bytes_[static_cast<size_t>(id)];
    return true;
}

std::string ByteBpeTokenizer::decode(const std::vector<int32_t>& ids,
                                     bool skip_special_tokens) const {
    StreamingDetokenizer detok(this, skip_special_tokens);
    std::string out;
    for (int32_t id : ids) {
        out.append(detok.push(id));
    }
    out.append(detok.flush());
    return out;
}

bool ByteBpeTokenizer::is_special_token(int32_t id) const {
    return special_ids_.find(id) != special_ids_.end();
}

bool ByteBpeTokenizer::is_eos_token(int32_t id) const {
    for (int32_t eos : eos_token_ids_) {
        if (eos == id) return true;
    }
    return false;
}

Status create_tokenizer_from_json(const JsonValue& json, std::unique_ptr<Tokenizer>* out) {
    if (!out || !json.is_object()) {
        return Status::Error(LLM_ERR_FORMAT, "invalid tokenizer JSON");
    }
    const JsonValue* type_v = json.find("type");
    if (!type_v || !type_v->is_string()) {
        return Status::Error(LLM_ERR_FORMAT, "tokenizer missing 'type'");
    }
    if (type_v->as_string() == "byte_bpe") {
        auto tok = std::make_unique<ByteBpeTokenizer>();
        Status st = tok->init_from_json(json);
        if (!st.ok()) return st;
        *out = std::move(tok);
        return Status::Ok();
    }
    return Status::Error(LLM_ERR_UNSUPPORTED,
                         "unsupported tokenizer type: " + type_v->as_string());
}

}  // namespace llm
