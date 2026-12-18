#include "util/json.h"

#include <cctype>
#include <cstdlib>
#include <cstring>

namespace llm {

const JsonValue* JsonValue::find(std::string_view key) const {
    if (type_ != Type::Object) return nullptr;
    for (const auto& kv : obj_val_) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

class Parser {
public:
    explicit Parser(std::string_view input) : data_(input.data()), len_(input.size()) {}

    Status parse(JsonValue* out) {
        skip_ws();
        Status st = parse_value(out, 0);
        if (!st.ok()) return st;
        skip_ws();
        if (pos_ != len_) {
            return Status::Error(LLM_ERR_FORMAT, "trailing characters after JSON value");
        }
        return Status::Ok();
    }

private:
    static constexpr int kMaxDepth = 128;

    void skip_ws() {
        while (pos_ < len_) {
            char c = data_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_hex4(uint32_t* out) {
        if (pos_ + 4 > len_) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = data_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + (c - 'A'));
            else return false;
        }
        *out = v;
        return true;
    }

    Status parse_string_raw(std::string* out) {
        if (pos_ >= len_ || data_[pos_] != '"') {
            return Status::Error(LLM_ERR_FORMAT, "expected '\"'");
        }
        ++pos_;
        out->clear();
        while (pos_ < len_) {
            char c = data_[pos_++];
            if (c == '"') {
                return Status::Ok();
            }
            if (static_cast<unsigned char>(c) < 0x20) {
                return Status::Error(LLM_ERR_FORMAT, "unescaped control char in JSON string");
            }
            if (c == '\\') {
                if (pos_ >= len_) {
                    return Status::Error(LLM_ERR_FORMAT, "unterminated escape sequence");
                }
                char esc = data_[pos_++];
                switch (esc) {
                    case '"':  out->push_back('"'); break;
                    case '\\': out->push_back('\\'); break;
                    case '/':  out->push_back('/'); break;
                    case 'b':  out->push_back('\b'); break;
                    case 'f':  out->push_back('\f'); break;
                    case 'n':  out->push_back('\n'); break;
                    case 'r':  out->push_back('\r'); break;
                    case 't':  out->push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(&cp)) {
                            return Status::Error(LLM_ERR_FORMAT, "invalid \\uXXXX escape");
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF) {
                            // High surrogate: must be followed by low surrogate \uDC00-\uDFFF
                            if (pos_ + 2 <= len_ && data_[pos_] == '\\' && data_[pos_ + 1] == 'u') {
                                pos_ += 2;
                                uint32_t low = 0;
                                if (!parse_hex4(&low) || low < 0xDC00 || low > 0xDFFF) {
                                    return Status::Error(LLM_ERR_FORMAT, "invalid UTF-16 surrogate pair");
                                }
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                            } else {
                                return Status::Error(LLM_ERR_FORMAT, "unpaired high surrogate");
                            }
                        }
                        append_utf8(*out, cp);
                        break;
                    }
                    default:
                        return Status::Error(LLM_ERR_FORMAT, "unknown escape sequence");
                }
            } else {
                out->push_back(c);
            }
        }
        return Status::Error(LLM_ERR_FORMAT, "unterminated JSON string");
    }

    Status parse_number(JsonValue* out) {
        size_t start = pos_;
        if (pos_ < len_ && data_[pos_] == '-') ++pos_;
        if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(data_[pos_]))) {
            return Status::Error(LLM_ERR_FORMAT, "invalid JSON number");
        }
        if (data_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        }
        bool is_float = false;
        if (pos_ < len_ && data_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(data_[pos_]))) {
                return Status::Error(LLM_ERR_FORMAT, "invalid fraction in JSON number");
            }
            while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        }
        if (pos_ < len_ && (data_[pos_] == 'e' || data_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < len_ && (data_[pos_] == '+' || data_[pos_] == '-')) ++pos_;
            if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(data_[pos_]))) {
                return Status::Error(LLM_ERR_FORMAT, "invalid exponent in JSON number");
            }
            while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(data_[pos_]))) ++pos_;
        }

        std::string tmp(data_ + start, pos_ - start);
        char* endptr = nullptr;
        if (!is_float) {
            long long v = std::strtoll(tmp.c_str(), &endptr, 10);
            if (endptr && *endptr == '\0') {
                *out = JsonValue(static_cast<int64_t>(v));
                return Status::Ok();
            }
        }
        double d = std::strtod(tmp.c_str(), &endptr);
        if (!endptr || *endptr != '\0') {
            return Status::Error(LLM_ERR_FORMAT, "failed to parse JSON number");
        }
        *out = JsonValue(d);
        return Status::Ok();
    }

    Status parse_array(JsonValue* out, int depth) {
        ++pos_;  // skip '['
        JsonValue::Array arr;
        skip_ws();
        if (pos_ < len_ && data_[pos_] == ']') {
            ++pos_;
            *out = JsonValue(std::move(arr));
            return Status::Ok();
        }
        while (pos_ < len_) {
            skip_ws();
            JsonValue elem;
            Status st = parse_value(&elem, depth + 1);
            if (!st.ok()) return st;
            arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= len_) return Status::Error(LLM_ERR_FORMAT, "unterminated JSON array");
            if (data_[pos_] == ']') {
                ++pos_;
                *out = JsonValue(std::move(arr));
                return Status::Ok();
            }
            if (data_[pos_] != ',') {
                return Status::Error(LLM_ERR_FORMAT, "expected ',' or ']' in JSON array");
            }
            ++pos_;
        }
        return Status::Error(LLM_ERR_FORMAT, "unterminated JSON array");
    }

    Status parse_object(JsonValue* out, int depth) {
        ++pos_;  // skip '{'
        JsonValue::Object obj;
        skip_ws();
        if (pos_ < len_ && data_[pos_] == '}') {
            ++pos_;
            *out = JsonValue(std::move(obj));
            return Status::Ok();
        }
        while (pos_ < len_) {
            skip_ws();
            std::string key;
            Status st = parse_string_raw(&key);
            if (!st.ok()) return st;
            skip_ws();
            if (pos_ >= len_ || data_[pos_] != ':') {
                return Status::Error(LLM_ERR_FORMAT, "expected ':' after JSON object key");
            }
            ++pos_;
            skip_ws();
            JsonValue val;
            st = parse_value(&val, depth + 1);
            if (!st.ok()) return st;
            obj.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= len_) return Status::Error(LLM_ERR_FORMAT, "unterminated JSON object");
            if (data_[pos_] == '}') {
                ++pos_;
                *out = JsonValue(std::move(obj));
                return Status::Ok();
            }
            if (data_[pos_] != ',') {
                return Status::Error(LLM_ERR_FORMAT, "expected ',' or '}' in JSON object");
            }
            ++pos_;
        }
        return Status::Error(LLM_ERR_FORMAT, "unterminated JSON object");
    }

    Status parse_value(JsonValue* out, int depth) {
        if (depth > kMaxDepth) {
            return Status::Error(LLM_ERR_FORMAT, "JSON nesting too deep");
        }
        skip_ws();
        if (pos_ >= len_) {
            return Status::Error(LLM_ERR_FORMAT, "unexpected end of JSON input");
        }
        char c = data_[pos_];
        if (c == '"') {
            std::string s;
            Status st = parse_string_raw(&s);
            if (!st.ok()) return st;
            *out = JsonValue(std::move(s));
            return Status::Ok();
        }
        if (c == '[') return parse_array(out, depth);
        if (c == '{') return parse_object(out, depth);
        if (c == 't' && pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "true", 4) == 0) {
            pos_ += 4;
            *out = JsonValue(true);
            return Status::Ok();
        }
        if (c == 'f' && pos_ + 5 <= len_ && std::memcmp(data_ + pos_, "false", 5) == 0) {
            pos_ += 5;
            *out = JsonValue(false);
            return Status::Ok();
        }
        if (c == 'n' && pos_ + 4 <= len_ && std::memcmp(data_ + pos_, "null", 4) == 0) {
            pos_ += 4;
            *out = JsonValue();
            return Status::Ok();
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        return Status::Error(LLM_ERR_FORMAT, "unexpected token in JSON");
    }

    const char* data_;
    size_t len_;
    size_t pos_ = 0;
};

}  // namespace

Status parse_json(std::string_view input, JsonValue* out) {
    if (!out) return Status::Error(LLM_ERR_INVALID_ARG, "null output");
    Parser p(input);
    return p.parse(out);
}

}  // namespace llm
