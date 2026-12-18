#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "util/status.h"

namespace llm {

// Minimal, zero-exception, zero-RTTI JSON DOM for .llmpk metadata and messages_json.
class JsonValue {
public:
    enum class Type {
        Null,
        Bool,
        Int,
        Double,
        String,
        Array,
        Object,
    };

    using Array = std::vector<JsonValue>;
    using Object = std::vector<std::pair<std::string, JsonValue>>;

    JsonValue() : type_(Type::Null) {}
    explicit JsonValue(bool b) : type_(Type::Bool), bool_val_(b) {}
    explicit JsonValue(int64_t i) : type_(Type::Int), int_val_(i) {}
    explicit JsonValue(double d) : type_(Type::Double), double_val_(d) {}
    explicit JsonValue(std::string s) : type_(Type::String), str_val_(std::move(s)) {}
    explicit JsonValue(Array a) : type_(Type::Array), arr_val_(std::move(a)) {}
    explicit JsonValue(Object o) : type_(Type::Object), obj_val_(std::move(o)) {}

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_int() const { return type_ == Type::Int; }
    bool is_number() const { return type_ == Type::Int || type_ == Type::Double; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool(bool def = false) const { return is_bool() ? bool_val_ : def; }
    int64_t as_int(int64_t def = 0) const {
        if (type_ == Type::Int) return int_val_;
        if (type_ == Type::Double) return static_cast<int64_t>(double_val_);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (type_ == Type::Double) return double_val_;
        if (type_ == Type::Int) return static_cast<double>(int_val_);
        return def;
    }
    const std::string& as_string() const { return str_val_; }
    const Array& as_array() const { return arr_val_; }
    const Object& as_object() const { return obj_val_; }

    const JsonValue* find(std::string_view key) const;

private:
    Type type_ = Type::Null;
    bool bool_val_ = false;
    int64_t int_val_ = 0;
    double double_val_ = 0.0;
    std::string str_val_;
    Array arr_val_;
    Object obj_val_;
};

Status parse_json(std::string_view input, JsonValue* out);

}  // namespace llm
