#include <gtest/gtest.h>

#include "util/json.h"

namespace llm {
namespace {

TEST(JsonTest, ParsesPrimitives) {
    JsonValue v;
    ASSERT_TRUE(parse_json("null", &v).ok());
    EXPECT_TRUE(v.is_null());

    ASSERT_TRUE(parse_json("true", &v).ok());
    EXPECT_TRUE(v.is_bool());
    EXPECT_TRUE(v.as_bool());

    ASSERT_TRUE(parse_json("false", &v).ok());
    EXPECT_TRUE(v.is_bool());
    EXPECT_FALSE(v.as_bool());

    ASSERT_TRUE(parse_json("-42", &v).ok());
    EXPECT_TRUE(v.is_int());
    EXPECT_EQ(v.as_int(), -42);

    ASSERT_TRUE(parse_json("3.14159", &v).ok());
    EXPECT_TRUE(v.is_number());
    EXPECT_NEAR(v.as_double(), 3.14159, 1e-9);

    ASSERT_TRUE(parse_json("1e-6", &v).ok());
    EXPECT_NEAR(v.as_double(), 1e-6, 1e-12);
}

TEST(JsonTest, ParsesStringsAndEscapes) {
    JsonValue v;
    ASSERT_TRUE(parse_json("\"hello\\n\\t\\\"world\\\\\"", &v).ok());
    ASSERT_TRUE(v.is_string());
    EXPECT_EQ(v.as_string(), "hello\n\t\"world\\");

    // Unicode BMP + surrogate pair (U+1F600 😀 = \uD83D\uDE00)
    ASSERT_TRUE(parse_json("\"\\u0041\\u00e9\\uD83D\\uDE00\"", &v).ok());
    ASSERT_TRUE(v.is_string());
    EXPECT_EQ(v.as_string(), "A\xC3\xA9\xF0\x9F\x98\x80");
}

TEST(JsonTest, ParsesNestedObjectsAndArrays) {
    const char* src = R"({
        "model_type": "qwen2",
        "n_layers": 24,
        "tie_word_embeddings": true,
        "eos_token_ids": [151645, 151643],
        "nested": {"eps": 1e-6, "empty_arr": []}
    })";
    JsonValue root;
    ASSERT_TRUE(parse_json(src, &root).ok());
    ASSERT_TRUE(root.is_object());

    const JsonValue* mt = root.find("model_type");
    ASSERT_NE(mt, nullptr);
    EXPECT_EQ(mt->as_string(), "qwen2");

    const JsonValue* nl = root.find("n_layers");
    ASSERT_NE(nl, nullptr);
    EXPECT_EQ(nl->as_int(), 24);

    const JsonValue* eos = root.find("eos_token_ids");
    ASSERT_NE(eos, nullptr);
    ASSERT_TRUE(eos->is_array());
    ASSERT_EQ(eos->as_array().size(), 2u);
    EXPECT_EQ(eos->as_array()[0].as_int(), 151645);
    EXPECT_EQ(eos->as_array()[1].as_int(), 151643);

    const JsonValue* nested = root.find("nested");
    ASSERT_NE(nested, nullptr);
    ASSERT_TRUE(nested->is_object());
    EXPECT_NEAR(nested->find("eps")->as_double(), 1e-6, 1e-12);
    EXPECT_EQ(nested->find("empty_arr")->as_array().size(), 0u);
    EXPECT_EQ(root.find("missing_key"), nullptr);
}

TEST(JsonTest, RejectsMalformedJson) {
    JsonValue v;
    EXPECT_FALSE(parse_json("", &v).ok());
    EXPECT_FALSE(parse_json("{unquoted: 1}", &v).ok());
    EXPECT_FALSE(parse_json("[1, 2, ]", &v).ok());
    EXPECT_FALSE(parse_json("{\"a\": 1} trailing", &v).ok());
    EXPECT_FALSE(parse_json("\"unterminated", &v).ok());
    EXPECT_FALSE(parse_json("tru", &v).ok());
}

}  // namespace
}  // namespace llm
