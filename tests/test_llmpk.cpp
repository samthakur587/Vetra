#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "model/weights_loader.h"

namespace llm {
namespace {

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

struct SyntheticTensor {
    std::string name;
    DType dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> bytes;
};

void write_u32(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
    std::memcpy(buf.data() + off, &v, 4);
}
void write_u64(std::vector<uint8_t>& buf, size_t off, uint64_t v) {
    std::memcpy(buf.data() + off, &v, 8);
}

std::string build_synthetic_llmpk(const std::string& meta_json,
                                  const std::vector<SyntheticTensor>& tensors,
                                  uint32_t format_version = 1,
                                  uint32_t layout_version = 1) {
    std::string path = "/tmp/test_llmpk_" + std::to_string(::getpid()) + "_" +
                       std::to_string(format_version) + "_" + std::to_string(layout_version) +
                       ".llmpk";
    const size_t header_size = 64;
    const size_t meta_size = meta_json.size();
    const size_t table_off = align_up(header_size + meta_size, 8);

    std::vector<uint8_t> table;
    std::vector<size_t> rel_offsets;
    size_t rel = 0;
    for (const auto& t : tensors) {
        rel = align_up(rel, 64);
        rel_offsets.push_back(rel);
        size_t entry_start = table.size();
        size_t padded_name = align_up(t.name.size(), 8);
        table.resize(entry_start + 64 + padded_name, 0);
        write_u32(table, entry_start + 0, static_cast<uint32_t>(t.name.size()));
        write_u32(table, entry_start + 4, static_cast<uint32_t>(t.dtype));
        write_u32(table, entry_start + 8, static_cast<uint32_t>(t.shape.size()));
        for (size_t d = 0; d < t.shape.size() && d < 4; ++d) {
            write_u64(table, entry_start + 16 + d * 8, t.shape[d]);
        }
        write_u64(table, entry_start + 48, rel);
        write_u64(table, entry_start + 56, t.bytes.size());
        std::memcpy(table.data() + entry_start + 64, t.name.data(), t.name.size());
        rel += t.bytes.size();
    }

    const size_t data_off = align_up(table_off + table.size(), 64);
    const size_t total_size = data_off + rel;
    std::vector<uint8_t> file_buf(total_size, 0);

    const uint8_t magic[8] = {'L', 'L', 'M', 'P', 'K', 0, 0, 0};
    std::memcpy(file_buf.data(), magic, 8);
    write_u32(file_buf, 8, format_version);
    write_u32(file_buf, 12, layout_version);
    write_u64(file_buf, 16, meta_size);
    write_u64(file_buf, 24, tensors.size());
    write_u64(file_buf, 32, table_off);
    write_u64(file_buf, 40, data_off);

    std::memcpy(file_buf.data() + header_size, meta_json.data(), meta_size);
    std::memcpy(file_buf.data() + table_off, table.data(), table.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        std::memcpy(file_buf.data() + data_off + rel_offsets[i], tensors[i].bytes.data(),
                    tensors[i].bytes.size());
    }

    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(file_buf.data()),
              static_cast<std::streamsize>(file_buf.size()));
    ofs.close();
    return path;
}

TEST(LlmpkTest, LoadsValidFileAndVerifies64ByteAlignment) {
    std::vector<float> fvals = {1.25f, -2.5f, 3.75f, 4.0f};
    std::vector<uint8_t> fbytes(fvals.size() * sizeof(float));
    std::memcpy(fbytes.data(), fvals.data(), fbytes.size());

    std::vector<uint8_t> b2 = {1, 2, 3, 4, 5, 6, 7, 8};

    std::string path = build_synthetic_llmpk(
        R"({"arch_spec":{"model_type":"qwen2"},"custom":123})",
        {
            {"tok_emb.weight", DType::FP32, {2, 2}, fbytes},
            {"final_norm.weight", DType::INT8, {8}, b2},
        },
        1, 1);

    WeightsLoader loader;
    Status st = loader.open(path);
    ASSERT_TRUE(st.ok()) << st.message;
    EXPECT_TRUE(loader.is_open());
    EXPECT_EQ(loader.format_version(), 1u);
    EXPECT_EQ(loader.weight_layout_version(), 1u);
    EXPECT_EQ(loader.tensor_count(), 2u);
    EXPECT_EQ(loader.metadata().find("custom")->as_int(), 123);

    const TensorView* t0 = loader.find_tensor("tok_emb.weight");
    ASSERT_NE(t0, nullptr);
    EXPECT_EQ(t0->dtype, DType::FP32);
    EXPECT_EQ(t0->ndim, 2u);
    EXPECT_EQ(t0->shape[0], 2u);
    EXPECT_EQ(t0->shape[1], 2u);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(t0->data) % 64u, 0u);
    float read_v = 0.0f;
    std::memcpy(&read_v, t0->data + 4, 4);
    EXPECT_FLOAT_EQ(read_v, -2.5f);

    const TensorView* t1 = loader.find_tensor("final_norm.weight");
    ASSERT_NE(t1, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(t1->data) % 64u, 0u);
    EXPECT_EQ(t1->data[7], 8u);

    loader.close();
    std::remove(path.c_str());
}

TEST(LlmpkTest, RejectsInvalidMagicAndUnsupportedVersion) {
    std::string bad_ver = build_synthetic_llmpk("{}", {}, 99, 1);
    WeightsLoader loader;
    Status st = loader.open(bad_ver);
    EXPECT_EQ(st.code, LLM_ERR_UNSUPPORTED);
    std::remove(bad_ver.c_str());

    std::string bad_magic = "/tmp/test_llmpk_bad_magic_" + std::to_string(::getpid()) + ".llmpk";
    {
        std::ofstream ofs(bad_magic, std::ios::binary);
        std::vector<uint8_t> zeros(128, 0);
        ofs.write(reinterpret_cast<const char*>(zeros.data()), 128);
    }
    st = loader.open(bad_magic);
    EXPECT_EQ(st.code, LLM_ERR_FORMAT);
    std::remove(bad_magic.c_str());
}

}  // namespace
}  // namespace llm
