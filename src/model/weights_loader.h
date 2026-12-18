#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "util/json.h"
#include "util/status.h"

namespace llm {

enum class DType : uint32_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    INT8 = 3,
    INT4_G32 = 4,
};

struct TensorView {
    std::string name;
    DType dtype = DType::FP32;
    uint32_t ndim = 0;
    uint64_t shape[4] = {0, 0, 0, 0};
    const uint8_t* data = nullptr;
    uint64_t size_bytes = 0;

    uint64_t numel() const {
        if (ndim == 0) return 0;
        uint64_t n = 1;
        for (uint32_t i = 0; i < ndim; ++i) n *= shape[i];
        return n;
    }
};

// Memory-mapped .llmpk reader. Zero-copy tensor access with 64-byte alignment guarantees.
class WeightsLoader {
public:
    WeightsLoader() = default;
    ~WeightsLoader();

    WeightsLoader(const WeightsLoader&) = delete;
    WeightsLoader& operator=(const WeightsLoader&) = delete;

    Status open(const std::string& path);
    void close();

    bool is_open() const { return mapped_ != nullptr; }
    uint32_t format_version() const { return format_version_; }
    uint32_t weight_layout_version() const { return weight_layout_version_; }

    const JsonValue& metadata() const { return metadata_; }
    const TensorView* find_tensor(std::string_view name) const;
    size_t tensor_count() const { return tensors_.size(); }

private:
    uint8_t* mapped_ = nullptr;
    size_t file_size_ = 0;
    uint32_t format_version_ = 0;
    uint32_t weight_layout_version_ = 0;
    JsonValue metadata_;
    std::unordered_map<std::string, TensorView> tensors_;
};

}  // namespace llm
