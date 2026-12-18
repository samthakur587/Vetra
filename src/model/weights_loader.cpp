#include "model/weights_loader.h"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace llm {

namespace {

constexpr uint8_t kMagic[8] = {'L', 'L', 'M', 'P', 'K', '\0', '\0', '\0'};
constexpr size_t kHeaderSize = 64;

uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint64_t read_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

size_t align_up(size_t val, size_t align) {
    return (val + align - 1) & ~(align - 1);
}

}  // namespace

WeightsLoader::~WeightsLoader() {
    close();
}

void WeightsLoader::close() {
    if (mapped_ != nullptr) {
        ::munmap(mapped_, file_size_);
        mapped_ = nullptr;
        file_size_ = 0;
    }
    tensors_.clear();
    metadata_ = JsonValue();
    format_version_ = 0;
    weight_layout_version_ = 0;
}

Status WeightsLoader::open(const std::string& path) {
    close();

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return Status::Error(LLM_ERR_IO, "failed to open .llmpk file: " + path);
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        return Status::Error(LLM_ERR_IO, "fstat failed on .llmpk file: " + path);
    }
    if (st.st_size < static_cast<off_t>(kHeaderSize)) {
        ::close(fd);
        return Status::Error(LLM_ERR_FORMAT, ".llmpk file too small for header");
    }

    size_t fsize = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) {
        return Status::Error(LLM_ERR_IO, "mmap failed on .llmpk file: " + path);
    }

    mapped_ = static_cast<uint8_t*>(ptr);
    file_size_ = fsize;

    // Hint OS kernel for aggressive sequential readahead of mmap'd weight pages.
    (void)::madvise(mapped_, file_size_, MADV_SEQUENTIAL);

    // Parse 64-byte header
    if (std::memcmp(mapped_, kMagic, 8) != 0) {
        close();
        return Status::Error(LLM_ERR_FORMAT, "invalid .llmpk magic");
    }

    format_version_ = read_u32_le(mapped_ + 8);
    weight_layout_version_ = read_u32_le(mapped_ + 12);
    if (format_version_ != 1) {
        close();
        return Status::Error(LLM_ERR_UNSUPPORTED, "unsupported .llmpk format_version");
    }

    uint64_t metadata_size = read_u64_le(mapped_ + 16);
    uint64_t tensor_count = read_u64_le(mapped_ + 24);
    uint64_t tensor_table_offset = read_u64_le(mapped_ + 32);
    uint64_t tensor_data_offset = read_u64_le(mapped_ + 40);

    if (kHeaderSize + metadata_size > file_size_ ||
        tensor_table_offset > file_size_ ||
        tensor_data_offset > file_size_ ||
        tensor_table_offset < kHeaderSize + metadata_size ||
        tensor_data_offset < tensor_table_offset ||
        (tensor_data_offset % 64) != 0) {
        close();
        return Status::Error(LLM_ERR_FORMAT, "invalid .llmpk section offsets");
    }

    // Parse metadata JSON
    std::string_view meta_sv(reinterpret_cast<const char*>(mapped_ + kHeaderSize),
                             static_cast<size_t>(metadata_size));
    Status meta_st = parse_json(meta_sv, &metadata_);
    if (!meta_st.ok()) {
        close();
        return Status::Error(LLM_ERR_FORMAT, "metadata JSON parse error: " + meta_st.message);
    }

    // Parse tensor table
    size_t cursor = static_cast<size_t>(tensor_table_offset);
    tensors_.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        // Fixed part of entry: 4*4 + 4*8 + 2*8 = 64 bytes
        if (cursor + 64 > tensor_data_offset) {
            close();
            return Status::Error(LLM_ERR_FORMAT, "truncated tensor table entry");
        }
        uint32_t name_len = read_u32_le(mapped_ + cursor + 0);
        uint32_t dtype_raw = read_u32_le(mapped_ + cursor + 4);
        uint32_t ndim = read_u32_le(mapped_ + cursor + 8);
        // uint32_t reserved = read_u32_le(mapped_ + cursor + 12);
        if (ndim > 4) {
            close();
            return Status::Error(LLM_ERR_FORMAT, "tensor ndim > 4");
        }

        TensorView tv;
        tv.dtype = static_cast<DType>(dtype_raw);
        tv.ndim = ndim;
        for (uint32_t d = 0; d < 4; ++d) {
            tv.shape[d] = read_u64_le(mapped_ + cursor + 16 + d * 8);
        }
        uint64_t rel_offset = read_u64_le(mapped_ + cursor + 48);
        uint64_t data_size = read_u64_le(mapped_ + cursor + 56);
        cursor += 64;

        if (cursor + name_len > tensor_data_offset) {
            close();
            return Status::Error(LLM_ERR_FORMAT, "truncated tensor name in table");
        }
        tv.name.assign(reinterpret_cast<const char*>(mapped_ + cursor), name_len);
        cursor = align_up(cursor + name_len, 8);

        if ((rel_offset % 64) != 0 ||
            rel_offset > file_size_ - tensor_data_offset ||
            data_size > file_size_ - tensor_data_offset - rel_offset) {
            close();
            return Status::Error(LLM_ERR_FORMAT, "invalid tensor data bounds for " + tv.name);
        }
        tv.data = mapped_ + tensor_data_offset + rel_offset;
        tv.size_bytes = data_size;

        std::string key = tv.name;
        tensors_.emplace(std::move(key), std::move(tv));
    }

    return Status::Ok();
}

const TensorView* WeightsLoader::find_tensor(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    if (it == tensors_.end()) return nullptr;
    return &it->second;
}

}  // namespace llm
