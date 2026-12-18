#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace llm {

// Simple 64-byte aligned bump arena for per-forward scratch buffers.
class Arena {
public:
    Arena() = default;
    ~Arena();

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    bool init(size_t capacity_bytes);
    void reset() { offset_ = 0; }

    template <typename T>
    T* alloc(size_t count) {
        return static_cast<T*>(alloc_bytes(count * sizeof(T), 64));
    }

    void* alloc_bytes(size_t bytes, size_t align = 64);

    size_t capacity() const { return capacity_; }
    size_t used() const { return offset_; }

private:
    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
};

}  // namespace llm
