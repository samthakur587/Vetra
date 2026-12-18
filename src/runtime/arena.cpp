#include "runtime/arena.h"

#include <cstdlib>

namespace llm {

Arena::~Arena() {
    if (base_) {
        std::free(base_);
        base_ = nullptr;
    }
}

bool Arena::init(size_t capacity_bytes) {
    if (base_) {
        std::free(base_);
        base_ = nullptr;
    }
    capacity_ = 0;
    offset_ = 0;
    if (capacity_bytes == 0) return true;

    size_t aligned_cap = (capacity_bytes + 63) & ~static_cast<size_t>(63);
    void* p = nullptr;
    if (::posix_memalign(&p, 64, aligned_cap) != 0 || !p) {
        return false;
    }
    base_ = static_cast<uint8_t*>(p);
    capacity_ = aligned_cap;
    return true;
}

void* Arena::alloc_bytes(size_t bytes, size_t align) {
    if (align < 8) align = 8;
    size_t aligned_off = (offset_ + align - 1) & ~(align - 1);
    if (aligned_off + bytes > capacity_) {
        return nullptr;
    }
    void* ptr = base_ + aligned_off;
    offset_ = aligned_off + bytes;
    return ptr;
}

}  // namespace llm
