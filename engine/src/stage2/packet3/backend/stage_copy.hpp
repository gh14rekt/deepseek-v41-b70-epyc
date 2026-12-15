#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#endif

namespace q4stage {
inline bool available() {
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
// One full cache line per pair of stores. Mapped GGUF rows can be unaligned.
__attribute__((target("avx2"))) inline void stream(uint8_t *dst, const uint8_t *src, size_t n) {
    for (size_t i=0; i<n; i+=64) {
        const auto *s = reinterpret_cast<const __m256i *>(src+i);
        auto *d = reinterpret_cast<__m256i *>(dst+i);
        const auto a = _mm256_loadu_si256(s);
        const auto b = _mm256_loadu_si256(s+1);
        _mm256_stream_si256(d,a);
        _mm256_stream_si256(d+1,b);
    }
}
#endif

// 'enabled' is selected once at initialization, after checking the host ISA.
// Return true only if the caller owes a fence before submitting the upload.
inline bool copy(uint8_t *dst, const uint8_t *src, size_t n, bool enabled) {
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
    if (enabled && n && !(reinterpret_cast<uintptr_t>(dst)%64) && !(n%64)) {
        stream(dst,src,n);
        return true;
    }
#endif
    std::memcpy(dst,src,n);
    return false;
}
inline void publish(bool streamed) {
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
    if (streamed) _mm_sfence();
#endif
}
}
