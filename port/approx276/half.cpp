// One card: FP32 to FP16 of half276.hpp against the processor's F16C for every one of the 2^32 bit patterns, back again for all 2^16,
// strips and strides, and the counters.
#include "stage2/packet3/kernels/half276.hpp"
#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <tuple>
#include <vector>
int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
    std::printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    constexpr unsigned rows = 1u << 15, strip = 256;                     // 2^23 values a turn, strip 3 of 8
    constexpr size_t n = size_t(rows) * strip, plane = n * 8;
    float *x = sycl::malloc_device<float>(plane, q), *h = sycl::malloc_device<float>(plane / 2, q);
    uint32_t *seen = sycl::malloc_device<uint32_t>(4, q);
    std::vector<uint16_t> got(n);
    std::atomic<long> wrong{0}, over{0};
    long told = 0;
    for (unsigned turn = 0; turn < 1024; ++turn) {                       // all patterns as they are, then as rows of h values
        const uint32_t base = turn << 23;
        const auto kind = turn < 512 ? half276::ACT : half276::OUT;
        const float scale = half276::scale_of(kind);
        q.memset(seen, 0, 16);
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { const size_t k = i[0]; reinterpret_cast<uint32_t *>(x)[k / strip * strip * 8 + 3 * strip + k % strip] = base + uint32_t(k); });
        half276::pack(q, kind, rows, strip, 3, x, h, seen, seen + 1);
        const auto *hs = reinterpret_cast<const sycl::half *>(h);
        auto *c = sycl::malloc_device<sycl::half>(n, q);
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { const size_t k = i[0]; c[k] = hs[k / strip * strip * 8 + 3 * strip + k % strip]; });
        uint32_t s[4];
        q.memcpy(got.data(), c, n * 2);
        q.memcpy(s, seen, 16).wait_and_throw();
        sycl::free(c, q);
        told += s[1];
        std::vector<std::thread> t;
        for (int w = 0; w < 16; ++w) t.emplace_back([&, w] {
            long bad = 0, big = 0;
            for (size_t k = n / 16 * w; k < n / 16 * (w + 1); ++k) {
                const uint32_t b = base + uint32_t(k);
                float f;
                std::memcpy(&f, &b, 4);
                const uint16_t half = _cvtss_sh(f * scale, _MM_FROUND_TO_NEAREST_INT);
                const bool out = (half & 0x7c00) == 0x7c00;             // infinity or NaN: counted, and a finite value travels
                const uint16_t want = out ? uint16_t((b >> 31 << 15) | 0x7bff) : half;
                if (got[k] != want) { if (!bad++) std::printf("first of a part: %08x -> %04x, want %04x\n", b, got[k], want); }
                big += out;
            }
            wrong += bad;
            over += big;
        });
        for (auto &y : t) y.join();
    }
    std::printf("FP32 to FP16: 2 x 2^32 patterns, %ld wrong; counted out of range %ld, expected %ld\n", wrong.load(), told, over.load());
    // Back, through a whole plane.
    std::vector<uint16_t> all(65536);
    for (unsigned i = 0; i < 65536; ++i) all[i] = uint16_t(i);
    q.memcpy(h, all.data(), 131072);
    half276::unpack(q, half276::ACT, 32, 256, h, x);
    std::vector<uint32_t> back(65536);
    q.memcpy(back.data(), x, 262144).wait_and_throw();
    long bad = 0;
    for (unsigned i = 0; i < 65536; ++i) {
        const float f = _cvtsh_ss(uint16_t(i));
        uint32_t b;
        std::memcpy(&b, &f, 4);
        float g;
        std::memcpy(&g, &back[i], 4);
        bad += f != f ? g == g : back[i] != b;
    }
    std::printf("FP16 to FP32: 2^16 patterns, %ld wrong\n", bad);
    // The three shapes of the engine, every card's strip.
    long shape = 0;
    for (auto [r, w, kind] : {std::tuple{half276::act_rows, half276::act_strip, half276::ACT}, std::tuple{half276::out_rows, half276::out_strip, half276::OUT},
                               std::tuple{half276::out_rows, half276::oa_strip, half276::OA}}) {
        const float unit = 0.03125f / half276::scale_of(kind), top = 65504.0f / half276::scale_of(kind);
        const size_t m = size_t(r) * w * 8;
        q.parallel_for(sycl::range<1>(m), [=](sycl::id<1> i) { x[i] = float(int(i[0] % 4001) - 2000) * unit; });
        q.single_task([=] { x[1] = top; x[m - 1] = -top; });     // the largest values that fit
        q.memset(h, 0xff, m * 2);
        q.memset(seen, 0, 16);
        for (unsigned me = 0; me < 8; ++me) half276::pack(q, kind, r, w, me, x, h, seen, seen + 1);
        float *y = sycl::malloc_device<float>(m, q);
        half276::unpack(q, kind, r, w, h, y);
        std::vector<float> a(m), b(m);
        uint32_t s[4];
        q.memcpy(a.data(), x, m * 4);
        q.memcpy(b.data(), y, m * 4);
        q.memcpy(s, seen, 16).wait_and_throw();
        for (size_t i = 0; i < m; ++i) shape += a[i] != b[i];
        shape += sycl::bit_cast<float>(s[0]) != top || s[1];
        sycl::free(y, q);
        for (int k = 0; k < 3; ++k) {
            q.wait();
            auto t = std::chrono::steady_clock::now();
            for (int j = 0; j < 100; ++j) half276::pack(q, kind, r, w, 3, x, h, seen, seen + 1);
            q.wait();
            const double p = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / 100;
            t = std::chrono::steady_clock::now();
            for (int j = 0; j < 100; ++j) half276::unpack(q, kind, r, w, h, x);
            q.wait();
            if (k == 2) std::printf("%u x %u: pack %.4f ms, unpack %.4f ms\n", r, w * 8, p, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / 100);
        }
    }
    std::printf("planes: %ld wrong\n%s\n", shape, wrong || bad || shape || told != over ? "FAIL" : "half276 PASS");
    return wrong || bad || shape || told != over;
}
