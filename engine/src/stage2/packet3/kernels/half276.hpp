// FP16 on the wire between the cards, FP32 everywhere else. NOT bit-exact: every value that travels is rounded once, to nearest even.
//
// A plane has `rows` rows of 8 strips, one per card, `strip` values each. A card packs its own strip into the FP16 plane, the copy engines
// carry it to the seven others, and each card unpacks all eight strips, its own too, so that all cards go on with the same values.
#pragma once
#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>

namespace half276 {
constexpr unsigned act_rows = 1792, act_strip = 288, out_rows = 256, out_strip = 640, oa_strip = 1024;           // oa: 256 rows of output-a
constexpr unsigned WG = 64;
constexpr unsigned words(unsigned rows, unsigned strip) { return rows * strip * 8 / 2; }                       // in 4-byte words
constexpr unsigned act_words = words(act_rows, act_strip), out_words = words(out_rows, out_strip);
constexpr unsigned total = 2 * (act_words + out_words) + 2 * act_words;
static_assert(act_words % 32 == 0 && out_words % 32 == 0);                                                      // 128-byte lines
constexpr unsigned act_at(unsigned i) { return i * act_words; }
constexpr unsigned out_at(unsigned i) { return 2 * act_words + i * out_words; }
// Exchanges on the compute queue take turns on two planes of their own. A peer may still unpack exchange k when a faster card launches
// k + 1, never when it launches k + 2: that waits for the end of k + 1 on every card.
constexpr unsigned direct_at(unsigned i) { return 2 * (act_words + out_words) + i * act_words; }
static_assert(words(out_rows, oa_strip) <= act_words && out_words <= act_words);
// The carried attention exchanges borrow the planes of the expert visits. Every card drains its queues between two visits.
constexpr unsigned oa_at(unsigned slot) { return act_at(slot & 1); }
// What the packed values looked like. Largest finite magnitude, as float bits, and values that FP16 cannot hold.
enum Kind : unsigned { ACT, OUT, OA };        // OUT: rows of h values, expert outputs and output-b
struct Seen { uint32_t max[3]{}, over[3]{}; };
#ifdef OWN_LAB_FORCE276
// Test builds only: values from `most` on count as out of range on card `card` (-1: all), so that a real prompt takes the repeat path.
struct Force { float most = 1e38f; int card = -1; };
inline Force force;
#endif

// Rows of h values travel divided by 8. The largest one seen is 16,114, FP16 ends at 65,504. A power of two costs no rounding, except that
// values below 2^-11 lose bits earlier than they would have.
constexpr float scale_of(Kind k) { return k == OUT ? 0.125f : 1.0f; }
struct Pack {
    unsigned rows, strip, me;
    float scale;
    const float *x;
    sycl::half *y;
    uint32_t *max, *over;
#ifdef OWN_LAB_FORCE276
    float most;
#endif
    void operator()(sycl::nd_item<1> it) const {
        const size_t k = it.get_global_linear_id(), n = size_t(rows) * strip;
        float seen = 0.0f;
        uint32_t bad = 0;
        if (k < n) {
            const size_t at = k / strip * (size_t(strip) * 8) + size_t(me) * strip + k % strip;
            const float v = x[at] * scale, a = sycl::fabs(v);
            // From 65520 on to nearest even gives infinity; the comparison is false for a NaN too. The prompt is then read again
            // with the exact kernels. Until it ends, the other layers get a finite value in place of this one.
            float top = 65504.0f;
            bool fits = a < 65520.0f;
#ifdef OWN_LAB_FORCE276
            if (!(a < most * scale)) fits = false, top = sycl::fmin(top, most * scale);
#endif
            y[at] = sycl::half(fits ? v : sycl::copysign(top, v));
            if (fits) seen = a / scale;
            else bad = 1;
        }
        const float m = sycl::reduce_over_group(it.get_group(), seen, sycl::maximum<float>());
        const uint32_t b = sycl::reduce_over_group(it.get_group(), bad, sycl::plus<uint32_t>());
        if (it.get_local_linear_id() == 0) {
            using A = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>;
            A(*max).fetch_max(sycl::bit_cast<uint32_t>(m));
            if (b) A(*over).fetch_add(b);
        }
    }
};
struct Unpack {
    size_t n;
    float back;
    const sycl::half *x;
    float *y;
    void operator()(sycl::nd_item<1> it) const {
        const size_t k = it.get_global_linear_id();
        if (k < n) y[k] = float(x[k]) * back;
    }
};
inline size_t round(size_t n) { return (n + WG - 1) / WG * WG; }
template <class Q> sycl::event pack(Q &q, Kind kind, unsigned rows, unsigned strip, unsigned me, const float *x, float *plane, uint32_t *max, uint32_t *over) {
    return q.parallel_for(sycl::nd_range<1>(round(size_t(rows) * strip), WG), Pack{rows, strip, me, scale_of(kind), x, reinterpret_cast<sycl::half *>(plane), max, over
#ifdef OWN_LAB_FORCE276
        , force.card < 0 || force.card == int(me) ? force.most : 1e38f
#endif
    });
}
template <class Q> sycl::event unpack(Q &q, Kind kind, unsigned rows, unsigned strip, const float *plane, float *y) {
    const size_t n = size_t(rows) * strip * 8;
    return q.parallel_for(sycl::nd_range<1>(round(n), WG), Unpack{n, 1.0f / scale_of(kind), reinterpret_cast<const sycl::half *>(plane), y});
}
} // namespace half276
