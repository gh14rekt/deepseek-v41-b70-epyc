// Routed MXFP4 experts in ESIMD: the outputs of RoutedMXFP4G2<8, true, 2>, bit for bit, in about a third of its time.
// Found by a kernel search on synthetic data (port/xforge-routed) and then given the slot map and the three weight banks.
//
// Per (slot, row) there are 32 running float sums, one per column index modulo 32. Each adds (d*v)*x over the blocks in
// ascending order, product rounded first, no fused multiply-add. The 32 sums are then added in the order of
// reduce_over_group on a 32-wide sub-group (halving: 16+16, 8+8, 4+4, 2+2, 1+1).
//
// One hardware thread computes R rows of one group for its K slots. Weights and activations come in with block loads.
// Decode: a code's low three bits placed at bit 9 of a half are v * 2^-15 exactly (code 1 is a half denormal), sign at bit 15.
// Register blocks are separate small vectors indexed by constants only: one large vector makes the compiler copy it.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include "stage2/packet3/kernels/routed_mxfp4g_v2.hpp"

namespace routed268 {
using G = ops41sycl::RUGrp;
namespace es = sycl::ext::intel::esimd;
// R: rows per thread. STEP: blocks per step. GRF: registers per thread.
// AHEAD: up to this many blocks of activations (slots x blocks) are requested together at the start of a step.
// DIST: prefetch distance in steps. WG: threads per work-group. ITEMS: most threads of a launch, tiles beyond that wrap around.
constexpr unsigned MT = 8, R = 2, STEP = 8, AHEAD = 24, GRF = 128, DIST = 1, WG = 8, ITEMS = 65536;
using Lanes = es::simd<float, 32>;
using Row = es::simd<uint32_t, STEP / 4 * 17>;

template <typename T, int N> ESIMD_INLINE es::simd<T, N> load(const T *p) {
    return es::block_load<T, N>(p, es::properties{es::alignment<4>, es::cache_hint_L1<es::cache_hint::cached>,
                                                  es::cache_hint_L2<es::cache_hint::cached>});
}

// A product the backend cannot fuse with the add that follows (it forms mad in spite of -ffp-contract=off).
ESIMD_INLINE Lanes mul(Lanes a, Lanes b) {
    Lanes p;
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("mul (M1, 32) %0 %1 %2" : "=r"(p.data_ref()) : "r"(a.data()), "r"(b.data()));
#else
    p = a * b;
#endif
    return p;
}

// v(code) * 2^-15 of the 32 codes of a block.
ESIMD_INLINE Lanes codes(es::simd<uint8_t, 16> c) {
    es::simd<uint16_t, 16> w = c;
    es::simd<int16_t, 32> s;
    s.select<16, 1>(0) = w << 12;
    s.select<16, 1>(16) = w << 8;
    s = s >> 3;
    s = s & (int16_t)0x8E00;
    es::simd<sycl::half, 32> h = s.bit_cast_view<sycl::half>();
    Lanes f = h;
    return f;
}

// One step, any scale: d * 2^15 leaves the float range for e > 240, so it is applied in two exact factors. Compact code.
template <unsigned K>
ESIMD_INLINE void step_any(Row (&w)[R], const float *const *xs, Lanes (&sums)[R][K]) {
#pragma nounroll
    for (unsigned b = 0; b < STEP; ++b) {
#pragma unroll
        for (unsigned j = 0; j < R; ++j) {
            auto by = w[j].template bit_cast_view<uint8_t>();
            const uint32_t e = (uint8_t)by[b * 17], e1 = e >= 128 ? e - 64 : e;
            es::simd<uint8_t, 16> c = by.template select<16, 1>(b * 17 + 1);
            Lanes dv = codes(c) * sycl::bit_cast<float>((e1 + 14) << 23);
            dv = dv * (e >= 128 ? 0x1p64f : 1.0f);
#pragma unroll
            for (unsigned i = 0; i < K; ++i) sums[j][i] += mul(dv, load<float, 32>(xs[i] + (size_t)b * 32));
        }
    }
}

// d * 2^15 of the blocks of a step, row after row; e <= 240.
using Scales = es::simd<float, R * STEP>;

// d*v of block b for the R rows.
ESIMD_INLINE void decode(Row (&w)[R], Scales &sc, unsigned b, Lanes (&dv)[R]) {
#pragma unroll
    for (unsigned j = 0; j < R; ++j) {
        es::simd<uint8_t, 16> c = w[j].template bit_cast_view<uint8_t>().template select<16, 1>(b * 17 + 1);
        dv[j] = codes(c) * (float)sc[j * STEP + b];
    }
}

// One step with every e <= 240.
template <unsigned K>
ESIMD_INLINE void step(Row (&w)[R], Scales &sc, const float *const *xs, Lanes (&sums)[R][K]) {
    constexpr unsigned XB = K * 8 <= AHEAD ? 8 : K * 4 <= AHEAD ? 4 : 2; // blocks of activations requested together
    es::simd<float, 64> xa[K][XB / 2];
#pragma unroll
    for (unsigned b = 0; b < STEP; ++b) {
        if (b % XB == 0) {
#pragma unroll
            for (unsigned i = 0; i < K; ++i)
#pragma unroll
                for (unsigned a = 0; a < XB; a += 2) xa[i][a / 2] = load<float, 64>(xs[i] + (b + a) * 32);
        }
        // Block by block over all slots: two adds to one sum are then K * R products apart.
        Lanes dv[R];
        decode(w, sc, b, dv);
#pragma unroll
        for (unsigned i = 0; i < K; ++i) {
            Lanes x = xa[i][b % XB / 2].template select<32, 1>(b % 2 * 32);
#pragma unroll
            for (unsigned j = 0; j < R; ++j) sums[j][i] += mul(dv[j], x);
        }
    }
}

// Weights of the step at row, R rows.
ESIMD_INLINE void weights(Row (&w)[R], const uint8_t *row, size_t rb) {
#pragma unroll
    for (unsigned j = 0; j < R; ++j) {
        const uint32_t *p = (const uint32_t *)(row + j * rb);
        w[j].template select<STEP * 4, 1>(0) = load<uint32_t, STEP * 4>(p);
        w[j].template select<STEP / 4, 1>(STEP * 4) = load<uint32_t, STEP / 4>(p + STEP * 4);
    }
}

// Prefetch for block b, DIST steps after the one at row and px: the weights of this thread's rows, and the activations of
// one slot (px). The threads of a work-group take a slot each: they run the same group of slots at about the same block
// and share the L1.
ESIMD_INLINE void ahead(const uint8_t *row, size_t rb, const float *px, unsigned b, unsigned nb) {
    if (b >= nb) return;
    const es::properties hints{es::alignment<4>, es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
#pragma unroll
    for (unsigned a = 0; a < STEP; a += 2) es::prefetch<float, 64>(px + (DIST * STEP + a) * 32, hints);
#pragma unroll
    for (unsigned j = 0; j < R; ++j) {
        const uint32_t *p = (const uint32_t *)(row + j * rb + DIST * STEP * 17);
        if (b + 2 * STEP <= nb) es::prefetch<uint32_t, 64>(p, hints);
        else es::prefetch<uint32_t, 32>(p, hints); // stays inside the row
    }
}

// K >= cnt; the sums of slots from cnt on are not stored. ANY: takes every scale. Otherwise returns false, with nothing
// stored, when it meets a scale above 240: one slow instance serves all K, which keeps the kernel small.
template <unsigned K, bool ANY = false>
ESIMD_INLINE bool tile(const uint8_t *row, size_t rb, unsigned nb, const float *const *xs, const float *px, const uint32_t *slot,
                       unsigned cnt, unsigned rows, unsigned r, float *out) {
    Lanes sums[R][K];
#pragma unroll
    for (unsigned j = 0; j < R; ++j)
#pragma unroll
        for (unsigned i = 0; i < K; ++i) sums[j][i] = 0.0f;
    // Pointers advance once per step, so that a load address is a base and a constant.
    const float *xb[K];
#pragma unroll
    for (unsigned i = 0; i < K; ++i) xb[i] = xs[i];
    for (unsigned b = 0; b < nb; b += STEP) {
        Row w[R];
        ahead(row, rb, px, b + DIST * STEP, nb);
        weights(w, row, rb);
        if constexpr (ANY) {
            step_any<K>(w, xb, sums);
        } else {
            es::simd<uint8_t, R * STEP> e;
#pragma unroll
            for (unsigned j = 0; j < R; ++j)
                e.template select<STEP, 1>(j * STEP) = w[j].template bit_cast_view<uint8_t>().template select<STEP, 17>(0);
            if ((e > (uint8_t)240).any()) return false;
            es::simd<uint32_t, R * STEP> bits = e;
            bits = (bits + 14u) << 23;
            Scales sc = bits.template bit_cast_view<float>();
            step<K>(w, sc, xb, sums);
        }
        row += STEP * 17;
        px += STEP * 32;
#pragma unroll
        for (unsigned i = 0; i < K; ++i) xb[i] += STEP * 32;
    }
#pragma unroll
    for (unsigned i = 0; i < K; ++i) {
        es::simd<float, R> v;
#pragma unroll
        for (unsigned j = 0; j < R; ++j) {
            Lanes s = sums[j][i];
            es::simd<float, 16> s16 = s.template select<16, 1>(0) + s.template select<16, 1>(16);
            es::simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
            es::simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
            es::simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
            v[j] = (float)s2[0] + (float)s2[1];
        }
        if (i < cnt) es::block_store<float, R>(out + (size_t)slot[i] * rows + r, v, es::properties{es::alignment<4>});
    }
    return true;
}

struct Kernel {
    unsigned rows, cols, nexp, hot;
    bool per_slot_x;
    const uint8_t *w, *cold, *retained;
    const uint32_t *map;
    const float *x;
    const uint32_t *grp;
    float *out;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const unsigned n = (unsigned)it.get_global_range(0), nb = cols / 32, tiles = rows / R;
        const size_t rb = (size_t)nb * 17;
        const unsigned np = grp[0] * tiles;
        for (unsigned p = (unsigned)it.get_global_id(0); p < np; p += n) {
            const unsigned u = p / tiles, r = p % tiles * R, cnt = grp[G::CNT + u];
            es::simd<uint32_t, MT> sl = load<uint32_t, MT>(grp + G::SLOT + u * G::CAP);
            // the bank rules of RoutedMXFP4G2: map[first slot], or the group's own index
            uint32_t ex = map ? map[(uint32_t)sl[0]] : grp[G::EXP + u];
            ex = ex < nexp ? ex : 0u;
            const uint8_t *bank = w;
            if (retained && ex >= hot + 48u) { bank = retained; ex -= hot + 48u; }
            else if (cold && ex >= hot) { bank = cold; ex -= hot; }
            const uint8_t *row = bank + ((size_t)ex * rows + r) * rb;
            uint32_t slot[MT];
            const float *xs[MT];
#pragma unroll
            for (unsigned i = 0; i < MT; ++i) {
                const uint32_t s = i < cnt ? (uint32_t)sl[i] : 0u;
                slot[i] = s;
                xs[i] = x + (size_t)(per_slot_x ? (s / 6 * 7 + s % 6) : s / 6) * cols;
            }
            // the threads of a work-group prefetch the activations of one slot each
            const float *px = xs[(unsigned)it.get_local_id(0) % cnt];
            bool done;
            if (cnt == 1) done = tile<1>(row, rb, nb, xs, px, slot, cnt, rows, r, out);
            else if (cnt == 2) done = tile<2>(row, rb, nb, xs, px, slot, cnt, rows, r, out);
            else if (cnt == 3) done = tile<3>(row, rb, nb, xs, px, slot, cnt, rows, r, out);
            else if (cnt == 4) done = tile<4>(row, rb, nb, xs, px, slot, cnt, rows, r, out);
            else if (cnt == 5) done = tile<5>(row, rb, nb, xs, px, slot, cnt, rows, r, out);
            else if (cnt == 6) done = tile<6>(row, rb, nb, xs, px, slot, cnt, rows, r, out);
            else if (cnt == 7) done = tile<7>(row, rb, nb, xs, px, slot, cnt, rows, r, out);
            else done = tile<8>(row, rb, nb, xs, px, slot, cnt, rows, r, out);
            if (!done) tile<MT, true>(row, rb, nb, xs, px, slot, cnt, rows, r, out);
        }
    }
};

// What the kernel was checked for. Everything else stays on RoutedMXFP4G2.
template <typename K> constexpr bool groups_of_eight = false; // the group table this kernel reads
template <bool B, unsigned T> constexpr bool groups_of_eight<q4group::RoutedMXFP4G2<MT, B, T>> = true;
template <typename K> inline bool fits(const K &k, unsigned slots) {
    return groups_of_eight<K> && slots && slots <= G::MAXU && k.rows && k.rows % R == 0 && k.cols && k.cols % 256 == 0 && k.spt == 6 &&
           k.xtok == (k.per_slot_x ? 7 * k.cols : k.cols);
}
template <typename K>
inline sycl::event launch(sycl::queue &q, const K &k, unsigned slots, const uint8_t *w, const float *x, const uint32_t *grp, float *out) {
    const size_t n = std::min<size_t>((size_t(slots) * k.rows / R + WG - 1) / WG * WG, ITEMS);
    const sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<GRF>};
    return q.parallel_for(sycl::nd_range<1>(n, WG), props,
                          Kernel{k.rows, k.cols, k.nexp, k.hot, k.per_slot_x, w, k.cold, k.retained86, k.map, x, grp, out});
}
} // namespace routed268
