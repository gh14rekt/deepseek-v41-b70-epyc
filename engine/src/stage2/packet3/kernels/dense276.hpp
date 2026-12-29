// Dense Q8_0 rows for prompt tiles on the matrix units (XMX). NOT bit-exact with dense269: same weights, other rounding.
//
// y[t*ys + r] = row r of w * (x + t*xs), weights stored as described in dense269.hpp.
// - weight: int8 value times its FP16 chunk scale (times 64, exact), rounded once to FP16 (relative error up to 2^-11).
// - activation: FP16 upper part plus FP16 rest, so about 22 bits of it are used. PLANES=1 drops the rest.
// - sums: FP32 in the systolic array, in another order than dense269.
// Pack writes the activations as packed operand B, 16 tokens per tile, columns in the byte order of the stored weights.
// The weights of a row are then read as they are stored and serve as operand A.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include <cstdint>

namespace dense276 {
namespace es = sycl::ext::intel::esimd;
using H = sycl::half;
constexpr unsigned TT = 16;                                                    // tokens per tile
constexpr unsigned row_bytes(unsigned C) { return (C * 34 + 15) & ~15u; }
constexpr float UP = 64.0f;                                                    // keeps small weights out of the FP16 denormals
// packed size in halves: [tile][plane][group of 4 chunks][64 pairs][16 tokens][2]
constexpr size_t packed(unsigned C, unsigned tokens, unsigned planes) { return size_t((tokens + TT - 1) / TT) * planes * C * 32 * TT; }

template <unsigned C, unsigned PLANES> struct Pack {
    unsigned tokens;
    size_t xs;
    const float *x;
    H *b;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace es;
        // one item: one tile of 16 tokens, half h (16 lanes) of one group of 4 chunks
        const unsigned id = it.get_global_linear_id(), G = C / 4, tile = id / (2 * G), g = id % (2 * G) / 2, h = id & 1;
        simd<H, 2 * 32 * TT> hi, lo; // [pair 0..31][token][2]
        const unsigned t0 = tile * TT;
#pragma unroll
        for (unsigned t = 0; t < TT; ++t) {
            simd<float, 64> v = 0.0f; // [chunk c][lane l]
            if (t0 + t < tokens) {
                const float *p = x + size_t(t0 + t) * xs + size_t(g) * 128 + h * 16;
#pragma unroll
                for (unsigned c = 0; c < 4; ++c) v.template select<16, 1>(c * 16) = block_load<float, 16>(p + c * 32, properties{alignment<4>});
            }
            simd<H, 64> a = v;
            simd<float, 64> back = a;
            simd<H, 64> r = v - back;
            // pair p = 2*lane + c/2, element e = c%2
#pragma unroll
            for (unsigned c = 0; c < 4; ++c)
#pragma unroll
                for (unsigned l = 0; l < 16; ++l) {
                    const unsigned to = (2 * l + c / 2) * 2 * TT + 2 * t + c % 2;
                    hi.template select<1, 1>(to) = a.template select<1, 1>(c * 16 + l);
                    if constexpr (PLANES == 2) lo.template select<1, 1>(to) = r.template select<1, 1>(c * 16 + l);
                }
        }
        H *o = b + size_t(tile) * PLANES * C * 32 * TT + (size_t(g) * 2 + h) * 64 * TT;
#pragma unroll
        for (unsigned i = 0; i < 1024; i += 256) block_store<uint32_t, 128>(reinterpret_cast<uint32_t *>(o + i), hi.template select<256, 1>(i).template bit_cast_view<uint32_t>().read(), properties{alignment<64>});
        if constexpr (PLANES == 2) {
            o += size_t(C) * 32 * TT;
#pragma unroll
            for (unsigned i = 0; i < 1024; i += 256) block_store<uint32_t, 128>(reinterpret_cast<uint32_t *>(o + i), lo.template select<256, 1>(i).template bit_cast_view<uint32_t>().read(), properties{alignment<64>});
        }
    }
};

// One tile of 16 tokens x R rows, its columns split over the S threads of a work-group, which add their parts through local memory.
template <unsigned C, unsigned R, unsigned PLANES, unsigned S, unsigned PF = 3> struct Mul { // PF: 1 prefetch weights, 2 activations
    static_assert(C % 4 == 0 && R % 8 == 0 && R <= 32);
    static constexpr unsigned RB = row_bytes(C), G = C / 4, AHEAD = 2;
    unsigned rows, tokens;
    size_t ys;
    const uint8_t *w;
    const H *b;
    float *y;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    static ESIMD_INLINE void ahead(const uint32_t *wd, unsigned wh, const H *bt, unsigned g, unsigned r0) {
        using namespace es;
        constexpr sycl::ext::oneapi::experimental::properties hint{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
        if constexpr (PF & 1) {
            prefetch_2d<uint32_t, 16, R>(wd, RB - 1, wh, RB - 1, g * 32, r0, hint);
            prefetch_2d<uint32_t, 16, R>(wd, RB - 1, wh, RB - 1, g * 32 + 16, r0, hint);
        }
        if constexpr (PF & 2)
#pragma unroll
        for (unsigned p = 0; p < PLANES; ++p) {
            const auto *bp = reinterpret_cast<const uint32_t *>(bt + size_t(p) * C * 32 * TT + size_t(g) * 128 * TT);
#pragma unroll
            for (unsigned k = 0; k < 16; ++k) prefetch<uint32_t, 64>(bp + k * 64, hint);
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace es;
        constexpr sycl::ext::oneapi::experimental::properties hint{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
        constexpr sycl::ext::oneapi::experimental::properties whole{alignment<64>, cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
        if constexpr (S > 1) slm_init<S * R * TT * 4>();
        const unsigned nr = (rows + R - 1) / R, id = it.get_group_linear_id(), part = it.get_local_linear_id(), r0 = id % nr * R, tile = id / nr;
        const auto *wd = reinterpret_cast<const uint32_t *>(w);
        const unsigned ww = RB - 1, wh = rows - 1, g0 = part * G / S, g1 = (part + 1) * G / S;
        const H *bt = b + size_t(tile) * PLANES * C * 32 * TT;
        prefetch_2d<uint32_t, 16, R>(wd, ww, wh, ww, C * 8 + g0 * 2, r0, hint);
#pragma unroll 1
        for (unsigned g = g0; g < g0 + AHEAD && g < g1; ++g) ahead(wd, wh, bt, g, r0);
        simd<float, 16 * R> acc = 0.0f; // [row][token]
#pragma unroll 1
        for (unsigned g = g0; g < g1; ++g) {
            if (g + AHEAD < g1) ahead(wd, wh, bt, g + AHEAD, r0);
            simd<uint32_t, 2 * R> sw = load_2d<uint32_t, 2, R>(wd, ww, wh, ww, C * 8 + g * 2, r0, hint);
            simd<uint32_t, 32 * R> raw;
            raw.template select<16 * R, 1>(0) = load_2d<uint32_t, 16, R>(wd, ww, wh, ww, g * 32, r0, hint);
            raw.template select<16 * R, 1>(16 * R) = load_2d<uint32_t, 16, R>(wd, ww, wh, ww, g * 32 + 16, r0, hint);
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                simd<uint32_t, 512 * PLANES> bw;
#pragma unroll
                for (unsigned p = 0; p < PLANES; ++p)
#pragma unroll
                    for (unsigned k = 0; k < 4; ++k)
                        bw.template select<128, 1>(p * 512 + k * 128) = block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(bt + size_t(p) * C * 32 * TT + (size_t(g) * 2 + h) * 64 * TT + k * 256), whole);
                simd<H, 4 * R> sc = sw.template bit_cast_view<H>().read() * H(UP);
                auto by = raw.template bit_cast_view<int8_t>();
                simd<H, 64 * R> a;
#pragma unroll
                for (unsigned r = 0; r < R; ++r) {
                    simd<H, 64> v = simd<int8_t, 64>(by.template select<64, 1>(h * 64 * R + r * 64));
                    simd<H, 4> s4 = sc.template select<4, 1>(r * 4);
                    a.template select<64, 1>(r * 64) = v * s4.template replicate<16>();
                }
#pragma unroll
                for (unsigned k = 0; k < 4; ++k)
#pragma unroll
                    for (unsigned q = 0; q < R; q += 8) {
                        simd<H, 128> av;
#pragma unroll
                        for (unsigned i = 0; i < 8; ++i) av.template select<16, 1>(i * 16) = a.template select<16, 1>((q + i) * 64 + k * 16);
                        simd<float, 128> c = acc.template select<128, 1>(q * 16);
#pragma unroll
                        for (unsigned p = 0; p < PLANES; ++p) {
                            simd<H, 256> bv = bw.template select<128, 1>(p * 512 + k * 128).template bit_cast_view<H>().read();
                            c = xmx::dpas<8, 8, float, float, H, H>(c, bv, av);
                        }
                        acc.template select<128, 1>(q * 16) = c;
                    }
            }
        }
        if constexpr (S > 1) {
            if (part) {
#pragma unroll
                for (unsigned q = 0; q < R; q += 8) slm_block_store<float, 128>((part * R + q) * TT * 4, acc.template select<128, 1>(q * 16).read(), properties{alignment<64>});
            }
            es::barrier();
            if (part) return;
#pragma unroll 1
            for (unsigned o = 1; o < S; ++o)
#pragma unroll
                for (unsigned q = 0; q < R; q += 8) acc.template select<128, 1>(q * 16) += slm_block_load<float, 128>((o * R + q) * TT * 4, properties{alignment<64>});
        }
        const simd<uint32_t, 16> ti(tile * TT, 1);
        const simd<uint64_t, 16> off = simd<uint64_t, 16>(ti) * uint64_t(ys * 4);
        const simd_mask<16> ok = ti < tokens;
#pragma unroll
        for (unsigned r = 0; r < R; ++r)
            if (r0 + r < rows) scatter<float, 16>(y + r0 + r, off, simd<float, 16>(acc.template select<16, 1>(r * 16) * (1.0f / UP)), ok);
    }
};

template <unsigned C, unsigned PLANES> inline sycl::event pack(sycl::queue &q, unsigned tokens, const float *x, size_t xs, H *b) {
    const size_t n = size_t((tokens + TT - 1) / TT) * (C / 4) * 2;
    return q.parallel_for(sycl::nd_range<1>(n, 1), Pack<C, PLANES>{tokens, xs, x, b});
}
template <unsigned C, unsigned R, unsigned PLANES, unsigned S, unsigned PF = 3>
inline sycl::event mul(sycl::queue &q, unsigned rows, unsigned tokens, const uint8_t *w, const H *b, float *y, size_t ys) {
    const size_t n = size_t((rows + R - 1) / R) * ((tokens + TT - 1) / TT) * S;
    return q.parallel_for(sycl::nd_range<1>(n, S), Mul<C, R, PLANES, S, PF>{rows, tokens, ys, w, b, y});
}

constexpr size_t ROOM = packed(256, 256, 1);                                  // halves for the widest matrix and a whole prompt tile
// Pack, then 16 rows per thread group, activations in one plane. Few rows: more threads share the columns of a tile.
template <unsigned C, typename Note>
inline void launch(sycl::queue &q, unsigned rows, unsigned tokens, const uint8_t *w, const float *x, size_t xs, float *y, size_t ys, H *b, const Note &note) {
    static_assert(packed(C, 256, 1) <= ROOM);
    note(pack<C, 1>(q, tokens, x, xs, b));
    const size_t n = size_t((rows + 15) / 16) * ((tokens + TT - 1) / TT);
    note(n >= 512   ? mul<C, 16, 1, 1, 0>(q, rows, tokens, w, b, y, ys)
         : n >= 256 ? mul<C, 16, 1, 2, 0>(q, rows, tokens, w, b, y, ys)
         : n >= 128 ? mul<C, 16, 1, 4, 0>(q, rows, tokens, w, b, y, ys)
                    : mul<C, 16, 1, 8, 0>(q, rows, tokens, w, b, y, ys));
}
} // namespace dense276
