// Dense Q8_0 rows for several tokens: the outputs of the DenseRows* forms of GemvQ8P / WsQ8, bit for bit, in less time.
// Found by a kernel search on synthetic data (port/xforge-dense). Two kernels: Tile for 17 to 256 tokens, Write for 4 to 8.
//
// y[t*ys + r] = row r of w * (x + t*xs). A row has C chunks of 32 columns: C*32 int8 values, C half scales, zeros up to a multiple of
// 16 bytes. Column l of chunk c is value byte (c/4)*128 + l*4 + c%4. For one (token, row) there are 32 running float sums from 0, one
// per column index l. Each adds (scale*value)*x over the chunks in ascending order, product rounded first, no fused multiply-add. The
// 32 sums are then added as sg_tree32 does: neighbours, then +2, +4, +8, +16.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include <cstdint>

namespace dense269 {
namespace es = sycl::ext::intel::esimd;
constexpr unsigned row_bytes(unsigned C) { return (C * 34 + 15) & ~15u; }

// The ESIMD back end fuses a multiply and an add whatever -ffp-contract says. An add it cannot see through keeps both roundings.
ESIMD_INLINE void add_to(es::simd<float, 16> &a, es::simd<float, 16> m) {
#ifdef __SYCL_DEVICE_ONLY__
    es::simd<float, 16> r;
    __asm__("add (M1, 16) %0 %1 %2" : "=r"(r.data_ref()) : "r"(a.data()), "r"(m.data()));
    a = r;
#else
    a = a + m;
#endif
}

// One thread owns R rows x T tokens x 16 of the 32 column sums (half h), so an activation serves R rows and a scaled weight T tokens.
// The two halves of a tile are neighbours in a work-group and join the last tree level through local memory. 2D block loads return 0
// outside the surface, which covers partial tiles. Every operand is loaded one step before its use.
template <unsigned C, unsigned R, unsigned T> struct Tile {
    static constexpr unsigned RB = row_bytes(C), WG = 8, G = C / 4, P = 16, B = T < 8 ? T : 8, PW = 2; // PW: prefetch distance in steps
    static_assert(C % 4 == 0 && T <= P);
    unsigned rows, tokens;
    size_t xs, ys;
    const uint8_t *w;
    const float *x;
    float *y;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using namespace es;
        constexpr sycl::ext::oneapi::experimental::properties hint{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
        slm_init<WG / 2 * R * P * 4>();
#ifdef __SYCL_DEVICE_ONLY__
        __asm__ volatile("or (M1_NM, 1) %%cr0(0,0)<1> %%cr0(0,0)<0;1,0> 0x4c0:ud" : : ); // keep denormals, as SYCL kernels do
#endif
        const unsigned lid = it.get_local_linear_id(), h = lid & 1, p = it.get_group_linear_id() * (WG / 2) + lid / 2;
        const unsigned nr = (rows + R - 1) / R, nt = (tokens + T - 1) / T;
        const unsigned r0 = p % nr * R, t0 = p / nr * T;
        const bool on = p < nr * nt;
        simd<float, R * P> res = 0.0f;
        if (on) {
            const auto *wd = reinterpret_cast<const uint32_t *>(w);
            const unsigned ww = RB - 1, wh = rows - 1, xw = C * 128 - 1, xh = tokens - 1, xp = unsigned(xs * 4 - 1);
            for (unsigned g = 0; g < PW; ++g) prefetch_2d<uint32_t, 16, R>(wd, ww, wh, ww, g * 32 + h * 16, r0, hint);
            for (unsigned s = h; s * 32 < C; s += 2) prefetch_2d<uint32_t, 16, R>(wd, ww, wh, ww, C * 8 + s * 16, r0, hint);
            simd<float, 16> acc[R * T];
#pragma unroll
            for (unsigned i = 0; i < R * T; ++i) acc[i] = 0.0f;
            simd<uint32_t, 16 * R> wn = load_2d<uint32_t, 16, R>(wd, ww, wh, ww, h * 16, r0, hint);
            simd<uint32_t, 2 * R> sn = load_2d<uint32_t, 2, R>(wd, ww, wh, ww, C * 8, r0, hint);
            simd<float, 16 * T> xa = load_2d<float, 16, T>(x, xw, xh, xp, h * 16, t0, hint), xb;
            for (unsigned g = 0; g < G; ++g) {
                if (g + PW < G) prefetch_2d<uint32_t, 16, R>(wd, ww, wh, ww, (g + PW) * 32 + h * 16, r0, hint);
                simd<float, 4 * R> sf = simd<sycl::half, 4 * R>(sn.template bit_cast_view<sycl::half>());
                const unsigned gn = std::min(g + 1, G - 1);
                simd<uint32_t, 16 * R> wr = wn;
                wn = load_2d<uint32_t, 16, R>(wd, ww, wh, ww, gn * 32 + h * 16, r0, hint);
                sn = load_2d<uint32_t, 2, R>(wd, ww, wh, ww, C * 8 + gn * 2, r0, hint);
                auto wb = wr.template bit_cast_view<int8_t>();
#pragma unroll
                for (unsigned k = 0; k < 4; ++k) {
                    simd<float, 16> ej;
                    auto &xv = k % 2 ? xb : xa;
                    auto &xn = k % 2 ? xa : xb;
                    const unsigned c = std::min(g * 4 + k + 1, C - 1);
                    xn = load_2d<float, 16, T>(x, xw, xh, xp, c * 32 + h * 16, t0, hint);
#pragma unroll
                    for (unsigned b = 0; b < R * T; b += B) {
                        simd<float, 16> m[B], e;
                        if (b % T == 0) {
                            e = simd<int8_t, 16>(wb.template select<16, 4>(b / T * 64 + k));
                            ej = e * float(sf[b / T * 4 + k]);
                        }
#pragma unroll
                        for (unsigned i = 0; i < B; ++i) m[i] = ej * xv.template select<16, 1>((b + i) % T * 16);
#pragma unroll
                        for (unsigned i = 0; i < B; ++i) add_to(acc[b + i], m[i]);
                    }
                }
            }
#pragma unroll
            for (unsigned j = 0; j < R; ++j) {
                simd<float, 16 * T> a;
#pragma unroll
                for (unsigned t = 0; t < T; ++t) a.template select<16, 1>(t * 16) = acc[j * T + t];
                simd<float, 8 * T> a1 = a.template select<8 * T, 2>(0) + a.template select<8 * T, 2>(1);
                simd<float, 4 * T> a2 = a1.template select<4 * T, 2>(0) + a1.template select<4 * T, 2>(1);
                simd<float, 2 * T> a3 = a2.template select<2 * T, 2>(0) + a2.template select<2 * T, 2>(1);
                res.template select<T, 1>(j * P) = a3.template select<T, 2>(0) + a3.template select<T, 2>(1);
            }
            if (h) {
#pragma unroll
                for (unsigned j = 0; j < R; ++j) slm_block_store<float, P>((lid / 2 * R + j) * P * 4, res.template select<P, 1>(j * P));
            }
        }
        es::barrier();
        if (on && !h) {
            const simd<uint32_t, P> ti(t0, 1);
            const simd<uint64_t, P> off = simd<uint64_t, P>(ti) * uint64_t(ys * 4);
            const simd_mask<P> ok = ti < std::min(tokens, t0 + T);
#pragma unroll
            for (unsigned j = 0; j < R; ++j) {
                simd<float, P> v = res.template select<P, 1>(j * P) + slm_block_load<float, P>((lid / 2 * R + j) * P * 4);
                if (r0 + j < rows) scatter<float, P>(y + r0 + j, off, v, ok);
            }
        }
    }
};
// Few rows or tokens: halve the tile until there are 1024 threads, or it has 4 tokens.
template <unsigned C, unsigned R, unsigned T = 16>
inline sycl::event launch_tile(sycl::queue &q, unsigned rows, unsigned tokens, const uint8_t *w, const float *x, size_t xs, float *y, size_t ys) {
    using K = Tile<C, R, T>;
    const size_t n = size_t((rows + R - 1) / R) * ((tokens + T - 1) / T) * 2;
    if constexpr (T > 4)
        if (n < 1024) return launch_tile<C, R, T / 2>(q, rows, tokens, w, x, xs, y, ys);
    return q.parallel_for(sycl::nd_range<1>((n + K::WG - 1) / K::WG * K::WG, K::WG), K{rows, tokens, xs, ys, w, x, y});
}

// One row and T tokens on one sub-group, which is a work-group of its own, so that few rows spread over all cores. A loop over blocks of
// 32 chunks, not fully unrolled: the launch is so short that fetching a long instruction stream costs more than the loop.
template <unsigned C, unsigned T> struct Write {
    static_assert(C % 32 == 0);
    static constexpr unsigned XB = T >= 3 ? 4 : 2; // chunks per activation load
    unsigned rows, tokens;
    size_t xs, ys;
    const uint8_t *w;
    const float *x;
    float *y;
    template <int N, typename E> static sycl::vec<E, N> load(sycl::sub_group sg, const E *p) { // lane l gets p[l], p[32 + l], ...
        return sg.load<N>(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(const_cast<E *>(p)));
    }
    [[sycl::reqd_sub_group_size(32)]] void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const unsigned lane = sg.get_local_linear_id(), p = it.get_group_linear_id();
        const unsigned ng = (tokens + T - 1) / T, r = p / ng, t0 = p % ng * T; // token groups of one row are neighbours
        const uint8_t *row = w + size_t(r) * row_bytes(C);
        const auto *v = reinterpret_cast<const uint32_t *>(row);
        const auto *h = reinterpret_cast<const uint16_t *>(row + size_t(C) * 32);
        const float *xp = x + size_t(t0) * xs;
        float sum[T];
#pragma unroll
        for (unsigned t = 0; t < T; ++t) sum[t] = 0;
#pragma nounroll
        for (unsigned c = 0; c < C; c += 32) {
            const float d = float(sycl::bit_cast<sycl::half>(load<1>(sg, h + c)[0]));
#pragma unroll
            for (unsigned c0 = c; c0 < c + 32; c0 += 8) {
                const auto q = load<2>(sg, v + c0 * 8);
#pragma unroll
                for (unsigned b = 0; b < 8; b += XB) {
                    sycl::vec<float, XB> xv[T];
#pragma unroll
                    for (unsigned t = 0; t < T; ++t) xv[t] = load<XB>(sg, xp + t * xs + (c0 + b) * 32);
#pragma unroll
                    for (unsigned i = 0; i < XB; ++i) {
                        const unsigned k = b + i;
                        const float e = sycl::select_from_group(sg, d, c0 - c + k) * float(int8_t(uint8_t(q[k / 4] >> (8 * (k % 4)))));
#pragma unroll
                        for (unsigned t = 0; t < T; ++t) sum[t] = sum[t] + e * xv[t][i];
                    }
                }
            }
        }
#pragma unroll
        for (unsigned t = 0; t < T; ++t) {
            float s = sum[t];
#pragma unroll
            for (unsigned d = 1; d < 32; d *= 2) {
                const float o = sycl::select_from_group(sg, s, (lane + d) % 32);
                if (lane % (2 * d) == 0) s = s + o;
            }
            if (lane == 0 && t0 + t < tokens) y[(t0 + t) * ys + r] = s;
        }
    }
};
template <unsigned C, unsigned T>
inline sycl::event launch_write(sycl::queue &q, unsigned rows, unsigned tokens, const uint8_t *w, const float *x, size_t xs, float *y, size_t ys) {
    return q.parallel_for(sycl::nd_range<1>(size_t(rows) * ((tokens + T - 1) / T) * 32, 32), Write<C, T>{rows, tokens, xs, ys, w, x, y});
}

// Where the kernels are correct and were faster. While writing, the narrower matrices keep the engine's tuned forms.
// have: tokens the caller's x buffer holds. Write loads whole groups of up to 4 tokens and drops the sums of those past the last one, so
// it needs up to SPARE more rows of x than tokens. The engine's buffers have 8 spare rows (MTA, see backend_sycl_v41.hpp).
constexpr unsigned SPARE = 3;
template <unsigned C> constexpr bool width = C == 40 || C == 72 || C == 128 || C == 160 || C == 192 || C == 256;
template <unsigned C> inline bool fits(unsigned rows, unsigned tokens, unsigned have, const void *w, const float *x, size_t xs, const float *y, size_t ys) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x);
    if (!width<C> || !rows || x == y || xs < C * 32 || ys < rows || tokens > have) return false;
    if (tokens > 16) return tokens <= 256 && a % 64 == 0 && xs % 16 == 0 && xs < (1u << 22); // 2D block loads
    return (C == 160 || C == 256) && tokens >= 4 && tokens <= 8 && rows <= 1024 && tokens + SPARE <= have && a % 16 == 0 && xs % 4 == 0; // sub-group block loads
}
template <unsigned C>
inline sycl::event launch(sycl::queue &q, unsigned rows, unsigned tokens, const uint8_t *w, const float *x, size_t xs, float *y, size_t ys) {
    if (tokens <= 16) {
        if constexpr (C % 32 == 0) switch (rows <= 64 ? 1 : rows <= 300 ? 2 : (tokens + 1) / 2) { // the fewer rows, the fewer tokens per thread
        case 1: return launch_write<C, 1>(q, rows, tokens, w, x, xs, y, ys);
        case 2: return launch_write<C, 2>(q, rows, tokens, w, x, xs, y, ys);
        case 3: return launch_write<C, 3>(q, rows, tokens, w, x, xs, y, ys);
        default: return launch_write<C, 4>(q, rows, tokens, w, x, xs, y, ys);
        }
    }
    if constexpr (C == 160) {
        if (rows <= 64) return launch_tile<C, 4>(q, rows, tokens, w, x, xs, y, ys);
        if (rows <= 160) return launch_tile<C, 5>(q, rows, tokens, w, x, xs, y, ys);
        return launch_tile<C, 9>(q, rows, tokens, w, x, xs, y, ys);
    } else return launch_tile<C, C == 40 || C == 128 ? 8 : 10>(q, rows, tokens, w, x, xs, y, ys);
}
} // namespace dense269
