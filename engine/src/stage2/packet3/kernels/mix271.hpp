// Dot products of the stream mix for many tokens: what SkDotsWM<8> gives the finish, bit for bit, in about half its time.
// Found by a kernel search on synthetic data (port/xforge-mix).
//
// For each token t and row r < 25 over N = 20480 floats a = streams + t*ss: r < 24: sum of fn[r*N + i] * a[i]; r == 24: sum of a[i]^2.
// out[t*os + r*8 + k], k < 8, are doubles. The reader adds the 8 values of a row in order from 0.0 to T and uses only
//   r < 24: float(T);   r == 24: float(1 / sqrt(T / N + 1e-20)).
// Those 25 floats equal the ones of the reference sum: 8 segments of 2560, in a segment 32 running double sums of the exact products, one
// per i modulo 32 in ascending order, added as a tree of neighbours; T adds the 8 segments in order. The partial sums themselves differ, as
// they already do in SkDotsWM<8>.
//
// A work-group of 32 large-GRF threads takes 8 tokens, each thread 640 consecutive i of all 24 + 8 rows. A row piece is scaled by a power
// of two to 48 bit fixed point and cut into 6 byte digits. The systolic array forms the exact digit products, one int32 sum per digit
// weight; the lowest weights are dropped. The error is bounded from the maxima and norms of the pieces: dropped products, lost bits, and
// every double rounding of this sum and of the reference. A (token, row) whose bound does not settle the final float is redone with the
// reference sum by the same work-group.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include <utility>
namespace mix271 {
constexpr unsigned N = 20480, SEG = 8;
namespace es = sycl::ext::intel::esimd;
namespace sx = sycl::ext::intel::experimental;
namespace ox = sycl::ext::oneapi::experimental;
template <typename T, int W> using V = es::simd<T, W>;
constexpr unsigned TOK = 8, ROWS = 25, THR = 32, LEN = N / THR, CH = 32; // tokens and threads per group, elements per thread and per chunk
constexpr int DG = 6, LOW = 4, ND = 2 * DG - 1 - LOW; // digit products below weight 256^LOW are dropped and bounded
constexpr float DROP = float(LEN) * 65025.0f * (4 * 0x1p24f + 3 * 0x1p16f + 2 * 0x1p8f + 1);
constexpr unsigned SLM_B = THR * TOK * ROWS * 8, SLM_F = SLM_B + THR * TOK * ROWS * 4, SLM_SIZE = SLM_F + 1024;
constexpr float P60 = 0x1p-60f;

// Float arithmetic may flush denormals: maxima are taken on the bits, the bound has a term for flushed values.
ESIMD_INLINE V<int, 16> bits(V<float, 16> v) { return v.bit_cast_view<int>().read(); }
ESIMD_INLINE V<float, 16> flt(V<int, 16> v) { return v.bit_cast_view<float>().read(); }
struct Stat {
    V<int, 16> mx;      // bits of the largest |x| of a row piece
    V<unsigned, 16> mn; // bits of the smallest nonzero |x|, less one
};
// one row piece
template <int R> ESIMD_INLINE void scan(const float *p, Stat &q) {
    V<int, LEN> v;
#pragma unroll
    for (unsigned c = 0; c < LEN; c += 64) v.template select<64, 1>(c) = es::block_load<int, 64>(reinterpret_cast<const int *>(p + c));
    V<int, 64> m = 0;
    V<unsigned, 64> n = 0xffffffffu;
#pragma unroll
    for (unsigned c = 0; c < LEN; c += 64) {
        V<int, 64> x = v.template select<64, 1>(c) & 0x7fffffff;
        m = es::max(m, x);
        x -= 1;
        n = es::min(n, V<unsigned, 64>(x.bit_cast_view<unsigned>().read()));
    }
    q.mx[R] = es::hmax<int>(m);
    q.mn[R] = es::hmin<unsigned>(n);
}
// power of two above m
ESIMD_INLINE V<float, 16> scale_of(V<int, 16> m) {
    V<float, 16> s = flt(m & 0x7f800000) * 2.0f;
    return es::max(s, V<float, 16>(P60));
}
struct Src {
    const float *fn, *st;
    unsigned stp, sth; // pitch - 1 in bytes, height - 1
};
// 8 consecutive i of 16 rows, x[i][row]; half 0: fn rows 0-15, half 1: fn rows 16-23 and the 8 tokens
template <int HALF> ESIMD_INLINE V<float, 128> load8(const Src &s, unsigned x) {
    if constexpr (HALF == 0) {
        return es::load_2d<float, 8, 16, 1, true, false>(s.fn, N * 4 - 1, 23, N * 4 - 1, x, 0);
    } else {
        V<float, 64> f = es::load_2d<float, 8, 8, 1, true, false>(s.fn, N * 4 - 1, 23, N * 4 - 1, x, 16);
        V<float, 64> a = es::load_2d<float, 8, 8, 1, true, false>(s.st, N * 4 - 1, s.sth, s.stp, x, 0);
        V<float, 128> r;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            r.template select<8, 1>(i * 16) = f.template select<8, 1>(i * 8);
            r.template select<8, 1>(i * 16 + 8) = a.template select<8, 1>(i * 8);
        }
        return r;
    }
}
// 32 consecutive i of 16 rows to 48 bit fixed point, cut into digits d[k]: [i / 4][row][i % 4]
template <int HALF> ESIMD_INLINE void digits(const Src &s, unsigned x, V<float, 16> s24, V<unsigned char, 512> *d) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        V<float, 128> f = load8<HALF>(s, x + c * 8);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int at = (c * 2 + i / 4) * 64 + i % 4;
            V<float, 16> v = f.template select<16, 1>(i * 16);
            v = v * s24;                         // |v| < 2^23, exact
            V<float, 16> h = es::rnde<float>(v); // exact down to the conversion of l, which drops less than one unit
            V<float, 16> l = (v - h) * 0x1p24f;
            V<int, 16> li = l, hi = h;
            hi += li >> 24; // value = hi * 2^24 + (li & 0xffffff)
            auto lb = li.template bit_cast_view<unsigned char>();
            auto hb = hi.template bit_cast_view<unsigned char>();
            d[0].template select<16, 4>(at) = lb.template select<16, 4>(0);
            d[1].template select<16, 4>(at) = lb.template select<16, 4>(1);
            d[2].template select<16, 4>(at) = lb.template select<16, 4>(2);
            d[3].template select<16, 4>(at) = hb.template select<16, 4>(0);
            d[4].template select<16, 4>(at) = hb.template select<16, 4>(1);
            d[5].template select<16, 4>(at) = hb.template select<16, 4>(2);
        }
    }
}
template <int J, int K> ESIMD_INLINE void mac(V<int, 128> *acc, V<unsigned char, 512> *b, V<unsigned char, 256> *a) {
    using BT = std::conditional_t<J == DG - 1, signed char, unsigned char>;
    using AT = std::conditional_t<K == DG - 1, signed char, unsigned char>;
    V<BT, 512> bv = b[J].template bit_cast_view<BT>().read();
    V<AT, 256> av = a[K].template bit_cast_view<AT>().read();
    acc[J + K - LOW] = es::xmx::dpas<8, 8, int, int, BT, AT>(acc[J + K - LOW], bv, av);
}
// neighbours in this order have different sums
ESIMD_INLINE void macs(V<int, 128> *acc, V<unsigned char, 512> *b, V<unsigned char, 256> *a) {
    mac<0, 4>(acc, b, a), mac<0, 5>(acc, b, a), mac<1, 5>(acc, b, a), mac<2, 5>(acc, b, a), mac<3, 5>(acc, b, a), mac<4, 5>(acc, b, a), mac<5, 5>(acc, b, a);
    mac<1, 3>(acc, b, a), mac<1, 4>(acc, b, a), mac<2, 4>(acc, b, a), mac<3, 4>(acc, b, a), mac<4, 4>(acc, b, a), mac<5, 4>(acc, b, a);
    mac<2, 2>(acc, b, a), mac<2, 3>(acc, b, a), mac<3, 3>(acc, b, a), mac<4, 3>(acc, b, a), mac<5, 3>(acc, b, a);
    mac<3, 1>(acc, b, a), mac<3, 2>(acc, b, a), mac<4, 2>(acc, b, a), mac<5, 2>(acc, b, a);
    mac<4, 0>(acc, b, a), mac<4, 1>(acc, b, a), mac<5, 1>(acc, b, a), mac<5, 0>(acc, b, a);
}
// 32 floats as doubles, denormals, infinities and NaNs too
ESIMD_INLINE V<double, 32> exact(V<int, 32> i) {
    // rebias the exponent with integer operations, the conversion would run at the rate of double arithmetic
    V<int, 64> w;
    w.select<32, 2>(0) = i << 29;
    V<int, 32> h = ((i >> 3) & 0x8fffffff) + 0x38000000;
    h.merge(V<int, 32>(h + 0x38000000), (i & 0x7f800000) == 0x7f800000); // exponent 255 becomes 2047
    w.select<32, 2>(1) = h;
    V<double, 32> d = w.bit_cast_view<double>().read();
    es::simd_mask<32> tiny = (i & 0x7f800000) == 0;
    if (tiny.any()) {
        V<int, 32> m = i & 0x7fffff;
        m.merge(V<int, 32>(-m), i < 0);
        V<double, 32> e = m;
        d.merge(V<double, 32>(e * 0x1p-149), tiny);
    }
    return d;
}
// segment of a row, the reference sum
ESIMD_INLINE double segment(const float *a, const float *b) {
    V<double, 32> acc = 0.0;
    for (unsigned c = 0; c < N / SEG; c += 512) {
        V<int, 512> av, bv; // many loads in flight
#pragma unroll
        for (int k = 0; k < 512; k += 64) {
            av.select<64, 1>(k) = es::block_load<int, 64>(reinterpret_cast<const int *>(a + c + k));
            bv.select<64, 1>(k) = es::block_load<int, 64>(reinterpret_cast<const int *>(b + c + k));
        }
#pragma unroll
        for (int k = 0; k < 512; k += 32) // the product is exact, so fused or not is the same
            acc = sx::esimd::fma(exact(bv.select<32, 1>(k)), exact(av.select<32, 1>(k)), acc);
    }
    V<double, 16> v16 = acc.select<16, 2>(0) + acc.select<16, 2>(1);
    V<double, 8> v8 = v16.select<8, 2>(0) + v16.select<8, 2>(1);
    V<double, 4> v4 = v8.select<4, 2>(0) + v8.select<4, 2>(1);
    V<double, 2> v2 = v4.select<2, 2>(0) + v4.select<2, 2>(1);
    return double(v2[0]) + double(v2[1]);
}
struct Gram {
    size_t ss, os;
    unsigned tokens;
    const float *streams, *fn;
    double *out;
    auto get(ox::properties_tag) const {
        return ox::properties{sx::grf_size<256>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_SIZE>();
        const unsigned w = it.get_local_linear_id(), t0 = it.get_group_linear_id() * TOK;
        const unsigned nt = tokens - t0 < TOK ? tokens - t0 : TOK, x0 = w * LEN;
        const Src src{fn, streams + t0 * ss, unsigned(ss * 4 - 1), nt - 1};
        partial(src, w, x0);
        es::barrier();
        reduce(w, t0, nt);
        es::barrier();
        redo(w, t0);
    }
    template <int... R, int... T>
    static ESIMD_INLINE void scans(const Src &src, size_t sp, unsigned x0, Stat *q, std::integer_sequence<int, R...>, std::integer_sequence<int, T...>) {
        (scan<R>(src.fn + size_t(R) * N + x0, q[0]), ...);
        (scan<T>(src.fn + size_t(16 + T) * N + x0, q[1]), ...);
        ((unsigned(T) <= src.sth ? scan<8 + T>(src.st + T * sp + x0, q[1]) : void()), ...);
    }
    ESIMD_INLINE void partial(const Src &src, unsigned w, unsigned x0) const {
        V<int, 128> acc[2][ND];
        Stat q[2];
        V<float, 16> S[2];
        const size_t sp = (size_t(src.stp) + 1) / 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            q[h].mx = 0, q[h].mn = 0xffffffffu;
#pragma unroll
            for (int k = 0; k < ND; ++k) acc[h][k] = 0;
        }
        scans(src, sp, x0, q, std::make_integer_sequence<int, 16>{}, std::make_integer_sequence<int, 8>{});
        S[0] = scale_of(q[0].mx);
        S[1] = scale_of(q[1].mx);
        {
            // 2^23 / S, exact
            V<unsigned, 16> i0 = (0x7f000000u + (23u << 23)) - S[0].bit_cast_view<unsigned>().read();
            V<unsigned, 16> i1 = (0x7f000000u + (23u << 23)) - S[1].bit_cast_view<unsigned>().read();
            const V<float, 16> m0 = i0.bit_cast_view<float>().read(), m1 = i1.bit_cast_view<float>().read();
            for (unsigned c = 0; c < LEN; c += CH) {
                const unsigned x = x0 + c;
                V<unsigned char, 512> d[DG];
                V<unsigned char, 256> a[DG];
                digits<1>(src, x, m1, d);
#pragma unroll
                for (int k = 0; k < DG; ++k) { // [i / 4][token] to [token][i / 4]
                    auto dw = d[k].bit_cast_view<unsigned>();
                    V<unsigned, 64> u, v;
#pragma unroll
                    for (int i = 0; i < 8; ++i) u.select<8, 1>(i * 8) = dw.select<8, 1>(i * 16 + 8);
                    v.select<32, 2>(0) = u.select<32, 1>(0), v.select<32, 2>(1) = u.select<32, 1>(32);
                    u.select<32, 2>(0) = v.select<32, 1>(0), u.select<32, 2>(1) = v.select<32, 1>(32);
                    v.select<32, 2>(0) = u.select<32, 1>(0), v.select<32, 2>(1) = u.select<32, 1>(32);
                    a[k] = v.bit_cast_view<unsigned char>().read();
                }
                macs(acc[1], d, a);
                digits<0>(src, x, m0, d);
                macs(acc[0], d, a);
            }
        }
        const V<float, 16> u0 = S[0] * 0x1p-47f, u1 = S[1] * 0x1p-47f;
        const V<float, 16> d0 = lost(q[0], S[0], u0), d1 = lost(q[1], S[1], u1);
#pragma unroll
        for (int t = 0; t < int(TOK); ++t) {
            const unsigned e = (w * TOK + t) * ROWS;
            const int ma = q[1].mx[8 + t];
            const float ua = u1[8 + t], da = d1[8 + t];
            V<double, 16> T0 = value(acc[0], t, u0, ua), T1 = value(acc[1], t, u1, ua);
            // sum |a| <= sqrt(LEN * sum a^2) and <= LEN * max |a|
            V<float, 1> aa = V<double, 1>(T1.select<1, 1>(8 + t));
            float sa = float(LEN) * sycl::bit_cast<float>(ma);
            if (float(aa[0]) > 1e-30f) {
                V<float, 1> n = es::sqrt(V<float, 1>(aa * float(LEN)));
                sa = n[0];
            }
            V<float, 16> B0 = bound(q[0].mx, u0, d0, ma, ua, da, sa), B1 = bound(q[1].mx, u1, d1, ma, ua, da, sa);
            es::slm_block_store<double, 16>(e * 8, T0);
            es::slm_block_store<double, 8>(e * 8 + 128, T1.select<8, 1>(0));
            es::slm_block_store<double, 1>(e * 8 + 192, T1.select<1, 1>(8 + t));
            es::slm_block_store<float, 16>(SLM_B + e * 4, B0);
            es::slm_block_store<float, 8>(SLM_B + e * 4 + 64, B1.select<8, 1>(0));
            es::slm_block_store<float, 1>(SLM_B + e * 4 + 96, B1.select<1, 1>(8 + t));
        }
    }
    // bound of the sum of |lost parts| of a row piece: 0 if the last bit of the smallest element is at least one unit
    static ESIMD_INLINE V<float, 16> lost(Stat &q, V<float, 16> S, V<float, 16> u) {
        V<float, 16> least = S * 0x1p-24f;
        V<unsigned, 16> l = least.bit_cast_view<unsigned>().read() - 1;
        V<float, 16> d = u * float(LEN);
        d.merge(V<float, 16>(0.0f), q.mn >= l);
        return d;
    }
    // the digit sums of token t; hi and lo are exact, their sum is rounded once
    static ESIMD_INLINE V<double, 16> value(V<int, 128> *acc, int t, V<float, 16> ub, float ua) {
        V<double, 16> D[ND];
#pragma unroll
        for (int k = 0; k < ND; ++k) D[k] = V<int, 16>(acc[k].select<16, 1>(t * 16));
        V<double, 16> hi = (D[ND - 1] * 256.0 + D[ND - 2]) * 256.0 + D[ND - 3]; // exact
        V<double, 16> lo = D[ND - 4];
#pragma unroll
        for (int k = ND - 5; k >= 0; --k) lo = lo * 256.0 + D[k];
        V<double, 16> u = ub;
        return (hi * 0x1p32 + lo) * (u * (double(ua) * 0x1p32));
    }
    // |partial sum - exact partial sum| plus this part's share of the roundings of the reference (93 additions on a path) and of ours (33)
    static ESIMD_INLINE V<float, 16> bound(V<int, 16> mbi, V<float, 16> ub, V<float, 16> db, int mai, float ua, float da, float sa) {
        const V<float, 16> mb = flt(mbi);
        const float ma = sycl::bit_cast<float>(mai);
        V<float, 16> b = mb * da + db * (ma + ua) + ub * (ua * DROP) + mb * (sa * 2e-14f);
        b = b * 1.001f + (mb + ma) * (float(LEN) * 1.2e-38f) + 1e-37f; // the last two: flushed denormals, underflow in this line
        b.merge(V<float, 16>(0.0f), mbi == 0); // all products are zeros: the sum is +0 exactly
        if (mai == 0) b = 0.0f;
        // infinities and NaNs never settle: the reference sum decides, also beside a row of zeros
        b.merge(V<float, 16>(sycl::bit_cast<float>(0x7f800000)), mbi >= 0x7f800000);
        if (mai >= 0x7f800000) b = sycl::bit_cast<float>(0x7f800000);
        return b;
    }
    ESIMD_INLINE void reduce(unsigned w, unsigned t0, unsigned nt) const {
        const unsigned t = w >> 2, r0 = (w & 3) * 8, e = t * ROWS + r0;
        V<double, 8> T = 0.0, B = 0.0;
        for (unsigned v = 0; v < THR; ++v) {
            T += es::slm_block_load<double, 8>((v * TOK * ROWS + e) * 8);
            V<float, 8> b = es::slm_block_load<float, 8>(SLM_B + (v * TOK * ROWS + e) * 4);
            B += V<double, 8>(b);
        }
        V<int, 8> ok = 0;
        if (r0 < 24) {
            V<double, 8> at = es::abs(T);
            V<double, 8> b = B * 1.00001 + at * 3e-16;
            V<float, 8> lo = V<double, 8>(T - b), hi = V<double, 8>(T + b);
            ok.merge(V<int, 8>(1), (lo == hi) & (at > 1e-30) & (at < 1e30));
        } else {
            V<double, 8> X = T * (1.0 / N) + 1e-20;
            V<float, 8> xf = X;
            xf = es::max(xf, V<float, 8>(1e-21f));
            V<float, 8> yf = es::rsqrt(xf);
            V<double, 8> y = yf;
            y = y * (1.5 - 0.5 * X * y * y);
            y = y * (1.5 - 0.5 * X * y * y);
            V<float, 8> lo = V<double, 8>(y * (1 - 4e-12)), hi = V<double, 8>(y * (1 + 4e-12));
            ok.merge(V<int, 8>(1), (lo == hi) & (T > 1e-25) & (T < 1e30) & (B < T * 1e-12));
        }
        es::simd_mask<8> zero = B == 0.0;
        T.merge(V<double, 8>(0.0), zero);
        ok.merge(V<int, 8>(1), zero);
        if (t >= nt) ok = 1;
        if (r0 == 24) es::slm_block_store<int, 1>(SLM_F + e * 4, ok.select<1, 1>(0));
        else es::slm_block_store<int, 8>(SLM_F + e * 4, ok);
        if (t >= nt) return;
        double *o = out + (t0 + t) * os + r0 * SEG;
        const int n = r0 == 24 ? 1 : 8;
        for (int r = 0; r < n; ++r)
            if (ok[r]) {
                V<double, 8> v = 0.0;
                v.select<1, 1>(0) = T.select<1, 1>(r);
                es::block_store<double, 8>(o + r * SEG, v, ox::properties{es::alignment<8>});
            }
    }
    // the reference sum where the bound does not settle the float
    ESIMD_INLINE void redo(unsigned w, unsigned t0) const {
        V<int, 256> ok = 1;
        ok.select<64, 1>(0) = es::slm_block_load<int, 64>(SLM_F);
        ok.select<64, 1>(64) = es::slm_block_load<int, 64>(SLM_F + 256);
        ok.select<64, 1>(128) = es::slm_block_load<int, 64>(SLM_F + 512);
        ok.select<8, 1>(192) = es::slm_block_load<int, 8>(SLM_F + 768);
        if ((ok != 0).all()) return;
        unsigned job = 0;
        for (unsigned e = 0; e < TOK * ROWS; ++e) {
            if (ok[e]) continue;
            for (unsigned s = (w - job) % THR; s < SEG; s += THR) {
                const unsigned t = t0 + e / ROWS, r = e % ROWS;
                const float *a = streams + t * ss, *b = r < 24 ? fn + size_t(r) * N : a;
                V<double, 1> v = segment(a + s * (N / SEG), b + s * (N / SEG));
                es::block_store<double, 1>(out + t * os + r * SEG + s, v, ox::properties{es::alignment<8>});
            }
            job += SEG;
        }
    }
};

// From MIN tokens on; below that a token's rows fill the card better as groups of their own. The 2D block loads want 64 byte alignment.
constexpr unsigned MIN = 64;
inline bool fits(unsigned tokens, const float *streams, size_t ss, const float *fn, size_t os) {
    return tokens >= MIN && ss >= N && ss % 16 == 0 && ss <= (size_t(1) << 22) && os >= ROWS * SEG &&
           (reinterpret_cast<uintptr_t>(streams) | reinterpret_cast<uintptr_t>(fn)) % 64 == 0;
}
inline sycl::event launch(sycl::queue &q, unsigned tokens, const float *streams, size_t ss, const float *fn, double *out, size_t os) {
    return q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<1>(size_t((tokens + TOK - 1) / TOK) * THR, THR), Gram{ss, os, tokens, streams, fn, out});
    });
}
} // namespace mix271
