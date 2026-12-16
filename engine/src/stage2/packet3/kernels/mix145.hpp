#pragma once
// STEVE-145 candidate (Claude prototype extended for partial groups): stream reuse for the mHC fn dot rows.
// Replaces ops41sycl::SkDotsWM<K> (one work-group per (token, row), 25 x m work-groups, every one reading its
// token's 80 KB of streams and one 80 KB fn row) by SkDotsWMR<K, RG, TT>: one work-group per (TT tokens, RG rows).
// A sub-group loads each of its stream chunks once and reuses it for the RG rows; an fn chunk is loaded once
// and reused for the TT tokens.
//
// Exactness (bitwise partials, including fallback rows): for every (token, row) the code is SkDotsFF<K>::run's:
// the same chunk -> sub-group assignment (g = sgi + 16 k, 80 chunks of 256), the same sg_bloadN<8> addresses, the
// same K-term float-float blocks in the same order into that (token, row)'s own acc / ef, the same lane xor
// tree, the same 16-partial local-memory xor tree (48 words per (token, row)), the same check() and on failure the
// same HcMixDotsP<5120, 8>::row fallback on sub-groups 0..7. Rows and tokens never share an accumulator, so the
// interleaving changes nothing in any row's arithmetic sequence. Requires the engine's FP flags (precise, no
// contraction) exactly as for SkDotsWM.
// Shapes (early143 skmix): streams stride ss = H4 = 20480 floats, partials stride os = FS = 200 doubles, fn 24 x 20480.
// Launch: launch_wgl<SLM>(c, ceil(m / TT) * ceil(25 / RG), 512, SkDotsWMR<K, RG, TT>{m, ss, os}, streams, fn, out)
//   with SLM = SkDotsWMR<K, RG, TT>::SLM words.
// Registers per lane (SIMD32): acc TT x RG doubles + ef TT x RG floats + TT stream chunks (8 floats) + 1 fn chunk.
//   RG 5 / TT 1: ~62 GRF of state (128-GRF candidate). RG 5 / TT 2: ~108 (likely spills at 128 GRF).
//   RG 25 / TT 1: ~182 (large-GRF only). Check zeinfo; drop any arm that spills.
#include "stage2/packet3/kernels/sycl_v41.hpp"

namespace mix145 {

template <unsigned K, unsigned RG, unsigned TT> struct SkDotsWMR {
    using F = ops41sycl::SkDotsFF<K>;
    static_assert(RG && RG<=25);
    static_assert(TT >= 1 && TT <= 4, "1 .. 4 tokens per work-group");
    static constexpr unsigned SGS = F::SGS, SEG = F::SEG, N = F::N, NCH = F::NCH, MY = F::MY, LMW = 48, NRG = (25 + RG - 1) / RG;
    static constexpr size_t SLM = size_t(LMW) * RG * TT;
    static_assert(SGS == 16 && SEG == 8 && N == 20480 && NCH == 80 && MY == 5, "SkDotsFF shape changed");
    unsigned m;
    size_t ss, os;
    [[gnu::flatten]] void operator()(sycl::nd_item<1> it, const float *streams, const float *fn, double *out,
                                     uint32_t *lm) const {
        const unsigned g = (unsigned)it.get_group_linear_id();
        const unsigned t0 = (g / NRG) * TT, r0 = (g % NRG) * RG;
        if (t0 >= m) return; // uniform per work-group (the launch has exactly ceil(m / TT) * NRG)
        const unsigned nt = m - t0 < TT ? m - t0 : TT; // uniform per work-group
        sycl::sub_group sg = it.get_sub_group();
        const unsigned lane = sg.get_local_linear_id(), sgi = sg.get_group_linear_id();
        double acc[TT][RG];
        float ef[TT][RG];
#pragma unroll
        for (unsigned u = 0; u < TT; ++u)
#pragma unroll
            for (unsigned j = 0; j < RG; ++j) { acc[u][j] = 0; ef[u][j] = 0; }
#pragma unroll
        for (unsigned k = 0; k < MY; ++k) {
            const unsigned gc = sgi + k * SGS;
            if (gc < NCH) {
                sycl::vec<float, 8> a[TT];
#pragma unroll
                for (unsigned u = 0; u < TT; ++u) // a token past m reads token t0's chunk (never stored)
                    a[u] = ops41sycl::sg_bloadN<8>(sg, streams + size_t(t0 + (u < nt ? u : 0)) * ss + gc * 256);
#pragma unroll
                for (unsigned j = 0; j < RG; ++j) {
                    const unsigned r = r0 + j;
                    sycl::vec<float, 8> bf{};
                    if (r < 24) bf = ops41sycl::sg_bloadN<8>(sg, fn + (size_t)r * N + gc * 256);
#pragma unroll
                    for (unsigned u = 0; u < TT; ++u) {
                        const auto b = r < 24 ? bf : a[u];
#pragma unroll
                        for (unsigned h0 = 0; h0 < 8; h0 += K) {
                            float hi = 0, lo = 0;
#pragma unroll
                            for (unsigned q = h0; q < h0 + K; ++q) { // SkDotsFF<K>::run's block, verbatim
                                const float p = b[q] * a[u][q];
                                const float e = sycl::fma(b[q], a[u][q], -p);
                                const float t = hi + p;
                                const float z = t - hi;
                                const float er = (hi - (t - z)) + (p - z);
                                hi = t;
                                lo = lo + (er + e);
                                ef[u][j] = ef[u][j] + sycl::fabs(p);
                            }
                            acc[u][j] = acc[u][j] + double(hi);
                            acc[u][j] = acc[u][j] + double(lo);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (unsigned u = 0; u < TT; ++u)
#pragma unroll
            for (unsigned j = 0; j < RG; ++j) {
                double v = acc[u][j];
                float e = ef[u][j];
                for (int w = 16; w; w >>= 1) {
                    v += sycl::select_from_group(sg, v, (int)lane ^ w);
                    e += sycl::select_from_group(sg, e, (int)lane ^ w);
                }
                uint32_t *l = lm + (u * RG + j) * LMW;
                if (lane == 0) {
                    ops41sycl::sk_put(l, (int)sgi, v);
                    l[2 * SGS + sgi] = sycl::bit_cast<uint32_t>(e);
                }
            }
        sycl::group_barrier(it.get_group());
#pragma unroll
        for (unsigned u = 0; u < TT; ++u) {
            if (u >= nt) continue; // uniform
            const float *st = streams + size_t(t0 + u) * ss;
            double *ot = out + size_t(t0 + u) * os;
#pragma unroll
            for (unsigned j = 0; j < RG; ++j) {
                const unsigned r = r0 + j;
                if(r>=25)continue;
                const uint32_t *l = lm + (u * RG + j) * LMW;
                double T = lane < SGS ? ops41sycl::sk_get(l, (int)lane) : 0.0;
                float E = lane < SGS ? sycl::bit_cast<float>(l[2 * SGS + lane]) : 0.0f;
                for (int w = 1; w < 32; w <<= 1) {
                    T += sycl::select_from_group(sg, T, (int)lane ^ w);
                    E += sycl::select_from_group(sg, E, (int)lane ^ w);
                }
                T = sycl::select_from_group(sg, T, 0);
                E = sycl::select_from_group(sg, E, 0);
                if (F::check(r, T, E)) {
                    if (sgi == 0 && lane < SEG) ot[r * SEG + lane] = lane == 0 ? T : 0.0;
                } else if (sgi < SEG) {
                    ops41sycl::HcMixDotsP<5120, 8>::row(sg, lane, r * SEG + sgi, st, fn, ot);
                }
            }
        }
    }
};

} // namespace mix145
