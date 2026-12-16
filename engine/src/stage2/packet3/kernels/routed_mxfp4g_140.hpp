#pragma once
// STEVE-140 candidate (Claude, verified on the 140 fixtures): small-M decode tiling for routed MXFP4.
// Derived from combo130 kernels/routed_mxfp4g_v2.hpp (RoutedMXFP4G2<MT, true, 2>, the tile106 decode form).
// Change: a sub-group position covers FOUR adjacent rows of one expert group (positions = groups x rows/4).
//   cnt <= 2 : one tile<K, 4> over rows r..r+3          (K = 1 or 2, exactly the K today's R2 path picks)
//   cnt  > 2 : two tile<K, 2> calls, rows r..r+1 then r+2..r+3 (K = 4 / 8 / 16 as today)
// Per (row, slot) every operation is today's: the same blocks in the same b order, the same dv expression
// (mxfp4_d(scale) * mxfp4_v(code)), the same product with the same x element, the same running float sum, the
// same reduce_over_group, the same store address out[slot * rows + row]. R only changes how many rows one
// sub-group walks, so outputs are bitwise identical to RoutedMXFP4G2<MT, true, 2> by construction.
// Host requirements (checked by the caller, e.g. mx_rows before submit_grouped(part, 4)):
//   rows % 4 == 0 (288 and 640 qualify), Buckets semantics (decode), the same nexp/hot/cold/map/retained86.
#include "stage2/packet3/kernels/sycl_v41_draft.hpp"

namespace q4group {

template <unsigned MT> struct RoutedMXFP4G2S140 {
    static_assert(MT >= 1 && MT <= ops41sycl::RUGrp::CAP && MT <= 32, "1 .. 16 slots per group");
    unsigned rows, cols, spt, xtok;
    bool per_slot_x;
    unsigned nexp = 128;
    unsigned hot = 0;
    const uint8_t *cold = nullptr;
    const uint32_t *map = nullptr;
    const uint8_t *retained86 = nullptr;

    static bool eligible(unsigned rows) { return rows % 4 == 0; }

    // Today's tile<K> with R as a template parameter of the call (RR rows from row r). Body identical to
    // RoutedMXFP4G2::tile with R replaced by RR.
    template <unsigned K, unsigned RR>
    inline void tile(sycl::sub_group sg, const uint8_t *row, const float *x, float *out,
                     unsigned cnt, unsigned sl, unsigned xo, unsigned r, size_t rb) const {
        const unsigned lane = sg.get_local_linear_id();
        const unsigned bi = 1u + (lane & 15u), sh = lane < 16 ? 0u : 4u;
        uint32_t base[K];
        float sums[RR][K] = {};
#pragma unroll
        for (unsigned i = 0; i < K; ++i)
            base[i] = sycl::select_from_group(sg, xo, i) + lane;
#pragma unroll 4
        for (unsigned b = 0; b < cols / 32; ++b) {
            float dv[RR];
#pragma unroll
            for (unsigned j = 0; j < RR; ++j) {
                const uint8_t *blk = row + j * rb + (size_t)b * 17;
                dv[j] = ops41draft::mxfp4_d(blk[0]) * ops41draft::mxfp4_v((blk[bi] >> sh) & 15u);
            }
#pragma unroll
            for (unsigned i = 0; i < K; ++i) {
                const float xv = x[base[i] + b * 32];
#pragma unroll
                for (unsigned j = 0; j < RR; ++j) sums[j][i] += dv[j] * xv;
            }
        }
#pragma unroll
        for (unsigned i = 0; i < K; ++i) {
            if (i < cnt) {
                const unsigned slot = sycl::select_from_group(sg, sl, i);
#pragma unroll
                for (unsigned j = 0; j < RR; ++j) {
                    const float value = sycl::reduce_over_group(sg, sums[j][i], sycl::plus<float>());
                    if (lane == 0) out[(size_t)slot * rows + r + j] = value;
                }
            }
        }
    }

    // Dispatch: as RoutedMXFP4G2<MT, true, 2>::operator() with tiles = rows / 4 (no residual rows, rows % 4 == 0).
    void operator()(sycl::nd_item<1> it, const uint8_t *w, const float *x, const uint32_t *grp, float *out) const {
        using G = ops41sycl::RUGrp;
        sycl::sub_group sg = it.get_sub_group();
        const unsigned lane = sg.get_local_linear_id();
        const unsigned nsg = (unsigned)(it.get_global_range(0) / 32);
        const unsigned nb = cols / 32;
        const size_t rb = (size_t)nb * 17;
        const unsigned nu = grp[0];
        const unsigned tiles = rows / 4;          // eligible(): rows % 4 == 0
        const unsigned np = nu * tiles;
        for (unsigned p = (unsigned)(it.get_global_linear_id() / 32); p < np; p += nsg) {
            const unsigned u = p / tiles, t = p % tiles;
            const unsigned r = t * 4;
            const unsigned cnt = grp[G::CNT + u];
            const uint32_t s0 = grp[G::SLOT + u * G::CAP];
            unsigned ex = map ? map[s0] : grp[G::EXP + u];
            ex = ex < nexp ? ex : 0u;
            const uint8_t *wm = w;                                       // same bank selection as today
            if (retained86 && ex >= hot + 48u) { wm = retained86; ex -= hot + 48u; }
            else if (cold && ex >= hot) { wm = cold; ex -= hot; }
            const uint8_t *row = wm + ((size_t)ex * rows + r) * rb;       // row r of expert ex; r+1..r+3 follow at rb
            const uint32_t sl = lane < cnt ? grp[G::SLOT + u * G::CAP + lane] : 0u;
            const uint32_t xo = (sl / spt) * xtok + (per_slot_x ? (sl % spt) * cols : 0u);
            if (cnt == 1) tile<1, 4>(sg, row, x, out, cnt, sl, xo, r, rb);
            else if (cnt == 2) tile<2, 4>(sg, row, x, out, cnt, sl, xo, r, rb);
            else if (cnt <= 4 && MT >= 4) {
                tile<4, 2>(sg, row, x, out, cnt, sl, xo, r, rb);
                tile<4, 2>(sg, row + 2 * rb, x, out, cnt, sl, xo, r + 2, rb);
            } else if (cnt <= 8 && MT >= 8) {
                tile<8, 2>(sg, row, x, out, cnt, sl, xo, r, rb);
                tile<8, 2>(sg, row + 2 * rb, x, out, cnt, sl, xo, r + 2, rb);
            } else if (MT == 16) {
                tile<16, 2>(sg, row, x, out, cnt, sl, xo, r, rb);
                tile<16, 2>(sg, row + 2 * rb, x, out, cnt, sl, xo, r + 2, rb);
            }
        }
    }
};

} // namespace q4group
