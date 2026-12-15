// Candidate v2 for the wide20 integration (Claude and Codex). The parity argument is that of
// routed_mxfp4g.hpp (the bench under test). Two changes, neither touching any slot's arithmetic:
//  1. map (optional): the group's bank index is map[first slot of the group] instead of grp[EXP]. The layer's
//     groups can then be built ONCE from the router's raw ids (b.ids, on the card, before the host map exists) and
//     serve the resident layers (map = nullptr), the fixed hot/cold layers (map = mx_map[c]), gate, up and down.
//     The raw -> mapped index is injective per expert in one call, so every group of raw ids is exactly one group
//     of mapped indices: the same partition, the same per-slot sums.
//  2. registers: RoutedU's broadcast form. Lane i holds slot i's index and x offset (one register each), and every
//     use is select_from_group(sg, ., i). Only sum[MT] is an array (MT values per lane) instead of sum, xs (64-bit)
//     and sl (~5 MT 32-bit values per lane in v1).
#pragma once
#include "stage2/packet3/kernels/sycl_v41_draft.hpp"

namespace q4group {

template <unsigned MT, bool Buckets = false, unsigned R = 1> struct RoutedMXFP4G2 {
    static_assert(MT >= 1 && MT <= ops41sycl::RUGrp::CAP && MT <= 32, "1 .. 16 slots per group");
    static_assert(R == 1 || (Buckets && (R == 2 || R == 4)));
    unsigned rows, cols, spt, xtok;
    bool per_slot_x;
    unsigned nexp = 128;
    unsigned hot = 0;
    const uint8_t *cold = nullptr;
    const uint32_t *map = nullptr; // slot -> bank index (fixed hot/cold); nullptr: the group's own index (resident)
    // Cache hits on a bypass use a distinct retained bank, following the
    // reserved range of 48 transient IDs. Wide prompt tiles never use it.
    const uint8_t *retained86 = nullptr;
    // All lanes in a subgroup choose the same size. Unused slots read slot
    // zero's activation and never store a result. No inner-loop predicates.
    template<unsigned K>
    inline void bucket(sycl::sub_group sg, const uint8_t *row, const float *x, float *out,
                       unsigned cnt, unsigned sl, unsigned xo, unsigned r) const {
        const unsigned lane = sg.get_local_linear_id();
        const unsigned bi = 1u + (lane & 15u), sh = lane < 16 ? 0u : 4u;
        uint32_t base[K];
        float sums[K] = {};
#pragma unroll
        for (unsigned i = 0; i < K; ++i)
            base[i] = sycl::select_from_group(sg, xo, i) + lane;
        // The two TP8 projections have 160 and 72 sequential blocks.
#pragma unroll 4
        for (unsigned b = 0; b < cols / 32; ++b) {
            const uint8_t *blk = row + (size_t)b * 17;
            const float d = ops41draft::mxfp4_d(blk[0]);
            const float dv = d * ops41draft::mxfp4_v((blk[bi] >> sh) & 15u);
#pragma unroll
            for (unsigned i = 0; i < K; ++i)
                sums[i] += dv * x[base[i] + b * 32];
        }
#pragma unroll
        for (unsigned i = 0; i < K; ++i) {
            if (i < cnt) {
                float value = sycl::reduce_over_group(sg, sums[i], sycl::plus<float>());
                unsigned slot = sycl::select_from_group(sg, sl, i);
                if (lane == 0) out[(size_t)slot * rows + r] = value;
            }
        }
    }

    // Each lane reads one activation per slot and b, reused by R adjacent rows.
    // The dependency chain for an individual (row, slot) remains in b order.
    template<unsigned K>
    inline void tile(sycl::sub_group sg, const uint8_t *row, const float *x, float *out,
                     unsigned cnt, unsigned sl, unsigned xo, unsigned r, size_t rb) const {
        const unsigned lane = sg.get_local_linear_id();
        const unsigned bi = 1u + (lane & 15u), sh = lane < 16 ? 0u : 4u;
        uint32_t base[K];
        float sums[R][K] = {};
#pragma unroll
        for (unsigned i = 0; i < K; ++i)
            base[i] = sycl::select_from_group(sg, xo, i) + lane;
#pragma unroll 4
        for (unsigned b = 0; b < cols / 32; ++b) {
            float dv[R];
#pragma unroll
            for (unsigned j = 0; j < R; ++j) {
                const uint8_t *blk = row + j * rb + (size_t)b * 17;
                dv[j] = ops41draft::mxfp4_d(blk[0]) * ops41draft::mxfp4_v((blk[bi] >> sh) & 15u);
            }
#pragma unroll
            for (unsigned i = 0; i < K; ++i) {
                const float xv = x[base[i] + b * 32];
#pragma unroll
                for (unsigned j = 0; j < R; ++j) sums[j][i] += dv[j] * xv;
            }
        }
#pragma unroll
        for (unsigned i = 0; i < K; ++i) {
            if (i < cnt) {
                const unsigned slot = sycl::select_from_group(sg, sl, i);
#pragma unroll
                for (unsigned j = 0; j < R; ++j) {
                    const float value = sycl::reduce_over_group(sg, sums[j][i], sycl::plus<float>());
                    if (lane == 0) out[(size_t)slot * rows + r + j] = value;
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it, const uint8_t *w, const float *x, const uint32_t *grp, float *out) const {
        using G = ops41sycl::RUGrp;
        sycl::sub_group sg = it.get_sub_group();
        const unsigned lane = sg.get_local_linear_id();
        const unsigned nsg = (unsigned)(it.get_global_range(0) / 32);
        const unsigned nb = cols / 32;
        const size_t rb = (size_t)nb * 17;
        const unsigned nu = grp[0];
        const unsigned tiles = rows / R + rows % R; // residual rows each get one subgroup
        const unsigned np = nu * tiles;
        const unsigned bi = 1u + (lane & 15u), sh = lane < 16 ? 0u : 4u;
        for (unsigned p = (unsigned)(it.get_global_linear_id() / 32); p < np; p += nsg) {
            const unsigned u = p / tiles, t = p % tiles;
            const unsigned r = t < rows / R ? t * R : (rows / R) * R + (t - rows / R);
            const unsigned cnt = grp[G::CNT + u];
            const uint32_t s0 = grp[G::SLOT + u * G::CAP]; // the group's first slot (every slot: the same index)
            unsigned ex = map ? map[s0] : grp[G::EXP + u];
            ex = ex < nexp ? ex : 0u;
            const uint8_t *wm = w;
            if (retained86 && ex >= hot+48u) { wm = retained86; ex -= hot+48u; }
            else if (cold && ex >= hot) { wm = cold; ex -= hot; }
            const uint8_t *row = wm + ((size_t)ex * rows + r) * rb;
            // lane i < cnt: slot i of the group and its x offset (floats), broadcast per use
            const uint32_t sl = lane < cnt ? grp[G::SLOT + u * G::CAP + lane] : 0u;
            const uint32_t xo = (sl / spt) * xtok + (per_slot_x ? (sl % spt) * cols : 0u);
            if constexpr (R > 1) {
                if (t < rows / R) {
                    if (cnt == 1) tile<1>(sg,row,x,out,cnt,sl,xo,r,rb);
                    else if (cnt == 2) tile<2>(sg,row,x,out,cnt,sl,xo,r,rb);
                    else if (cnt <= 4 && MT >= 4) tile<4>(sg,row,x,out,cnt,sl,xo,r,rb);
                    else if (cnt <= 8 && MT >= 8) tile<8>(sg,row,x,out,cnt,sl,xo,r,rb);
                    else if (MT == 16) tile<16>(sg,row,x,out,cnt,sl,xo,r,rb);
                    continue;
                }
            }
            if constexpr (Buckets) {
                if (cnt == 1) bucket<1>(sg,row,x,out,cnt,sl,xo,r);
                else if (cnt == 2) bucket<2>(sg,row,x,out,cnt,sl,xo,r);
                else if (cnt <= 4 && MT >= 4) bucket<4>(sg,row,x,out,cnt,sl,xo,r);
                else if (cnt <= 8 && MT >= 8) bucket<8>(sg,row,x,out,cnt,sl,xo,r);
                else if (MT == 16) bucket<16>(sg,row,x,out,cnt,sl,xo,r);
                continue;
            }
            float sum[MT];
#pragma unroll
            for (unsigned i = 0; i < MT; ++i) sum[i] = 0.0f;
            for (unsigned b = 0; b < nb; ++b) {
                const uint8_t *blk = row + (size_t)b * 17;
                const float d = ops41draft::mxfp4_d(blk[0]);
                const unsigned code = (blk[bi] >> sh) & 15u;
                const float dv = d * ops41draft::mxfp4_v(code);
#pragma unroll
                for (unsigned i = 0; i < MT; ++i)
                    if (i < cnt) sum[i] += dv * x[(size_t)sycl::select_from_group(sg, xo, i) + (size_t)b * 32 + lane];
            }
#pragma unroll
            for (unsigned i = 0; i < MT; ++i) {
                if (i < cnt) {
                    const float s = sycl::reduce_over_group(sg, sum[i], sycl::plus<float>());
                    const unsigned slot = sycl::select_from_group(sg, sl, i);
                    if (lane == 0) out[(size_t)slot * rows + r] = s;
                }
            }
        }
    }
};

} // namespace q4group
