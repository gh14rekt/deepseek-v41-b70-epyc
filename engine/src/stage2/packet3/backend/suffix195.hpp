#pragma once
#include "limits183.hpp"
#include <cstddef>

// Verified prefixes only. These bounds describe token positions in the live
// owner. There is no separate span arena and no rewind of committed state.
namespace suffix195 {
constexpr unsigned block=128, align=256, floor=4096;
#ifdef OWN_LAB_TILE220
#ifndef OWN_LAB_SUFFIX218
#error 220 requires the aligned 218 kernels
#endif
// Shortest useful hit is one full native visit followed by a verifier.
// Stop the leading teacher-forced group at the first page boundary.
constexpr unsigned quantum=block, minimum=block+1, extent=block;
#else
constexpr unsigned quantum=align, minimum=512, extent=2*block;
#endif
// Combine two aligned visits only while both index slabs with canaries
// fit in the two inactive pools. The control/verifier suffix never moves.
constexpr unsigned ceiling218=293632,stride218=ceiling218+64;
#ifdef OWN_LAB_SPLIT260
// Beyond that point the scores of 256 rows no longer fit. Score and select
// two groups of 128 rows, one after the other, through one score slab. The
// candidate marks of all 256 rows stay resident from L20 to the last layer.
constexpr unsigned half260=block,ceiling260=489472,stride260=ceiling260+64;
#endif
#ifdef OWN_LAB_SHARE261
#if !defined(OWN_LAB_SUFFIX218) || !defined(OWN_LAB_SMALL228) || defined(OWN_LAB_SPLIT260)
#error 261 needs the aligned short and wide tiles and replaces the split scratch
#endif
// Every rank scores and selects an eighth of the rows, then all lists are
// exchanged. The scratch of one eighth fits at every position.
constexpr unsigned ranks261=8;
#endif
#ifdef OWN_LAB_SMALL228
#ifndef OWN_LAB_TILE220
#error 228 requires the aligned 128 and 256 suffix kernels
#endif
// Below 4096 the caller commits a real prefix on the verifier. On the
// 128-grid only the tile at 1024 would mix direct and scored rows of a
// half-rate source. Leave the entire tile to the verifier.
constexpr unsigned mixed228=1024, late228=mixed228+block;
static_assert(late228/2>512 && mixed228%align==0 && block==128);
#ifdef OWN_LAB_SHARE261
// A fresh short prompt may begin with a tile: no history, no scored row.
// The value stands for the first grid point in plan228, which is zero.
constexpr unsigned zero261=1;
constexpr bool native_at(size_t at) { return at!=mixed228; }
#else
constexpr bool native_at(size_t at) { return at>=block && at!=mixed228; }
#endif
// Commit one real ring, run one tile and retain a final verifier row.
#ifdef OWN_LAB_SHARE261
// One tile from zero already fills every ring slot.
constexpr unsigned proof_min=block+2;
#else
constexpr unsigned proof_min=2*block+1;
#endif
constexpr bool index228(long at,int rows,int si,int slot,int direct,int scored,const long *lengths) {
    if(at<0 || at>=long(floor) || !native_at(size_t(at)) ||
#ifdef OWN_LAB_SHORT276
       // The rest of a prompt on one more tile: whole groups of eight rows.
       !(rows==int(block) || rows==int(align) ? at%rows==0 :
         at>=long(block) && at%block==0 && rows>=96 && rows<int(block) && rows%8==0) || !lengths ||
#else
       (rows!=int(block) && rows!=int(align)) || at%rows || !lengths ||
#endif
       slot<0 || slot>=8 || si!=(slot<3?slot:3))return false;
    const bool fill=direct==rows && scored==0;
    if(!fill && !(scored==rows && direct==0))return false;
    for(int t=0;t<rows;++t) {
        const long expected=(at+t+1)/(si==3?1:2);
        if(lengths[t]!=expected || (expected<=512)!=fill)return false;
    }
    return true;
}
#else
constexpr bool native_at(size_t at) { return at>=floor; }
constexpr unsigned proof_min=floor;
#endif
constexpr bool large218(size_t at) {
#ifdef OWN_LAB_SUFFIX218
    static_assert(cap183::long_enabled && align==2*block && ceiling218%align==0);
    static_assert(stride218%64==0 &&
        3*4096ull+5ull*stride218*align<=cap183::tail_pools*240ull*783360);
#ifdef OWN_LAB_SPLIT260
    static_assert(ceiling260%align==0 && ceiling260>ceiling218 && ceiling260<=cap183::prompt && stride260%64==0 &&
        3*4096ull+(4ull*half260+align)*stride260<=cap183::tail_pools*240ull*783360);
    return native_at(at) && at<=ceiling260-align && at%align==0;
#elif defined(OWN_LAB_SHARE261)
    static_assert(cap183::prompt%align==0 && align%(8*ranks261)==0);
    return native_at(at) && at<=cap183::prompt-align && at%align==0;
#else
    return native_at(at) && at<=ceiling218-align && at%align==0;
#endif
#else
    (void)at;
    return false;
#endif
}
#ifdef OWN_LAB_SPLIT260
constexpr bool split260(size_t at,bool force=false) { return large218(at) && (force || at>ceiling218-align); }
#endif
constexpr unsigned width(size_t at,size_t n) {
    return large218(at) && n>at+align ? align:block;
}
struct Plan {
    unsigned begin=0,end=0;
    constexpr unsigned visits()const {
        unsigned count=0;
        for(unsigned at=begin;at<end;at+=width(at,end+1))if(contains(at))++count;
        return count;
    }
    constexpr explicit operator bool() const { return end>begin; }
    constexpr bool contains(size_t p) const {
        return native_at(p) && p>=begin && p<end && (p-begin)%block==0 && end-p>=block;
    }
};
constexpr Plan plan(size_t held,size_t n,unsigned cap,bool exclusive) {
    // At least the final verifier group stays on the control path. This
    // preserves output selection, including its rounding and draft anchor.
    if(!exclusive || held<floor || held>=n || n-held<minimum ||
       n>cap183::prompt || n>=cap) return {};
    const unsigned begin=(unsigned(held)+quantum-1)/quantum*quantum;
    const unsigned end=(unsigned(n)-1)/block*block;
    if(end<begin || end-begin<extent)return {};
    return {begin,end};
}
#ifdef OWN_LAB_SMALL228
// A verified short extension may cross the 4096 boundary, a fresh wide
// prompt always belongs to the existing span planner. Never rewind.
constexpr Plan plan228(size_t held,size_t n,unsigned cap,bool exclusive,unsigned first) {
    if(!exclusive || (first!=block && first!=late228
#ifdef OWN_LAB_SHARE261
        && first!=zero261
#endif
       ) || held>=floor ||
       (!held && n>=floor) || held>=n || n-held<minimum ||
       n>cap183::prompt || n>=cap)return {};
    unsigned begin=(unsigned(held)+block-1)/block*block;
#ifdef OWN_LAB_SHARE261
    if(first!=zero261)
#endif
    if(begin<first)begin=first;
    if(begin==mixed228)begin=late228;
    unsigned end=(unsigned(n)-1)/block*block;
    if(end==late228)end=mixed228;
    if(begin>=end)return {};
    return {begin,end};
}
#ifdef OWN_LAB_SHARE261
static_assert(native_at(0) && large218(0) && !native_at(mixed228) && !large218(mixed228));
#else
static_assert(!native_at(0) && !native_at(mixed228) && !large218(mixed228));
#endif
#endif
#ifdef OWN_LAB_RAGGED245
// Consume only full eight-row groups. Keep the final verifier launch
// exactly as it would run with all groups on the verifier. Four shapes.
constexpr unsigned keep245=8, least245=96;
constexpr unsigned ragged245(size_t at,size_t n,unsigned cap) {
#ifdef OWN_LAB_SHORT276
    // Behind one committed ring. The tile at 1024 stays with the verifier.
    constexpr unsigned from=block;
#else
    constexpr unsigned from=floor;
#endif
    if(at<from || !native_at(at) || at%block || n<=at || n>cap183::prompt || n>=cap ||
       at>cap183::prompt-block || n-at>block || n-at<=least245) return 0;
    return unsigned(n-at-1)/keep245*keep245;
}
static_assert(ragged245(8192,8192+128,65536)==120 && ragged245(8192,8192+121,65536)==120 &&
              ragged245(8192,8192+120,65536)==112 && ragged245(8192,8192+105,65536)==104 &&
              ragged245(8192,8192+104,65536)==96 && ragged245(8192,8192+97,65536)==96 &&
              ragged245(8192,8192+96,65536)==0 && ragged245(8192,8192+129,65536)==0 &&
              ragged245(8200,8200+120,65536)==0 && ragged245(4000,4120,65536)==0 &&
              ragged245(1024,1144,65536)==0 && ragged245(8192,8312,8312)==0);
#endif
#ifdef OWN_LAB_HEAD267
#ifndef OWN_LAB_RAGGED245
#error 267 needs the grouped partial tiles
#endif
// Lead-in of an append: one tile from a multiple of eight to the next grid
// point, in place of verifier groups. Only when a native tile follows, so that
// everything from the grid on is planned as before. The rows never cross a
// 128-row boundary. The value of the flag is the shortest head.
constexpr unsigned least267=OWN_LAB_HEAD267;
static_assert(least267>=keep245 && least267<block && least267%keep245==0);
constexpr unsigned head267(size_t at,size_t n,unsigned cap) {
    if(at<floor || at%keep245 || at%block==0 || n>cap183::prompt || n>=cap || n<=at)return 0;
    const unsigned rows=block-unsigned(at%block);
    return rows<least267 || n-at<=rows+block ? 0u : rows;
}
static_assert(head267(8192,8192+400,65536)==0 && head267(8200,8200+249,65536)==120 &&
              head267(8200,8200+248,65536)==0 && head267(8201,8201+400,65536)==0 &&
              head267(4088,4088+400,65536)==0 && head267(8200,8200+400,8600)==0 &&
              head267(8320-least267,8320+129,65536)==least267 && head267(8320-least267+8,8320+129,65536)==0);
#endif
static_assert(block==128 && align%block==0 && block%8==0);
static_assert(3*4096ull+5ull*(cap183::prompt+64)*block<=cap183::tail_pools*240ull*783360);
}
