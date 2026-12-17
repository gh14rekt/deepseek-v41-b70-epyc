#pragma once
#include "limits183.hpp"
#include <cstddef>

// Strict extensions only. These bounds describe token positions in the live
// owner. There is no separate span arena and no rewind of committed state.
namespace suffix195 {
constexpr unsigned block=128, align=256, floor=4096, minimum=512;
struct Plan {
    unsigned begin=0,end=0;
    constexpr explicit operator bool() const { return end>begin; }
    constexpr bool contains(size_t p) const {
        return p>=begin && p<end && (p-begin)%block==0 && end-p>=block;
    }
};
constexpr Plan plan(size_t held,size_t n,unsigned cap,bool exclusive) {
    // At least the final verifier group stays on the control path. This
    // preserves output selection, including its rounding and draft anchor.
    if(!exclusive || held<floor || held>=n || n-held<minimum ||
       n>cap183::prompt || n>=cap) return {};
    const unsigned begin=(unsigned(held)+align-1)/align*align;
    const unsigned end=(unsigned(n)-1)/block*block;
    if(end<begin || end-begin<2*block)return {};
    return {begin,end};
}
static_assert(block==128 && align%block==0 && block%8==0);
static_assert(3*4096ull+5ull*(cap183::prompt+64)*block<=240ull*783360);
}
