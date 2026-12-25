#pragma once
// Order in which a card visits its seven peers in an exchange. Every order
// writes the same bytes. The pairwise rounds below keep two cards on a shared
// PCIe root from sending to, or receiving from, the same root at once.
namespace order265 {
// Nibble k-1 holds the partner offset of round k. Bit 31 selects xor pairs,
// otherwise the offsets rotate around the ring.
constexpr unsigned ring=0x07654321u, pairs=0x84521673u;
constexpr unsigned peer(unsigned me,unsigned round,unsigned plan) {
    const unsigned n=(plan>>(4*(round-1)))&7u;
    return plan>>31 ? me^n : (me+n)&7u;
}
constexpr bool complete(unsigned plan) {
    for(unsigned c=0;c<8;++c) {
        unsigned seen=1u<<c;
        for(unsigned k=1;k<8;++k) seen|=1u<<peer(c,k,plan);
        if(seen!=255u) return false;
    }
    return true;
}
static_assert(complete(ring) && complete(pairs));
constexpr unsigned first=pairs, copies=pairs, kernels=pairs;
}
