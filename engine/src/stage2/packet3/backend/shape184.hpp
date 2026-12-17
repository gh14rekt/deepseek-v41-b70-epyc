#pragma once
#include "limits183.hpp"
#ifdef OWN_LAB_EDGE175
#error 184 requires native unpadded final rows
#endif
#include <algorithm>
#include <stdexcept>
namespace serve184 {
// A single full 4096-token span includes the trim and the output head.
// Keep the allocation and dispatch thresholds identical.
inline constexpr unsigned solo_floor186=4096;
// A 512K client owns the whole pool, but the live prefix plus its complete
// answer budget may fit below the mirror scratch. Never place the canary for
// a full 512K allocation inside those borrowed slabs. The logical contract
// stays in the slot. A growing continuation that outgrows this reservation
// must rebook and prefill from scratch before appending.
constexpr unsigned physical185(unsigned client,unsigned tokens,unsigned output,bool exclusive) {
    return client==524288 && exclusive && tokens>=solo_floor186 && tokens<=cap183::prompt &&
           output && output<=cap183::lease-tokens ? cap183::lease : client;
}
constexpr bool fits185(unsigned cap,unsigned tokens,unsigned output){
    return tokens>0 && tokens<cap && output>0 && output<=cap-tokens;
}
// Position points at the pending anchor. An active reply always has at
// least that row and one output left. DSpark may propose more rows than
// the final block permits. Keep the existing verifier position fence.
constexpr int bounded185(int width,long position) {
    if(width<2 || width>8 || width%2 || position<0 || position>long(cap183::lease)-2)
        throw std::invalid_argument("185 verifier extent");
    const auto room=long(cap183::lease)-position;
    return room>=width ? width : int(room/2)*2;
}
struct Slice {
    unsigned base,count;
    constexpr unsigned end()const{return base+count;}
};
// Feature rows left by the preceding write, followed by rows starting at
// zero from the final tail. Used only for internal draft-state comparisons.
constexpr Slice features186(unsigned r) {
    if(r>255)throw std::invalid_argument("186 draft rows");
    return r>128 ? Slice{r-128,256-r} : Slice{128+r,128-r};
}
// A solo lease is a capability: it is separate from the user-supplied
// request identifier. Only a leading span may be short. Limit the native
// suffix to two visits. At least one full span survives the causal trim.
struct Shape {
    unsigned tokens,output,capacity,aligned,spans;
    constexpr Shape(unsigned n,unsigned budget,unsigned cap,bool exclusive,bool fresh) :
        tokens(n),output(budget),capacity(cap),aligned(0),spans(0){
        if(!n || !budget || n>cap || budget>cap-n ||
           (cap!=65536 && cap!=131072 && cap!=262144 && cap!=cap183::lease && cap!=524288))
            throw std::invalid_argument("184 request shape");
        if(exclusive && fresh && n>=solo_floor186 && n<=cap183::prompt && cap<=cap183::lease){
            aligned=n/256*256;spans=(aligned+4095)/4096;
        }
    }
    constexpr unsigned first()const{return aligned ? 1+(aligned/256-1)%16 : 0;}
    constexpr unsigned full()const{return aligned/4096;}
    constexpr unsigned offset()const{return spans-full();}
    constexpr unsigned block(unsigned i)const{
        if(i>=spans)throw std::out_of_range("184 span");
        return i==0?0:first()+(i-1)*16;
    }
    constexpr Slice tail(unsigned at)const{
        if(!spans || at<aligned || at>=tokens || (at-aligned)%128)
            throw std::out_of_range("184 suffix cursor");
        return {at,std::min(128u,tokens-at)};
    }
};
static_assert(cap183::prompt==262144);
static_assert(3*4096ull+5ull*(cap183::prompt+64)*128<=240ull*783360);
}

namespace serve184 {
// Written only between requests. Read after the release/acquire TP barrier.
// Only internal, synthetic requests may use reference or poisoned-history mode.
// End with the original 32K paired proof. Never change this list via HTTP.
inline constexpr unsigned proofs186[]={4096,4097,4351,4352,8191,32768};
constexpr bool proof186(unsigned n) {
    for(unsigned size:proofs186)if(n==size)return true;
    return false;
}
// L20 publishes all rows, but issues a long selection only after 512.
// A short leading span can consume zero, one or both short-list blocks.
constexpr unsigned fills186(unsigned blocks){
    if(blocks<16 || blocks>cap183::prompt/256)throw std::invalid_argument("186 index shape");
    return blocks<18?18-blocks:0;
}
inline constexpr long fast=1100;
inline bool booted=false;
inline Shape current{1,1,65536,false,false};
inline void select(Shape s) {
    if(!s.spans || !s.full())throw std::runtime_error("184 empty plan");
    current=s;
}
inline const Shape &active(long request) {
    if((request!=fast && ((request!=1070 && request!=1080) || booted || !proof186(current.tokens))) || !current.spans)throw std::runtime_error("184 no active core");
    return current;
}
// Sample the third span of the long proof as before. On boundary proofs
// sample the sole complete span, never a short leading span.
inline unsigned sample186(long request){
    const auto &s=active(request);
    if(request!=1070 && request!=1080)throw std::runtime_error("186 internal proof only");
    return s.spans>2 ? 2 : s.spans-1;
}
}
