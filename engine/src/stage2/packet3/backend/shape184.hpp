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
// stays in the slot. Growth requires a fresh reservation. Only a verified
// in-place promotion may retain the committed prefix across that change.
#if defined(OWN_LAB_CARRY216) && (!defined(OWN_LAB_LONG215) || !defined(OWN_LAB_PARK198) || !defined(OWN_LAB_SUFFIX195))
#error 216 needs full-window scratch, joined lease validation and prefix extensions
#endif
constexpr unsigned physical185(unsigned client,unsigned tokens,unsigned output,bool exclusive) {
    return client==524288 && exclusive && tokens>=solo_floor186 && tokens<=cap183::short_prompt &&
           output && output<=cap183::lease-tokens ? cap183::lease : client;
}
#ifdef OWN_LAB_ELASTIC234
#if !defined(OWN_LAB_PARK198) || !defined(OWN_LAB_LONG215) || !defined(OWN_LAB_CARRY216)
#error 234 needs 198, 215 and 216
#endif
static_assert(cap183::lease==263168 && cap183::logical==526336);
constexpr unsigned booked234(unsigned cap) {
    // All supported caps are page aligned. One page contains the
    // speculative margin, then one page separates adjacent owners.
    return cap+512;
}
static_assert(booked234(cap183::lease)+booked234(262144)==cap183::logical);
// Two independently primed 512K clients must still fit together when they
// return. Reserve the smallest validated class that covers every promised
// output token. Keep the 263168 class for requests just above that boundary.
constexpr unsigned shared234=262144;
constexpr unsigned physical234(unsigned client,unsigned tokens,unsigned output,bool exclusive) {
    if(client==524288 && tokens && tokens<shared234 && output && output<=shared234-tokens)
        return shared234;
    if(client==524288 && exclusive && tokens && tokens<solo_floor186 && output && output<=cap183::lease-tokens)
        return cap183::lease;
    return physical185(client,tokens,output,exclusive);
}
static_assert(booked234(shared234)*2<=cap183::logical);
static_assert(physical234(524288,128,1,true)==shared234);
static_assert(physical234(524288,4096,shared234-4096,true)==shared234);
static_assert(physical234(524288,shared234,1,true)==cap183::lease);
static_assert(physical234(524288,shared234,1025,true)==524288);
static_assert(physical234(524288,shared234,1,false)==524288);
#endif
constexpr bool fits185(unsigned cap,unsigned tokens,unsigned output){
    return tokens>0 && tokens<cap && output>0 && output<=cap-tokens;
}
// Position points at the pending anchor. An active reply always has at
// least that row and one output left. DSpark may propose more rows than
// the final block permits. Keep the existing verifier position fence.
constexpr int bounded185(int width,long position,unsigned cap=cap183::lease) {
    if((cap!=cap183::lease && !(cap183::long_enabled && cap==cap183::whole)) || width<2 || width>8 || width%2 || position<0 || position>long(cap)-2)
        throw std::invalid_argument("185 verifier extent");
    const auto room=long(cap)-position;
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
    // A span plan starts at base. Everything below it is committed history.
    unsigned tokens,output,capacity,aligned,spans,base=0;
    // The rows behind this pass run on the ordinary tiles, so its spans use
    // the same exact kernels and leave a joined owner.
    bool joined=false;
    constexpr Shape(unsigned n,unsigned budget,unsigned cap,bool exclusive,bool fresh) :
        tokens(n),output(budget),capacity(cap),aligned(0),spans(0){
        if(!n || !budget || n>cap || budget>cap-n ||
           (cap!=65536 && cap!=131072 && cap!=262144 && cap!=cap183::lease && cap!=524288))
            throw std::invalid_argument("184 request shape");
        if(exclusive && fresh && n>=solo_floor186 && ((n<=cap183::short_prompt && cap<=cap183::lease) ||
            (cap183::long_enabled && cap==cap183::whole && n<=cap183::prompt))){
            aligned=n/256*256;spans=(aligned+4095)/4096;
        }
    }
#ifdef OWN_LAB_WIDE262
    static constexpr unsigned floor262=4096,pass262=64,least262=4;
    // An exact extension of a joined owner alone on the cards. The leading
    // rows up to the grid run on the ordinary path before the first span.
    // A last span is complete, so no upper layer reads old windows. An append
    // below one span is a single short one, whose upper layers do read them.
    static constexpr Shape extend(unsigned held,unsigned n,unsigned budget,unsigned cap,bool exclusive) {
        Shape s(n,budget,cap,exclusive,false);
        if(!exclusive || held<floor262 || held>=n || s.spans || n>cap183::prompt)return s;
        // Leave at least one row for the verifier, which owns the head. At most
        // 79 blocks per pass and never a rest shorter than one full span.
        const unsigned from=(held+255)/256*256;
        unsigned to=(n-1)/256*256;
        if(to<from || to-from<least262*256)return s;
        if(to-from>=(pass262+16)*256)to=from+pass262*256;
        s.base=from;s.aligned=to;s.spans=(to-from+4095)/4096;s.joined=true;
        return s;
    }
#ifdef OWN_LAB_SHORT276
    // A fresh prompt below one complete span is a single short one from zero.
    // It has to reach past 1024, so that every lower index layer issues a long
    // selection and the block whose first row is short lies inside.
    static constexpr unsigned least276=5;
    static constexpr Shape opening(unsigned n,unsigned budget,unsigned cap,bool exclusive) {
        Shape s(n,budget,cap,false,false);
        if(!exclusive || n>=solo_floor186)return s;
        const unsigned to=(n-1)/256*256;
        if(to<least276*256)return s;
        s.aligned=to;s.spans=1;s.joined=true;
        return s;
    }
#endif
#endif
    constexpr unsigned blocks()const{return (aligned-base)/256;}
    constexpr unsigned first()const{return aligned ? 1+(blocks()-1)%16 : 0;}
    constexpr unsigned full()const{return (aligned-base)/4096;}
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
static_assert(cap183::short_prompt==262144 && cap183::whole==524288);
static_assert(3*4096ull+5ull*(cap183::prompt+64)*128<=cap183::tail_pools*240ull*783360);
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
#ifdef OWN_LAB_SHORT276
    if(blocks<Shape::least276 || blocks>cap183::prompt/256)throw std::invalid_argument("186 index shape");
    return blocks<16?2:blocks<18?18-blocks:0;
#else
    if(blocks<16 || blocks>cap183::prompt/256)throw std::invalid_argument("186 index shape");
    return blocks<18?18-blocks:0;
#endif
}
inline constexpr long fast=1100;
inline bool booted=false;
// Rows of the boot check whose state the live requests inherit.
inline unsigned last186=32768;
inline Shape current{1,1,65536,false,false};
inline void select(Shape s) {
    if(!s.spans || (!s.full() && !s.joined))throw std::runtime_error("184 empty plan");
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
