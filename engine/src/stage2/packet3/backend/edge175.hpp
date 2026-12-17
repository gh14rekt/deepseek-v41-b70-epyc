#pragma once
#include "limits183.hpp"
#ifdef OWN_LAB_TRACE180
#include "plan180.hpp"
#endif
#include <stdexcept>
#include <cstddef>

namespace edge175 {
// One fixed-width last tile. Only the logical rows can enter the session.
// Two disjoint source slices form the last 256 real draft features.
struct Slice { unsigned from, to, count; };
struct Plan {
    int physical;
    unsigned valid;
    constexpr Plan(int width, unsigned r):physical(width),valid(r) {
        if(width<4096 || width>long(cap183::prompt) || width%256 || r==0 || r>256)
            throw std::invalid_argument("175 terminal tile shape");
    }
    constexpr unsigned inactive() const {return 256-valid;}
    constexpr int size() const {return physical-int(inactive());}
    constexpr int last() const {return physical-256;}
    constexpr bool at(long pos) const {return pos==last();}
    constexpr Slice previous() const {return {valid,0,inactive()};}
    constexpr Slice current() const {return {0,inactive(),valid};}
    constexpr unsigned rows(long start) const {
        if(start<0 || start>last() || start%256)throw std::runtime_error("175 unaligned tile");
        return at(start)?valid:256;
    }
    constexpr int published(int si) const {
        if(si<0 || si>=4)throw std::invalid_argument("175 source");
        return si==3 ? size():size()/2;
    }
    constexpr int retired(int si) const {
        return (si==3?physical:physical/2)-published(si);
    }
    // Local fixtures supply real input only. These are source indices for
    // inactive scratch lanes, never counted or committed to the user prefix.
    constexpr int fill(unsigned j,bool alternate) const {
        if(j>=inactive())throw std::invalid_argument("175 fill");
        return alternate?int(j):size()-1;
    }
};
// A conservative common bound for every tail. Round down in layer pairs
// for the double-buffered route and the two-sided slot readiness checks.
constexpr unsigned need(unsigned l) {
    if(l<22 || l>=40)throw std::invalid_argument("175 layer");
    return 128+(39-l)*127;
}
constexpr unsigned start(unsigned l) {
    return l<22 ? 0u : (4096u-255-need(l&~1u))/512*2;
}
constexpr unsigned prior(unsigned l){
    unsigned n=0;
    for(unsigned k=22;k<l;++k)n+=start(k);
    return n;
}
static_assert(prior(40)==172 && start(37)==12 && start(39)==14);
constexpr bool candidate(long k){
    return k==1040 || k==1050 || k==1100 || k==1110;
}
constexpr bool alternate(long k) {
#ifdef OWN_LAB_TRACE180
    return trace180::trial(k).alternate();
#else
    return candidate(k);
#endif
}
constexpr Plan fixture(long k) {
#ifdef OWN_LAB_TRACE180
    if(trace180::trial(k).enabled)return Plan(16640,trace180::trial(k).valid);
#endif
    switch(k) {
        case 1010:return Plan(4096,256);
        case 1070:case 1080:return Plan(32768,127);
        case 1030:case 1040:return Plan(16640,1);
        case 1050:case 1060:return Plan(16640,127);
        case 1090:case 1100:return Plan(16640,128);
        case 1110:case 1120:return Plan(16640,255);
        default:throw std::runtime_error("175 request");
    }
}
}
