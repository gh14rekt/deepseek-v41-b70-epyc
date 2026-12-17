#pragma once
#include "limits183.hpp"
#include "retained168_plan.hpp"
#include <cstddef>
#include <stdexcept>
namespace post181 {
using std::size_t;
constexpr unsigned elements=256*5120, slots=16, phases=16;
constexpr size_t owned=32ull*retained168::cols*sizeof(float);
constexpr size_t bytes=elements*sizeof(float);
constexpr size_t guard=retained168::guard;
constexpr bool saves(int l){return (l>=2 && l<=12) || (l>=14 && l<=18);}
constexpr unsigned order(int l){
    if(!saves(l))throw std::runtime_error("181 nonconsumer");
    return l<13?unsigned(l-2):unsigned(l-3);
}
struct Slice {
    unsigned pool;
    size_t before,begin,stop,end;
};
constexpr Slice slice(unsigned s){
    auto v=retained168::region(s);
    // Keep an extra page between the stored L14 projection and the prefill
    // collapse. All access stays inside the original reservation for this slot.
    size_t lo=v.lo+owned+3*guard;
    if(lo+2*guard+bytes>v.end || (lo%guard) || v.pool>2)
        throw std::runtime_error("181 slot capacity");
    return {v.pool,lo,lo+guard,lo+guard+bytes,lo+2*guard+bytes};
}
struct Ledger {
    unsigned pending=0,sent=0,used=0;
    unsigned push(unsigned span,int l,unsigned slot){
        if(slot>=slots || span>=cap183::spans || (pending&(1u<<slot)) ||
           (span*phases+order(l))*slots+slot!=sent || used!=sent-slot)
            throw std::runtime_error("181 bad post");
        ++sent;pending|=1u<<slot;
        return sent;
    }
    void pull(unsigned span,int next,unsigned slot){
        if(slot>=slots || span>=cap183::spans || !(pending&(1u<<slot)) ||
           (span*phases+order(next-1))*slots+slot!=used || sent!=used+slots-slot)
            throw std::runtime_error("181 bad consumption");
        ++used;pending^=1u<<slot;
    }
    void check(unsigned spans)const{
        if(spans>cap183::spans || pending || used!=sent || sent!=spans*phases*slots)
            throw std::runtime_error("181 incomplete sequence");
    }
};
}
