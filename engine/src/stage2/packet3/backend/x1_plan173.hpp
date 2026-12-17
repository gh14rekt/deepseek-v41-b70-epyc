#pragma once
#include "limits183.hpp"
#include <stdexcept>
namespace x1_173 {
constexpr int N=16,blocks=15,activeLayers=15;
constexpr bool selected(int l) {
    return 3<=l && l<=19 && l!=8 && l!=14;
}
constexpr int layer_index(int l) {
    return l-3-(l>8)-(l>14);
}
constexpr int ao(int j) {return (j&1)?17:0;}
constexpr unsigned phaseA=1, phaseB=2;
struct Step {
    int slot;
    unsigned half;
    // A previous slot's transfer launches before this slot's attention.
    // The last output still uses the original direct gather.
    constexpr int copy() const {return half==phaseA && slot>0?slot-1:-1;}
    constexpr bool direct() const {return half==phaseB && slot==N-1;}
};
constexpr Step at(int k) {
    if(k<0 || k>=2*N)throw std::runtime_error("173 half step");
    if(!k)return {0,phaseA};
    if(k==2*N-1)return {N-1,phaseB};
    return (k&1)?Step{(k+1)/2,phaseA}:Step{k/2-1,phaseB};
}
template<class F> void visit(int slot,F run) {
    if(slot<0 || slot>=N)throw std::runtime_error("173 dispatch slot");
    if(!slot)run(at(0));
    else {
        run(at(2*slot-1));run(at(2*slot));
        if(slot==N-1)run(at(2*slot+1));
    }
}
constexpr unsigned ordinal(unsigned span,int l) {
    if(span>=cap183::spans || !selected(l))throw std::runtime_error("173 layer");
    return span*activeLayers+unsigned(layer_index(l));
}
struct Count {
    unsigned halves=0,sent=0,joined=0,direct=0;
    void enter(Step s,unsigned span,int l,unsigned next) {
        const auto i=ordinal(span,l);
        if(halves<2*N*i || halves>=2*N*(i+1))throw std::runtime_error("173 half cursor");
        const auto expected=at(int(halves-2*N*i));
        if(s.slot!=expected.slot || s.half!=expected.half || joined!=sent ||
           direct!=i || next!=unsigned(s.copy()>=0?s.slot-1:s.slot))
            throw std::runtime_error("173 visit order");
        ++halves;
    }
    void push(unsigned span,int l,int slot) {
        if(slot<0 || slot>=N-1 || sent!=joined || sent!=blocks*ordinal(span,l)+unsigned(slot))
            throw std::runtime_error("173 X1 reuse");
        ++sent;
    }
    void retire() {
        if(sent!=joined+1)throw std::runtime_error("173 X1 join");
        ++joined;
    }
    void last(unsigned span,int l){
        if(sent!=joined || direct!=ordinal(span,l) || sent!=blocks*(direct+1) ||
           halves!=2*N*(direct+1))throw std::runtime_error("173 X1 direct");
        ++direct;
    }
    void finish(unsigned spans)const {
        if(sent!=joined || direct!=activeLayers*spans || sent!=blocks*direct ||
           halves!=2*N*direct)throw std::runtime_error("173 coverage");
    }
};
}
