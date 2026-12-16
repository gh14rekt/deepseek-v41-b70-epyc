#pragma once
#include <cstdint>
#include <istream>
#include <stdexcept>

namespace q4fixed {
// 128K serving profile, 22*384 + 18*144 resident.
// The list is immutable from upload to exit. There is no replacement policy.
struct Plan {
    static constexpr int first=22, layers=40, keep=144, total=384;
    // The experiment uploads one immutable extension. Only a fully drained
    // solo worker can expose it. The 240-row transfer/cache pool never shrinks.
#ifdef OWN_LAB_RESIDENT153
    static constexpr int uploaded=150;
#else
    static constexpr int uploaded=keep;
#endif
    struct Bank {
        uint16_t source[uploaded]={};
#ifdef OWN_LAB_RESIDENT153
        uint16_t order[total]={};
        unsigned limit=keep;
        unsigned active() const { return limit; }
        unsigned visit(unsigned i) const { return order[i]; }
#else
        static constexpr unsigned active() { return keep; }
        static constexpr unsigned visit(unsigned i) { return i; }
#endif
        int16_t local[total]={};
    } banks[layers];
    bool enabled=false;
    unsigned active() const { return banks[first].active(); }
#ifdef OWN_LAB_RESIDENT153
    void select153(unsigned n) {
        if(!enabled || (n!=keep && n!=uploaded))throw std::invalid_argument("153 switch");
        for(int l=first;l<layers;++l){
            auto &b=banks[l];
            for(int j=keep;j<uploaded;++j)
                b.local[b.source[j]]=n==keep ? -1 : int16_t(j);
            b.limit=n;
        }
    }
#endif
    void read(std::istream &in) {
        enabled=false;
        for (int l=first;l<layers;++l) {
            int id;
            if (!(in>>id) || id!=l) throw std::invalid_argument("invalid fixed layer");
            auto &b=banks[l];
            for (auto &v:b.local) v=-1;
            for (int j=0;j<uploaded;++j) {
                if (!(in>>id) || id<0 || id>=total || b.local[id]>=0)
                    throw std::invalid_argument("invalid fixed expert");
                b.local[id]=int16_t(j);
                b.source[j]=uint16_t(id);
            }
#ifdef OWN_LAB_RESIDENT153
            // Common rows first, in increasing order. The extra six live
            // at the end of the host bank for the 144 control only.
            unsigned slot=0;
            for(int e=0;e<total;++e)
                if(b.local[e]<keep)b.order[slot++]=uint16_t(e);
            for(int j=keep;j<uploaded;++j){
                b.order[slot++]=b.source[j];
                b.local[b.source[j]]=-1;
            }
            if(slot!=total)throw std::logic_error("153 order");
            b.limit=keep;
#endif
        }
        in>>std::ws;
        if (!in.eof() || in.bad()) throw std::invalid_argument("trailing fixed plan data");
        enabled=true;
    }
};
}
