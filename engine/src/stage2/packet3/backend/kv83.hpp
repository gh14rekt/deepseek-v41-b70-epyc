#pragma once
#include "limits183.hpp"
#include <array>
#include <cstdint>
#include <stdexcept>
#include <algorithm>
#include <limits>

// Contiguous positions in the original TP8 mirrors. Allocate all 4 sources
// together. Rounding to 256 positions preserves both ratio-2 alignments.
// A guard page follows each allocation. Keep offsets stable until release.
namespace kv83 {
struct Lease {
    unsigned owner=0, begin=0, limit=0;
    uint64_t generation=0;
    bool operator==(const Lease &) const=default;
};
class Pool {
    unsigned total;
    uint64_t generation=0;
    std::array<Lease,4> leases{};
public:
    static constexpr unsigned page=256;
    explicit Pool(unsigned positions=0):total(positions) {
        if(total%page || total>(1u<<30))throw std::invalid_argument("KV capacity");
    }
    const Lease &get(unsigned owner) const {return leases.at(owner);}
    bool holds(Lease l) const {
        return l.owner<leases.size() && l.limit && get(l.owner)==l;
    }
    bool release(Lease l) {
        if(!holds(l))return false;
        leases[l.owner]={};
        return true;
    }
    // Move a lease to an unused owner index. Same place, same generation.
    bool rename260(unsigned from,unsigned to) {
        if(from>=leases.size() || to>=leases.size() || from==to || !leases[from].limit || leases[to].limit)return false;
        leases[to]=leases[from];
        leases[to].owner=to;
        leases[from]={};
        return true;
    }
    // Reserve prompt, output and speculative tail before accepting work.
    // Atomic after a successful fence. Failed growth leaves old state live.
    Lease reserve(unsigned owner,unsigned input,unsigned output,unsigned margin=8) {
        if(owner>=leases.size() || !input || !output || margin<8 ||
           uint64_t(input)+output+margin>total || generation==UINT64_MAX)
            throw std::invalid_argument("KV request bounds");
        unsigned need=(input+output+margin+page-1)/page*page;
        unsigned candidate=0;
        while(candidate+need+page<=total) {
            unsigned next=candidate;
            for(const auto &l:leases)if(l.limit && l.owner!=owner &&
               candidate<l.begin+l.limit+page && l.begin<candidate+need+page)
                next=std::max(next,l.begin+l.limit+page);
            if(next==candidate) return leases[owner]={owner,candidate,need,++generation};
            candidate=next;
        }
        throw std::length_error("KV pool full or fragmented");
    }
    // Plan on a snapshot. Evict the smallest set of idle prefixes needed
    // for a contiguous span. The caller verifies old canaries before commit.
    int admit(unsigned owner,unsigned cap,unsigned busy) {
        if(owner>=4 || (busy & (1u<<owner)) ||
           (cap!=65536 && cap!=131072 && cap!=262144 && cap!=524288
#ifdef OWN_LAB_PROFILE141
             && cap!=cap183::lease
#endif
           ))
            throw std::invalid_argument("invalid context reservation");
        for(unsigned count=0;count<4;++count) for(unsigned mask=0;mask<16;++mask) {
            if((mask & (busy | (1u<<owner))) || unsigned(__builtin_popcount(mask))!=count)continue;
            Pool trial=*this;
            for(unsigned i=0;i<4;++i)if(mask & (1u<<i))trial.release(trial.get(i));
            try {trial.reserve(owner,cap-1,1);}
            catch(const std::length_error &){continue;}
            *this=trial;
            return int(mask);
        }
        // Contiguous space is fragmented. Pack active leases towards zero in
        // physical order, so every move is leftwards. No change on overflow.
        auto sorted=leases;
        std::sort(sorted.begin(),sorted.end(),[](Lease a,Lease b){return a.begin<b.begin;});
        Pool packed=*this;
        packed.leases={};
        int evicted=0;
        try {
            for(auto l:sorted)if(l.limit && l.owner!=owner) {
                if(busy & (1u<<l.owner))packed.reserve(l.owner,l.limit-page-1,1);
                else evicted|=1<<l.owner;
            }
            packed.reserve(owner,cap-1,1);
        } catch(const std::length_error &) {return -1;}
        *this=packed;
        return evicted;
    }
    static unsigned row(unsigned pos,unsigned source) {
        if(source>=4 || pos%2)throw std::invalid_argument("KV alignment");
        return source==3?pos:pos/2;
    }
};
}
