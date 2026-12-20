#pragma once
#include "fixed_experts.hpp"
#ifdef OWN_LAB_CACHE163
#include "cache163.hpp"
#endif
#include <cstdint>
#include <stdexcept>

namespace cache62 {
using Plan=q4fixed::Plan;
#ifdef OWN_LAB_CACHE163
constexpr unsigned capacity=7, per_pool=27, max_slots=48, max_capacity=40;
#else
constexpr unsigned capacity=7, per_pool=27, max_slots=48, max_capacity=32;
#endif
static_assert(2*per_pool==3*(Plan::layers-Plan::first));
static_assert(per_pool*capacity<=Plan::total-Plan::keep);

struct Location { unsigned pool, row; };
#ifdef OWN_LAB_C16_236
// Sixteen rows per region for the plain decode cache when no sole-client mode owns the key tails.
// 39 regions stay in the union pools (9 behind the 48-row bypass in pool 0, 15 each in pools 1 and 2);
// 15 regions use the k3 rows of the source-3 key slab, reported here as pool 3. A region never straddles pools.
namespace cache236 {
constexpr unsigned tag=16, capacity=16, regions=54, tail_regions=15, pool_rows=Plan::total-Plan::keep;
constexpr Location at(unsigned i) {
    if(i>=regions)throw std::invalid_argument("236 region");
    return i<9 ? Location{0,max_slots+capacity*i} : i<24 ? Location{1,capacity*(i-9)} :
           i<39 ? Location{2,capacity*(i-24)} : Location{3,capacity*(i-39)};
}
constexpr unsigned rows(unsigned p) {
    if(p>3)throw std::invalid_argument("236 pool");
    return p<3 ? pool_rows : tail_regions*capacity;
}
constexpr bool valid() {
    unsigned used[4]={max_slots,0,0,0};
    for(unsigned i=0;i<regions;++i) {
        const auto a=at(i);
        if(a.row+capacity>rows(a.pool) || (a.pool==0 && a.row<max_slots))return false;
        used[a.pool]+=capacity;
        for(unsigned j=0;j<i;++j) {
            const auto b=at(j);
            if(a.pool==b.pool && a.row<b.row+capacity && b.row<a.row+capacity)return false;
        }
    }
    return used[0]<=pool_rows && used[1]==pool_rows && used[2]==pool_rows && used[3]==rows(3);
}
static_assert(valid() && capacity<=max_capacity && pool_rows==240);
// Byte extent of the tail block inside the source-3 key slab (1024 bytes per position row), relative to the
// slab's first byte: after the logical pool, the extension and the allocator's two padding rows, page aligned,
// with one guard page on each side.
constexpr unsigned long long cold=783360, page=4096, row_bytes=1024;
constexpr unsigned long long first=((cap183::physical+2ull)*row_bytes+page+page-1)/page*page;
constexpr unsigned long long bytes=1ull*tail_regions*capacity*cold;
constexpr unsigned long long slab=(1ull*cap183::physical+cap183::k3_rows)*row_bytes;
static_assert(cap183::long_enabled && cap183::k3_rows && first%page==0);
static_assert(first-page>=(cap183::physical+2ull)*row_bytes && first+bytes+page<=slab);
static_assert(cap183::mirror_end(3,false)==cap183::physical+cap183::k3_rows);
}
#endif
// Mode 10 packs 39 regions of 10 and 15 of 9, in three existing pools.
// Freeze the offline fit before any timing. No tuning during a request.
inline unsigned mixed_capacity(unsigned layer) {
    constexpr unsigned caps[18]={10,10,9,9,9,10,9,10,10,10,10,10,10,9,10,10,10,10};
    if (layer<22 || layer>=40) throw std::invalid_argument("mixed cache layer");
    return caps[layer-22];
}
inline Location location(unsigned i, unsigned cap) {
#ifdef OWN_LAB_CACHE163
    if(cap183::long_enabled && cap==cache215::tag) {
        const auto p=cache215::at(i);
        return {p.pool,p.row};
    }
    if(cap==cache163::tag) {
        const auto p=cache163::at(i);
        return {p.pool,p.row};
    }
#endif
    // Solo lab only. Pools 3..6 denote protected key tails. Each key
    // extent starts beyond the reserved prefix and a separate guard page.
    if(cap==32 && i<54) {
        if(i<6)return {0,48+32*i};
        if(i<20)return {1+(i-6)/7,32*((i-6)%7)};
        if(i<44)return {3+(i-20)/8,32*((i-20)%8)};
        return {6,32*(i-44)};
    }
#ifdef OWN_LAB_C16_236
    if(cap==cache236::tag)return cache236::at(i);
#endif
    if(i>=54 || (cap!=7 && cap!=9 && cap!=10 && cap!=12)) throw std::invalid_argument("cache region");
    if(cap==12) {
        // 54 regions of 12 rows, plus the 48-row serial fallback in pool 0.
        static_assert(Plan::total-Plan::keep==240 && max_slots==48);
        if(i<40) return {1+i/20, (i%20)*12};
        return {0,max_slots+(i-40)*12};
    }
    if(cap==10) {
        unsigned n=0, size=mixed_capacity(22+i/3);
        for(unsigned j=0;j<i;++j) n+=mixed_capacity(22+j/3)==size;
        if(size==10) {
            if(n<19) return {1,10*n};
            if(n<31) return {2,10*(n-19)};
            return {0,max_slots+10*(n-31)};
        }
        if(n<8) return {2,120+9*n};
        return {0,max_slots+80+9*(n-8)};
    }
    if(cap==7) return {1+i/per_pool, (i%per_pool)*7};
    // The first 48 rows in pool zero remain available to serial bypass.
    if(i>=42) return {0, max_slots+(i-42)*9};
    return {1+i/21, (i%21)*9};
}
static_assert(21*9<=192 && max_slots+12*9<=192);

struct Batch {
    unsigned layer=0, unique=0, uploads=0;
    bool cached=false, partial=false;
    uint32_t experts[max_capacity]={}, offsets[max_capacity]={};
};

// Only the owning card submitter mutates this metadata. Each index names
// the same expert in the gate, up and down regions, on one in-order queue.
struct Layer {
    int tags[max_capacity];
    Layer(){ for(auto &tag:tags) tag=-1; }
    uint64_t age[max_capacity]={}, clock=0;

    Batch plan(const Plan::Bank &bank,unsigned layer,const uint32_t *ids,
               unsigned n,uint32_t *map, unsigned cap=capacity) {
#ifdef OWN_LAB_CACHE163
        if(cap!=7 && cap!=9 && cap!=10 && cap!=12 && cap!=32 && cap!=cache163::capacity(layer) &&
#ifdef OWN_LAB_C16_236
           cap!=cache236::capacity &&
#endif
           !(cap183::long_enabled && cap==cache215::capacity(layer))) throw std::invalid_argument("cache size");
#else
        if(cap!=7 && cap!=9 && cap!=10 && cap!=12 && cap!=32) throw std::invalid_argument("cache size");
#endif
        if (!ids || !map || !n || n>max_slots || layer<Plan::first || layer>=Plan::layers)
            throw std::invalid_argument("cache62 shape");
        Batch b;
        b.layer=layer;
        unsigned unique[max_slots], ranks[max_slots];
        for(unsigned s=0;s<n;++s) {
            unsigned e=ids[s];
            if(e>=Plan::total)throw std::invalid_argument("cache62 expert");
            if(bank.local[e]>=0) continue;
            unsigned i=0;
            while(i<b.unique && unique[i]!=e)++i;
            if(i==b.unique)unique[b.unique++]=e;
            ranks[s]=i;
        }
        // Whole-layer fallback leaves all tags and all cache data untouched.
        if(b.unique>cap)return b;
        b.cached=true;
        unsigned dst[max_capacity];
        bool pinned[max_capacity]={};
        for(unsigned i=0;i<b.unique;++i) {
            unsigned j=0;
            while(j<cap && tags[j]!=int(unique[i]))++j;
            dst[i]=j;
            if(j<cap)pinned[j]=true;
        }
        for(unsigned i=0;i<b.unique;++i) {
            if(dst[i]==cap) {
                unsigned v=cap;
                for(unsigned j=0;j<cap;++j)
                    if(!pinned[j] && (v==cap || age[j]<age[v]))v=j;
                if(v==cap) throw std::logic_error("cache62 eviction");
                pinned[v]=true;
                dst[i]=v;
                tags[v]=int(unique[i]);
                b.experts[b.uploads]=unique[i];
                b.offsets[b.uploads++]=v;
            }
            age[dst[i]]=++clock;
        }
        for(unsigned s=0;s<n;++s) {
            const int hot=bank.local[ids[s]];
            map[s]=hot>=0 ? unsigned(hot) : bank.active()+dst[ranks[s]];
        }
        return b;
    }
};

inline unsigned region(unsigned layer,unsigned part) {
    if(layer<Plan::first || layer>=Plan::layers || part>=3)
        throw std::invalid_argument("cache62 region");
    return (layer-Plan::first)*3+part;
}
}
