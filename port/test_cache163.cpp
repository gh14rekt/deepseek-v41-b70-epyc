#define OWN_LAB_CACHE163 1
#define OWN_LAB_RESIDENT153 1
#include "cache62.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

template<class F> void reject(F f){
    try {f();} catch (const std::invalid_argument &) {return;}
    throw std::runtime_error("163 accepted invalid cache input");
}
int main() {
    using namespace cache163;
    static_assert(cache62::max_capacity==40 && valid());
    constexpr size_t B=783360, guard=4096, offset=256ULL<<20, dpas=528*8*5120*4;
    constexpr size_t stripe=29ull<<20, offset215=234ull<<20;
    for(unsigned pool=3;pool<12;pool++) {
        const bool index=pool>=8;
        const unsigned j=index?pool-8:pool==7?3:pool-3;
        const size_t width=(j==3?2u:1u)*(index?128u:512u);
        const size_t start=pool==7?offset+dpas+3*guard:0;
        const size_t end=pool==6?offset:width*(cap183::mirror_end(j,index)-cap183::prefix);
        assert(start+2*guard+cache163::rows(pool)*B<=end);
        assert((B*cache163::rows(pool))%guard==0);
    }
    if constexpr(cap183::long_enabled) {
        for(unsigned j=0;j<4;j++){
            const size_t extent=(cap183::mirror_end(j,false)-cap183::logical)*(j==3?1024u:512u);
            const size_t end=j==3?offset215:extent;
            assert(j!=3 || offset215+dpas+3*guard<=extent);
            assert((j==3?8:2)*stripe+2*guard<=end);
            assert(cache215::rows(j+3)*B+2*guard<=end);
            assert(cache215::rows(j+3)*B%guard==0);
        }
        assert(stripe+2*guard<=(cap183::mirror_end(3,true)-cap183::logical)*256);
        assert(cache215::valid());
        reject([]{(void)cache215::at(54);});
        reject([]{(void)cache215::capacity(21);});
        reject([]{(void)cache215::capacity(40);});
        reject([]{(void)cache215::rows(7);});
    }
    std::mt19937 rnd{163};
    q4fixed::Plan::Bank bank{};
    bank.limit=150;
    for(unsigned i=0;i<384;++i)bank.local[i]=i<150?int(i):-1;
    unsigned generated=0,bypassed=0;
    for(unsigned large=0;large<=unsigned(cap183::long_enabled);++large)
    for(unsigned l=22;l<40;++l) {
        const unsigned cap=large?cache215::capacity(l):capacity(l);
        for(unsigned j=0;j<3;++j) {
            unsigned i=cache62::region(l,j);
            auto loc=cache62::location(i,large?cache215::tag:tag);
            if(large) {
                const auto p=cache215::at(i);
                assert(loc.pool==p.pool && loc.row==p.row && loc.row+cap<=cache215::rows(p.pool));
            }else
            assert(loc.pool==at(i).pool && loc.row==at(i).row && loc.row+cap<=rows(loc.pool));
            assert(loc.pool || loc.row>=48);
        }
        cache62::Layer plan;
        uint32_t ids[48]{},map[48]{};
        reject([&]{(void)plan.plan(bank,l,ids,48,map,large?(cap==20?24:20):(cap==36?40:36));});
        std::vector<unsigned> recent;
        int memory[40];
        std::fill_n(memory,40,-1);
        for(unsigned round=0;round<300;++round) {
            const unsigned n=round<2?48:12*(1+rnd()%4);
            std::vector<unsigned> wanted;
            for(unsigned k=0;k<n;++k) {
                unsigned v=round==0?150+k:round==1?150+k%cap:rnd()%384;
                ids[k]=v;
                if(v>=150 && std::find(wanted.begin(),wanted.end(),v)==wanted.end())wanted.push_back(v);
            }
            auto call=plan.plan(bank,l,ids,n,map,cap);
            assert(call.unique==wanted.size() && call.cached==(wanted.size()<=cap));
            generated++;
            if(!call.cached) {
                assert(!call.uploads);
                bypassed++;
                continue;
            }
            unsigned missed=0;
            for(auto v:wanted) {
                auto p=std::find(recent.begin(),recent.end(),v);
                if(p!=recent.end())recent.erase(p);
                else missed++;
            }
            recent.insert(recent.end(),wanted.begin(),wanted.end());
            if(recent.size()>cap)recent.erase(recent.begin(),recent.end()-cap);
            assert(missed==call.uploads);
            for(unsigned k=0;k<call.uploads;++k) {
                assert(call.offsets[k]<cap);
                memory[call.offsets[k]]=int(call.experts[k]);
            }
            for(unsigned k=0;k<n;++k) {
                if(ids[k]<150)assert(map[k]==ids[k]);
                else {
                    assert(150<=map[k] && map[k]<150+cap);
                    assert(memory[map[k]-150]==int(ids[k]));
                }
            }
            for(unsigned v:recent)assert(std::find(memory,memory+cap,int(v))!=memory+cap);
        }
    }
    assert(bypassed>=18);
    std::printf("PASS 163/215 all 54 locations per layout, guarded tails, %u batches, %u fallbacks\n",generated,bypassed);
}
