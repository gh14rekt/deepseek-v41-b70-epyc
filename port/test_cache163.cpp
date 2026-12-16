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
    for(unsigned pool=3;pool<12;pool++) {
        const size_t width=pool==7||pool==6 ? 1024 : pool<=5 ? 512 : pool==11 ? 256 : 128;
        const size_t start=pool==7?offset+dpas+3*guard:0;
        const size_t end=pool==6?offset:width*(526336-133120);
        assert(start+2*guard+rows(pool)*B<=end);
        assert((B*rows(pool))%guard==0);
    }
    reject([]{(void)at(54);});
    reject([]{(void)capacity(21);});
    reject([]{(void)capacity(40);});
    reject([]{(void)rows(12);});
    std::mt19937 rnd{163};
    q4fixed::Plan::Bank bank{};
    bank.limit=150;
    for(unsigned i=0;i<384;++i)bank.local[i]=i<150?int(i):-1;
    unsigned generated=0,bypassed=0;
    for(unsigned l=22;l<40;++l) {
        const unsigned cap=capacity(l);
        for(unsigned j=0;j<3;++j) {
            unsigned i=cache62::region(l,j);
            auto loc=cache62::location(i,tag);
            assert(loc.pool==at(i).pool && loc.row==at(i).row && loc.row+cap<=rows(loc.pool));
            assert(loc.pool || loc.row>=48);
        }
        cache62::Layer plan;
        uint32_t ids[48]{},map[48]{};
        reject([&]{(void)plan.plan(bank,l,ids,48,map,cap==36?40:36);});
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
    std::printf("PASS 163 all 54 locations, 9 guarded tails, %u batches, %u fallbacks\n",generated,bypassed);
}
