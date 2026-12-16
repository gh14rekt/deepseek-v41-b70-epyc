// Fixed-point aging and shadow checks using synthetic verifier batches.
#include "retention174.hpp"
#include <cassert>
#include <array>
#include <iostream>
#include <stdexcept>
#include <random>
#include <algorithm>
#include <cmath>

using namespace cache62;
static unsigned bad;
template<class F> void reject(F callback) {
    try {callback();} catch (const std::exception &) {++bad; return;}
    throw std::runtime_error("174 mutation passed");
}
int main(){
    std::mt19937 prng(174);
    std::array<Layer,18> original;
    Plan::Bank bank;
    bank.limit=150;
    unsigned v=0;
    for(auto &x:bank.local){x=(v<150)?int(v):-1;++v;}
    retention174::Shadow trial;
    std::array<std::array<double,384>,18> ref{};
    uint64_t lookups=0,misses=0;
    for(unsigned t=0;t<4096;++t)for(unsigned j=0;j<18;++j) {
        const unsigned n=12*(1+prng()%4),cap=cache163::capacity(22+j);
        uint32_t ids[max_slots],map[max_slots];
        bool seen[384]={};
        for(unsigned i=0;i<n;++i){
            ids[i]=(t%73==0)?i%5:(i%3==0)?prng()%150:150+prng()%234;
            seen[ids[i]]=true;
        }
        auto b=original[j].plan(bank,22+j,ids,n,map,cap);
        assert(b.cached && b.unique<=32);
        const auto before=original[j].clock;
        trial.observe(bank,22+j,ids,n,b);
        assert(original[j].clock==before);
        for(unsigned e=150;e<384;++e){
            auto &a=ref[j][e];
            if(!(t%32))a/=2;
            if(seen[e])a+=std::exp2(24.0+(t%32)/32.0);
            assert(std::abs(a-trial.history[j].score[e])<34);
        }
        for(unsigned i=0;i<cap;++i){
            auto &s=trial.hypothetical[j];
            if(s.tags[i]==-1)assert(!s.age[i]);
            else assert(s.age[i]>>32==trial.history[j].score[s.tags[i]]);
        }
        lookups+=b.unique;
        misses+=b.uploads;
    }
    trial.verify(4096,lookups,misses);
    reject([&]{trial.verify(4095,lookups,misses);});
    reject([&]{trial.verify(4096,lookups+1,misses);});
    reject([&]{trial.verify(4096,lookups,misses+1);});
    retention174::History h;
    Layer z;
    uint32_t raw[]={151,151,151,11},map[4];
    auto b=z.plan(bank,22,raw,4,map,36);
    h.update(z,b,36,150,4,map);
    assert(b.unique==1 && h.score[151]==(1u<<24));
    reject([&]{trial.observe(bank,23,raw,4,b);});
    reject([&]{h.update(z,b,35,150,4,map);});
    reject([&]{h.update(z,b,36,149,4,map);});
    reject([&]{h.update(z,b,36,150,0,map);});
    reject([&]{h.update(z,b,36,150,4,nullptr);});
    map[0]=186;
    reject([&]{h.update(z,b,36,150,4,map);});
    map[0]=151;
    reject([&]{h.update(z,b,36,150,4,map);});
    map[0]=150;b.unique=2;
    reject([&]{h.update(z,b,36,150,4,map);});
    b.unique=1;h.score[151]=0xffffffffu;
    reject([&]{h.update(z,b,36,150,4,map);});
    assert(bad==12);
    std::cout<<"174 CPU shadow matches 73728 synthetic visits and rejects "<<bad<<" mutations\n";
}
