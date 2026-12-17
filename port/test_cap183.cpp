#define OWN_LAB_PROFILE141 1
#define OWN_LAB_CONE164 1
#include "limits183.hpp"
#include "kv83.hpp"
#include "geometry171.hpp"
#include "plan181.hpp"
#include "plan179.hpp"
#include "x1_plan173.hpp"
#include "cone164_plan.inc"
#include "skip161_plan.inc"
#include "publish167_plan.inc"
#include <cassert>
#include <cstdio>
template<class F> void reject(F bad) {
    try { bad(); } catch(const std::exception&) { return; }
    throw std::runtime_error("accepted overflow");
}
int main(){
    using namespace cap183;
    kv83::Pool arena(logical);
    assert(arena.admit(0,lease,0)==0);
    const auto r=arena.get(0);
    assert(!r.begin && r.limit==lease+kv83::Pool::page);
    assert(r.limit+kv83::Pool::page<=prefix && physical-prefix==393216);
    assert(arena.holds(r));
    reject([&]{arena.admit(0,lease+1,0);});
    kv83::Pool full(logical);
    for(unsigned o=0;o<4;o++)assert(full.admit(o,131072,(1u<<o)-1)==0);
    assert(full.get(3).limit<=logical);
    assert(full.admit(0,262144,14)<0);
    kv83::Pool pair(logical);
    assert(pair.admit(0,262144,0)==0 && pair.admit(1,262144,1)==0);
    assert(pair.admit(2,65536,3)<0);
    unsigned tests=0;
    for(unsigned b=16;b<=prompt/256;++b){
        span171::Geometry grid(b);
        assert(grid.end()==int(256*b));
        for(int i=0;i<grid.spans;++i){
            assert(grid.cursor(grid.at(i,0))==i);
            assert(grid.live(i)<=16 && grid.live(i)>=1 && (i==0 || grid.live(i)==16));
            for(int j=0;j<grid.live(i);++j)assert(grid.at(i,j)==(grid.before(i)+j)*256);
        }
        assert(grid.cursor(grid.end())==grid.spans);
    }
    reject([]{span171::Geometry g(prompt/256+1);(void)g;});
    post181::Ledger log;
    for(unsigned i=0;i<spans;++i){
        Plan164::block(i,spans,i*4096,prompt,prompt-128,i==0);
        assert(Shape161::dropped(1040,spans)==spans-1);
        assert(Source167::action(true,i,spans,20,1)==unsigned(i+1<spans));
        for(int l=2;l<=19;++l){
            if(ff179::resident(l))assert(x1_173::ordinal(i,l)==tests++);
            if(post181::saves(l)){
                for(unsigned j=0;j<16;++j) log.push(i,l,j);
                for(unsigned j=0;j<16;++j) log.pull(i,l+1,j);
            }
        }
        if(i+1<spans)for(unsigned j=0;j<16;++j){
            long pos=i*4096+j*256;
            Source167::admit(i*16+j,j,i,pos,prompt,pos,true);
        }
    }
    log.check(spans);
    assert(tests==15*spans);
    reject([]{Plan164::old(1040,spans+1);});
    reject([]{Shape161::dropped(1040,spans+1);});
    reject([]{Source167::action(true,0,spans+1,20,1);});
    reject([]{x1_173::ordinal(spans,3);});
    reject([&]{log.push(spans,2,0);});
    std::printf("logical=%u physical=%u prompt=%u bound=%u spans=%u layers=%u handoffs=%u extra=%zu MiB\n",logical,physical,prompt,r.limit,spans,tests,log.used,extra*per_position/(1024*1024));
}
