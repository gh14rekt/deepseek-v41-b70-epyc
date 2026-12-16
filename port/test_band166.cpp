#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <cstdint>
#include <algorithm>
#include <initializer_list>
#include "split36.hpp"
// Match the nested include in Backend41 for constexpr evaluation.
struct TestBackend166 {
#include "band166_plan.inc"
};
using Band166=TestBackend166::Band166;
using P=Band166;
template<class F> void reject(F f){
    bool caught=false;
    try{f();}catch(const std::runtime_error &){caught=true;}
    assert(caught);
}
static uint64_t mix(uint64_t a){
    a^=a>>29; a*=0xbf58476d1ce4e5b9ull;
    a^=a>>33; a*=0x94d049bb133111ebull;
    return a^(a>>31);
}
// Model a pointwise query into the unchanged lower history and an
// independent, causal window ring above L21. Retain all window words,
// 128 draft rows of each tap, and the final output.
std::vector<uint64_t> model(bool cut,int bad,uint64_t outside,unsigned seed) {
    constexpr int n=8192,w=128;
    std::vector<uint64_t> a(n),b(n),ck(n),state;
    for(int i=0;i<n;++i)a[i]=ck[i]=mix(i+1+seed*65537u);
    for(int L=22;L<40;++L){
        uint64_t ring[w];
        std::fill_n(ring,w,outside);
        uint64_t h=outside*w;
        auto at=cut ? n-4096+int(P::start(L))*256:0;
        if(bad==L)at+=512;
        if(cut)std::fill_n(a.begin(),at,mix(outside+L));
        for(int p=at;p<n;++p) {
            uint64_t k=mix(a[p]^(ck[p]*33)^uint64_t(L));
            h+=k-ring[p%w];
            ring[p%w]=k;
            b[p]=mix(a[p]+h)+ck[a[p]%uint64_t(p+1)];
        }
        state.insert(state.end(),ring,ring+w);
        if(L>=37)state.insert(state.end(),a.end()-w,a.end());
        a.swap(b);
    }
    state.push_back(a.back());
    return state;
}
#define OWN_LAB_BAND166 1
#define OWN_LAB_MATRIX165 1
#define OWN_LAB_SKIP161 1
#define OWN_LAB_CONE164 1
#define OWN_LAB_DRAFT128 1
#define OWN_LAB_SHORT138 1
#define OWN_LAB_PROFILE141 1
#define OWN_LAB_INDEX147 1
#define OWN_LAB_OWNER146 1
#define OWN_LAB_RESIDENT153 1
#define OWN_LAB_FLOOR141 45
#include "gate88.hpp"
#include "cone164_plan.inc"
#include "mhc162_plan.inc"
#include "token159_plan.inc"
int main(){
    long before=0;
    for(long r:{1010,1070,1080,1030,1040}) {
        assert(matrix165::next(before,r));
        assert(!matrix165::next(r,r));
        assert(Plan164::enabled(r)==(r==1080||r==1030||r==1040));
        assert(matrix165::accelerated(r)==(r!=1010));
        before=r;
    }
    reject([]{(void)matrix165::get(1050);});
    for(unsigned n=1;n<=32;n++) {
        unsigned seq=0,live=0,groups=0,joins=0,reads=0;
        split36::schedule((n-1)*4096,[&](split36::Range r){
            if(r.begin<22)return;
            unsigned s=P::start(r.begin);
            P::validate(r.begin,s,1);
            if(unsigned(r.slot)<s){
                P::omit(seq++,r.begin,r.pass,r.slot,r.position((n-1)*4096),n*4096);
                return;
            }
            if(r.pass==1){
                if(r.begin%4==0)++reads;
                ++live;
                if(r.slot==15)++groups;
            }else if(r.slot<15)for(unsigned j=0;j<2;j++){
                unsigned index=((r.begin-22)*15+r.slot-P::prior(r.begin+1))*2+j;
                assert(index==joins++);
            }
        },false,true,16,true,true,true,false);
        assert(groups==18 && live==100 && seq==376 && joins==164 && reads==20);
    }
    for(int L=22;L<40;L++){
        for(unsigned s=0;s<=16;s++)if(s!=P::start(L))reject([&]{P::validate(L,s,1);});
        reject([&]{P::validate(L,P::start(L),2);});
        reject([&]{P::omit(0,L,1,P::start(L),256*P::start(L),4096);});
    }
    for(unsigned seed=1;seed<6;seed++){
        auto gold=model(false,-1,0,seed);
        assert(gold==model(true,-1,0,seed));
        assert(gold==model(true,-1,0x3434343434343434ULL,seed));
        for(int l=22;l<40;l++)assert(gold!=model(true,l,77,seed));
    }
    puts("PASS 166 retained history, 90 boundary perturbations, 32 lengths, count and join guards");
}
