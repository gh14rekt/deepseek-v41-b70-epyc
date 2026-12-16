#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include <initializer_list>
#include <cstdint>
#include <algorithm>
#include "engine/src/stage2/packet3/backend/split36.hpp"
#include "engine/src/stage2/packet3/backend/cone164_plan.inc"
#define OWN_LAB_CONE164 1
#include "engine/src/stage2/packet3/backend/skip161_plan.inc"

using P=Plan164;
template<class F> void reject(F f){
    bool caught=false;
    try{f();}catch(const std::runtime_error &){caught=true;}
    assert(caught);
}
// Propagate integer fingerprints through causal sliding windows and a
// frozen lower source. Disturb the old inputs, then a retained window.
std::vector<uint64_t> model(int first,uint64_t outside,bool mutate) {
    constexpr int n=8192,w=128;
    std::vector<uint64_t> a(n),b(n),ck(n),state;
    for(int i=0;i<n;++i)a[i]=ck[i]=uint64_t(i+17)*2654435761u;
    for(int L=22;L<40;++L){
        uint64_t ring[w];
        std::fill_n(ring,w,outside);
        uint64_t h=outside*w;
        for(int p=first;p<n;++p) {
            uint64_t k=(a[p]^(ck[p]*33))*(L*2+1);
            if(mutate && L==39 && p==n-128) k^=1u;
            h+=k-ring[p%w];
            ring[p%w]=k;
            b[p]=(a[p]+h)*16777619u+ck[a[p]%uint64_t(p+1)];
        }
        state.insert(state.end(),ring,ring+w);
        if(L>=37)state.insert(state.end(),a.end()-w,a.end());
        a.swap(b);
    }
    // Check even all 128 final outputs, although only the last goes to the head.
    state.insert(state.end(),a.end()-w,a.end());
    return state;
}
int main(){
    for(long rid:{1010,1030,1040,1070,1080})for(unsigned n=1;n<=32;n++) {
        if(P::enabled(rid) && n==1){reject([&]{P::old(rid,n);});continue;}
        unsigned groups=0,resident=0,exchanges=0,head=0,early=0;
        long keep=n*4096L-128;
        for(unsigned j=0;j<n;j++){
            P::block(j,n,4096L*j,n*4096L,keep,!j);
            unsigned seq=0,live=0;
            assert(groups==18*j-P::prior(rid,n,j));
            split36::schedule(j*4096,[&](split36::Range r){
                const auto p=r.position(j*4096);
                const bool dr=p+256<=keep,off=!(r.last() && p+256==keep+128);
                if(r.begin>=22 && j<P::old(rid,n)){
                    P::gap(seq++,r.begin,r.end,r.pass,r.slot,p,keep,off);
                    return;
                }
                ++live;
                if(!off)++head;
                if(r.begin==39) {
                    auto k=Shape161::early(rid,n,j,r.slot,r.pass,p,keep,dr,off);
                    assert(k==0 || k==3);
                }
                if(r.pass==1 && r.slot==15){
                    if(r.begin>=22)assert(groups++==18*j-P::prior(rid,n,j)+r.begin-22);
                    else ++resident;
                }
                if(r.pass==2 && r.slot<15)for(unsigned q=0;q<2;q++){
                    auto idx=((25*j-P::prior(rid,n,j)+r.begin-15)*15+r.slot)*2+q;
                    assert(exchanges++==idx);
                }
            },false,true,16,true,true,true,false);
            assert(live+seq==816 && seq==(j<P::old(rid,n)?576:0));
            early+=seq;
        }
        assert(head==1 && resident==7*n && early==32*P::prior(rid,n,n));
        assert(groups==(P::enabled(rid)?18:18*n) && exchanges==30*(groups+resident));
    }
    for(int i=0;i<8;i++) reject([&]{P::gap(i==0?576:0,i==1?21:22,i==2?24:23,
                       i==3?0:1,i==4?16:0,i==5?256:0,i==6?512:16256,i!=7);});
    for(int i=0;i<6;i++) reject([&]{P::block(i==0?4:0,i==1?33:4,i==2?256:0,
                                      i==3?16385:16384,i==4?16383:16256,i!=5);});
    reject([]{P::prior(1040,4,5);});
    const auto full=model(0,0,false);
    assert(full==model(4096,0,false));
    assert(full==model(4096,0x3434343434343434ULL,false));
    assert(full!=model(4096,0,true));
    assert(full!=model(8192-P::history+1,0,false));
    puts("PASS cone164 1..32 spans, fresh-only schedule, causal windows, poison and retained-row mutations");
}
