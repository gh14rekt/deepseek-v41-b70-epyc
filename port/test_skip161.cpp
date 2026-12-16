#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <initializer_list>
#include "engine/src/stage2/packet3/backend/split36.hpp"
#include "engine/src/stage2/packet3/backend/skip161_plan.inc"

int main() {
    using S=Shape161;
    for(unsigned spans:{1,4,8,16,32})for(long rid:{1010,1030,1040,1050,1060,1070}) {
        unsigned joins=0,staged=0,kv=0,skips=0,heads=0,dual=0;
        for(unsigned n=0;n<spans;++n) {
            assert(staged==n*18-S::prior(rid,spans,n));
            const long keep=4096L*spans-128;
            split36::schedule(n*4096,[&](split36::Range r){
                if(!r.pass)return;
                long at=r.position(n*4096);
                if(r.begin==39) {
                    const bool dr=at+256<=keep,head=!(r.last() && at+256==keep+128);
                    unsigned kind=S::early(rid,spans,n,r.slot,r.pass,at,keep,dr,head);
                    if(kind==1){++kv;return;}
                    if(kind==2){++skips;return;}
                    if(kind==3)++dual;
                    if(!head)++heads;
                }
                if(r.pass==1 && r.begin>=22 && r.slot==15)
                    assert(staged++==n*18-S::prior(rid,spans,n)+r.begin-22);
                if(r.pass==2 && r.slot<15)for(unsigned j=0;j<2;++j) {
                    auto offset=((25*n-S::prior(rid,spans,n)+r.begin-15)*15+r.slot)*2+j;
                    assert(joins++==offset);
                }
            },false,true,16,true,true,true,false);
        }
        assert(heads==1 && kv==skips && kv==16*S::dropped(rid,spans));
        assert(dual==(S::prove(rid)?16*(spans-1):0));
        assert(staged==spans*18-kv/16 && joins==30*(25*spans-kv/16));
    }
    for(unsigned i=0;i<8;i++){
        bool rejected=false;
        try{
            (void)S::early(1040,i==0?0:4,i==1?4:0,i==2?16:0,i==3?0:1,
                           i==4?256:0,i==5?16383:16256,i!=6,i!=7);
        }catch(const std::runtime_error &){rejected=true;}
        assert(rejected);
    }
    puts("PASS skip161 visit order, ready events, expert groups, draft retention and invalid tails");
}
