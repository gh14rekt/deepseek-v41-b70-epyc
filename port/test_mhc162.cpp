#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <initializer_list>
#include "mhc162_plan.inc"

template <class F> void reject(F f){
    try {f();} catch (const std::runtime_error &) {return;}
    throw std::runtime_error("invalid verifier schedule accepted");
}
int main() {
    using V=Mhc162;
    assert(V::enabled(1040)&&V::enabled(1050)&&V::enabled(1070));
    assert(!V::enabled(1010)&&!V::enabled(1030)&&!V::enabled(1060));
    assert(V::proof(1070)&&!V::proof(1040));
    unsigned cnt[4]={8,1,1,2};
    for(long r:{1010,1030,1040,1050,1060,1070}){
        V a[8]{};
        unsigned tag=1;
        if(V::enabled(r))for(unsigned m:{8,4,8,6}){
            for(int L=0;L<40;L++)for(bool f:{false,true}){
                ++tag;
                unsigned owners=0;
                for(int c=0;c<8;c++) {
                    V &v=a[c];
                    auto prev=v;
                    v.start(c,L,m,f);
                    owners+=v.local-prev.local;
                    if(c==0){
                        reject([&]{auto x=prev;x.start(8,L,m,f);});
                        reject([&]{auto x=prev;x.start(c,L,2,f);});
                        reject([&]{auto x=prev;x.start(c,L+1,m,f);});
                        reject([&]{auto x=prev;x.start(c,L,m,!f);});
                        if(prev.m)reject([&]{auto x=prev;x.start(c,L,10-m,f);});
                        reject([&]{auto x=v;x.start(c,L,m,f);});
                        reject([&]{auto x=v;x.finish(!f);});
                        reject([&]{auto x=v;x.arm(f);});
                    }
                    v.finish(f);
                    if(!c)reject([&]{auto x=v;x.send(f,tag);});
                    v.arm(f);
                    if(!c){
                        reject([&]{auto x=v;x.send(!f,tag);});
                        reject([&]{auto x=v;x.send(f,x.last);});
                        reject([&]{auto x=v;x.consume(f,false);});
                    }
                    v.send(f,tag);
                    if(!c)reject([&]{auto x=v;x.consume(!f,true);});
                    v.consume(f,V::proof(r));
                }
                assert(owners==m);
            }
        }
        for(int c=0;c<8;c++){
            auto v=a[c];
            v.audit(c,r,cnt);
            for(unsigned *field:{&v.layer,&v.m,&v.phase,&v.rounds[1],&v.norms,&v.sends,&v.keeps,&v.checks,&v.local}){
                ++*field;reject([&]{v.audit(c,r,cnt);});--*field;
            }
        }
    }
    puts("PASS mhc162 widths, owners, phase order, tags, retirement and rejects");
}
