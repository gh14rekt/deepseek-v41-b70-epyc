#include <cassert>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <algorithm>
#include <vector>
#include "split36.hpp"
struct TestBackend167 {
#include "publish167_plan.inc"
#include "band166_plan.inc"
};
using Band166=TestBackend167::Band166;
using Source167=TestBackend167::Source167;
using S=Source167;
template<class F> void reject(F&& f){
    bool caught=false;
    try{f();}catch(const std::runtime_error &){caught=true;}
    assert(caught);
}
int main(){
    for(unsigned n=1;n<=32;n++) {
        unsigned seen=0,dead=0,total=0,cm=0,upper=0,ordinary=0;
        for(unsigned b=0;b<n;b++) {
            unsigned before=total;
            split36::schedule(b*4096,[&](split36::Range r){
                unsigned a=S::action(true,b,n,r.begin,r.pass);
                long pos=r.position(4096*b);
                assert(!S::action(false,b,n,r.begin,r.pass));
                if(r.begin>=22) {
                    if(b+1<n)return;
                    if(unsigned(r.slot)<Band166::start(r.begin))return;
                    upper++;
                }
                if(a==2){S::omit(dead++,r.begin,r.pass,r.slot,pos,n*4096);return;}
                if(a==1) {
                    auto f=[&](unsigned q,long pub){S::admit(q,r.slot,b,pos,n*4096,pub,r.pass==1);};
                    f(seen,pos);
                    reject([&]{f(seen+1,pos);});
                    reject([&]{f(seen,pos+256);});
                    ++seen;
                } else ++ordinary;
                if(r.begin==20 && r.pass==1) {
                    assert(pos==long(cm));
                    cm+=256;
                }
                total++;
            },false,true,16,true,true,true,false);
            assert(total-before==(b+1<n?192:440));
        }
        assert(seen==(n-1)*16 && dead==48*(n-1));
        assert(cm==n*4096 && upper==200 && total==ordinary+seen);
    }
    reject([]{S::admit(16,0,1,4096,4096,4096,true);});
    reject([]{S::omit(0,20,1,0,0,8192);});
    reject([]{S::omit(0,20,2,0,0,2048);});
    reject([]{(void)S::action(true,0,33,20,1);});
    puts("PASS 167 one publication per row, early visits, final bands, gaps and stale state");
}
