#include "x1_plan173.hpp"
#include <cassert>
#include <cstdio>
using namespace x1_173;
template<class F> void reject(F f){
    bool failed=false;
    try{f();}catch(const std::runtime_error&){failed=true;}
    assert(failed);
}
struct Planes {
    int mhc[18]{},oa[2]{},last=-1;
    void write(int j,int fault){
        // Negative sentinels map to a free plane.
        int &m=mhc[fault==1?0:ao(j)],&o=oa[fault==2?0:j%2];
        if(m || o)throw std::runtime_error("clobbered previous carrier");
        m=o=j+1;
    }
    void send(int j) {
        if(j!=last+1 || mhc[ao(j)]!=j+1 || oa[j%2]!=j+1)throw std::runtime_error("unproduced carrier");
        last=j;
    }
    void read(int j,int fault){
        int &m=mhc[ao(j)], &o=oa[j%2];
        if(j!=last || m!=j+1 || o!=j+1 || mhc[j+1])throw std::runtime_error("stale carrier");
        mhc[j+1]=j+1;
        if(fault!=3)o=m=0;
    }
};
unsigned test(int fault) {
    Count a;
    unsigned n=0;
    for(int s=0;s<32;++s){
        for(int l=2;l<=20;++l)if(l!=2 && l!=8 && l!=14 && l!=20){
            assert(selected(l));
            Planes v;
            unsigned u=0;
            for(int j=0;j<16;++j)visit(j,[&](Step t){
                const int k=t.slot;
                a.enter(t,s,l,u);
                ++n;
                if(t.copy()>=0){
                    if(fault!=4)a.push(s,l,t.copy());
                    v.send(k-1);
                }
                if(t.half==phaseA) {
                    v.write(k,fault);
                    if(k && fault!=5)a.retire();
                } else {
                    if(t.direct()){a.last(s,l);v.send(k);}
                    v.read(k,fault);
                    ++u;
                }
            });
            assert(u==16);
            for(int j=0;j<16;++j)assert(v.mhc[j+1]==j+1);
            assert(!v.mhc[0] && !v.mhc[17] && !v.oa[0] && !v.oa[1]);
        }
        a.finish(s+1);
    }
    return n;
}
int main() {
    const auto n=test(0);
    assert(n==32*15*32);
    for(int i=1;i<=5;++i)reject([&]{test(i);});
    for(int l:{1,2,8,14,20,21,22,39})reject([&]{ordinal(0,l);});
    reject([]{Count{}.enter(at(0),0,3,1);});
    reject([]{Count{}.enter(at(1),0,3,0);});
    reject([]{Count{}.push(0,3,1);});
    reject([]{Count{}.finish(1);});
    reject([]{Count{}.last(0,3);});
    reject([]{Count{}.retire();});
    reject([]{at(-1);});
    reject([]{at(32);});
    std::printf("173 checked %u visits, rejected 21 mutations\n",n);
}
