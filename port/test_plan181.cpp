#include "plan181.hpp"
#include <cassert>
#include <cstdio>
using namespace post181;
unsigned rejected;
template<class F> void reject(F f){
    try{f();}catch(std::runtime_error const &){++rejected;return;}
    throw std::runtime_error("181 accepted");
}
int main(){
    static_assert(owned==3276800 && bytes==5242880);
    for(unsigned s=0;s<slots;++s){
        auto v=slice(s);
        auto u=retained168::region(s);
        assert(v.pool==u.pool && v.before>=u.lo+owned+2*guard && v.end<=u.end);
        assert(v.begin%4096==0 && v.stop-v.begin==bytes && v.end<=240ull*retained168::row);
        if(!u.pool)assert(v.before>=168ull*retained168::row);
        for(unsigned t=0;t<slots;++t)if(t!=s){
            auto a=retained168::region(t);
            assert(a.pool!=u.pool || a.end<=v.before || a.lo>=v.end);
        }
    }
    reject([]{(void)slice(16);});
    reject([]{(void)slice(~0u);});
    for(int l=-1;l<=40;++l)if(!saves(l))reject([&]{(void)order(l);});
    Ledger v;
    for(unsigned span=0;span<32;++span){
        for(int l=2;l<=20;++l){
            if(saves(l-1))for(unsigned s=0;s<slots;++s){
                auto old=v;
                reject([&]{auto x=old;x.pull(span,l,16);});
                reject([&]{auto x=old;x.pull(span,l,15-s);});
                reject([&]{auto x=old;x.pull(span,l+1,s);});
                v.pull(span,l,s);
                reject([&]{auto x=v;x.pull(span,l,s);});
            }
            if(saves(l))for(unsigned s=0;s<slots;++s){
                reject([&]{auto x=v;x.push(span,l,16);});
                reject([&]{auto x=v;x.push(span,l,15-s);});
                reject([&]{auto x=v;x.push(span,l+1,s);});
                assert(v.push(span,l,s)==(span*16+order(l))*16+s+1);
                reject([&]{auto x=v;x.push(span,l,s);});
                reject([&]{v.check(span+1);});
            }
        }
        v.check(span+1);
    }
    assert(v.used==8192);
    std::printf("181 per-rank handoffs %u, rejected %u, all slot extents checked\n",v.used,rejected);
}
