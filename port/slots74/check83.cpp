#include "../../engine/src/stage2/packet3/backend/kv83.hpp"
#include <cassert>
#include <random>
#include <iostream>
using namespace kv83;
int main() {
    Pool p(20736);
    auto a=p.reserve(0,2048,192);
    auto b=p.reserve(1,2048,64);
    assert(a.begin==0 && a.limit==2304 && b.begin==2560);
    try {p.reserve(0,20000,100);assert(false);} catch(const std::length_error&) {}
    assert(p.holds(a) && p.holds(b));
    auto c=p.reserve(0,4096,128);
    assert(c.begin>b.begin && !p.release(a) && !p.holds(a) && p.release(c));
    try {p.reserve(0,UINT32_MAX,100);assert(false);} catch(const std::invalid_argument&) {}
    assert(p.release(b) && !p.release(b));
    std::mt19937 rng(83);
    for(int i=0;i<100000;++i) {
        unsigned u=rng()%4;
        auto old=p.get(u);
        if(rng()%5==0) p.release(old);
        else {
            try {
                auto l=p.reserve(u,256*(1+rng()%33),1+rng()%2048);
                assert(!p.holds(old) && p.holds(l));
            } catch(const std::length_error&) {assert(p.get(u)==old);}
        }
        for(unsigned j=0;j<4;++j) {
            auto x=p.get(j);
            if(!x.limit)continue;
            assert(x.owner==j && x.begin%256==0 && x.limit%256==0);
            for(unsigned s=0;s<4;++s) {
                unsigned lo=Pool::row(x.begin,s),hi=Pool::row(x.begin+x.limit+256,s);
                assert(hi<=Pool::row(20736,s));
                for(unsigned k=0;k<j;++k) {
                    auto y=p.get(k);
                    if(y.limit)assert(hi<=Pool::row(y.begin,s) || lo>=Pool::row(y.begin+y.limit+256,s));
                }
            }
        }
    }
    std::cout<<"PASS 100000 allocations, releases, guards, stale handles and fragmentation\n";
}
