#define OWN_LAB_TAIL170 1
#define OWN_LAB_CONFIRM169 1
#include "tail170_plan.hpp"
#include <cassert>
#include <cstdio>
#include <algorithm>
int main() {
    int passed=0;
    for (long b=4096;b<=131072;b+=4096) {
        for(long n=b;n<b+256 && n<=131072;++n) {
            assert(long(tail170::keeps(b,n))==std::max(0L,b-(n-128)));
            assert(n-128-20*127>=b-4096);
            for(int s=0;s<4;++s){
                long g=tail170::published(s,b);
                for(long i=b;i<n;++i)if(s==3 || (i&1))++g;
                assert(g==tail170::published(s,n));
            }
            passed++;
        }
    }
    for(unsigned r=1;r<256;r++) {
        const auto z=tail170::scratch(r);
        assert(z.mid==tail170::page+4*r*tail170::ss);
        assert(z.total==z.mid+2*tail170::page+r*tail170::ss);
        assert(z.total<=240*783360 && z.mid%64==0);
    }
    for(unsigned r:{0u,256u,~0u}) {
        try{ (void)tail170::scratch(r);assert(false); }catch(std::runtime_error const &){}
    }
    int cases=0;
    for(auto &v:matrix165::table) {
        const auto r=v.request, n=long(tail170::core(r)+tail170::rows(r));
        for(long z:{n-1,n,n+1,n+256})for(long budget:{1,96,97,1024})
            assert(tail170::valid(r,z,budget)==(z==n && budget==96));
        assert(v.short_prompt==(r==1080||r==1040||r==1050||r==1100||r==1110));
        assert(v.verify==(r!=1010));
        cases++;
    }
    for(long x:{0,4095,4097,8191,8448,131073}) {
        try{ (void)tail170::keeps(8192,x);assert(false); }catch(std::runtime_error const &){}
    }
    assert(cases==11 && !tail170::valid(999,4096,96));
    std::printf("PASS 170 %d endpoints, %d admitted fixtures, source lengths and straddling draft\n",passed,cases);
}
