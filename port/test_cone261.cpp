// Every fresh short prompt that starts with a tile keeps the 235 recurrence.
#include "suffix195.hpp"
#include "cone235.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
int main(){
    unsigned cut=0,plans=0;
    for(unsigned n=1;n<6000;++n)for(unsigned held:{0u,1u,130u,2000u}){
        if(held>=n)continue;
        const auto v=suffix195::plan228(held,n,65536,true,suffix195::zero261);
        if(!v)continue;
        ++plans;
        auto r=cone235::Rings::complete(0);
        if(held)r=cone235::Rings::complete(held);
        for(unsigned at=held;at<n;){
            if(v.contains(at)){
                const auto w=suffix195::width(at,n);
                const int b=cone235::blocks(long(n)-long(at+w));
                cut+=b<40;
                r.step(at,w,b);at+=w;
            }else{
                const auto k=std::min({8u,n-at,256-at%256,at<v.begin?v.begin-at:n-at});
                r.step(at,k,40);at+=k;
            }
        }
        assert(r.ready(n));
    }
    std::printf("cone261 PASS plans=%u cut=%u\n",plans,cut);
}
