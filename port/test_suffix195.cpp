#include "suffix195.hpp"
#include "kv83.hpp"
#include <cstdlib>
#include <cassert>
#include <algorithm>
#include <iostream>
using namespace suffix195;
static unsigned run(size_t a,size_t b,unsigned cap,bool one) {
    Plan p=plan(a,b,cap,one);
    if(!p) return 0;
    assert(one && a>=floor && b>a && b-a>=minimum && b<cap && b<=cap183::prompt);
    assert(p.begin%256==0 && p.end%128==0 && p.begin>=a && p.begin-a<256);
    assert(p.end<b && b-p.end<=128 && p.end-p.begin>=256);
    assert(!p.contains(p.begin-1) && !p.contains(p.end));
    unsigned visits=0;
    for(size_t at=a;at<b;){
        if(p.contains(at)){
            assert(at%128==0 && at+128<b);
            at+=block; ++visits;
        }else{
            assert(at<p.begin || at>=p.end);
            at+=std::min<size_t>({8,b-at,256-at%256});
        }
    }
    assert(visits==(p.end-p.begin)/block);
    return visits;
}
int main(){
    size_t probes=0,visits=0;
    for(unsigned cap:{65536u,131072u,262144u,cap183::lease,524288u}) {
        for(size_t x:{0u,3840u,4096u,16384u,cap-512u,cap183::prompt-512u,cap183::prompt}){
            for(unsigned s=0;s<256;++s)for(unsigned n:{0u,1u,7u,8u,127u,128u,255u,256u,257u,510u,511u,512u,513u,640u,895u,896u,1024u,3070u,3903u,4096u,16384u}){
                assert(!plan(x+s,x+s+n,cap,false));
                assert(!plan(x+s+n,x+s,cap,true));
                auto k=run(x+s,x+s+n,cap,true);
                if(x+s>=floor && n>=minimum && x+s+n<=cap183::prompt && x+s+n<cap)assert(k>=2);
                visits+=k;++probes;
            }
        }
        visits+=run(4097,cap183::prompt,cap,true);
    }
    assert(!plan(0,cap183::prompt,524288,true));
    assert(!plan(4096,~size_t(0),524288,true));
    assert(!plan(~size_t(0),4096,524288,true));
    assert(plan(4096,4610,65536,true).contains(4096));
    assert(!plan(4096,4610,65536,true).contains(4097));
    std::cout<<"195 boundaries "<<probes<<" native chunks "<<visits<<" OK\n";
}
