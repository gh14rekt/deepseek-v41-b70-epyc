#include "retained168_plan.hpp"
#include "split36.hpp"
#include <cassert>
#include <cstdio>
#include <initializer_list>
using namespace retained168;
template<class F> void reject(F&& f){
    bool caught=false;
    try{f();}catch(const std::runtime_error&){caught=true;}
    assert(caught);
}
int main(){
    for(long start:{0L,256L,4096L,122880L})for(int s=0;s<16;s++){
        const auto at=start+s*256;
        cursor(true,false,false,0,0,s,at,19,-1);
        cursor(false,true,false,s,0,s,at,s?14:13,s?start:-1);
        reject([&]{cursor(true,true,false,0,0,s,at,14,start);});
        reject([&]{cursor(true,false,false,1,0,s,at,14,start);});
        reject([&]{cursor(false,false,false,s,0,s,at,14,start);});
        reject([&]{cursor(false,true,true,s,0,s,at,14,start);});
        reject([&]{cursor(false,true,false,s,1,s,at,14,start);});
        reject([&]{cursor(false,true,false,s+1,0,s,at,14,start);});
        if(s){
            reject([&]{cursor(false,true,false,0,0,s,at,14,start);});
            reject([&]{cursor(false,true,false,s,0,s,at,13,start);});
            reject([&]{cursor(false,true,false,s,0,s,at,14,start+256);});
        }
    }
    for(unsigned s=0;s<16;s++) {
        auto a=region(s);
        assert(a.end-a.lo==25u*1024*1024+8192 && a.end<=240*row && a.lo%guard==0 && a.pool<3);
        if(!a.pool)assert(a.lo>=48*row);
        for(unsigned j=0;j<s;j++) {
            auto b=region(j);assert(a.pool!=b.pool || a.lo>=b.end || a.end<=b.lo);
        }
    }
    reject([]{(void)region(16);});
    reject([]{(void)first(1120);});
    reject([]{(void)source(15,40);});
    for(int k: {2,9,14,15}) for(unsigned n=1;n<=32;n++) {
        Track g{};
        int list[16][4]={};
        for(unsigned s=0;s<n;s++){
            int len[16][4]={};
            int total=0;
            split36::schedule(s*4096,[&](const split36::Range& r) {
                ++total;
                int a=r.slot;
                long at=r.position(s*4096);
                if(r.pass==2)return;
                int index=source(k,r.begin);
                for(int l=r.begin;l<r.end;l++){
                    if(k<15 && l==1) {
                        auto v=g;
                        reject([&]{v.put(a,at+256);});
                        g.put(a,at);
                        reject([&]{v=g;v.put(a,at);});
                    }
                    if(k<15 && l==14) {
                        auto v=g;
                        reject([&]{v.fence(s);});
                        g.get(a,at);
                        reject([&]{v=g;v.get(a,at);});
                        if(a==15)g.fence(s);
                    }
                    if(l<2)continue;
                    int si=l>=20?3:l>=14?2:l>=8?1:0;
                    if(l==2 || l==8 || l==14 || l==20) {
                        len[a][si]=(at+256)/(si==3?1:2);
                        if(index==si) list[a][0]=int(at+1+si);
                    }
                    assert(len[a][si]==(at+256)/(si==3?1:2));
                    if(l<24 && !r.prefix())assert(list[a][0]==int(at+1+si));
                }
            },false,true,16,true,true,true,false,k);
            assert(total==16*(1+2*(40-k)));
            g.check(k<15?s+1:0);
        }
    }
    puts("PASS 168 all slots, guarded offsets, 4 splits, 1..32 spans, source carries and order");
}
