#include "owner176.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
int main() {
    using namespace owner176;
    // Every output word has precisely one producer, including local columns.
    // Tile one destination at a time to keep this simulation small.
    std::vector<unsigned char> used(r*pieces*w);
    for(unsigned d=0;d<cards;++d) {
        std::fill(used.begin(),used.end(),0);
        for(unsigned s=0;s<cards;++s) {
            geometry(s,64,w,pieces*m,s*k,(s+1)*k,1,false,64,slab+64);
            for(unsigned cell=0;cell<r*pieces*k;cell+=4) {
                unsigned i=routed(s,(d+8-s)%8,cell);
                assert(i%4==0 && i>=row(d,0,0) && i+3<row(d+1,0,0));
                assert(i==row(d,cell/(2*k),(cell/k)%2)+s*k+(cell%k));
                for(unsigned j=0;j<4;++j)assert(++used[i+j-row(d,0,0)]==1);
            }
        }
        for(auto i:used)assert(i==1);
        for(unsigned t=0;t<r;t++)assert(out(d,t)+h+4==out(d,t+1) && out(d,t)+h+4<=panel*8);
    }
    for(unsigned n: {4,8,16,32}) {
        Counts z;
        for(unsigned s=0;s<n;s++) {
            for(unsigned i=0;i<16;++i) {
                int p=(16*s+i)*m;
                z.visit(p,-1);z.visit(p,1);
            }
            for(unsigned i=0;i<16;++i)z.visit((16*s+i)*m,14);
        }
        z.end(n*16,0);
    }
    int neg=0;
    auto bad=[&](auto f){try{f();assert(false);}catch(const std::logic_error &){++neg;}};
    for(unsigned i=0;i<10;++i)bad([i]{geometry(i==0?8:0,i==1?65:64,w+(i==2),pieces*m+(i==3),
        i==4,k-(i==5),i!=6,i==7,i==8?32:64,slab+64-(i==9));});
    bad([]{Counts{}.visit(1,1);});
    bad([]{Counts{}.visit(0,0);});
    bad([]{Counts{}.visit(0,1);});
    bad([]{Counts{}.visit(0,14);});
    bad([]{Counts z;z.visit(0,-1);z.visit(0,1);z.visit(0,14);});
    bad([]{Counts z;z.visit(0,-1);z.visit(0,-1);});
    bad([]{Counts z;z.visit(0,-1);z.visit(256,-1);});
    bad([]{Counts z;z.end(128,0);});
    bad([]{Counts z;z.end(0,128);});
    bad([]{Counts z;z.end(0,1);});
    assert(neg==20);
    std::printf("owner176 %u words, %u packet words, %d rejected cases\n",slab,panel*8,neg);
}
