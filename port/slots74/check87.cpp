// CPU test of the actual admission and mirror relocation code. Small head
// dimension, real index width, queue copies must never overlap.
#include "../../engine/src/stage2/packet3/backend/kv83.hpp"
#include <random>
#include <vector>
#include <cassert>
#include <cstdio>
#include <cstring>

struct Queue {
    Queue& memcpy(void *d,const void *s,size_t n) {
        auto a=uintptr_t(d),b=uintptr_t(s);
        assert(a+n<=b || b+n<=a);
        std::memcpy(d,s,n);return *this;
    }
    Queue& memset(void *d,int x,size_t n) {std::memset(d,x,n);return *this;}
    void wait_and_throw() {}
};
struct Backend {
    static constexpr int TILES=8,max_seq=526336;
    struct {unsigned hd=16;} g;
    struct State {uint16_t *kv[8][4]{},*ik[8][4]{};};
    std::array<State,4> parked76{};
    Queue qs[8];
    struct Scratch { unsigned limit=0; } span98, borrowed95;
    bool safe76=true,packed78=false,active36=false;
    unsigned bound76=1,stride79=1,owner79[4]{},px_tok=0;
    uint16_t *ckv_mirror[8][4]{},*ik_mirror[8][4]{};
#include "../../engine/src/stage2/packet3/backend/pool83.inc"
public:
    void check() {
        pooled83=true;
        arena83=kv83::Pool(max_seq);
        std::vector<uint16_t> kv[8][4],ix[8][4];
        for(unsigned c=0;c<8;++c)for(unsigned j=0;j<4;++j) {
            unsigned n=kv83::Pool::row(max_seq,j)+2;
            kv[c][j].resize(n*g.hd);ix[c][j].resize(n*128);
            keys83[c][j]=kv[c][j].data();indexes83[c][j]=ix[c][j].data();
        }
        auto tag=[&](unsigned u,bool write) {
            auto l=arena83.get(u);
            for(unsigned c=0;c<8;++c)for(unsigned j=0;j<4;++j) {
                unsigned n=kv83::Pool::row(l.limit,j)+2;
                auto k=u==bound76?ckv_mirror[c][j]:parked76[u].kv[c][j];
                auto i=u==bound76?ik_mirror[c][j]:parked76[u].ik[c][j];
                assert(k==keys83[c][j]+kv83::Pool::row(l.begin,j)*g.hd);
                assert(i==indexes83[c][j]+kv83::Pool::row(l.begin,j)*128);
                for(unsigned r=0;r<n;++r) {
                    uint16_t v=uint16_t(r*31+u*5+c*11+j+1);
                    if(write){k[r*g.hd]=v;i[r*128+127]=v^127;}
                    else {assert(k[r*g.hd]==v);assert(i[r*128+127]==(v^127));}
                }
            }
        };
        for(auto *scratch : {&span98, &borrowed95}) {
            scratch->limit=1;
            bool rejected=false;
            try { book87(0,65536,0); } catch (const std::runtime_error&) { rejected=true; }
            assert(rejected && !arena83.get(0).limit);
            scratch->limit=0;
        }
        assert(book87(0,65536,0)==0);
        assert(book87(1,131072,0)==0);
        assign83(1,131071,1);tag(1,true);
        assert(book87(2,131072,2)==0);
        for(unsigned c=0;c<8;++c)for(unsigned j=0;j<4;++j) {
            size_t b=kv83::Pool::row(arena83.get(2).begin,j);
            parked76[2].kv[c][j]=keys83[c][j]+b*g.hd;
            parked76[2].ik[c][j]=indexes83[c][j]+b*128;
        }
        tag(2,true);
        assert(book87(3,524288,6)==-1);
        tag(1,false);tag(2,false);
        assert(book87(3,262144,6)==1);
        assert(arena83.get(1).begin==0 && arena83.get(2).begin==131584);
        tag(1,false);tag(2,false);
        for(unsigned u=1;u<=3;++u)guard83(arena83.get(u),false);
    }
};
int main(){
    kv83::Pool p(526336);
    std::mt19937 rng(87);
    for(int i=0;i<100000;++i) {
        unsigned u=rng()%4, k=65536u<<(rng()%4), busy=rng()%16 & ~(1u<<u);
        auto prev=p;
        unsigned total=k;
        for(int j=0;j<4;++j)if(busy>>j&1) {
            auto l=p.get(j);
            if(l.limit)total+=l.limit-256;
            else busy&=~(1u<<j);
        }
        int ev=p.admit(u,k,busy);
        assert((ev<0)==(total>524288));
        if(ev>=0)assert(!(ev&busy) && p.get(u).limit==k+256);
        for(int j=0;j<4;++j) {
            auto l=p.get(j),old=prev.get(j);
            if(ev<0)assert(l==old);
            if(busy>>j&1)assert(l.limit==old.limit && l.begin<=old.begin);
            if(!l.limit)continue;
            assert(l.begin+l.limit+256<=526336);
            for(int q=0;q<j;++q) {
                auto y=p.get(q);
                if(y.limit)assert(y.begin+y.limit+256<=l.begin || l.begin+l.limit+256<=y.begin);
            }
        }
    }
    Backend b;b.check();
    std::puts("100000 mixed admissions, overlapping moves, guards and atomic refusal passed");
}
