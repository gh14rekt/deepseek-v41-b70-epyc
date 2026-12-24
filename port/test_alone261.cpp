// The real lease code: other owners leave, the last one slides to zero. Every
// mirror row, the guards, the pointers of a bound and of a parked owner.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <sys/mman.h>
#include "kv83.hpp"
struct Queue {
    struct Event{void wait_and_throw(){}};
    size_t moved=0;
    Event memcpy(void *out,const void *in,size_t n){
        const auto a=reinterpret_cast<uintptr_t>(out),b=reinterpret_cast<uintptr_t>(in);
        assert(a+n<=b || b+n<=a);                 // one device copy never overlaps
        std::memcpy(out,in,n);moved+=n;return {};
    }
    Event memset(void *p,int v,size_t n){std::memset(p,v,n);return {};}
    void wait_and_throw(){}
};
template<class T> T *zeros(size_t n){
    void *p=mmap(nullptr,n*sizeof(T),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
    assert(p!=MAP_FAILED);return static_cast<T*>(p);
}
struct Model {
    static constexpr int TILES=8;
    struct {int hd=512,h=4096;} g;
    uint16_t *ckv_mirror[TILES][4]{},*ik_mirror[TILES][4]{};
    struct Seq {long position=0;uint16_t *kv[TILES][4]{},*ik[TILES][4]{};};
    std::array<Seq,4> parked76{};
    bool safe76=true,active36=false,packed78=false,mt_n=false,mt_heads=false,pend_state=false;
    unsigned max_seq=cap183::logical,bound76=0,request115=0,stride79=1,owner79[8]{},px_tok=0;
    kv83::Lease span98{},borrowed95{},lane195{};
    Queue qs[TILES];
    bool joined198() const {
        return safe76 && pooled83 && !span98.limit && !borrowed95.limit && !lane195.limit && !request115 && !active36;
    }
#include "pool83.inc"
public:
    void setup(){
        pooled83=true;arena83=kv83::Pool(max_seq);
        for(int c=0;c<TILES;++c)for(int j=0;j<4;++j){
            const size_t rows=cap183::physical+1024;
            keys83[c][j]=zeros<uint16_t>(rows*512);indexes83[c][j]=zeros<uint16_t>(rows*128);
        }
    }
    void admit(unsigned u,unsigned cap){
        assert(book87(u,cap,0)==0);
        const auto l=arena83.get(u);
        for(int c=0;c<TILES;++c)for(int j=0;j<4;++j){
            const size_t row=kv83::Pool::row(l.begin,j);
            (u==bound76?ckv_mirror[c][j]:parked76[u].kv[c][j])=keys83[c][j]+row*512;
            (u==bound76?ik_mirror[c][j]:parked76[u].ik[c][j])=indexes83[c][j]+row*128;
        }
    }
    uint16_t want(int c,int j,size_t row,bool index){return uint16_t(row*7+31*c+5*j+(index?3:1));}
    void paint(unsigned u,bool check){
        const auto l=arena83.get(u);
        for(int c=0;c<TILES;++c)for(int j=0;j<4;++j){
            const size_t base=kv83::Pool::row(l.begin,j),rows=kv83::Pool::row(l.limit,j)+2;
            auto *k=u==bound76?ckv_mirror[c][j]:parked76[u].kv[c][j];
            auto *i=u==bound76?ik_mirror[c][j]:parked76[u].ik[c][j];
            assert(k==keys83[c][j]+base*512 && i==indexes83[c][j]+base*128);
            for(size_t r=0;r<rows;++r){
                if(!check){k[r*512]=k[r*512+511]=want(c,j,r,false);i[r*128]=i[r*128+127]=want(c,j,r,true);}
                else assert(k[r*512]==want(c,j,r,false) && k[r*512+511]==want(c,j,r,false) &&
                            i[r*128]==want(c,j,r,true) && i[r*128+127]==want(c,j,r,true));
            }
        }
        guard83(l,false);
    }
    const kv83::Pool &arena()const{return arena83;}
    void spoil(unsigned u){
        const auto l=arena83.get(u);
        keys83[3][1][(kv83::Pool::row(l.begin+l.limit,1)+2)*512]^=1;
    }
};
int main(){
    unsigned moves=0;
    for(unsigned bound:{0u,1u})for(unsigned first:{65536u,262144u}){
        Model m;m.setup();m.bound76=bound;
        const unsigned mine=1;
        m.admit(0,first);m.admit(mine,131072);
        m.paint(mine,false);
        const auto before=m.arena().get(mine);
        assert(before.begin==first+512);
        assert(m.alone261(mine));
        const auto l=m.arena().get(mine);
        assert(!l.begin && l.limit==before.limit && l.generation>before.generation && !m.arena().get(0).limit);
        m.paint(mine,true);++moves;
        const auto moved=m.qs[0].moved;
        assert(m.alone261(mine) && m.arena().get(mine)==l && m.qs[0].moved>=moved);  // guard reads only
        m.paint(mine,true);
        assert(!m.alone261(0) && !m.alone261(4));
        m.request115=1;assert(!m.alone261(mine));m.request115=0;
    }
    {
        Model m;m.setup();m.admit(0,65536);m.admit(1,65536);m.spoil(0);
        bool caught=false;
        try{m.alone261(1);}catch(const std::runtime_error&){caught=true;}
        assert(caught);
    }
    std::printf("alone261 PASS moves=%u\n",moves);
}
