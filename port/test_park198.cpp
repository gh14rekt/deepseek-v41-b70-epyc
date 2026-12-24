// CPU double for the exact transfer loops. Exercise both mirror ratios, ring
// sizes, hidden state, remapping, odd carries, stale metadata and DMA failures.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>
#include "kv83.hpp"
#ifdef OWN_LAB_SHELF260
#include <thread>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <iterator>
#include <mutex>
#include <fstream>
#include <string>
#include <memory>
#include <exception>
#include "pool260.hpp"
#endif
struct Queue {
    unsigned calls=0,drained=0,fail=0;
    struct Event{void wait_and_throw(){}};
    Event memcpy(void *out,const void *in,size_t n){
        if(++calls==fail)throw std::runtime_error("injected submission failure");
        std::memcpy(out,in,n);
        return {};
    }
    void wait_and_throw(){++drained;}
    void wait(){++drained;}
};
struct Model {
    static constexpr int MTX=256,DR_WIN=128,DR_STAGES=3,TILES=8;
    using act_t=uint16_t;
    struct {int hd=512,h=4096;} g;
    struct {int tp_pin[TILES+1]={0,-1,-1,-1,-1,-1,-1,-1,-1};} o;
    struct {float *kv_state=nullptr,*score_state=nullptr;} sc[TILES];
    uint16_t *ckv_mirror[TILES][4]{},*ik_mirror[TILES][4]{},*ring[TILES][40]{},*dring[TILES][DR_STAGES]{};
    act_t *streams[TILES]{};
    long tlen[TILES][4]{},pos=0;
    bool safe76=true,pooled83=true,active36=false,packed78=false,mt_n=false,mt_heads=false,pend_state=false;
    unsigned max_seq=cap183::logical,bound76=3,request115=0;
    struct Seq {long position=0,lengths[TILES][4]{};std::vector<int64_t> ids;};
    std::array<Seq,4> parked76{};
    std::vector<int64_t> comp_ids;
    kv83::Pool arena83{cap183::logical};
    kv83::Lease span98{},borrowed95{},lane195{};
    Queue qs[TILES];
    void guard83(kv83::Lease l,bool fill){assert(arena83.holds(l) && !fill);}
    void bind76(unsigned lane,bool fresh,bool prompt,unsigned quantum,unsigned input=0,unsigned output=0){
        assert(quantum==2048 && prompt==fresh && safe76);safe76=false;
        if(!fresh)assert(bound76==lane);
        else{assert(input+output==65536);pos=0;comp_ids.clear();}
        bound76=lane;
    }
    void drain76(){assert(!safe76 && comp_ids.size()==size_t(pos));safe76=true;}
#ifdef OWN_LAB_SHELF260
    std::vector<std::unique_ptr<uint8_t[]>> slabs260[TILES];
    std::vector<std::unique_ptr<uint8_t[]>> pool;
    std::mutex pooled;
    uint8_t *grab260(size_t n){std::lock_guard<std::mutex> hold(pooled);pool.emplace_back(new uint8_t[n]);return pool.back().get();}
    uint8_t *stage260(int c,size_t n){slabs260[c].emplace_back(new uint8_t[n]);return slabs260[c].back().get();}
#endif
#include "park198.inc"
public:
    // Distinct storage and a distinct canary on either end of every array.
    struct Block{
        size_t bytes;
        std::vector<unsigned char> data;
    };
    std::vector<Block> device;
    template<class T> void init(T *&p,size_t n) {
        size_t size=sizeof(T)*n;
        device.push_back({size,std::vector<unsigned char>(size+128,0xd7)});
        p=reinterpret_cast<T*>(device.back().data.data()+64);
    }
    void init(unsigned n) {
        for(int c=0;c<TILES;c++){
            for(int j=0;j<4;j++){
                tlen[c][j]=j==3?n:n/2;
                init(ckv_mirror[c][j],(tlen[c][j]+2)*512);
                init(ik_mirror[c][j],(tlen[c][j]+2)*128);
            }
            for(auto &p:ring[c])init(p,(128+MTX)*512);
            for(auto &p:dring[c])init(p,(DR_WIN+MTX)*512);
            init(streams[c],4*g.h);init(sc[c].kv_state,4096);init(sc[c].score_state,4096);
        }
        pos=n;comp_ids.resize(n);std::iota(comp_ids.begin(),comp_ids.end(),1000);
        arena83.reserve(3,65535,1);
    }
    void pattern(int stage){
        size_t i=0;
        for(auto &b:device){
            auto &v=b.data;
            for(size_t j=0;j<64;j++)assert(v[j]==0xd7 && v[v.size()-1-j]==0xd7);
            for(size_t j=0;j<b.bytes;j++){
                auto &x=v[j+64];
                unsigned char val=static_cast<unsigned char>(19*i+j+(j>>8)*13+(j>>16)*7);
                if(stage==0)x=val;
                if(stage==1)x=0x5a;
                if(stage==2)assert(x==val);
            }
            i++;
        }
    }
    void budget(){
        assert(bytes198(524288)<budget198);
        try{bytes198(524289);assert(false);}catch(const std::runtime_error &){}
    }
};
static int rejected=0;
template<class F> void reject(F fn) {
    try{fn();assert(false);}catch(const std::runtime_error &){rejected++;}
}
static void test(unsigned n){
    Model m;
#ifdef OWN_LAB_SHELF260
    assert(m.init260(size_t(8)*pool260::slab)==size_t(8)*pool260::slab);
    const size_t full=m.free260();
#endif
    m.init(n);m.pattern(0);m.budget();
    std::vector<int> held(n);std::iota(held.begin(),held.end(),0);
    std::vector<int32_t> map(n);std::iota(map.begin(),map.end(),1000);
    Model::Store198 x;
    auto save=[&]{if(!m.transfer198(x,2,3,65536,held,map,false))throw std::runtime_error("uncacheable");};
    auto load=[&]{m.transfer198(x,2,1,65536,held,map,true);};
    assert(m.preview198(0,262144,0)==0);
    assert(m.candidate198(3,65536,held,map)>0);
    auto &p=m.parked76[3];p.ids=m.comp_ids;p.position=m.pos;
    std::memcpy(p.lengths,m.tlen,sizeof m.tlen);
    m.bound76=1;
    assert(m.candidate198(3,65536,held,map)>0);
    p.lengths[7][0]--;assert(!m.candidate198(3,65536,held,map));
    m.bound76=3;
    m.safe76=false;reject(save);m.safe76=true;
    m.lane195.limit=1;reject(save);m.lane195.limit=0;
    m.comp_ids.back()++;reject(save);m.comp_ids.back()--;
    m.request115=1;reject(save);m.request115=0;
    m.span98.limit=1;reject(save);m.span98.limit=0;
    m.borrowed95.limit=1;reject(save);m.borrowed95.limit=0;
    m.packed78=true;reject(save);m.packed78=false;
    m.pos--;reject(save);m.pos++;
    m.tlen[7][3]++;reject(save);m.tlen[7][3]--;assert(!x);x={};
    m.qs[4].fail=m.qs[4].calls+2;
    const auto drained=m.qs[0].drained;
    reject(save);assert(!x && m.qs[0].drained==drained+1);x={};
    m.qs[4].fail=0;
    save();assert(x);reject(save);
    reject([&]{m.transfer198(x,2,3,65536,held,map,true);});
    assert(m.arena83.release(m.arena83.get(3)));
    m.arena83.reserve(0,262143,1);
    m.arena83.reserve(1,65535,1);
    m.pattern(1);
    m.pos=0;m.comp_ids.clear();std::memset(m.tlen,0,sizeof m.tlen);
    x.owner=1;reject(load);x.owner=2;
    x.cap=131072;reject(load);x.cap=65536;
    map[0]++;reject(load);map[0]--;
    
#ifdef OWN_LAB_SHELF260
    assert(m.free260()<full);
    x.data.misreport(-1);reject(load);x.data.misreport(1);
    {auto moved=std::move(x);assert(!x.data.size() && moved);x=std::move(moved);}
#else
    auto last=x.data.back();x.data.pop_back();reject(load);x.data.push_back(last);
#endif

    load();assert(!x && x.data.empty() && x.ids.empty());reject(load);
    assert(m.safe76 && m.bound76==1 && m.pos==long(n) && m.comp_ids.size()==n);
    assert(std::equal(m.comp_ids.begin(),m.comp_ids.end(),map.begin()));
    for(auto &a:m.tlen)for(int j=0;j<4;j++)assert(a[j]==long(j==3?n:n/2));
    m.pattern(2);
#ifdef OWN_LAB_SHELF260
    assert(m.free260()==full);
    // Rename the only lease. Nothing on the cards moves.
    m.arena83.release(m.arena83.get(0));assert(!m.relabel260(1));
    m.arena83.release(m.arena83.get(1));m.arena83.reserve(1,65535,1);
    const auto l=m.arena83.get(1);m.parked76[0].position=77;
    assert(!m.relabel260(0) && !m.relabel260(2) && m.relabel260(1));
    assert(m.bound76==0 && m.parked76[1].position==77 && !m.arena83.get(1).limit);
    assert(m.arena83.get(0).generation==l.generation && m.arena83.get(0).limit==l.limit && m.arena83.get(0).owner==0);
    m.pattern(2);
    // An empty pool refuses, without touching the record.
    pool260::Blob big[9];unsigned got=0;
    for(auto &b:big)got+=b.take(m.park260,pool260::slab);
    assert(got==8 && !m.free260() && !m.fits260(1));
    big[3]=pool260::Blob{};assert(m.free260()==pool260::slab);
#endif
}
int main(){
    for(unsigned n:{1u,256u,4097u
#ifdef OWN_LAB_SHELF260
        ,20001u,45000u    // three and seven chunks per card
#endif
    })test(n);
    std::fprintf(stderr,"198 byte parity across 8 ranks, all regions, DMA failure and %d negative cases PASS\n",rejected);
}
