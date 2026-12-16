#include "plan178.hpp"
#include <chrono>
#include <thread>
#include "x1_plan173.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
#include <cstdint>
#include <cstring>
#include <memory>
#include <algorithm>
#define OWN_LAB_X2178 1
constexpr int TILES=8;
using act_t=float;
struct Host {
    unsigned base146=100;
    static constexpr unsigned plane146=6144,xobM=64;
    static constexpr unsigned PX_P0A=1,PX_P0B=2,PX_P1=4,PX_P1B=8,
        PX_P2A=16,PX_P2B=32,PX_P3A=64,PX_X1=0;
    int mt_n=256;
    struct {unsigned begin=3,pass=1;int slot=0;} range36;
    struct {unsigned ototal=8192;} g;
    struct View {float *xn,*prob,*pre,*post,*comb;};
    struct {
        unsigned next=0;
        bool live=false,bound=false;
        View slots[16];
        uint32_t *ids;
    }un37[8];
    float *strm[8]{},*xarena[8]{};
    struct {float *mix,*stream;}carry36[8][15];
    struct {float *cur_pre,*xn,*pre_f,*post_f,*comb_f,*prob,*ob;uint32_t *ids;}scm[8][256];
    struct { bool holds(const auto &)const{return true;} }arena83;
    struct {int limit=1;}span98;
    struct {int limit=0;}borrowed95;
    struct {x1_173::Count count;}ex173[8];
    struct {
        auto &memcpy(void *dst,const void *src,size_t bytes){std::memcpy(dst,src,bytes);return *this;}
        void wait_and_throw(){}
        bool is_in_order()const{return true;}
    }qs[8];
    struct Layout{unsigned oa0[8]{},oa1[8]{};}layout;
    unsigned xseq[8]{},span120=0;
    long pos=0,virtual81=-1,request115=1050;
    x1_173::Step phase173{-1,0};
    unsigned spans120()const{return 4;}
    bool active146()const{return true;}
    const Layout &lay_m(int)const{return layout;}
    unsigned which173(int)const{return 0;}
    void xsite(int,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned){}
    void arm146(int,bool){}
    unsigned off146(bool ff)const{return ff?1+range36.slot:0;}
    int xp_oa_m(unsigned)const{return 0;}
    unsigned mix173(int slot)const{return base146+x2_178::mix(slot,dual178())*plane146;}
    void bind37(int c,int slot){
        auto &u=un37[c];
        u.bound=!u.bound;
        int j=u.bound?slot:0;
        auto &v=u.slots[j];
        for(unsigned t=0;t<256;++t){
            auto &b=scm[c][t];
            b.xn=v.xn+size_t(t)*5120;b.ids=u.ids+j*1536+t*6;
            b.pre_f=v.pre+4*t;b.post_f=v.post+4*t;b.comb_f=v.comb+16*t;b.prob=v.prob+6*t;
        }
    }
    void start173(int c,int l){
        ++xseq[c];
        ex173[c].count.push(span120,l,phase173.copy());
        if(carry178(c)) {
            ++ex178[c].copies;
            ex178[c].payload+=uint64_t(7)*256*640*4;
        }
    }
    void join173(int c){ex173[c].count.retire();}
    std::vector<float> stream,cur,ob,xn,small;
    std::vector<uint32_t> ids;
    void tpm_layer(int l,int c,unsigned seg){
        const int j=slot178(c);
        auto &u=un37[c];
        assert(l==int(range36.begin));
        assert(strm[c]==stream.data()+j);
        check178(c,j,cur.data()+j*1024,stream.data()+j);
        assert(pos178(c)==span120*4096+256*j);
        if(seg&PX_P0A)assert(phase173.slot==j);
        if(seg&PX_P2B)assert(carry178(c)==(dual178() && j<14));
        if((seg&PX_P2B) && !carry178(c)){
            auto &ob=ex178[c].ob;
            const bool before=ob.conflicts(xobM,256*5120,++xseq[c]);
            assert(before==(dual178() && j==14));
            if(before)ob.ready();
        }
        if(seg&PX_P3A){
            assert(!carry178(c) && unsigned(j)==u.next);
            if(++u.next==16)u.live=true;
        }
    }
#include "visit178.inc"
    void test(long request){
        request115=request;
        // Only addresses are used for the wide scratch planes. Bias the
        // origin to distinguish every slot while avoiding redundant memory.
        stream.resize(16);cur.resize(16384);ob.resize(xobM+256*5120);
        xn.resize(256*5120+16);small.resize(256*16+16);ids.resize(16*1536);
        for(int c=0;c<8;++c){
            auto &u=un37[c];
            u.ids=ids.data();xarena[c]=ob.data();
            for(int j=0;j<16;++j){
                auto *x=small.data()+j;
                u.slots[j]={xn.data()+j,x,x,x,x};
            }
            for(int t=0;t<256;++t)scm[c][t].ob=ob.data()+xobM+5120*t;
        }
        // Run ranks independently. The transfer model exercises the peers.
        for(span120=0;span120<4;++span120)for(int l=3;l<20;++l)if(x1_173::selected(l)){
            range36.begin=l;
            for(int i=0;i<17;++i) {
                int slot=std::min(i,15);
                phase173={slot,i==16?x1_173::phaseB:x1_173::phaseA};
                pos=span120*4096+256*slot;
                range36.slot=slot;
                for(int c=0;c<8;++c) {
                    auto &u=un37[c];
                    if(!i){u.live=false;u.next=0;}
                    for(int j=1;j<16;++j){
                        int idx=j==slot?0:j;
                        carry36[c][j-1]={cur.data()+idx*1024,stream.data()+idx};
                    }
                    strm[c]=stream.data()+slot;
                    for(int t=0;t<256;++t)scm[c][t].cur_pre=cur.data()+slot*1024+4*t;
                    bind37(c,slot);
                    visit178(c,l);
                    check178(c,slot,cur.data()+slot*1024,stream.data()+slot);
                    assert(u.live==(i==16));
                    bind37(c,slot);
                }
            }
        }
        for(auto &x:ex173)x.count.finish(4);
        finish178();
    }
};
int main(){
    for(long request:{1040,1050})std::make_unique<Host>()->test(request);
    std::puts("178 local views restored after both schedules on all eight ranks");
}
