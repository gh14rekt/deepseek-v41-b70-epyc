// Exercise the actual 195 lease, scratch guards and proof readback on the
// host. The only doubles here are queues and the surrounding TP runtime.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cassert>
#include <vector>
#include <array>
#include <stdexcept>
#include <memory>
#include <algorithm>
#include <sys/mman.h>
#include "kv83.hpp"
#include "shape184.hpp"
#include "tail170_plan.hpp"
#include "suffix195.hpp"
#ifdef OWN_LAB_CONE235
#include "cone235.hpp"
#endif
#ifdef OWN_LAB_TILE220
namespace ops41sycl {
struct RUGrp { static constexpr unsigned MAXU=1536,CAP=16; };
struct ExpertGroupPM { static constexpr unsigned SMAX=1536,EMAX=512; };
}
#endif
namespace union36 {constexpr size_t cold=240;}
static constexpr size_t cold_bytes=783360,bytes=cap183::tail_pools*union36::cold*cold_bytes;
struct Scratch {
    uint8_t *base=static_cast<uint8_t*>(mmap(nullptr,bytes,PROT_READ|PROT_WRITE,
                              MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0));
    Scratch(){assert(base!=MAP_FAILED);}
    ~Scratch(){assert(munmap(base,bytes)==0);}
};
struct Host {
    static constexpr int TILES=8,DR_STAGES=3;
    static constexpr unsigned use148rows=32;
    static constexpr size_t row148=tail170::ss;
    struct Queue {
        bool order=true;
        bool is_in_order()const{return order;}
        Queue& memset(void *d,int v,size_t n){std::memset(d,v,n);return *this;}
        Queue& memcpy(void *d,const void *s,size_t n){std::memcpy(d,s,n);return *this;}
        void wait_and_throw(){}
    } qs[TILES];
    Scratch scratch[TILES];
    kv83::Pool arena83{cap183::logical};
    kv83::Lease span98{},borrowed95{};
    bool safe76=true,pooled83=true,active36=false,mt_heads=false,dr_step=false,
         skip_head=false,pend_state=false,ixr_on=false,ck1=false,blm[TILES]{};
#ifdef OWN_LAB_TILE220
    struct {uint64_t grouped_layers=0,grouped_calls=0,tiled_calls=0;} stats[TILES];
#endif
    unsigned bound76=0,max_seq=cap183::logical;
    long pos=4096,request115=0,dr_keep_from=-1,vpos0=-1;
    int packed78=0,mt_n=0;
    struct { bool dr_last=true,dspark=true,px=false,q4_host_bank=true;
        int q4_block=256,tp=8;bool cache62_on=true,head=true; }o;
    struct { int h=5120,hd=512,vocab=129280; }g;
    std::vector<int> comp_ids,eng_ahead;
    struct {bool ready=true;} decode62[TILES];
    struct {bool live=false,bound=false,next=false;uint8_t *pool[3]{};} un37[TILES];
    long tlen[TILES][4]{};
    uint8_t *mx_stage[TILES]{},dummy[16]{};
    uint16_t *ring[TILES][40]{},*dring[TILES][DR_STAGES]{};
    uint16_t *ckv_mirror[TILES][4]{},*ik_mirror[TILES][4]{};
    struct {float *kv_state=nullptr,*score_state=nullptr;}sc[TILES];
    int tv0[TILES]{},tv1[TILES]{};
    float *tlogm[TILES]{};
    unsigned checked=0;
    void guard83(kv83::Lease l,bool fill){assert(arena83.holds(l) && !fill);++checked;}
    void bind76(unsigned user,bool fresh,bool prompt,unsigned q){
        assert(safe76 && !fresh && prompt && q==2048);
        bound76=user;safe76=false;
        for(auto &v:decode62)v.ready=false;
    }
    void drain76(){assert(!safe76);safe76=true;dr_keep_from=-1;}
#ifdef OWN_LAB_CONE235
    static int isrc_for(int l){return l<20?l/7:3+(l-20)/4;}
#endif
    enum Fault{none,lost_owner,short_rank,bad_guard,skip_visit,overrun,cache_taken,failed_head,late_position} fault=none;
    unsigned decodes=0,underreport=0;
    void lengths(unsigned n){
        for(auto &v:tlen)for(int j=0;j<4;++j)v[j]=tail170::published(j,n);
    }
    int decode_block_tp(const int *first,int rows) {
#ifdef OWN_LAB_TILE220
        for(auto &s:stats){s.grouped_layers+=40;s.grouped_calls+=120;s.tiled_calls+=120;}
        if(underreport==1)--stats[2].grouped_layers;
        if(underreport==2)--stats[7].grouped_calls;
        if(underreport==3)--stats[0].tiled_calls;
#endif
        ++decodes;
        assert(!safe76 && partial170 && valid195(rows) && 
#ifdef OWN_LAB_HEAD267
               (lead267 ? unsigned(rows)==lead267 && grouped245(rows) && !grouped245(rows-8) && !end235 : !grouped245(rows)) &&
               (lead267 ||
#else
               (
#endif
                unsigned(rows)==suffix195::width(pos,4600)) && dr_keep_from==4472);
        assert(comp_ids.size()==size_t(pos+rows) && first[0]==pos);
        for(int c=0;c<8;++c){
            auto &s=space170[c];
            assert(s.scores && s.marks && !s.seen);
#ifdef OWN_LAB_SHARE261
            // The scratch holds one eighth of the tile at the full stride.
            const unsigned part=unsigned(rows)/8;
            assert(s.shared && s.stride==row148);
#else
            const unsigned part=unsigned(rows);
            assert(s.stride==(rows==256 ? suffix195::stride218:row148));
#endif
            for(unsigned j=0;j<8;++j){
                assert(valid195(rows) && s.seen==j);
                ++s.seen;
            }
            s.scores[0]=1;s.scores[size_t(s.stride)*part-1]=2;
            s.marks[0]=42;s.marks[size_t(s.stride)*part-1]=24;
        }
        pos+=rows;lengths(pos);
        switch(fault){
        case lost_owner:assert(arena83.release(lane195));break;
        case short_rank:--tlen[5][3];break;
        case bad_guard:space170[4].guard[1][39]^=1;break;
        case skip_visit:--space170[7].seen;break;
        case overrun:space170[3].guard[2][4095]^=1;break;
        case cache_taken:decode62[1].ready=true;break;
        case failed_head:return -1;
        case late_position:++pos;break;
        default:break;
        }
        return 0;
    }
#include "native-head195.inc"
    Host(){
        serve184::booted=true;
        assert(arena83.admit(0,65536,0)==0 && arena83.admit(2,131072,1)==0);
        lengths(pos);
        comp_ids.resize(pos);
        for(int i=0;i<8;++i){
            blm[i]=true;
            mx_stage[i]=un37[i].pool[0]=dummy+i;
            un37[i].pool[1]=scratch[i].base;
            un37[i].pool[2]=cap183::long_enabled?scratch[i].base+bytes/2:dummy+8+i;
        }
    }
};
template<class F> void reject(F f){
    bool caught=false;
    try{f();}catch(const std::runtime_error&){caught=true;}
    assert(caught);
}
int main(){
    std::vector<int> input(4600),map(input.size());
    for(size_t j=0;j<input.size();++j){input[j]=j;map[j]=j+3;}
    auto tile=[&](Host &h,unsigned at=4096){h.extend195(2,131072,at,input,map);};
    {
        Host h;
        const auto initial=h.layout195();
        tile(h);
        if(!suffix195::large218(4096))tile(h,4224);
        tile(h,4352);
        assert(h.safe76 && h.bound76==2 && !h.lane195.limit && !h.begin195 && !h.partial170);
        assert(h.pos==4480 && h.comp_ids.size()==4480 && h.comp_ids.back()==4482);
        assert(h.layout195()==initial && h.decodes==(suffix195::large218(4096)?2u:3u));
        for(auto &s:h.space170)assert(!s.marks && !s.scores && !s.seen);
    }
#ifdef OWN_LAB_TILE220
    for(unsigned missing=1;missing<=3;++missing) {
        Host h;
        tile(h);
        h.underreport=missing;
        reject([&]{tile(h,4352);});
        assert(h.decodes==2);
    }
#endif
    for(auto fault:{Host::lost_owner,Host::short_rank,Host::bad_guard,Host::skip_visit,
                    Host::overrun,Host::cache_taken,Host::failed_head,Host::late_position}){
        Host h;h.fault=fault;
        reject([&]{tile(h);});
        assert(h.decodes==1);
        reject([&]{tile(h,4224);});
        assert(h.decodes==1);
    }
#ifdef OWN_LAB_SMALL228
    for(unsigned start:{0u,128u,256u,384u,512u,768u,896u,1024u,1152u,1280u,3968u}){
        Host h;
        h.pos=start;h.comp_ids.resize(start);
        if(start)h.lengths(start);
        else std::memset(h.tlen,0,sizeof h.tlen);
#ifdef OWN_LAB_SHARE261
        if(start==1024){
#else
        if(!start || start==1024){
#endif
            reject([&]{tile(h,start);});assert(!h.decodes);
        }else{
            tile(h,start);
            assert(h.decodes==1 && h.safe76 && h.pos==start+suffix195::width(start,input.size()));
        }
    }
#endif
    for(int t=0;t<17;++t){
        Host h;
        switch(t){
        case 0:h.active36=true;break;
        case 1:h.span98=h.arena83.get(2);break;
        case 2:h.borrowed95=h.arena83.get(2);break;
        case 3:h.pos=4097;break;
        case 4:h.mt_heads=true;break;
        case 5:h.packed78=2;break;
        case 6:h.qs[4].order=false;break;
        case 7:h.un37[5].pool[1]=h.mx_stage[5];break;
        case 8:h.tlen[7][2]--;break;
        case 9:h.request115=1100;break;
        case 10:h.safe76=false;break;
        case 11:h.eng_ahead.push_back(1);break;
        case 12:h.comp_ids.pop_back();break;
        case 13:h.un37[6].bound=true;break;
        case 14:h.space170[0].seen=1;break;
        case 15:h.arena83.release(h.arena83.get(2));break;
        case 16:serve184::booted=false;break;
        }
        reject([&]{tile(h);});
        assert(!h.decodes);
    }
    {
        Host h;
        for(unsigned n:{4097u,4352u}){
            h.pos=n;h.comp_ids.resize(n);h.lengths(n);
            std::vector<uint16_t> memory(n*512,22);
            std::vector<float> state(3072,33.f),results(8*16160);
            for(unsigned k=0;k<8;++k)std::fill_n(results.begin()+k*16160,16160,float(k+1));
            for(int c=0;c<8;++c){
                for(auto &v:h.ring[c])v=memory.data();
                for(auto &v:h.dring[c])v=memory.data();
                for(auto &v:h.ckv_mirror[c])v=memory.data();
                for(auto &v:h.ik_mirror[c])v=memory.data();
                h.tv0[c]=16160*c;h.tv1[c]=16160*(c+1);
                h.tlogm[c]=results.data();h.sc[c]={state.data(),state.data()};
            }
            for(unsigned k:{1u,5u,8u}){
                const auto w=h.witness195(n,k);
                assert(w.logits.size()==129280 && w.logits.front()==float(k) && w.logits.back()==float(k));
                assert(w.state.size()==(n%2?8*3*1024:0));
                assert(w.mirrors.size()==8ull*(n+3*(n/2))*640);
                assert(w.rings.size()==8*40*128*512 && w.draft.size()==8*3*128*512);
            }
            results.back()=NAN;
            reject([&]{h.witness195(n,8);});
            reject([&]{h.witness195(n,9);});
            h.tv0[6]=0;
            reject([&]{h.witness195(n,1);});
        }
        assert(h.checked==20);
    }
#ifdef OWN_LAB_HEAD267
    // Heads end on the grid. Every other start or length is refused before
    // anything runs, and a fault inside the head is not accepted either.
    auto head=[&](Host &h,unsigned at,unsigned rows,unsigned n=4600){
        h.pos=at;h.comp_ids.resize(at);h.lengths(at);
        std::vector<int> v(input.begin(),input.begin()+n);
        h.extend195(2,131072,at,v,map,false,0,rows);
    };
    for(unsigned rows=suffix195::least267;rows<=120;rows+=8){
        Host h;const auto initial=h.layout195();
        h.rule235=true;
        head(h,4224-rows,rows);
        assert(h.decodes==1 && h.pos==4224 && !h.lead267 && !h.lane195.limit && !h.begin195 && h.safe76 && h.layout195()==initial);
        for(auto &s:h.space170)assert(!s.scores && !s.seen);
        h.rule235=false;                          // the double counts 40 layers
        tile(h,4224);
        assert(h.decodes==2 && h.pos==4352);
    }
    for(auto bad:std::vector<std::array<unsigned,3>>{{4104,112,4600},{4105,119,4600},{4224,128,4600},{4224,120,4600},
            {3976,120,4600},{4104,120,4352},{4224-suffix195::least267+8,suffix195::least267-8,4600}}){
        Host h;
        reject([&]{head(h,bad[0],bad[1],bad[2]);});assert(!h.decodes);
    }
    for(auto f:{Host::lost_owner,Host::short_rank,Host::bad_guard,Host::skip_visit,Host::overrun,Host::failed_head,Host::late_position}){
        Host h;h.fault=f;
        reject([&]{head(h,4104,120);});assert(h.decodes==1);
    }
    {
        Host h;
        reject([&]{h.extend195(2,131072,4104,input,map,false,96,120);});
        reject([&]{h.extend195(2,131072,4104,input,map,true,0,120);});
        h.probe235=true;reject([&]{head(h,4104,120);});assert(!h.decodes);
    }
    std::fprintf(stderr,"267 heads, refusals and faults OK\n");
#endif
    std::fprintf(stderr,"195 native lease, scratch boundaries, 25 failure paths, all-rank readback and guard failures OK\n");
}
