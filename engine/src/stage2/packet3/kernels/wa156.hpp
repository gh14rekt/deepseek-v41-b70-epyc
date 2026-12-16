#pragma once
#include <sycl/sycl.hpp>
#include "stage2/packet3/kernels/sycl_v41.hpp"
#include "stage2/packet3/kernels/sycl_v41_attn.hpp"

// Local eight-head verifier. Preserve the WA score code, ticket counter,
// per-slot softmax and stores. The reassociated arm is diagnostic only.
namespace split150 {
using namespace ops41sycl;
using V4=sycl::vec<uint32_t,4>;
constexpr int HD=512,H=8, NI=640, K=20, WG=512, WR=128;
enum Mode {Control,Columns,Split,Complete,ColumnsShared};
using Native=SparseOutF<HD,NI,false,ActF32,16,true>;
constexpr unsigned SLM=Native::SLM;
static_assert(SLM>=K*512 && Native::WG==WG);

struct Data {
    const float *q;
    uint16_t *ring;
    const uint16_t *cache;
    int32_t *idx;
    const float *block;
    const int32_t *compressed;
    float *scores,*out,*ry;
    const float *cosb,*sinb,*sinks;
    uint32_t *count,*err;
};
template<Mode mode,unsigned grf=256> struct Attention {
    static constexpr bool paircols=mode==Columns||mode==ColumnsShared;
    static constexpr int Pieces=paircols?8:16;
    static constexpr int Stages=paircols?2:1;
    static constexpr int S=K/Stages;
    static constexpr int N=S*(paircols?2:1);
    static_assert(N==20);
    static constexpr unsigned Words=SLM+(mode==ColumnsShared?H*NI:0);
    Native a;
    Data d;
    sycl::local_accessor<uint32_t,1> scratch;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<grf>,
            sycl::ext::oneapi::experimental::sub_group_size<32>};
    }
    static size_t groups(unsigned m){return size_t(m)*(K+Pieces);}
    [[gnu::always_inline]] void operator()(sycl::nd_item<1> it) const {
        using AR=sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::device,
                                  sycl::access::address_space::global_space>;
        auto *lm=&scratch[0];
        unsigned gid=it.get_group_linear_id();
        if(gid<a.m*K){
            a(it,d.q,d.ring,d.cache,d.idx,d.block,d.compressed,nullptr,d.scores,d.out,d.ry,
              d.cosb,d.sinb,d.sinks,nullptr,d.count,d.err,lm);
            return;
        }
        auto sg=it.get_sub_group();
        unsigned lane=sg.get_local_linear_id(),g=sg.get_group_linear_id(),lid=it.get_local_linear_id();
        unsigned og=gid-a.m*K,t=og/Pieces,oj=og%Pieces;
        int p=a.start_pos,wr=a.win_rows;
        unsigned col0=oj*(paircols?64:32),piece=paircols?g/8:0,base=col0+32*piece;
        const int32_t *ct=d.compressed+512*t;
        const unsigned h=g%8;
        const bool active=paircols || mode==Split || g<8;
        int csl[K];
        #pragma unroll
        for(unsigned k=0;k<4;k++)csl[k]=att_wa_win(p,t,32*k+lane);
        att_bload_ks<4,4>(sg,ct,csl);
        #pragma unroll
        for(unsigned k=4;k<K;k++)csl[k]=csl[k]<0?csl[k]:csl[k]+wr-WR;
        // Two column pieces use a 40 KiB staging plane twice. Keep both
        // batches of loads in registers instead of allocating an 80 KiB plane.
        V4 tile[Stages][5];
        #pragma unroll
        for(unsigned s=0;s<Stages;s++){
            #pragma unroll
            for(unsigned j=0;j<5;j++){
                unsigned job=g+16*j,b=job/4,k=s*S+b%S,part=b/S;
                unsigned i=32*k+lane,col=col0+part*32+(job%4)*8;
                int sl=att_wa_entry(p,t,k,i,ct,wr-WR);
                bool here=att_wa_blk(t,i);
                int ix=sl<0?0:sl;
                const uint16_t *src=here?reinterpret_cast<const uint16_t*>(d.q):
                    (ix<wr?d.ring+size_t(ix)*HD:d.cache+size_t(ix-wr)*HD);
                V4 v=*reinterpret_cast<const V4*>(src+col);
                // Block rows occupy the final eight positions of tile 3. In
                // paired columns jobs 12..15 and 52..55 both load that tile.
                // Neither piece may consume its dummy query vector.
                if(k==3){
                    auto row=d.block+size_t(here?int(t)+int(i)-127:0)*HD+col;
                    #pragma unroll
                    for(int e=0;e<4;e++){
                        auto z=att_wa_word<ActF32>(row,e);
                        v[e]=here?z:uint32_t(v[e]);
                    }
                }
                tile[s][j]=v;
            }
        }
        float weight[K],o=0;
        #pragma unroll
        for(unsigned s=0;s<Stages;s++){
            if(s)sycl::group_barrier(it.get_group());
            #pragma unroll
            for(unsigned j=0;j<5;j++){
                unsigned job=g+16*j,pp=16*(job/4)+lane/2;
                V4 x=tile[s][j];
                #pragma unroll
                for(unsigned e=0;e<4;e++){
                    uint32_t v=x[e],y=sycl::permute_group_by_xor(sg,v,1u);
                    uint32_t z=(lane&1)?((y>>16)|(v&0xffff0000u)):((v&0xffffu)|(y<<16));
                    unsigned c=8*(job%4)+2*e+(lane&1);
                    lm[((pp/4)*32+c)*4+pp%4]=z;
                }
            }
            if(!s && !lid){
                AR cnt(*d.count);
                long count=0;
                while(int32_t(cnt.load()-a.target)<0 && ++count<a.spin){}
                if(count>=a.spin)d.err[0]=1u;
                sycl::atomic_fence(sycl::memory_order::acquire,sycl::memory_scope::device);
            }
            sycl::group_barrier(it.get_group());
            if(!s){
                if(active && (mode!=ColumnsShared || g<8)){
                    att_bload_k<0>(sg,d.scores+t*a.ss+h*NI,weight);
                    att_softmax_regs<K,true>(sg,weight,csl,d.sinks[h]);
                    if constexpr(mode==ColumnsShared){
                        #pragma unroll
                        for(unsigned k=0;k<K;k++)lm[SLM+h*NI+32*k+lane]=sycl::bit_cast<uint32_t>(weight[k]);
                    }
                }
                if constexpr(mode==ColumnsShared){
                    sycl::group_barrier(it.get_group());
                    if(g>=8){
                        #pragma unroll
                        for(unsigned k=0;k<K;k++)weight[k]=sycl::bit_cast<float>(lm[SLM+h*NI+32*k+lane]);
                    }
                }
            }
            if(active){
                auto *plane=reinterpret_cast<const V4*>(lm);
                constexpr unsigned end=mode==Split?K/2:S;
                const unsigned start=mode==Split?g/8*(K/2):s*S;
                #pragma unroll
                for(unsigned b=0;b<end;b++){
                    unsigned k=start+b,row=paircols?piece*S+b:k;
                    bool all=mode==Complete || sycl::all_of_group(sg,csl[k]>=0);
                    const uint32_t mask=csl[k]>=0?0xffffffffu:0x80000000u;
                    V4 x[4];
                    #pragma unroll
                    for(unsigned qd=0;qd<4;qd++)x[qd]=plane[(4*row+qd)*32+lane];
                    auto getv=[&](unsigned u) {
                        uint32_t z=x[u/8][(u/2)%4];
                        return sycl::bit_cast<float>((u&1)?(z&0xffff0000u):(z<<16));
                    };
                    if(all){
                        #pragma unroll
                        for(unsigned u=0;u<32;u++)o+=sycl::select_from_group(sg,weight[k],u)*getv(u);
                    } else {
                        #pragma unroll
                        for(unsigned u=0;u<32;u++){
                            float v=sycl::select_from_group(sg,weight[k],u)*getv(u);
                            o+=sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(v)&sycl::select_from_group(sg,mask,u));
                        }
                    }
                }
            }
        }
        if constexpr(mode==Split){
            // Preserve the full ordered softmax. Only the value sum splits.
            sycl::group_barrier(it.get_group());
            if(g>=8)lm[lid-256]=sycl::bit_cast<uint32_t>(o);
            sycl::group_barrier(it.get_group());
            if(g<8)o+=sycl::bit_cast<float>(lm[lid]);
        }
        if(!oj){
            int32_t *dest=d.idx+t*a.is;
            dest[lid]=att_wa_entry(p,t,g,lid,ct,wr-WR);
            if(lid<128)dest[512+lid]=att_wa_c(ct,384+lid,wr-WR);
        }
        if(g==0 || (paircols && g==8))
            d.ring[(WR+t)*HD+base+lane]=ops41::bf16b(d.block[t*HD+base+lane]);
        if(!paircols && g>=8)return;
        float z=o;
        if(base>=HD-64){
            unsigned i=t*32+(base+lane-HD+64)/2;
            float cs=d.cosb[i],sn=-d.sinb[i];
            float other=sycl::select_from_group(sg,o,lane^1u);
            z=(lane&1)?other*sn+o*cs:o*cs-other*sn;
        }
        d.out[t*a.os+h*HD+base+lane]=o;
        d.ry[t*a.rs+h*HD+base+lane]=z;
    }
};
}
