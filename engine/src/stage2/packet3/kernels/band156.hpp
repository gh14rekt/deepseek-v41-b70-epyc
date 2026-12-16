#pragma once
#include "index156.hpp"

// Diagnostic policy only. The model assumes at most float-rounding
// accumulation error per multiply/add, includes FTZ for half inputs,
// and uses the original (unpacked) query for all ambiguous rows.
namespace band155 {
using namespace lab149;
constexpr int WG=128;
struct Envelope {
    unsigned *key; // positive FP32 words, max norm, max conversion error
    float *radius,*cut,*cutb;
    unsigned *count, *rows;
};
using Atom=sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,
                           sycl::memory_scope::device,sycl::access::address_space::global_space>;
inline float under(float x) {return sycl::fabs(x)<0x1p-14f ? sycl::fabs(x) : 0.f;}
inline E publish(Q &q,IndexData d,Envelope b){
    auto ev=q.memset(b.key,0,2*sizeof(unsigned));
    q.parallel_for(sycl::nd_range<1>(d.N*16,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        unsigned id=it.get_global_linear_id()/16, lane=sg.get_local_linear_id();
        float s=0,e=0;
        #pragma unroll
        for(unsigned j=0;j<8;++j){
            float x=id<unsigned(d.len[d.M-1]) ? sycl::bit_cast<float>(unsigned(d.k[id*128+j*16+lane])<<16) : 0.f;
            float k=float(F16(x));
            float r=sycl::fabs(x-k)+under(k);
            if(!sycl::isfinite(x) || !sycl::isfinite(k) || sycl::fabs(x)>65504)r=INFINITY;
            s+=x*x;
            e+=r*r;
        }
        s=sycl::reduce_over_group(sg,s,sycl::plus<float>());
        e=sycl::reduce_over_group(sg,e,sycl::plus<float>());
        s=sycl::reduce_over_group(it.get_group(),s,sycl::maximum<float>());
        e=sycl::reduce_over_group(it.get_group(),e,sycl::maximum<float>());
        if(!it.get_local_linear_id()) {
            Atom(b.key[0]).fetch_max(sycl::bit_cast<unsigned>(s));
            Atom(b.key[1]).fetch_max(sycl::bit_cast<unsigned>(e));
        }
    });
    return ev;
}
// The exact k-th score is within radius of the approximate k-th
// score, so it suffices to revisit rows potentially within 2*radius.
// The forced newest block has an exact +inf key and never sets the cut.
inline E threshold(Q &q, IndexData d,Envelope b,bool force){
    return q.parallel_for(sycl::nd_range<1>(d.M*256,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        unsigned t=it.get_group(0),j=it.get_local_id(0);
        const float *f=d.scores+t*d.N;
        const int *list=d.out+t*512;
        const int *blocks=d.blocks ? d.blocks+t*2112 : nullptr;
        float cut=INFINITY,cutb=INFINITY;
        for(unsigned i=j;i<512;i+=256) {
            int r=list[i]-128;
            if(r>=0 && r<d.len[t])cut=sycl::fmin(cut,f[r]);
        }
        if(d.blocks && d.len[t]>16384){
            for(unsigned i=j;i<2047;i+=256){
                int r=blocks[1+i]*8;
                if(r<0 || r+8>d.len[t])continue;
                float hi=-INFINITY;
                #pragma unroll
                for(unsigned k=0;k<8;++k)hi=sycl::fmax(hi,f[r+k]);
                cutb=sycl::fmin(cutb,hi);
            }
        }
        auto g=it.get_group();
        cut=sycl::reduce_over_group(g,cut,sycl::minimum<float>());
        cutb=sycl::reduce_over_group(g,cutb,sycl::minimum<float>());
        auto sg=it.get_sub_group();
        unsigned lane=sg.get_local_linear_id();
        float na=0,ne=0;
        // Match the exact power-of-two normalization in PackIndex.
        #pragma unroll
        for(unsigned a=0;a<2;++a){
            unsigned h=j/16+16*a,id=t*32+h;
            float u[8],x=0,vv=0,ee=0;
            #pragma unroll
            for(unsigned k=0;k<8;++k){
                u[k]=d.q[id*128+k*16+lane];
                x=sycl::fmax(x,sycl::fabs(u[k]));
            }
            x=sycl::reduce_over_group(sg,x,sycl::maximum<float>());
            int p=x==0?0:sycl::clamp(14-sycl::ilogb(x),-110,110);
            float scale=sycl::bit_cast<float>(unsigned(p+127)<<23);
            #pragma unroll
            for(unsigned k=0;k<8;++k){
                float v=u[k]*scale,hi=float(F16(v)),lo=float(F16(v-hi));
                float e=(sycl::fabs((v-hi)-lo)+under(hi)+under(lo))/scale;
                vv+=u[k]*u[k];ee+=e*e;
            }
            vv=sycl::reduce_over_group(sg,vv,sycl::plus<float>());
            ee=sycl::reduce_over_group(sg,ee,sycl::plus<float>());
            float w=sycl::fabs(d.w[id]);
            if(!lane) {
                na+=w*sycl::sqrt(vv);
                ne+=w*sycl::sqrt(ee);
                if((w!=0 && (w/scale<0x1p-80f || w/scale>0x1p80f)) ||
                   x>0x1p30f || w>0x1p30f || (x!=0 && x<0x1p-30f))ne=INFINITY;
            }
        }
        na=sycl::reduce_over_group(g,na,sycl::plus<float>());
        ne=sycl::reduce_over_group(g,ne,sycl::plus<float>());
        if(j==0){
            float kn=sycl::sqrt(sycl::bit_cast<float>(b.key[0]));
            float ke=sycl::sqrt(sycl::bit_cast<float>(b.key[1]));
            float mag=na*kn, conv=na*ke+ne*(kn+ke);
            float err=1.02f*((mag+conv)*0x1p-14f+conv)+0x1p-55f;
            b.radius[t]=(force || !sycl::isfinite(err) || !sycl::isfinite(cut) ||
                         (d.blocks && d.len[t]>16384 && !sycl::isfinite(cutb)))?INFINITY:err;
            b.cut[t]=cut;b.cutb[t]=cutb;b.count[t]=0;
        }
    });
}
// One lane per eight scores. A single append per subgroup. Distinct
// blocks never own overlapping rows, including the final partial one.
inline E collect(Q &q,IndexData d,Envelope b){
    return q.parallel_for(sycl::nd_range<1>(d.M*(d.N/8),WG),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg=it.get_sub_group();
        unsigned id=it.get_global_linear_id(),t=id/(d.N/8),i=id*8-t*d.N,n=d.len[t];
        float r=2.001f*b.radius[t],cut=b.cut[t],cutb=b.cutb[t];
        const float *f=d.scores+t*d.N;
        float mx=-INFINITY;
        unsigned flags=0;
        if(i<n){
            for(unsigned k=0;k<8 && i+k<n;k++){
                float s=f[i+k];
                mx=sycl::fmax(mx,s);
                if(!sycl::isfinite(r) || !sycl::isfinite(s) || sycl::fabs(s-cut)<=r)flags|=1u<<k;
            }
            if(d.blocks && n>16384 && i+8<n && sycl::fabs(mx-cutb)<=r)flags=255;
        }
        unsigned num=sycl::popcount(flags);
        unsigned cnt=sycl::reduce_over_group(sg,num,sycl::plus<unsigned>());
        unsigned base=sycl::exclusive_scan_over_group(sg,num,sycl::plus<unsigned>());
        unsigned start=(cnt && sg.leader())?Atom(b.count[t]).fetch_add(cnt):0;
        base+=sycl::group_broadcast(sg,start,0);
        for(unsigned k=0;k<8;k++)if((flags>>k)&1u)b.rows[t*d.N+base++]=i+k;
    });
}
// Each uncertain row uses the source expression and sequential dimension
// order of IndexerScoreBMS. No reassociation or contracted multiplies.
inline E rescore(Q &q,IndexData d,Envelope b){
    constexpr unsigned groups=4;
    return q.submit([&](sycl::handler &h){
        sycl::local_accessor<float,1> l(4128,h);
        h.parallel_for(sycl::nd_range<1>(d.M*groups*WG,WG),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            unsigned w=it.get_group(0),t=w/groups,part=w%groups,lid=it.get_local_id(0);
            unsigned count=b.count[t];
            if(part*WG>=count)return;
            for(unsigned j=lid;j<4096;j+=WG)l[j]=d.q[4096*t+j];
            if(lid<32)l[4096+lid]=d.w[32*t+lid];
            sycl::group_barrier(it.get_group());
            auto sg=it.get_sub_group();
            for(unsigned beg=part*WG;beg<count;beg+=groups*WG){
                unsigned z=beg+lid;
                unsigned i=z<count?b.rows[t*d.N+z]:0;
                float v[32]={};
                for(unsigned a=0;a<128;a+=16){
                    float keys[16];
                    #pragma unroll
                    for(unsigned u=0;u<16;u++)keys[u]=sycl::bit_cast<float>(unsigned(d.k[i*128+a+u])<<16);
                    #pragma unroll
                    for(unsigned k=0;k<32;k++){
                        float x=l[k*128+a+sg.get_local_linear_id()];
                        #pragma unroll
                        for(unsigned u=0;u<16;u++)v[k]+=sycl::group_broadcast(sg,x,u)*keys[u];
                    }
                }
                float s=0;
                #pragma unroll
                for(unsigned k=0;k<32;k++)s+=(v[k]>0?v[k]:0)*l[4096+k];
                if(z<count)d.scores[t*d.N+i]=s;
            }
        });
    });
}
}
