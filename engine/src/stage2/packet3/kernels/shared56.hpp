#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
namespace shared56 {
using namespace sycl::ext::intel::esimd;
using H=sycl::half;
constexpr unsigned M=256,D=5120,R=288,C=D/32,STRIPS=R/16,BS=34*16;
struct Tile {
    const uint8_t *w;
    const H *x;
    float *out;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        unsigned id=it.get_global_linear_id(),t=id/STRIPS,r=id%STRIPS;
        simd<float,128> result=0.f;
        #pragma unroll 1
        for(unsigned b=0;b<C;++b){
            auto p=w+(r*C+b)*BS;
            simd<float,16> scale=block_load<H,16>(reinterpret_cast<const H*>(p));
            simd<float,128> hi=0.f,lo=0.f;
            #pragma unroll
            for(unsigned h=0;h<2;++h){
                auto a=x+t*8*D+(2*b+h)*128;
                simd<H,256> bv=block_load<int8_t,256>(reinterpret_cast<const int8_t*>(p+32+h*256));
                hi=xmx::dpas<8,8,float,float,H,H>(hi,bv,block_load<H,128>(a));
                lo=xmx::dpas<8,8,float,float,H,H>(lo,bv,block_load<H,128>(a+M*D));
            }
            hi+=lo*(1.f/2048);
            #pragma unroll
            for(int j=0;j<8;++j)
                result.select<16,1>(16*j)+=hi.select<16,1>(16*j)*scale;
        }
        #pragma unroll
        for(int j=0;j<8;++j)
            block_store<float,16>(out+(8*t+j)*2304+16*r,simd<float,16>(result.select<16,1>(j*16)));
    }
};
#ifdef OWN_LAB_MODES108
// Arcane 20R idea on Q8_0. Four token panels share an unpacked
// eight-block weight tile. Original high/residual DPAS order is unchanged.
struct Cooperative108 {
    const uint8_t *w;
    const H *x;
    float *out;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr unsigned WG=4, STEP=8, WIDTH=32*16*sizeof(H);
        static_assert(C%STEP==0 && (M/8)%WG==0);
        slm_init<STEP*WIDTH>();
        unsigned id=it.get_global_linear_id(),lane=id%WG,r=(id/WG)%STRIPS,t=id/(WG*STRIPS)*WG+lane;
        simd<float,128> result=0.f;
        #pragma unroll 1
        for(unsigned base=0;base<C;base+=STEP){
            #pragma unroll
            for(unsigned j=0;j<STEP;j+=WG){
                unsigned idx=j+lane;
                auto q=w+(r*C+base+idx)*BS+32;
                #pragma unroll
                for(unsigned h=0;h<2;++h){
                    simd<H,256> v=block_load<int8_t,256>(reinterpret_cast<const int8_t*>(q+256*h));
                    slm_block_store<H,256>(idx*WIDTH+h*512,v);
                }
            }
            barrier();
            #pragma unroll 1
            for(unsigned i=0;i<STEP;++i){
            unsigned b=base+i;
            auto p=w+(r*C+b)*BS;
            simd<float,16> scale=block_load<H,16>(reinterpret_cast<const H*>(p));
            simd<float,128> hi=0.f,lo=0.f;
            #pragma unroll
            for(unsigned h=0;h<2;++h){
                auto a=x+t*8*D+(2*b+h)*128;
                simd<H,256> bv=slm_block_load<H,256>(i*WIDTH+h*512);
                hi=xmx::dpas<8,8,float,float,H,H>(hi,bv,block_load<H,128>(a));
                lo=xmx::dpas<8,8,float,float,H,H>(lo,bv,block_load<H,128>(a+M*D));
            }
            hi+=lo*(1.f/2048);
            #pragma unroll
            for(int j=0;j<8;++j)
                result.select<16,1>(16*j)+=hi.select<16,1>(16*j)*scale;
            }
            barrier();
        }
        #pragma unroll
        for(int j=0;j<8;++j)
            block_store<float,16>(out+(8*t+j)*2304+16*r,simd<float,16>(result.select<16,1>(j*16)));
    }
};
#endif
}

namespace shared56 {
// Convert tp135 packed SIMD rows to 16-column VNNI panels one projection
// at a time. Scratch is local to this rank's in-order compute queue.
inline void prepare_panel120(sycl::queue &q,const uint8_t *w,const float *x,float *out,
                    H *a,uint8_t *z,bool prepare) {
#ifdef OWN_LAB_FLOW172
    if (prepare) flow172::note("@input",q.parallel_for(sycl::range<1>(M*D),[=](sycl::id<1> id){
        unsigned i=id[0],t=i/(8*D)*8+(i/16)%8,k=i%(8*D)/128*16+i%16;
        float v=x[t*D+k];
        H upper(v);
        a[i]=upper;a[M*D+i]=H((v-float(upper))*2048.f);
    }));
#else
    if (prepare) q.parallel_for(sycl::range<1>(M*D),[=](sycl::id<1> id){
        unsigned i=id[0],t=i/(8*D)*8+(i/16)%8,k=i%(8*D)/128*16+i%16;
        float v=x[t*D+k];
        H upper(v);
        a[i]=upper;a[M*D+i]=H((v-float(upper))*2048.f);
    });
#endif
#ifdef OWN_LAB_FLOW172
    flow172::note("@panel",q.parallel_for(sycl::range<1>(R*C*16),[=](sycl::id<1> id){
        unsigned j=id[0],r=(j/(C*256))*16+j%16,b=(j/256)%C,pair=j/16%16;
        const uint8_t *s=w+r*C*34;
        uint8_t *v=z+(r/16*C+b)*BS;
        if(!pair){
            v[r%16*2]=s[D+b*2];
            v[r%16*2+1]=s[D+b*2+1];
        }
        unsigned ix=b/4*128+pair*8+b%4, iy=32+pair*32+r%16*2;
        v[iy]=s[ix]; v[iy+1]=s[ix+4];
    }));
#else
    q.parallel_for(sycl::range<1>(R*C*16),[=](sycl::id<1> id){
        unsigned j=id[0],r=(j/(C*256))*16+j%16,b=(j/256)%C,pair=j/16%16;
        const uint8_t *s=w+r*C*34;
        uint8_t *v=z+(r/16*C+b)*BS;
        if(!pair){
            v[r%16*2]=s[D+b*2];
            v[r%16*2+1]=s[D+b*2+1];
        }
        unsigned ix=b/4*128+pair*8+b%4, iy=32+pair*32+r%16*2;
        v[iy]=s[ix]; v[iy+1]=s[ix+4];
    });
#endif
}
inline void enqueue(sycl::queue &q,const uint8_t *w,const float *x,float *out,
                    H *a,uint8_t *z,bool prepare,bool cooperative=false) {
    prepare_panel120(q,w,x,out,a,z,prepare);
#ifdef OWN_LAB_MODES108
    if(cooperative){
        q.parallel_for(sycl::nd_range<1>(M/8*STRIPS,4),Cooperative108{z,a,out});
        return;
    }
#endif
    q.parallel_for(sycl::nd_range<1>(M/8*STRIPS,8),Tile{z,a,out});
}
}

#ifdef OWN_LAB_BCS116
// Both projections consume one activation panel. Keep separate FP32 outputs.
namespace shared56 {
struct Pair118 {
    const uint8_t *gate,*up;
    const H *x;
    float *yg,*yu;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        unsigned id=it.get_global_linear_id(),t=id/STRIPS,r=id%STRIPS;
        simd<float,128> result[2]={0.f,0.f};
        #pragma unroll 1
        for(unsigned b=0;b<C;++b){
            simd<float,128> hi[2]={0.f,0.f},lo[2]={0.f,0.f};
            const unsigned pos=(r*C+b)*BS;
            #pragma unroll
            for(unsigned h=0;h<2;++h){
                auto a=x+t*8*D+(2*b+h)*128;
                auto am=block_load<H,128>(a),al=block_load<H,128>(a+M*D);
                #pragma unroll
                for(int n=0;n<2;++n){
                    auto p=(n?up:gate)+pos+32+h*256;
                    simd<H,256> bv=block_load<int8_t,256>(reinterpret_cast<const int8_t*>(p));
                    hi[n]=xmx::dpas<8,8,float,float,H,H>(hi[n],bv,am);
                    lo[n]=xmx::dpas<8,8,float,float,H,H>(lo[n],bv,al);
                }
            }
            #pragma unroll
            for(int n=0;n<2;++n){
                simd<float,16> scale=block_load<H,16>(reinterpret_cast<const H*>((n?up:gate)+pos));
                hi[n]+=lo[n]*(1.f/2048);
                #pragma unroll
                for(int j=0;j<8;++j)
                    result[n].select<16,1>(16*j)+=hi[n].select<16,1>(16*j)*scale;
            }
        }
        #pragma unroll
        for(int n=0;n<2;++n){
            #pragma unroll
            for(int j=0;j<8;++j)
                block_store<float,16>((n?yu:yg)+(8*t+j)*2304+16*r,simd<float,16>(result[n].select<16,1>(j*16)));
        }
    }
};
}
#endif
