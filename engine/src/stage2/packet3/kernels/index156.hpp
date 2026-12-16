#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include "stage2/packet3/kernels/sycl_v41.hpp"
#include <cstdint>
// Investigate the two-part scorer from the Wave 20Y proposal on actual
// TP8 shards. Native keys stay in the original BF16 layout. The packing
// kernel is timed with the scorer and the native selects run separately.
namespace lab149 {
namespace es=sycl::ext::intel::esimd;
namespace k41=ops41sycl;
using F16=sycl::half;
using B16=sycl::ext::oneapi::bfloat16;
using E=sycl::event;
using Q=sycl::queue;
template<bool Half> using scalar=std::conditional_t<Half,F16,B16>;

struct IndexData {
    const float *q, *w;
    const uint16_t *k;
    float *scores, *factor;
    uint16_t *panel;
    const int *len;
    int *out,*blocks;
    uint8_t *cand;
    unsigned M,N;
};
template<bool Half,int Parts> struct PackIndex {
    IndexData d;
    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        auto sg=it.get_sub_group();
        unsigned id=it.get_global_linear_id()/16, lane=sg.get_local_linear_id();
        unsigned t=id/32,h=id%32;
        float x[8], a=0;
        #pragma unroll
        for(unsigned j=0;j<8;j++){
            x[j]=d.q[id*128+16*j+lane];
            a=sycl::fmax(a,sycl::fabs(x[j]));
        }
        float scale=1.f;
        if constexpr(Half){
            a=sycl::reduce_over_group(sg,a,sycl::maximum<float>());
            int power=a==0?0:sycl::clamp(14-sycl::ilogb(a),-110,110);
            scale=sycl::bit_cast<float>(uint32_t(power+127)<<23);
        }
        if(!lane)d.factor[id]=d.w[id]/scale;
        #pragma unroll
        for(unsigned j=0;j<8;j++){
            float v=x[j]*scale;
            unsigned ix=(t*8+j)*512+(h/16)*256+lane/2*32+(h%16)*2+lane%2;
            #pragma unroll
            for(int p=0;p<Parts;p++){
                scalar<Half> z(v);
                d.panel[ix+p*d.M*4096]=sycl::bit_cast<uint16_t>(z);
                v-=float(z);
            }
        }
    }
};
// Each ESIMD thread computes the 32-head scores of eight key rows.
// The B panel feeds all eight. One read of each key supplies both parts.
template<bool Half,int Parts> struct DotIndex {
    IndexData d;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using T=scalar<Half>;
        unsigned id=it.get_global_linear_id(),t=id/(d.N/8),j0=(id%(d.N/8))*8;
        unsigned n=d.len[t];
        if(j0>=((n+31u)&~31u))return;
        es::simd<float,128> acc[2][Parts];
        #pragma unroll
        for(int p=0;p<Parts;p++){
            acc[0][p]=0.f;
            acc[1][p]=0.f;
        }
        #pragma unroll 1
        for(unsigned j=0;j<8;j++) {
            es::simd<uint16_t,128> key;
            #pragma unroll
            for(int r=0;r<8;r++)
                key.template select<16,1>(16*r)=es::block_load<uint16_t,16>(d.k+(j0+r<n ? j0+r : n-1)*128+j*16);
            es::simd<T,128> ka;
            if constexpr(Half) {
                es::simd<uint32_t,128> bits=key;
                bits<<=16;
                es::simd<float,128> v=bits.template bit_cast_view<float>();
                ka=es::simd<T,128>(v);
            } else ka=key.template bit_cast_view<T>();
            #pragma unroll
            for(int h=0;h<2;h++){
                #pragma unroll
                for(int p=0;p<Parts;p++){
                    auto raw=es::block_load<uint16_t,256>(d.panel+(p*d.M+t)*4096+j*512+h*256);
                    es::simd<T,256> qb=raw.template bit_cast_view<T>();
                    acc[h][p]=es::xmx::dpas<8,8,float,float,T,T>(acc[h][p],qb,ka);
                }
            }
        }
        es::simd<float,32> wt=es::block_load<float,32>(d.factor+32*t);
        es::simd<float,8> y;
        #pragma unroll
        for(int r=0;r<8;r++) {
            es::simd<float,16> x(0.f);
            #pragma unroll
            for(int h=0;h<2;h++) {
                es::simd<float,16> v=acc[h][0].template select<16,1>(16*r);
                #pragma unroll
                for(int p=1;p<Parts;p++) v+=acc[h][p].template select<16,1>(16*r);
                v.merge(0.f,v<0.f);
                x+=v*wt.template select<16,1>(16*h);
            }
            es::simd<float,8> z=x.template select<8,1>(0)+x.template select<8,1>(8);
            es::simd<float,4> a=z.template select<4,1>(0)+z.template select<4,1>(4);
            y[r]=j0+r<n ? (float(a[0])+float(a[2]))+(float(a[1])+float(a[3])):-INFINITY;
        }
        es::block_store<float,8>(d.scores+t*d.N+j0,y);
    }
};
template<bool Half,int Parts> E pack_index(Q &q,IndexData d){
    return q.parallel_for(sycl::nd_range<1>(d.M*32*16,256),PackIndex<Half,Parts>{d});
}
template<bool Half,int Parts> E dot_index(Q &q,IndexData d){
    return q.parallel_for(sycl::nd_range<1>(size_t(d.M)*d.N/8,16),DotIndex<Half,Parts>{d});
}
}
