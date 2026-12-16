#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <bit>
namespace dpas42 {
using G=ops41sycl::RUGrp;
constexpr unsigned N=1536, NE=384, MT=8;
using namespace sycl::ext::intel::esimd;
using H=sycl::half;
constexpr int K=5120; // largest scratch allocation
constexpr size_t SZ=16*17;
// With U distinct selected experts there are at most U+(N-U)/8
// groups. This increases with U and U cannot exceed 384.
constexpr unsigned NG=NE+(N-NE)/MT;
static_assert(NG==528);
// Reuse the same decoded weights for high and scaled residual tiles.
constexpr bool residual=true;
template<int K,int R,unsigned Slots=N> struct Tile {
    static constexpr unsigned Groups=Slots==N?NG:48;
    static constexpr int STRIPS=R/16, BLK=K/32;
    static_assert((K==5120 && R==288) || (K==2304 && R==640));
    static_assert(BLK%4==0 && (NG*STRIPS)%8==0 && K*R*17/32==783360);
    const uint8_t *w;
    const H *a;
    const uint32_t *grp,*map;
    float *out;
    const uint8_t *cold;
    unsigned hot,nexp;
    const uint8_t *retained;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const unsigned gid=it.get_global_linear_id(),g=gid/STRIPS,col=gid%STRIPS;
        if(g>=grp[0])return;
        const auto *s=grp+G::SLOT+g*G::CAP;
        if(s[0]>=Slots)return;
        unsigned expert=map ? map[s[0]] : grp[G::EXP+g];
        const unsigned cnt=grp[G::CNT+g];
        if(expert>=nexp)return; // checked by prepare
        const uint8_t *bank=w;
        if(retained && expert>=hot+48u){bank=retained;expert-=hot+48u;}
        else if(cold && expert>=hot){bank=cold;expert-=hot;}
        const uint8_t *wt=bank+(size_t(expert)*STRIPS+col)*BLK*SZ;
        const H *x=a+size_t(g)*8*K;
        simd<float,128> acc=0.0f,low=0.0f;
        #pragma unroll 1
        for(unsigned base43=0;base43<BLK;base43+=4){
            static_assert(BLK%4==0);
            // 4 native blocks span exactly 17 aligned dwords. One read per
            // lane per dword, including the final byte of the final row.
            simd<uint32_t,16> words[17];
            const simd<uint32_t,16> rows(0,BLK*17);
            const auto *start=reinterpret_cast<const uint32_t *>(wt+17*base43);
            #pragma unroll
            for(int j=0;j<17;++j) words[j]=gather<uint32_t,16>(start+j,rows);
            #pragma unroll
            for(unsigned block43=0;block43<4;++block43){
                const unsigned b=base43+block43;
                const unsigned pos=block43*17;
                simd<uint16_t,16> scale=(words[pos/4]>>(8*(pos%4)))&255u;
                simd<uint16_t,16> base=(scale-uint16_t(113))*uint16_t(1024);
                #pragma unroll
                for(int h=0;h<2;++h){
                    simd<H,128> am=block_load<H,128>(x+(2*b+h)*128);
                    simd<H,256> bv;
                    #pragma unroll
                    for(int pair=0;pair<8;++pair){
                        const unsigned i=pos+1+pair*2;
                        simd<uint16_t,16> even=(words[i/4]>>(8*(i%4)))&255u;
                        simd<uint16_t,16> odd=(words[(i+1)/4]>>(8*((i+1)%4)))&255u;
                        simd<uint16_t,16> data=((even>>(4*h))&15)|(((odd>>(4*h))&15)<<4);
                        #pragma unroll
                        for(int t=0;t<2;++t){
                            simd<uint16_t,16> qv=(data>>(4*t))&15;
                            simd<uint16_t,16> mag=qv&7;
                            simd<uint16_t,16> bits=base+(mag<<9);
                            bits.merge(base,mag==1);
                            bits|=(qv&8)<<12;
                            bits.merge(uint16_t(0),mag==0);
                            bv.select<16,2>(pair*32+t)=bits.bit_cast_view<H>();
                        }
                    }
                    acc=xmx::dpas<8,8,float,float,H,H>(acc,bv,am);
                    if constexpr(residual){
                        simd<H,128> al=block_load<H,128>(x+size_t(Groups)*8*K+(2*b+h)*128);
                        low=xmx::dpas<8,8,float,float,H,H>(low,bv,al);
                    }
                }
            }
        }
        if constexpr(residual)acc+=low*(1.0f/2048);
        #pragma unroll
        for(unsigned t=0;t<8;++t) if(t<cnt && s[t]<Slots)
            block_store<float,16>(out+size_t(s[t])*R+16*col,simd<float,16>(acc.select<16,1>(t*16)));
    }
};

template<int K,int R,unsigned Slots=N> inline void enqueue(sycl::queue &q,const uint8_t *w,const float *x,const uint32_t *grp,
                    const uint32_t *map,float *out,const uint8_t *cold,unsigned hot,unsigned nexp,
                    H *a,unsigned *bad,bool prepare,const uint8_t *retained=nullptr) {
    static_assert(Slots==N || Slots==36 || Slots==48);
    constexpr unsigned Groups=Slots==N?NG:48;
    static_assert((Groups*(R/16))%8==0);
#ifdef OWN_LAB_FLOW172
    if(prepare) flow172::note("@pack",q.parallel_for(sycl::range<1>(Groups*8*K),[=](sycl::id<1> idx){
        unsigned j=idx[0],g=j/(8*K);
        if(g>=grp[0])return;
        const unsigned t=(j/16)%8,k=(j%(8*K))/128*16+j%16;
        const unsigned cnt=grp[G::CNT+g];
        const unsigned slot=t<cnt?grp[G::SLOT+g*G::CAP+t]:0;
        // X3 interleaves six routed vectors with one shared vector.
        // Consume only the first six and leave the shared path intact.
        const unsigned row=K==2304 ? (slot/6)*7+slot%6 : slot/6;
        const float f=t<cnt && slot<Slots?x[row*K+k]:0.0f;
        if(grp[0]>Groups || cnt>8 || !cnt || slot>=Slots || !sycl::isfinite(f) || sycl::fabs(f)>65504.f ||
           (!t && !k && (map ? map[slot] : grp[G::EXP+g])>=nexp)){
            sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*bad).store(1);
        }
        H upper(f);
        a[j]=upper;
        a[size_t(Groups)*8*K+j]=H((f-float(upper))*2048.f);
    }));
#else
    if(prepare) q.parallel_for(sycl::range<1>(Groups*8*K),[=](sycl::id<1> idx){
        unsigned j=idx[0],g=j/(8*K);
        if(g>=grp[0])return;
        const unsigned t=(j/16)%8,k=(j%(8*K))/128*16+j%16;
        const unsigned cnt=grp[G::CNT+g];
        const unsigned slot=t<cnt?grp[G::SLOT+g*G::CAP+t]:0;
        // X3 interleaves six routed vectors with one shared vector.
        // Consume only the first six and leave the shared path intact.
        const unsigned row=K==2304 ? (slot/6)*7+slot%6 : slot/6;
        const float f=t<cnt && slot<Slots?x[row*K+k]:0.0f;
        if(grp[0]>Groups || cnt>8 || !cnt || slot>=Slots || !sycl::isfinite(f) || sycl::fabs(f)>65504.f ||
           (!t && !k && (map ? map[slot] : grp[G::EXP+g])>=nexp)){
            sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*bad).store(1);
        }
        H upper(f);
        a[j]=upper;
        a[size_t(Groups)*8*K+j]=H((f-float(upper))*2048.f);
    });
#endif
#ifdef OWN_LAB_FLOW172
    flow172::note(K==2304?"@down":"@gateUp",q.parallel_for(sycl::nd_range<1>(Groups*(R/16),8),Tile<K,R,Slots>{w,a,grp,map,out,cold,hot,nexp,retained}));
#else
    q.parallel_for(sycl::nd_range<1>(Groups*(R/16),8),Tile<K,R,Slots>{w,a,grp,map,out,cold,hot,nexp,retained});
#endif
}
}
