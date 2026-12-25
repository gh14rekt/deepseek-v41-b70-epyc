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

// The full 256-row prompt tile. It adds the same products in the same order as
// Tile, so every output row keeps its bits. The operands trade places. Up to 16
// activation rows form the packed operand and the weights stay plain rows, which
// needs one read of each activation row and unpacks a weight block for 16 rows.
constexpr unsigned CAP=16;
constexpr unsigned WG=NE+(N-NE)/CAP; // upper bound as for NG
static_assert(CAP==G::CAP && WG==456);
constexpr unsigned input_rows(int K){ return K==2304 ? 7*N/6 : N/6; }
constexpr unsigned sixth(unsigned v){ return v*10923u>>16; }
static_assert([]{ for(unsigned i=0;i<N;++i) if(sixth(i)!=i/6)return false; return true; }());
template<int K,int R> struct Wide {
    static constexpr int WR=16, COLS=R/WR, BLK=K/32;
    static constexpr size_t RB=17;
    static_assert((K==5120 && R==288) || (K==2304 && R==640));
    static_assert(BLK%4==0 && (WG*COLS)%8==0);
    const uint8_t *w;
    const H *a;
    const uint32_t *grp,*map;
    float *out;
    const uint8_t *cold;
    unsigned hot,nexp;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const unsigned gid=it.get_global_linear_id(),g=gid/COLS,col=gid%COLS;
        if(g>=grp[0])return;
        const unsigned cnt=grp[G::CNT+g];
        simd<uint32_t,16> slot=block_load<uint32_t,16>(grp+G::SLOT+g*G::CAP,properties{alignment<4>});
        const uint32_t first=slot[0];
        if(first>=N)return;
        unsigned expert=map ? map[first] : grp[G::EXP+g];
        if(expert>=nexp)return; // checked by prepare
        // Lanes past the last row repeat the first one and store nothing.
        const simd<uint32_t,16> lane(0,1);
        slot.merge(first,lane>=cnt || slot>=N);
        simd<uint32_t,16> row=(slot*10923u)>>16;
        if constexpr(K==2304)row+=slot; // six routed rows, then one shared row
        row*=uint32_t(K*sizeof(H));
        const uint8_t *bank=w;
        if(cold && expert>=hot){bank=cold;expert-=hot;}
        const uint8_t *wt=bank+(size_t(expert)*R+col*WR)*BLK*RB;
        const size_t low=size_t(input_rows(K))*K;
        simd<float,256> acc=0.0f,res=0.0f;
        const simd<uint32_t,WR> step(0,BLK*RB);
        #pragma unroll 1
        for(int b4=0;b4<BLK;b4+=4){
            // Four native blocks span exactly 17 aligned dwords.
            simd<uint32_t,17*WR> words;
            #pragma unroll
            for(int r=0;r<WR;++r)
                words.template select<16,1>(17*r)=block_load<uint32_t,16>(
                    reinterpret_cast<const uint32_t*>(wt+r*(BLK*RB)+RB*b4),properties{alignment<4>});
            words.template select<WR,17>(16)=gather<uint32_t,WR>(reinterpret_cast<const uint32_t*>(wt+RB*b4)+16,step);
            auto bytes=words.template bit_cast_view<uint8_t>();
            #pragma unroll
            for(int q=0;q<4;++q){
                simd<uint16_t,16*WR> code,base;
                simd<uint16_t,WR> scale=bytes.template select<WR,68>(17*q);
                scale=(scale-uint16_t(113))*uint16_t(1024);
                #pragma unroll
                for(int r=0;r<WR;++r){
                    code.template select<16,1>(16*r)=bytes.template select<16,1>(68*r+17*q+1);
                    base.template select<16,1>(16*r)=uint16_t(scale[r]);
                }
                #pragma unroll
                for(int h=0;h<2;++h){
                    simd<uint16_t,16*WR> qv=(code>>(4*h))&uint16_t(15),mag=qv&uint16_t(7);
                    simd<uint16_t,16*WR> bits=base+(mag<<9);
                    bits.merge(base,mag==1);
                    bits|=(qv&uint16_t(8))<<12;
                    bits.merge(uint16_t(0),mag==0);
                    auto weight=bits.template bit_cast_view<H>();
                    const H *x=a+32*(b4+q)+16*h;
                    simd<uint32_t,128> hi=gather<uint32_t,128,8>(reinterpret_cast<const uint32_t*>(x),row);
                    simd<uint32_t,128> lo=gather<uint32_t,128,8>(reinterpret_cast<const uint32_t*>(x+low),row);
                    #pragma unroll
                    for(int s=0;s<2;++s){
                        simd<H,128> wv=weight.template select<128,1>(128*s);
                        acc.template select<128,1>(128*s)=xmx::dpas<8,8,float,float,H,H>(
                            simd<float,128>(acc.template select<128,1>(128*s)),simd<H,256>(hi.template bit_cast_view<H>()),wv);
                        res.template select<128,1>(128*s)=xmx::dpas<8,8,float,float,H,H>(
                            simd<float,128>(res.template select<128,1>(128*s)),simd<H,256>(lo.template bit_cast_view<H>()),wv);
                    }
                }
            }
        }
        acc+=res*(1.0f/2048);
        const simd_mask<16> live=lane<cnt;
        slot*=uint32_t(R*sizeof(float));
        #pragma unroll
        for(int s=0;s<2;++s)
            scatter<float,128,8>(out+col*WR+8*s,slot,simd<float,128>(acc.template select<128,1>(128*s)),live);
    }
};

// Split every activation row once. The first WG*CAP items also check the groups.
template<int K> struct Split {
    static constexpr unsigned ROWS=input_rows(K);
    static_assert(size_t(ROWS)*K>=WG*CAP);
    const float *x;
    const uint32_t *grp,*map;
    unsigned nexp;
    H *a;
    unsigned *bad;
    void fail() const {
        sycl::atomic_ref<unsigned,sycl::memory_order::relaxed,sycl::memory_scope::device,
                         sycl::access::address_space::global_space>(*bad).store(1);
    }
    void operator()(sycl::id<1> idx) const {
        const unsigned j=idx[0],row=j/K,g=j/CAP,t=j%CAP;
        if(grp[0]>WG)fail();
        else if(g<grp[0]){
            const unsigned cnt=grp[G::CNT+g];
            const unsigned slot=t<cnt?grp[G::SLOT+g*G::CAP+t]:0;
            if(!cnt || cnt>CAP || slot>=N || (!t && (map ? map[slot] : grp[G::EXP+g])>=nexp))fail();
        }
        // The seventh row of each block belongs to the shared expert.
        if(K==2304 && row%7==6)return;
        const float f=x[j];
        if(!sycl::isfinite(f) || sycl::fabs(f)>65504.f)fail();
        const H upper(f);
        a[j]=upper;
        a[size_t(ROWS)*K+j]=H((f-float(upper))*2048.f);
    }
};

template<int K,int R,unsigned Slots=N> inline void enqueue(sycl::queue &q,const uint8_t *w,const float *x,const uint32_t *grp,
                    const uint32_t *map,float *out,const uint8_t *cold,unsigned hot,unsigned nexp,
                    H *a,unsigned *bad,bool prepare,const uint8_t *retained=nullptr) {
    static_assert(Slots==N || Slots==36 || Slots==48);
    constexpr unsigned Groups=Slots==N?NG:48;
    static_assert((Groups*(R/16))%8==0);
    if constexpr(Slots==N){
        if(retained)throw std::runtime_error("DPAS42 prompt tile with a retained bank");
        const sycl::nd_range<1> range(WG*Wide<K,R>::COLS,8);
        const Split<K> split{x,grp,map,nexp,a,bad};
        const Wide<K,R> rows{w,a,grp,map,out,cold,hot,nexp};
#ifdef OWN_LAB_FLOW172
        if(prepare)flow172::note("@pack",q.parallel_for(sycl::range<1>(size_t(Split<K>::ROWS)*K),split));
        flow172::note(K==2304?"@down":"@gateUp",q.parallel_for(range,rows));
#else
        if(prepare)q.parallel_for(sycl::range<1>(size_t(Split<K>::ROWS)*K),split);
        q.parallel_for(range,rows);
#endif
        return;
    }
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
