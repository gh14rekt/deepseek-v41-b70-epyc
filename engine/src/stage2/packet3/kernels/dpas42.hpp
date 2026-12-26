#pragma once
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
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
// Tile, so every output row keeps its bits. The weights are the packed operand
// and a (slot, part) pair is one repeat, so the systolic work follows the number
// of live slots of a group. An activation row is read as a whole.
// A code is a tiny float (sign, 2 bits exponent, 1 bit mantissa, with a
// denormal). In bits 15 and 9..11 of an FP16 number it reads v * 2^-15, and two
// exact multiplications by powers of two give the weight.
// Large groups are spread evenly between the small ones and none starts last.
// Found by a kernel search on synthetic data (port/xforge-wide).
constexpr unsigned CAP=16;
constexpr unsigned WG=NE+(N-NE)/CAP; // upper bound as for NG
static_assert(CAP==G::CAP && WG==456);
constexpr unsigned input_rows(int K){ return K==2304 ? 7*N/6 : N/6; }
constexpr unsigned sixth(unsigned v){ return v*10923u>>16; }
static_assert([]{ for(unsigned i=0;i<N;++i) if(sixth(i)!=i/6)return false; return true; }());
template<int K,int R> struct Wide {
    // TILES: strips of 16 rows per thread. LOCAL: threads per work-group.
    static constexpr int TILES=1, WR=16, COLS=R/(WR*TILES), BLK=K/32, LOCAL=COLS>32?COLS/4:COLS/3;
    static constexpr unsigned PITCH=BLK*17, UNIT=4;
    static constexpr int AHEAD=2,ACT_AHEAD=1; // prefetch distances in steps of four blocks
    static_assert((K==5120 && R==288) || (K==2304 && R==640));
    static_assert(BLK%4==0 && R%(WR*TILES)==0 && COLS%LOCAL==0 && PITCH%8==0);
    static_assert(WG+32<=G::MAXU); // classes() reads whole blocks of 32 counts
    const uint8_t *w;
    const H *a;
    const uint32_t *grp,*map;
    float *out;
    const uint8_t *cold;
    unsigned hot,nexp;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>};
    }
    static ESIMD_INLINE void ahead(const uint8_t *p) {
        // 68 bytes end in a line the step before has not touched; they also start in a new one when they start at its first byte.
        const simd<uint32_t,16> step(0,PITCH);
        const simd<uint32_t,16> at=step+uint32_t(reinterpret_cast<uintptr_t>(p)&63);
        const properties hints{cache_hint_L1<cache_hint::cached>,cache_hint_L2<cache_hint::cached>};
        prefetch(reinterpret_cast<const uint32_t*>(p)+16,step,hints);
        prefetch(reinterpret_cast<const uint32_t*>(p),step,simd_mask<16>((at&63u)==0u),hints);
    }
    // Block q of a step to two packed FP16 tiles [16 columns][column pair][row][2]. raw: [dword][row].
    template<int RAW,int OUT>
    static ESIMD_INLINE void decode(simd<uint32_t,RAW> &all,int ro,simd<H,OUT> &weight,int wo,int q,simd<uint16_t,32> left) {
        // Scale 2^(e-113) as a product of two FP16 powers of two.
        simd<uint32_t,16> e=((all.template select<16,1>(ro+64*q)>>(8*q))&0xFFu)-113u;
        simd<uint32_t,16> e1=(e+1u)>>1,e2=e>>1;
        simd<uint32_t,16> s1=((e1+15u)<<10),s2=((e2+15u)<<10);
        s1|=s1<<16;
        s2|=s2<<16;
        const int o=(q+1)%4,b=4*q+(q+1)/4;
        simd<uint32_t,64> d;
        if(o==0)d=all.template select<64,1>(ro+16*b);
        else d=(all.template select<64,1>(ro+16*b)>>(8*o))|(all.template select<64,1>(ro+16*b+16)<<(32-8*o));
        #pragma unroll
        for(int h=0;h<2;++h){
            // The upper byte of the FP16 number, for four bytes at a time.
            simd<uint32_t,64> f;
            if(h==0)f=((d<<4)&0x80808080u)|((d<<1)&0x0E0E0E0Eu);
            else f=(d&0x80808080u)|((d>>3)&0x0E0E0E0Eu);
            #pragma unroll
            for(int j=0;j<8;++j){
                // Two bytes of a row to the upper bytes of two words.
                simd<uint16_t,32> v=f.template bit_cast_view<uint16_t>().template select<32,1>(32*(j/2)).read()
                    .template replicate_vs_w_hs<16,2,2,0>(j%2);
                v=(v<<left)&uint16_t(0xFF00);
                simd<H,32> m=v.template bit_cast_view<H>().read()*s1.template bit_cast_view<H>().read();
                weight.template select<32,1>(wo+256*h+32*j)=m*s2.template bit_cast_view<H>().read();
            }
        }
    }
    template<int M> ESIMD_INLINE void run(const uint8_t *wt,unsigned g,unsigned col,unsigned cnt) const {
        const size_t low=size_t(input_rows(K))*K;
        constexpr int Q=M<4?M:4, RAW=17*WR;
        simd<uint32_t,16> slot=block_load<uint32_t,16>(grp+G::SLOT+g*G::CAP,properties{alignment<4>});
        const simd<uint32_t,16> lane(0,1);
        const uint32_t first=slot[0];
        slot.merge(first,lane>=cnt || slot>=N); // padding repeats the first slot and is not stored
        simd<uint32_t,16> row=(slot*10923u)>>16;
        if constexpr(K==2304)row+=slot; // six routed rows, then one shared row
        row*=uint32_t(K);
        #pragma unroll
        for(int i=1;i<AHEAD;++i)
            #pragma unroll
            for(int t=0;t<TILES;++t)ahead(wt+68*i+t*(WR*PITCH));
        simd<uint32_t,16> left_pair=8u;
        const simd<uint16_t,32> left=left_pair.template bit_cast_view<uint16_t>().read();
        simd<float,32*M*TILES> acc=0.0f; // [tile][slot]: 16 sums of the upper parts, 16 of the residuals
        #pragma unroll 1
        for(int b4=0;b4<BLK;b4+=4){
            const uint8_t *p=wt+17*b4;
            if(b4+4*AHEAD<BLK){
                #pragma unroll
                for(int t=0;t<TILES;++t)ahead(p+68*AHEAD+t*(WR*PITCH));
            }
            if(b4+4*ACT_AHEAD<BLK){
                #pragma unroll
                for(int s=0;s<M;++s){
                    const properties hints{cache_hint_L1<cache_hint::cached>,cache_hint_L2<cache_hint::cached>};
                    const H *x=a+uint32_t(row[s])+32*(b4+4*ACT_AHEAD);
                    prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(x),hints);
                    prefetch<uint32_t,64>(reinterpret_cast<const uint32_t*>(x+low),hints);
                }
            }
            // Four blocks span exactly 17 aligned dwords: raw[tile][dword][row].
            simd<uint32_t,RAW*TILES> raw;
            #pragma unroll
            for(int t=0;t<TILES;++t){
                const simd<uint32_t,16> step(0,PITCH);
                const uint32_t *base=reinterpret_cast<const uint32_t*>(p+t*(WR*PITCH));
                raw.template select<128,1>(RAW*t)=gather<uint32_t,128,8>(base,step);
                raw.template select<128,1>(RAW*t+128)=gather<uint32_t,128,8>(base+8,step);
                raw.template select<16,1>(RAW*t+256)=gather<uint32_t,16>(base+16,step);
            }
            #pragma unroll
            for(int q2=0;q2<4;q2+=2){
                simd<H,128*M> act; // per slot: 64 columns of the upper part, 64 of the residual
                #pragma unroll
                for(int s=0;s<M;++s){
                    const H *x=a+uint32_t(row[s])+32*(b4+q2);
                    act.template select<64,1>(128*s).template bit_cast_view<uint32_t>()=
                        block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(x),properties{alignment<4>});
                    act.template select<64,1>(128*s+64).template bit_cast_view<uint32_t>()=
                        block_load<uint32_t,32>(reinterpret_cast<const uint32_t*>(x+low),properties{alignment<4>});
                }
                #pragma unroll
                for(int q=q2;q<q2+2;++q){
                    simd<H,512*TILES> weight;
                    #pragma unroll
                    for(int t=0;t<TILES;++t)decode(raw,RAW*t,weight,512*t,q,left);
                    #pragma unroll
                    for(int h=0;h<2;++h)
                        #pragma unroll
                        for(int s=0;s<M;s+=Q){
                            simd<H,32*Q> x;
                            #pragma unroll
                            for(int i=0;i<2*Q;++i)
                                x.template select<16,1>(16*i)=act.template select<16,1>(128*s+64*i+16*(2*(q-q2)+h));
                            #pragma unroll
                            for(int t=0;t<TILES;++t)
                                acc.template select<32*Q,1>(32*(M*t+s))=xmx::dpas<8,2*Q,float,float,H,H>(
                                    simd<float,32*Q>(acc.template select<32*Q,1>(32*(M*t+s))),
                                    simd<H,256>(weight.template select<256,1>(512*t+256*h)),x);
                        }
                }
            }
        }
        #pragma unroll
        for(int s=0;s<M;++s)
            if(unsigned(s)<cnt){
                #pragma unroll
                for(int t=0;t<TILES;++t){
                    simd<float,16> hi=acc.template select<16,1>(32*(M*t+s)),lo=acc.template select<16,1>(32*(M*t+s)+16);
                    hi+=lo*(1.0f/2048);
                    block_store<float,16>(out+size_t(uint32_t(slot[s]))*R+col*(WR*TILES)+WR*t,hi,properties{alignment<4>});
                }
            }
    }
    // Size classes 0..5 (13-16, 9-12, 5-8, 3-4, 2, 1 slots) of the groups i..i+31, 6 for none.
    ESIMD_INLINE simd<uint32_t,32> classes(unsigned i,unsigned groups) const {
        const simd<uint32_t,32> id(i,1),n=block_load<uint32_t,32>(grp+G::CNT+i,properties{alignment<4>});
        simd<uint32_t,32> c=0u;
        c.merge(1u,n<=12u);
        c.merge(2u,n<=8u);
        c.merge(3u,n<=4u);
        c.merge(4u,n==2u);
        c.merge(5u,n==1u);
        c.merge(6u,n==0u || id>=groups);
        return c;
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const unsigned gid=it.get_global_linear_id(),col=gid%COLS,groups=grp[0]<WG?grp[0]:WG; // prepare checks grp[0]
        unsigned rank=gid/COLS;
        if(rank>=groups)return;
        // The rank-th group in the order of falling size class: long threads start first.
        simd<uint32_t,8> num=0u;
        #pragma unroll 1
        for(unsigned i=0;i<groups;i+=32){
            const simd<uint32_t,32> cls=classes(i,groups);
            #pragma unroll
            for(int k=0;k<6;++k)num.template select<1,1>(k)+=cbit(pack_mask(simd_mask<32>(cls==uint32_t(k))));
        }
        // Spread the large groups (computation) over the first 7/8 of the small ones (weight traffic), so both run at any time.
        // They go in blocks of UNIT consecutive groups, which are often of one expert and then share its weights in L2.
        const unsigned large=(uint32_t(num[0])+uint32_t(num[1]))/UNIT,units=groups/UNIT,most=units-units/8,span=most>large?most:large;
        if(large>0){
            const unsigned u=rank/UNIT,v=rank%UNIT;
            const unsigned done=u<span?u*large/span:large,upto=u<span?(u+1)*large/span:large;
            rank=(upto>done?done:large+u-done)*UNIT+v;
        }
        unsigned k=0;
        while(k<6 && rank>=uint32_t(num[k])){ rank-=uint32_t(num[k]); ++k; }
        if(k==6)return;
        unsigned g=0;
        #pragma unroll 1
        for(unsigned i=0;i<groups;i+=32){
            uint32_t m=pack_mask(simd_mask<32>(classes(i,groups)==k));
            const uint32_t here=cbit(m);
            if(rank<here){
                for(;rank!=0;--rank)m&=m-1;
                g=i+uint32_t(fbl(m));
                break;
            }
            rank-=here;
        }
        const uint32_t first=grp[G::SLOT+g*G::CAP];
        if(first>=N)return;
        unsigned expert=map ? map[first] : grp[G::EXP+g];
        if(expert>=nexp)return; // checked by prepare
        const uint8_t *bank=w;
        if(cold && expert>=hot){bank=cold;expert-=hot;}
        const uint8_t *wt=bank+(size_t(expert)*R+col*(WR*TILES))*PITCH;
        const unsigned cnt=grp[G::CNT+g];
        if(cnt==1)run<1>(wt,g,col,cnt);
        else if(cnt==2)run<2>(wt,g,col,cnt);
        else if(cnt<=4)run<4>(wt,g,col,cnt);
        else if(cnt<=8)run<8>(wt,g,col,cnt);
        else if(cnt<=12)run<12>(wt,g,col,cnt);
        else run<16>(wt,g,col,cnt);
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
        const sycl::nd_range<1> range(WG*Wide<K,R>::COLS,Wide<K,R>::LOCAL);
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
