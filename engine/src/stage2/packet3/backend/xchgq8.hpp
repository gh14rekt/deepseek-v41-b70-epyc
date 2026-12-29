#pragma once
#include "xchgp8.hpp"
#include "order265.hpp"
#ifdef OWN_LAB_OWNERS176
#include "owner176.hpp"
#endif
// TP8 variant of tp135's sycl_v41_xchg2.hpp. Unlike XchgP8 each group
// visits the other devices in the order of its plan. One local counter per phase
// boundary and one for the final publishing group, in unused header lines.
namespace tp8 {
constexpr unsigned phase_word=384, finish_word=400;
static_assert(nonce+16<=phase_word && phase_word+16<=finish_word && finish_word+16<=header);
struct XchgQ8 {
#ifdef TP8_Q_LOCK
    static constexpr bool force_lock=true;
#else
    static constexpr bool force_lock=false;
#endif
    using Count=sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>;
    XchgP8 x;
    unsigned plan=order265::ring;
#ifdef OWN_LAB_MHC162
#ifdef OWN_LAB_OWNERS176
    template<bool withMix=false, bool raw=false, bool verifier=false, bool route176=false>
#else
    template<bool withMix=false, bool raw=false, bool verifier=false>
#endif
#else
    template<bool withMix=false, bool raw=false>
#endif
    void operator()(sycl::nd_item<1> it,float *a,float *b,float *c,float *d,float *e,float *f,float *g,float *h,
#ifdef OWN_LAB_MHC162
                    uint32_t *err,unsigned mix=0,unsigned width=0) const {
#else
                    uint32_t *err,unsigned mix=0) const {
#endif
        if(!x.seq) return;
        auto mine=x.pick(x.me,a,b,c,d,e,f,g,h);
        auto words=reinterpret_cast<uint32_t*>(mine);
        XchgP8::A bad(words[poison]);
        Count phase(words[phase_word]),finish(words[finish_word]);
        const unsigned t=it.get_local_linear_id(),n4=(x.hi-x.lo)/4,total=x.rows*n4;
        for(unsigned step=1;step<8;step++) {
            const unsigned to=order265::peer(x.me,step,plan);
            auto dst=x.pick(to,a,b,c,d,e,f,g,h);
            for(unsigned k=it.get_global_linear_id();k<total;k+=1024) {
                size_t i=x.off+size_t(k/n4)*x.stride+x.lo+4*(k%n4);
#ifdef OWN_LAB_OWNERS176
                // In this variant each peer gets only its own 32 tokens from both projections.
                if constexpr(route176)i=size_t(x.off)+owner176::routed(x.me,to,4*k);
#endif
                using Word=std::conditional_t<raw,uint32_t,float>;
                using Vec=sycl::vec<Word,4>;
                *reinterpret_cast<Vec*>(dst+i)=*reinterpret_cast<const Vec*>(mine+i);
            }
#ifdef OWN_LAB_OWNER146
#ifdef OWN_LAB_MHC162
            if constexpr(verifier) {
                unsigned k=it.get_global_linear_id();
                using V=sycl::vec<float,4>;
                if(x.me<width && k<6){
                    const unsigned pos=mix+(k<2?k*1024+4*x.me:2048+16*x.me+4*(k-2));
                    *reinterpret_cast<V*>(dst+pos)=*reinterpret_cast<const V*>(mine+pos);
                }
            }
#endif
            if constexpr(withMix) {
                unsigned k=it.get_global_linear_id();
                using V=sycl::vec<float,4>;
                if(k<32) {
                    const unsigned pos=mix+128*x.me+4*k;
                    *reinterpret_cast<V*>(dst+pos)=*reinterpret_cast<const V*>(mine+pos);
                    *reinterpret_cast<V*>(dst+pos+1024)=*reinterpret_cast<const V*>(mine+pos+1024);
                }
                if(k<128) {
                    const unsigned pos=mix+2048+512*x.me+4*k;
                    *reinterpret_cast<V*>(dst+pos)=*reinterpret_cast<const V*>(mine+pos);
                }
            }
#endif
            if((total>1024 || force_lock) && step<7) {
                sycl::group_barrier(it.get_group());
                if(!t) {
                    phase.fetch_add(1,sycl::memory_order::acq_rel);
                    unsigned i=0;
                    if(!bad.load()) {
                        while(phase.load(sycl::memory_order::acquire)<4*step && ++i<x.spin){}
                        if(i==x.spin && !bad.exchange(1)) {
                            err[0]=x.me+1;err[2]=phase_word+1;err[3]=x.seq;
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
            }
        }
        sycl::atomic_fence(sycl::memory_order::release,sycl::memory_scope::system);
        sycl::group_barrier(it.get_group());
        unsigned last=0;
        if(!t && finish.fetch_add(1,sycl::memory_order::acq_rel)==3) {
            last=1;
            phase.store(0);finish.store(0);
        }
        if(!sycl::group_broadcast(it.get_group(),last,0)) return;
        sycl::atomic_fence(sycl::memory_order::acquire,sycl::memory_scope::device);
        x.rendezvous(it,done,mine,x.pick(t,a,b,c,d,e,f,g,h),err);
    }
};
#ifdef OWN_LAB_OWNER146
#ifdef OWN_LAB_MHC162
inline sycl::event rotate162(sycl::queue &q,const XchgP8 x,float *const *p,uint32_t *err,unsigned off,unsigned width) {
    if(x.protect || !x.seq || !off || ((off|x.off|x.stride|x.lo|x.hi)%4) || !x.rows ||
       x.hi<=x.lo || x.hi>x.stride || !x.spin || off<x.off+size_t(x.stride)*x.rows ||
       width<4 || width>8 || width%2 || x.me>=8 || !q.is_in_order())
        throw std::invalid_argument("mhc162 shape");
    const unsigned plan=order265::kernels;
    auto a=p[0], b=p[1], c=p[2], d=p[3], e=p[4], f=p[5], g=p[6], h=p[7];
    return q.parallel_for(sycl::nd_range<1>(1024,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        XchgQ8{x,plan}.operator()<false,false,true>(it,a,b,c,d,e,f,g,h,err,off,width);
    });
}
#endif
inline sycl::event rotate146(sycl::queue &q,const XchgP8 x,float *const *p,uint32_t *err,unsigned off) {
    if(x.protect || !x.seq || !off || ((off|x.off|x.stride|x.lo|x.hi)%16) || !x.rows ||
       x.hi<=x.lo || x.hi>x.stride || !x.spin || off<x.off+size_t(x.stride)*x.rows)
        throw std::invalid_argument("owner146 shape");
    const unsigned plan=order265::kernels;
    auto a=p[0], b=p[1], c=p[2], d=p[3], e=p[4], f=p[5], g=p[6], h=p[7];
    return q.parallel_for(sycl::nd_range<1>(1024,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        XchgQ8{x,plan}.operator()<true>(it,a,b,c,d,e,f,g,h,err,off);
    });
}
#endif
#ifdef OWN_LAB_INDEX147
// First-ever attention exchange may already carry mHC. Retain the
// ordinary ready rendezvous in a single group. The subsequent four
// rotation groups are ordered after this kernel on the same queue.
inline void ready147(sycl::queue &q,const XchgP8 x,float *const *p,uint32_t *err) {
    if(!x.protect || !x.seq || x.me>=8 || !x.spin || !q.is_in_order())
        throw std::invalid_argument("cold mHC synchronization");
    auto a=p[0], b=p[1], c=p[2], d=p[3], e=p[4], f=p[5], g=p[6], h=p[7];
    q.parallel_for(sycl::nd_range<1>(256,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        auto mine=x.pick(x.me,a,b,c,d,e,f,g,h);
        auto peer=x.pick(unsigned(it.get_local_linear_id())%8,a,b,c,d,e,f,g,h);
        x.rendezvous(it,ready,mine,peer,err);
    });
}
inline sycl::event rotate147(sycl::queue &q,const XchgP8 x,float *const *p,uint32_t *err) {
    if(x.protect || !x.seq || x.me>=8 || x.rows!=1 || !x.spin || x.off%16 ||
       x.lo!=x.me*16384 || x.hi!=x.lo+16384 || x.stride!=8*16384)
        throw std::invalid_argument("index147 shape");
    const unsigned plan=order265::kernels;
    auto a=p[0], b=p[1], c=p[2], d=p[3], e=p[4], f=p[5], g=p[6], h=p[7];
    return q.parallel_for(sycl::nd_range<1>(1024,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        XchgQ8{x,plan}.operator()<false,true>(it,a,b,c,d,e,f,g,h,err);
    });
}
#ifdef OWN_LAB_SHARE261
#ifdef OWN_LAB_HEAD267
constexpr unsigned least261=OWN_LAB_HEAD267/8*512;
#else
constexpr unsigned least261=12*512;
#endif
// Index lists of a native tile: rank m holds lists [m*n,m*n+n) of 512 words.
inline sycl::event lists261(sycl::queue &q,const XchgP8 x,float *const *p,uint32_t *err) {
    const unsigned n=x.hi-x.lo;
    if(x.protect || !x.seq || x.me>=8 || x.rows!=1 || !x.spin || x.off%16 || n%512 ||
       n<least261 || n>16384 || x.lo!=x.me*n || x.stride!=8*n)
        throw std::invalid_argument("261 list shape");
    const unsigned plan=order265::kernels;
    auto a=p[0], b=p[1], c=p[2], d=p[3], e=p[4], f=p[5], g=p[6], h=p[7];
    return q.parallel_for(sycl::nd_range<1>(1024,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        XchgQ8{x,plan}.operator()<false,true>(it,a,b,c,d,e,f,g,h,err);
    });
}
#endif
#endif
#ifdef OWN_LAB_OWNERS176
inline void route176(sycl::queue &q,XchgP8 x,float *const *p,uint32_t *err,
                     unsigned region,size_t maxwords) {
    owner176::geometry(x.me,x.off,x.stride,x.rows,x.lo,x.hi,x.seq,x.protect,region,maxwords);
    if(!x.spin || !q.is_in_order())throw std::invalid_argument("176 route queue");
    x.rows=owner176::pieces*owner176::r;
    const unsigned plan=order265::kernels;
    auto a=p[0], b=p[1], c=p[2], d=p[3], e=p[4], f=p[5], g=p[6], h=p[7];
    q.parallel_for(sycl::nd_range<1>(1024,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        XchgQ8{x,plan}.operator()<false,true,false,true>(it,a,b,c,d,e,f,g,h,err);
    });
}
#endif
#ifdef OWN_LAB_APPROX276
// Rows whose words hold two FP16 values, with the owners' mix (mix=0: without). The plane lies behind the mix.
inline sycl::event rotate276(sycl::queue &q,const XchgP8 x,float *const *p,uint32_t *err,unsigned mix) {
    if(x.protect || !x.seq || x.me>=8 || ((mix|x.off|x.stride|x.lo|x.hi)%16) || !x.rows || x.hi<=x.lo || x.hi>x.stride ||
       !x.spin || size_t(mix)+6144>x.off || !q.is_in_order())
        throw std::invalid_argument("276 rows");
    const unsigned plan=order265::kernels;
    auto a=p[0], b=p[1], c=p[2], d=p[3], e=p[4], f=p[5], g=p[6], h=p[7];
    if(mix)return q.parallel_for(sycl::nd_range<1>(1024,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        XchgQ8{x,plan}.operator()<true,true>(it,a,b,c,d,e,f,g,h,err,mix);
    });
    return q.parallel_for(sycl::nd_range<1>(1024,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        XchgQ8{x,plan}.operator()<false,true>(it,a,b,c,d,e,f,g,h,err);
    });
}
#endif
inline sycl::event rotate(sycl::queue &q,const XchgP8 x,float *const *p,uint32_t *err) {
    if(x.protect) return submit(q,x,p,err);
    if(x.seq && ((x.off|x.stride|x.lo|x.hi)%16 || !x.rows || x.hi<=x.lo || x.hi>x.stride || !x.spin))
        throw std::invalid_argument("invalid XchgQ8 shape");
    const unsigned plan=order265::kernels;
    auto a=p[0], b=p[1], c=p[2], d=p[3], e=p[4], f=p[5], g=p[6], h=p[7];
    return q.parallel_for(sycl::nd_range<1>(1024,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        XchgQ8{x,plan}(it,a,b,c,d,e,f,g,h,err);
    });
}
}
