#pragma once
#include "xchgp8.hpp"
// TP8 variant of tp135's sycl_v41_xchg2.hpp. Unlike XchgP8 each group
// visits the other devices in a cyclic order. One local counter per phase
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
    void operator()(sycl::nd_item<1> it,float *a,float *b,float *c,float *d,float *e,float *f,float *g,float *h,
                    uint32_t *err) const {
        if(!x.seq) return;
        auto mine=x.pick(x.me,a,b,c,d,e,f,g,h);
        auto words=reinterpret_cast<uint32_t*>(mine);
        XchgP8::A bad(words[poison]);
        Count phase(words[phase_word]),finish(words[finish_word]);
        const unsigned t=it.get_local_linear_id(),n4=(x.hi-x.lo)/4,total=x.rows*n4;
        for(unsigned step=1;step<8;step++) {
            auto dst=x.pick((x.me+step)&7,a,b,c,d,e,f,g,h);
            for(unsigned k=it.get_global_linear_id();k<total;k+=1024) {
                size_t i=x.off+size_t(k/n4)*x.stride+x.lo+4*(k%n4);
                *reinterpret_cast<sycl::vec<float,4>*>(dst+i)=*reinterpret_cast<const sycl::vec<float,4>*>(mine+i);
            }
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
inline sycl::event rotate(sycl::queue &q,const XchgP8 x,float *const *p,uint32_t *err) {
    if(x.protect) return submit(q,x,p,err);
    if(x.seq && ((x.off|x.stride|x.lo|x.hi)%16 || !x.rows || x.hi<=x.lo || x.hi>x.stride || !x.spin))
        throw std::invalid_argument("invalid XchgQ8 shape");
    auto a=p[0], b=p[1], c=p[2], d=p[3], e=p[4], f=p[5], g=p[6], h=p[7];
    return q.parallel_for(sycl::nd_range<1>(1024,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        XchgQ8{x}(it,a,b,c,d,e,f,g,h,err);
    });
}
}
