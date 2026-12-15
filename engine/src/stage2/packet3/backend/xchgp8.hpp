#pragma once
// TP8 port of tp135 ops41sycl::XchgP. Each group writes directly to seven
// peer arenas, then publishes and observes flags in the same GPU kernel.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include <fcntl.h>
#include <array>
#include <stdexcept>
#include <cstdint>
#include <cstdio>

namespace tp8 {
constexpr auto l0=sycl::backend::ext_oneapi_level_zero;
constexpr unsigned done=0, ready=128, poison=256, nonce=320, header=1024;
static_assert(done+8*16<=ready && ready+8*16<=poison && poison<nonce && nonce+16<header);
struct XchgP8 {
    unsigned me,off,stride,rows,lo,hi,seq,spin;
    bool protect;
    using A=sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::system,
                             sycl::access::address_space::global_space>;
    static float *pick(unsigned t,float *a,float *b,float *c,float *d,float *e,float *f,float *g,float *h) {
        return t<4 ? (t<2 ? (t?b:a) : (t==2?c:d)) : (t<6 ? (t==4?e:f) : (t==6?g:h));
    }
    void rendezvous(sycl::nd_item<1> it,unsigned base,float *mine,float *dest,uint32_t *err) const {
        const unsigned t=it.get_local_linear_id();
        sycl::atomic_fence(sycl::memory_order::release,sycl::memory_scope::system);
        sycl::group_barrier(it.get_group());
        if(t<8 && t!=me) {
            A(reinterpret_cast<uint32_t*>(dest)[base+16*me]).store(seq,sycl::memory_order::release);
            A flag(reinterpret_cast<uint32_t*>(mine)[base+16*t]);
            A bad(reinterpret_cast<uint32_t*>(mine)[poison]);
            if(!bad.load()){
                unsigned i=0;
                while(flag.load(sycl::memory_order::acquire)<seq && ++i<spin){}
                if(i==spin && !bad.exchange(1)) {
                    err[0]=t+1;
                    err[2]=base+16*t+1;
                    err[3]=seq;
                }
            }
        }
        sycl::atomic_fence(sycl::memory_order::acquire,sycl::memory_scope::system);
        sycl::group_barrier(it.get_group());
    }
    void operator()(sycl::nd_item<1> it,float *a,float *b,float *c,float *d,float *e,float *f,float *g,float *h,uint32_t *err) const {
        if(seq==0) return; // compile only, no flags
        const unsigned t=it.get_local_linear_id();
        auto mine=pick(me,a,b,c,d,e,f,g,h), dest=pick(t,a,b,c,d,e,f,g,h);
        // Reusing a region without an intervening exchange needs a pre-write fence.
        if(protect) rendezvous(it,ready,mine,dest,err);
        const unsigned n4=(hi-lo)/4;
        for(unsigned k=t;k<rows*n4;k+=it.get_local_range(0)){
            const size_t i=off+size_t(k/n4)*stride+lo+4*(k%n4);
            const auto v=*reinterpret_cast<const sycl::vec<float,4>*>(mine+i);
            for(unsigned j=0;j<8;j++) if(j!=me)
                *reinterpret_cast<sycl::vec<float,4>*>(pick(j,a,b,c,d,e,f,g,h)+i)=v;
        }
        rendezvous(it,done,mine,dest,err);
    }
};
inline sycl::event submit(sycl::queue &q,const XchgP8 x,float *const *p,uint32_t *err) {
    auto a=p[0], b=p[1], c=p[2], d=p[3], e=p[4], f=p[5], g=p[6], h=p[7];
    return q.parallel_for(sycl::nd_range<1>(256,256),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        x(it,a,b,c,d,e,f,g,h,err);
    });
}
struct Arenas {
    float *p[8][8]{};
    ze_context_handle_t ctx[8]{};
    ze_device_handle_t dev[8]{};
    size_t words=0;
    static void require(bool ok,const char *op) { if(!ok) throw std::runtime_error(op); }
    static void ze(ze_result_t r,const char *op) {
        if(r!=ZE_RESULT_SUCCESS) throw std::runtime_error(std::string(op)+" "+std::to_string(unsigned(r)));
    }
    template<class Q> void allocate(Q &qs,size_t n) {
        require(n>header && n<(1ULL<<30),"arena size");
        words=n;
        size_t bytes=(4*n+65535)&~size_t(65535);
        for(int d=0;d<8;d++) {
            ctx[d]=sycl::get_native<l0>(qs[d].get_context());
            dev[d]=sycl::get_native<l0>(qs[d].get_device());
            require(qs[d].is_in_order(),"out-of-order queue");
        }
        for(int d=0;d<8;d++) {
            ze_external_memory_export_desc_t ex{ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC};
            ex.flags=ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
            ze_device_mem_alloc_desc_t md{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
            md.pNext=&ex;
            void *ptr=nullptr;
            ze(zeMemAllocDevice(ctx[d],&md,bytes,65536,dev[d],&ptr),"arena export");
            require(ptr,"null arena");
            p[d][d]=(float*)ptr;
            qs[d].memset(ptr,0,bytes).wait_and_throw();
            ze_external_memory_export_fd_t xf{ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD};
            xf.flags=ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
            xf.fd=-1;
            ze_memory_allocation_properties_t mp{ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES};
            mp.pNext=&xf;
            ze(zeMemGetAllocProperties(ctx[d],ptr,&mp,nullptr),"export fd");
            require(xf.fd>=0,"missing export fd");
            for(int s=0;s<8;s++) if(s!=d) {
                ze_external_memory_import_fd_t im{ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD};
                im.flags=ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF;
                im.fd=fcntl(xf.fd,F_DUPFD_CLOEXEC,0);
                require(im.fd>=0,"dup");
                md.pNext=&im;
                ptr=nullptr;
                ze(zeMemAllocDevice(ctx[s],&md,bytes,65536,dev[s],&ptr),"arena import");
                require(ptr,"null import");
                p[s][d]=(float*)ptr;
                std::array<unsigned,16> x{},got{};
                for(unsigned i=0;i<16;i++) x[i]=1+i+16*(8*s+d);
                qs[d].memcpy(p[d][d]+nonce,x.data(),64).wait_and_throw();
                qs[s].memcpy(got.data(),p[s][d]+nonce,64).wait_and_throw();
                require(x==got,"reverse nonce");
                for(auto &v:x) v=~v;
                qs[s].memcpy(p[s][d]+nonce,x.data(),64).wait_and_throw();
                qs[d].memcpy(got.data(),p[d][d]+nonce,64).wait_and_throw();
                require(x==got,"forward nonce");
            }
        }
    }
    template<class Q> void close(Q &qs) {
        for(int s=0;s<8;s++) qs[s].wait_and_throw();
        for(int s=0;s<8;s++) for(int d=0;d<8;d++) if(s!=d && p[s][d]) {
            ze(zeMemFree(ctx[s],p[s][d]),"free import");
            p[s][d]=nullptr;
        }
        for(int d=0;d<8;d++) if(p[d][d]) {
            ze(zeMemFree(ctx[d],p[d][d]),"free arena");
            p[d][d]=nullptr;
        }
        words=0;
    }
};
}
