#pragma once
// One host buffer the driver keeps mapped for all cards. A copy from ordinary
// memory makes the driver map the pages for that copy and unmap them at the
// next wait on the queue, once per card.
#include <sycl/sycl.hpp>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <sys/mman.h>
namespace pinned274 {
template<class T> class Buffer {
    T *p=nullptr;
    size_t n=0;
public:
    Buffer()=default;
    Buffer(const Buffer&)=delete;
    Buffer &operator=(const Buffer&)=delete;
    // The pages stay mapped until the process ends.
    void open(size_t count,const std::vector<sycl::context> &cards) {
        if(p) {
            if(n!=count)throw std::runtime_error("274 pinned size");
            return;
        }
        constexpr size_t page=size_t(2)<<20;
        const size_t bytes=(count*sizeof(T)+page-1)/page*page;
        if(!count || cards.empty())throw std::runtime_error("274 pinned shape");
        void *raw=std::aligned_alloc(page,bytes);
        if(!raw)throw std::bad_alloc();
        madvise(raw,bytes,MADV_HUGEPAGE);
        std::memset(raw,0,bytes);
        for(const auto &c:cards)sycl::ext::oneapi::experimental::prepare_for_device_copy(raw,bytes,c);
        p=static_cast<T*>(raw);
        n=count;
    }
    T *data()const { return p; }
    size_t size()const { return n; }
};
}
