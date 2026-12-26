#pragma once
#include "stage2/packet3/kernels/sycl_v41.hpp"
// Token embedding of a whole block in one launch. Per token this is EmbedRowA
// followed by Broadcast4PA: the same decode, the same act type, no arithmetic
// between them. Tokens lie at even distances: rows `bytes` apart, x and the
// four streams H and 4 H values apart, the pre-mix weights 4 apart.
namespace embed273 {
template <typename A> struct Rows {
    iq3::Type type;
    unsigned cols,bytes;
    const uint8_t *rows;
    typename A::T *x,*streams;
    float *pre;                      // null: the caller copies the weights itself
    void operator()(sycl::nd_item<1> it) const {
        const size_t n=it.get_global_linear_id();
        const size_t t=n/cols;
        const unsigned i=unsigned(n-t*cols);
        const auto l=iq3::layout(type);
        const typename A::T v=A::wr(iq3::decode(type,rows+t*bytes+size_t(i/l.elements)*l.bytes,i%l.elements));
        x[t*cols+i]=v;
        auto *s=streams+t*4*cols;
        for(unsigned j=0;j<4;++j)s[size_t(j)*cols+i]=v;
        if(pre && i<4)pre[4*t+i]=i==0?1.0f:0.0f;
    }
};
}
