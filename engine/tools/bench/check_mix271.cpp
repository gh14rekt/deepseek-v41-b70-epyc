// mix271 beside the engine's own sum and a sum on the host: infinities, NaNs, zeros beside them, the largest finite floats, denormals. Needs one card.
// icpx -std=c++20 -O2 -fp-model=precise -ffp-contract=off -fsycl -fsycl-targets=intel_gpu_bmg_g31 -Xsycl-target-backend=intel_gpu_bmg_g31 "-exclude_ir -options -ze-intel-enable-auto-large-GRF-mode" -I engine/src -I engine check_mix271.cpp
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <limits>
#include <vector>
#include "stage2/packet3/kernels/sycl_v41.hpp"
#include "stage2/packet3/kernels/mix271.hpp"
constexpr size_t N=20480,OS=200;
struct Rng{uint64_t s;uint64_t next(){uint64_t z=(s+=0x9e3779b97f4a7c15ull);z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;z=(z^(z>>27))*0x94d049bb133111ebull;return z^(z>>31);}};
static double ref(const float*a,const float*b){double T=0;for(int s=0;s<8;++s){double l[32]={};for(size_t i=0;i<2560;++i)l[i%32]=std::fma(double(b[s*2560+i]),double(a[s*2560+i]),l[i%32]);
    for(int n=32;n>1;n/=2)for(int i=0;i<n/2;++i)l[i]=l[2*i]+l[2*i+1];T+=l[0];}return T;}
int main(){
    sycl::queue q{sycl::gpu_selector_v,sycl::property::queue::in_order{}};const float inf=std::numeric_limits<float>::infinity(),nan=std::nanf("");const float big=std::numeric_limits<float>::max();
    unsigned long bad=0,all=0,odd=0,nonfinite=0,oldbad=0;
    for(unsigned nt:{64u,65u,72u,255u,256u}){
        Rng g{nt};auto r=[&](float s){return float(int64_t(g.next())>>40)/float(1<<23)*s;};std::vector<float> A(nt*N),F(24*N);
        for(size_t t=0;t<nt;++t)for(size_t i=0;i<N;++i)A[t*N+i]=r(2);
        for(size_t k=0;k<24;++k)for(size_t i=0;i<N;++i)F[k*N+i]=r(.02f);
        auto T=[&](size_t t){return A.begin()+t*N;};auto K=[&](size_t k){return F.begin()+k*N;};auto at=[&]{return size_t(g.next()%N);};
        for(size_t t=0;t+16<=nt;t+=16){ // eight kinds of token, plain ones between them
            T(t+1)[at()]=inf;T(t+3)[at()]=nan;std::fill(T(t+5),T(t+6),0.f);T(t+7)[at()]=-inf;T(t+8)[at()]=inf;T(t+8)[at()]=-inf;T(t+9)[at()]=big;
            for(size_t i=0;i<N;++i){T(t+11)[i]=(i&1)?big:-big;T(t+12)[i]=r(2)*0x1p-130f;}T(t+13)[0]=inf;T(t+14)[N-1]=nan;}
        if(nt>=72&&nt!=256){K(3)[at()]=inf;K(4)[at()]=nan;std::fill(K(5),K(6),0.f);std::fill(K(6),K(7),0.f);K(6)[7]=inf;for(size_t i=0;i<N;++i)K(9)[i]=r(1)*0x1p-140f;for(size_t i=0;i<N;++i)K(10)[i]=big*(i%3?1:-1);K(17)[at()]=-inf;}
        auto*a=sycl::aligned_alloc_device<float>(4096,A.size(),q),*f=sycl::aligned_alloc_device<float>(4096,F.size(),q);auto*y=sycl::aligned_alloc_device<double>(4096,nt*OS,q),*z=sycl::aligned_alloc_device<double>(4096,nt*OS,q);
        q.memcpy(a,A.data(),A.size()*4);q.memcpy(f,F.data(),F.size()*4);q.memset(y,1,nt*OS*8);q.memset(z,1,nt*OS*8);q.wait();
        if(!mix271::fits(nt,a,N,f,OS)){std::puts("does not fit");return 2;}
        mix271::launch(q,nt,a,N,f,y,OS).wait();const ops41sycl::SkDotsWM<8> k{nt,N,OS};
        q.submit([&](sycl::handler&h){sycl::local_accessor<uint32_t,1> lm(64,h);h.parallel_for(sycl::nd_range<1>(size_t(nt)*25*512,512),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {k(it,a,f,z,&lm[0]);});}).wait();
        std::vector<double> Y(nt*OS),Z(nt*OS);q.memcpy(Y.data(),y,nt*OS*8);q.memcpy(Z.data(),z,nt*OS*8).wait();
        auto fl=[](const double*p,int n){double s=0;for(int v=0;v<8;++v)s+=p[n*8+v];return n<24?float(s):float(1.0/std::sqrt(s/N+1e-20));};
        auto same=[](float u,float v){return std::isnan(u)?std::isnan(v):sycl::bit_cast<uint32_t>(u)==sycl::bit_cast<uint32_t>(v);};
        for(size_t t=0;t<nt;++t)for(int n=0;n<25;++n){const double s=ref(&A[t*N],n<24?&F[n*N]:&A[t*N]);const float w=n<24?float(s):float(1.0/std::sqrt(s/N+1e-20)),m=fl(&Y[t*OS],n),o=fl(&Z[t*OS],n);++all;
            nonfinite+=!std::isfinite(w);oldbad+=!same(o,w);if(!same(m,w)){if(!bad++||bad<6)std::printf("tokens %u token %zu row %d new %a old %a reference %a\n",nt,t,n,m,o,w);}odd+=!same(m,o);}
        sycl::free(a,q);sycl::free(f,q);sycl::free(y,q);sycl::free(z,q);}
    std::printf("floats %lu, not finite in the reference %lu, new kernel different %lu, engine kernel different %lu, new against engine %lu\n",all,nonfinite,bad,oldbad,odd);return bad!=0;
}
