// Exclusive TP8 profile. Score rows are scratch for one index invocation,
// including a native verifier of up to eight rows. Ordered block lists
// retain their 16 separate L20 slots all the way to L36.
#ifdef OWN_LAB_SERVE184
#include "packed187.inc"
#endif
static constexpr size_t native154=526336+64, short154=16384+64;
static constexpr size_t bytes154=4096, guard154=4*bytes154;
static constexpr size_t score154=std::max(32*row148,8*native154);
static constexpr size_t marks154=std::max(score154,16*32*short154);
static constexpr size_t payload154=4*score154+marks154+16*32*4*block148;
struct alignas(64) Scratch154 {
    uint8_t *edge[4]{};
    unsigned rebuilt=0;
} scratch154[TILES]{};
template<class T>
T *allocate154(int c,unsigned region,size_t count) {
    auto &v=scratch154[c];
    if(region>1 || v.edge[2*region] || !count || bytes154%sizeof(T))
        throw std::runtime_error("154 repeated allocation");
    auto *raw=dalloc<T>(c,count+2*bytes154/sizeof(T));
    auto *p=reinterpret_cast<uint8_t*>(raw);
    auto *hi=p+bytes154+count*sizeof(T);
    for(unsigned i=0;i<2;++i){
        unsigned slot=2*region+i;
        v.edge[slot]=i ? hi : p;
        qs[c].memset(v.edge[slot],0x41+slot,bytes154);
    }
    return raw+bytes154/sizeof(T);
}
void guard_scratch154(long rid,bool end) {
    std::array<uint8_t,bytes154> got{};
    for(int c=0;c<8;++c){
        auto &v=scratch154[c];
        for(unsigned j=0;j<4;++j){
            if(!v.edge[j])throw std::runtime_error("154 missing allocation");
            qs[c].memcpy(got.data(),v.edge[j],bytes154).wait_and_throw();
            for(auto b:got)if(b!=0x41+j)throw std::runtime_error("154 red zone");
        }
        if(v.rebuilt!=carry148[c].limited)throw std::runtime_error("154 rebuild count");
        std::fprintf(stderr,"scratch154 rid=%ld card=%d phase=%s guards=4 rebuilds=%u scores=%zu marks=%zu\n",
            rid,c,end?"end":"prompt",v.rebuilt,4*score154,marks154);
    }
}
// The long selector uses ordered blocks, except for its masked fallback.
// Rebuild even that fallback's bytes on the in-order queue before each
// read. There is no cross-visit mask dependency beyond the short tier.
// Aligned global vector stores do not straddle any block boundaries.
// The marks of short slots share this buffer. A last span across 16384 has
// live slots of both kinds, and the long ones overwrite the short marks. Such
// a short slot restores its own marks from its list before every later read.
#ifdef OWN_LAB_WIDE262
bool mixed262() const {
    const auto g=grid171();
    return span120+1==spans120() && g.start(int(span120))<16384 && g.end()>16384;
}
#endif
void rebuild154(int c,long pos,uint8_t *dst,const int32_t *blocks,bool narrow=false) {
    const size_t stride=narrow?short154:row148;
    constexpr unsigned WG=256;
    const unsigned start=unsigned(pos)+32*c;
    if((pos<16384)!=narrow || start+32>stride-64 || !blocks || !dst)
        throw std::runtime_error("154 long mask");
    if(!narrow)++scratch154[c].rebuilt;
    auto e=qs[c].parallel_for(sycl::nd_range<1>(32*WG,WG),[=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const unsigned r=it.get_group(0), tid=it.get_local_id(0);
        const unsigned n=start+r+1, nb=(n+7)/8;
        auto *d=dst+size_t(r)*stride;
        auto *list=blocks+size_t(r)*block148;
        for(unsigned j=tid;j<nb;j+=WG){
            for(unsigned k=0;k<8;++k)d[8*j+k]=0;
        }
        it.barrier(sycl::access::fence_space::global_space);
        const unsigned count=unsigned(list[0]);
        for(unsigned j=tid;j<count && j<2048;j+=WG){
            const unsigned b=unsigned(list[1+j]);
            if(b<nb)for(unsigned k=0;k<8;++k)d[8*b+k]=(8*b+k<n);
        }
    });
    (void)e;
}
