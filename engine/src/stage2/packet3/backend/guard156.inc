// Isolated 1214 TP8 timing. No verifier indexing changes. The proof arm
// shadows the two selectors and compares every active score to its envelope.
static constexpr size_t retry156=32*cap183::prompt, proofN156=32768, pad156=4096;
struct alignas(64) Guard156 {
    uint8_t *pool=nullptr;
    unsigned *totals=nullptr;
    float *raw=nullptr,*factor=nullptr;
    uint16_t *panel=nullptr;
    int *out=nullptr,*blocks=nullptr;
    uint8_t *mask=nullptr;
    band155::Envelope b{};
    unsigned index[8]{}, att2=0, att8=0;
    uint64_t valid=0;
} stats156[TILES]{};
static constexpr size_t bytes156=(retry156+32*4096+2*1024+32*proofN156+32*512+32*2112)*4
    +32*proofN156+pad156*2;
void allocate156(int c) {
    auto &s=stats156[c];
    if(s.pool) throw std::runtime_error("156 duplicate");
    s.pool=dalloc<uint8_t>(c,bytes156);
    qs[c].memset(s.pool,0xad,pad156);
    qs[c].memset(s.pool+bytes156-pad156,0xda,pad156);
    auto p=reinterpret_cast<unsigned*>(s.pool+pad156);
    s.b.rows=p;p+=retry156;
    s.panel=reinterpret_cast<uint16_t*>(p);p+=32*4096;
    s.factor=reinterpret_cast<float*>(p);p+=1024;
    s.totals=p;
    s.b.key=p+16;
    s.b.count=p+32;
    s.b.radius=reinterpret_cast<float*>(p+64);
    s.b.cut=s.b.radius+32;s.b.cutb=s.b.cut+32;
    p+=1024;
    s.raw=reinterpret_cast<float*>(p);p+=32*proofN156;
    s.out=reinterpret_cast<int*>(p);p+=32*512;
    s.blocks=reinterpret_cast<int*>(p);p+=32*2112;
    s.mask=reinterpret_cast<uint8_t*>(p);
    if(s.mask+32*proofN156!=s.pool+bytes156-pad156)
        throw std::runtime_error("156 footprint");
}
bool use156() const { return request115==1070 || request115==1050 || request115==1100; }
void reset156() {
    for(int c=0;c<8;c++) {
        auto &s=stats156[c];
        if(!s.pool || !qs[c].is_in_order())throw std::runtime_error("156 allocation");
        s.att2=s.att8=0;s.valid=0;
        std::fill_n(s.index,8,0u);
        qs[c].memset(s.totals,0,16*4);
    }
}
void end156(long rid,bool end) {
    for(int c=0;c<8;c++) {
        auto &s=stats156[c];
        unsigned v[8]{};
        qs[c].memcpy(v,s.totals,sizeof(v)).wait_and_throw();
        uint8_t edge[pad156];
        for(unsigned j=0;j<2;j++){
            qs[c].memcpy(edge,s.pool+j*(bytes156-pad156),pad156).wait_and_throw();
            for(auto x:edge)if(x!=(j?0xda:0xad))throw std::runtime_error("156 redzone");
        }
        std::fprintf(stderr,"guard156 rid=%ld card=%d phase=%s calls=%u,%u,%u,%u,%u,%u,%u,%u valid=%llu checked=%u revisited=%u rows=%u blocks=%u failed=%u,%u,%u,%u att2=%u att8=%u bytes=%zu\n",
            rid,c,end?"end":"prompt",s.index[0],s.index[1],s.index[2],s.index[3],s.index[4],s.index[5],s.index[6],s.index[7],
            (unsigned long long)s.valid,v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],s.att2,s.att8,bytes156);
        if(v[4]||v[5]||v[6]||v[7]||v[0]!=(proof148()?s.valid:0) ||
           ((!end || !use156()) && (s.att2 || s.att8)))
            throw std::runtime_error("156 shadow comparison");
    }
}
void check_band156(int c,lab149::IndexData d) {
    auto &s=stats156[c];
    const auto b=s.b;
    auto ref=s.raw;
    auto tot=s.totals;
    // Force a full check of the raw bound, regardless of shortlist membership.
    qs[c].parallel_for(sycl::nd_range<1>(32*256,256),[=](sycl::nd_item<1> it) {
        unsigned t=it.get_group(0),j=it.get_local_linear_id(),n=d.len[t];
        float r=b.radius[t];
        unsigned bad=0;
        for(unsigned i=j;i<n;i+=256) {
            float u=d.scores[t*d.N+i],v=ref[t*d.N+i];
            bad+=!sycl::isfinite(u)||!sycl::isfinite(v)||!sycl::isfinite(r)||sycl::fabs(u-v)>r;
        }
        bad=sycl::reduce_over_group(it.get_group(),bad,sycl::plus<unsigned>());
        if(!j){
            band155::Atom(tot[0]).fetch_add(n);
            band155::Atom(tot[1]).fetch_add(b.count[t]);
            if(bad || b.count[t]>n)band155::Atom(tot[4]).fetch_add(1);
        }
    });
}
void check_lists156(int c,lab149::IndexData d,size_t cs) {
    auto &s=stats156[c];
    auto b=s.b;
    auto ref=s.raw;
    auto tot=s.totals;
    auto dst=s.out;
    auto lists=s.blocks;
    auto mask=s.mask;
    qs[c].parallel_for(sycl::nd_range<1>(32*256,256),[=](sycl::nd_item<1> it){
        unsigned t=it.get_group(0),j=it.get_local_linear_id(),n=d.len[t];
        unsigned bad=0,changed=0,block=0;
        for(unsigned a=j;a<sycl::min(b.count[t],n);a+=256){
            unsigned i=b.rows[t*d.N+a];
            if(i>=n || sycl::bit_cast<unsigned>(ref[t*d.N+i])!=sycl::bit_cast<unsigned>(d.scores[t*d.N+i]))++bad;
        }
        for(unsigned i=j;i<512;i+=256)changed+=dst[t*512+i]!=d.out[t*512+i];
        if(d.blocks){
            unsigned lim=sycl::min(2048u,(n+7)/8);
            for(unsigned i=j;i<=lim;i+=256)block+=lists[t*2112+i]!=d.blocks[t*2112+i];
            for(unsigned i=j;i<n;i+=256)block+=mask[t*d.N+i]!=d.cand[t*cs+i];
        }
        bad=sycl::reduce_over_group(it.get_group(),bad,sycl::plus<unsigned>());
        changed=sycl::reduce_over_group(it.get_group(),changed,sycl::plus<unsigned>());
        block=sycl::reduce_over_group(it.get_group(),block,sycl::plus<unsigned>());
        if(!j){
            band155::Atom(tot[2]).fetch_add(1);
            if(d.blocks)band155::Atom(tot[3]).fetch_add(1);
            if(bad)band155::Atom(tot[5]).fetch_add(1);
            if(changed)band155::Atom(tot[6]).fetch_add(1);
            if(block)band155::Atom(tot[7]).fetch_add(1);
        }
    });
}
