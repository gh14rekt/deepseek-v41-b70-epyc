#ifndef OWN_LAB_PUBLISH167
#error retained168 needs the isolated 167 timing path
#endif
#ifndef OWN_LAB_SKIP161
#error 168 relies on explicit counts across early spans
#endif
static_assert(max119>=24000,"168 requires the PROFILE141 event capacity");
struct alignas(64) Hold168 {
    retained168::Track t;
    unsigned gates=0;
    size_t words=0;
    long len[16][2][256]{};
    // Private proof buffers, only alive through the excluded comparison.
    std::vector<uint32_t> host;
    std::vector<uint16_t> lower;
    std::vector<int32_t> list;
    unsigned visit[18]{};
    unsigned samples=0;
} hold168[TILES]{};
std::vector<uint32_t> reference168;
bool split168() const {return first36()<15;}
void held168(int c) const {
    const auto &u=un37[c];
    if(!active146() || !span98.limit || borrowed95.limit || !o.eng_split || o.start110 ||
       o.tp!=8 || !o.start70 || mt_n!=256 || virtual81>=0 || px_tok || px_run[c] ||
       mt_heads || dr_step || packed78 || decode62[c].ready ||
       !u.pool[0] || u.pool[0]!=mx_stage[c] || !u.pool[1] || !u.pool[2] ||
       u.pool[0]==u.pool[1] || u.pool[0]==u.pool[2] || u.pool[1]==u.pool[2] ||
       !qs[c].is_in_order() || o.q4_span46!=16 || !o.pipe49 || !mt_small ||
#ifdef OWN_LAB_SPAN171
       range36.slot<0 || range36.slot>=16 || pos!=grid171().at(span120,range36.slot))
#else
       range36.slot<0 || range36.slot>=16 || pos!=long(span120*4096+range36.slot*256))
#endif
        throw std::runtime_error("168 unowned activation");
    retained168::cursor(range36.prefix(),u.bound,u.live,u.next,u.groups,
                        range36.slot,pos,u.layer,u.base);
}
uint32_t *slot168(int c,unsigned s) {
    static_assert(union36::cold==240 && cold_bytes==retained168::row);
    auto v=retained168::region(s);
    auto *p=un37[c].pool[v.pool]+v.lo+retained168::guard;
    if(v.end>union36::cold*cold_bytes || reinterpret_cast<uintptr_t>(p)%16)
        throw std::runtime_error("168 alignment");
    return reinterpret_cast<uint32_t*>(p);
}
void pack168(int c,const float *from) {
    held168(c);
    auto &v=hold168[c];
    if(!range36.prefix() || un37[c].bound || !from)throw std::runtime_error("168 pack phase");
#ifdef OWN_LAB_SPAN171
    v.t.put171(range36.slot,pos-base262(),pre171(span120),width171());
#else
    v.t.put(range36.slot,pos);
#endif
    auto *dst=slot168(c,range36.slot);
    const auto *src=reinterpret_cast<const uint32_t *>(from);
#ifdef OWN_LAB_OWNERS176
    constexpr int G=retained168::guard/4,W=retained168::cols;
    const unsigned N=on176()?owner176::r*W:256*W;
    if(on176())src+=2*c*owner176::r*W;
#else
    constexpr int G=retained168::guard/4,W=retained168::cols,N=256*W;
#endif
    // Copy only live L14 keys and values after the projection exchange.
    auto *p=dst-G;
    qs[c].parallel_for(sycl::range<1>(N+2*G),[=](sycl::id<1> id){
        unsigned i=id[0],j=i-G;
        p[i]=j<N ? src[(j/W)*2*W+j%W] : 0x79b06ef5u;
    });
}
void proof168(int c,const float *operand,size_t step) {
    // All ranks read the same gathered native operand. Rank zero records
    // it once during the full reference. Check every retained rank against it.
    if(request115!=1080 && (request115!=1070 || c))return;
#ifdef OWN_LAB_CAP183
    if(!active146() || pos<0 || pos+256>grid171().end() || !operand ||
       step!=(split168()?1u:2u)*retained168::cols ||
       reference168.size()!=size_t(grid171().end())*retained168::cols)
#else
    if(!active146() || pos<0 || pos+256>32768 || !operand ||
       step!=(split168()?1u:2u)*retained168::cols ||
       reference168.size()!=size_t(32768)*retained168::cols)
#endif
        throw std::runtime_error("168 diagnostic gate range");
    auto &v=hold168[c];
#ifdef OWN_LAB_OWNERS176
    if(on176()){
        if(!split168() || v.words!=size_t(pos/8)*retained168::cols)
            throw std::runtime_error("176 packed L14 order");
        const size_t words=owner176::r*retained168::cols;
        v.host.resize(words);
        qs[c].memcpy(v.host.data(),operand,words*4).wait_and_throw();
        auto *ref=reference168.data()+size_t(pos+owner176::r*c)*retained168::cols;
        if(std::memcmp(ref,v.host.data(),words*4))throw std::runtime_error("176 L14 input");
        v.words+=words;
        return;
    }
#endif
    if(v.words!=size_t(pos)*retained168::cols)
        throw std::runtime_error("168 proof order");
    auto *ref=reference168.data()+v.words;
    v.host.resize(256*step);
    const auto *from=reinterpret_cast<const uint32_t *>(operand);
    // For the 10H layout start at the first half, skipping the L1
    // operands during the host copy. No reads beyond the 256 rows.
    size_t off=step-retained168::cols;
    qs[c].memcpy(v.host.data(),from-off,256*step*4).wait_and_throw();
    if(request115==1070){
        for(int t=0;t<256;t++)std::memcpy(ref+t*retained168::cols,v.host.data()+t*step+off,retained168::cols*4);
    }else if(!split168()){
        for(int t=0;t<256;t++)if(std::memcmp(ref+t*retained168::cols,
                v.host.data()+t*step+off,retained168::cols*4))
            throw std::runtime_error("169 native gate mismatch");
    }else if(std::memcmp(ref,v.host.data(),retained168::bytes))
        throw std::runtime_error("168 retained gate mismatch");
    v.words+=retained168::bytes/4;
}
void release168(int c){
    // Inspect both pages around every slot before allowing L22 to
    // acquire the three pools. These guards cease to exist at handoff.
    auto &v=hold168[c];
#ifdef OWN_LAB_SPAN171
    const unsigned live171=width171();
    v.t.fence171(pre171(span120),live171);
#else
    v.t.fence(span120);
#endif
    const auto *p0=un37[c].pool[0],*p1=un37[c].pool[1],*p2=un37[c].pool[2];
    auto *scratch=reinterpret_cast<uint32_t*>(un37[c].pool[0]+size_t(168)*retained168::row-retained168::guard);
    qs[c].memset(scratch,0,retained168::guard);
#ifdef OWN_LAB_OWNERS176
    const size_t extent=retained168::bytes/(on176()?8u:1u);
#else
    constexpr size_t extent=retained168::bytes;
#endif
    qs[c].parallel_for(sycl::range<1>(retained168::guard/4),[=](sycl::id<1> id){
        unsigned i=id[0],err=0;
#ifdef OWN_LAB_SPAN171
        for(unsigned s=0;s<live171;s++) {
#else
        for(unsigned s=0;s<16;s++) {
#endif
            const unsigned k=s/7;
            const size_t start=(k==2?168u*retained168::row:0u)+(s%7)*retained168::stride;
            const auto *src=(k==2?p0:k==0?p1:p2)+start;
            const auto *lo=reinterpret_cast<const uint32_t*>(src);
            const auto *hi=reinterpret_cast<const uint32_t*>(src+retained168::guard+extent);
            err|=(lo[i]^0x79b06ef5u)|(hi[i]^0x79b06ef5u);
        }
        scratch[i]=err;
    });
    uint32_t words[retained168::guard/4];
    qs[c].memcpy(words,scratch,sizeof words).wait_and_throw();
    for(auto x:words)if(x)throw std::runtime_error("168 gate guard");
}
const float *eng168(int c,int layer,const float *native,size_t &stride) {
    if(!active146())return native;
    if(stride!=10240u*5 || !native || (layer!=1 && layer!=14))
        throw std::runtime_error("168 geometry");
    auto &v=hold168[c];
    if(layer==1){
        if(split168())pack168(c,native+retained168::cols);
        return native;
    }
    ++v.gates;
    if(split168()) {
        held168(c);
        if(!un37[c].bound || range36.begin!=14 || range36.end!=15 || range36.pass!=1)
            throw std::runtime_error("168 gate phase");
#ifdef OWN_LAB_SPAN171
        v.t.get171(range36.slot,pos-base262(),pre171(span120),width171());
#else
        v.t.get(range36.slot,pos);
#endif
        native=reinterpret_cast<const float*>(slot168(c,range36.slot));
        stride=retained168::cols;
    }
    proof168(c,native,stride);
    return native;
}
// Inspect each visible compressed length before attention reads it.
// Compare every list at creation and again at its last causal reader.
void view168(int c,int layer,int si) {
    if(!active146() || layer<2 || layer>=20 || (request115!=1070 && request115!=1080))return;
    if(!mt_small || !active36 || o.dev_index_check || o.kv_shard || o.idx_split ||
#ifdef OWN_LAB_CAP183
       pos<0 || pos+256>grid171().end() || px_tok || px_run[c] || mt_n!=256 ||
#else
       pos<0 || pos+256>32768 || px_tok || px_run[c] || mt_n!=256 ||
#endif
       si!=(layer-2)/6 || isrc_for(layer)!=si || cr_of(layer)!=2 || !cidxm[c][si] ||
       tlen[c][si]<(pos+256)/2 || src_len[si])
        throw std::runtime_error("168 uncontrolled list reader");
    auto &v=hold168[c];
    if(256L*v.visit[layer-2]++!=pos)
        throw std::runtime_error("168 lower traversal order");
    for(int t=0;t<256;++t)if(mlen[c][si][t]!=(pos+t+1)/2)
        throw std::runtime_error("168 per-row visibility");
    const bool create=is_kv_source(layer);
    if(!create && layer!=7 && layer!=13 && layer!=19)return;
#ifdef OWN_LAB_CAP183
    const size_t n=size_t(256)*512, off=(size_t(grid171().end())*si+pos)*512;
#else
    const size_t n=size_t(256)*512, off=(32768*si+pos)*512;
#endif
    if(off+n>v.list.size())throw std::runtime_error("168 lower list span");
    auto *dst=v.list.data()+off;
    if(create && request115==1070) {
        qs[c].memcpy(dst,cidxm[c][si],n*4).wait_and_throw();
    } else {
        v.host.resize(n);
        qs[c].memcpy(v.host.data(),cidxm[c][si],n*4).wait_and_throw();
        if(std::memcmp(v.host.data(),dst,n*4))
            throw std::runtime_error("168 lower list mismatch");
    }
    ++v.samples;
}
void start168(long rid) {
    if(rid!=request115 || retained168::first(rid)!=first36() ||
       !o.start70 || o.start110 || !o.eng_late || !o.eng_early || !o.eng_split ||
       o.tp!=8 || !o.resident60 || !o.pipe48 || !o.pipe49 || !mt_small ||
       (split168() && (!deep167() || !band166())) ||
       (!reference168.empty())!=(rid==1080))
        throw std::runtime_error("168 start");
#ifdef OWN_LAB_CAP183
    if(rid==1070)reference168.resize(size_t(grid171().end())*retained168::cols);
#else
    if(rid==1070)reference168.resize(size_t(32768)*retained168::cols);
#endif
    for(int c=0;c<8;c++) {
        auto &v=hold168[c];
        v.t.check(0);
        if(v.gates || v.words || !v.host.empty() || (!v.lower.empty())!=(rid==1080))
            throw std::runtime_error("168 stale data");
        if(v.samples || (!v.list.empty())!=(rid==1080))
            throw std::runtime_error("168 lower list lifetime");
#ifdef OWN_LAB_CAP183
        if(rid==1070)v.list.resize(size_t(3)*grid171().end()*512);
#else
        if(rid==1070)v.list.resize(size_t(3)*32768*512);
#endif
        std::memset(v.len,0,sizeof v.len);
    }
}
void end168(long rid) {
    const bool save=rid==1070, compare=rid==1080;
    for(int c=0;c<8;c++) {
        auto &v=hold168[c];
        const unsigned n=spans120();
#ifdef OWN_LAB_SPAN171
        v.t.check171(split168()?blocks171():0u);
#else
        v.t.check(split168()?n:0u);
#endif
#ifdef OWN_LAB_SPAN171
#ifdef OWN_LAB_CAP183
        if(v.gates!=blocks171() || v.words!=size_t(compare || (save && !c))*grid171().end()*retained168::cols/(compare?8u:1u))
#else
        if(v.gates!=blocks171() || v.words!=size_t(compare || (save && !c))*32768*retained168::cols)
#endif
#else
#ifdef OWN_LAB_OWNERS176
#ifdef OWN_LAB_CAP183
        if(v.gates!=16*n || v.words!=size_t(compare || (save && !c))*grid171().end()*retained168::cols/(compare?8u:1u))
#else
        if(v.gates!=16*n || v.words!=size_t(compare || (save && !c))*32768*retained168::cols/(compare?8u:1u))
#endif
#else
#ifdef OWN_LAB_CAP183
        if(v.gates!=16*n || v.words!=size_t(compare || (save && !c))*grid171().end()*retained168::cols)
#else
        if(v.gates!=16*n || v.words!=size_t(compare || (save && !c))*32768*retained168::cols)
#endif
#endif
#endif
            throw std::runtime_error("168 incomplete gate");
        for(int s=0;s<3;s++) {
            if(tlen[c][s]!=pos/2 || src_len[s] || synced[c][s] || !h_ik[s].empty() ||
               !h_ckv[s].empty() || !ckv_mirror[c][s] || !ik_mirror[c][s])
                throw std::runtime_error("168 sources");
#ifdef OWN_LAB_SPAN171
            const auto start=pos-((s>=2 || first36()<=9)?256L*last262():256L);
#else
            const auto start=pos-((s>=2 || first36()<=9)?4096:256);
#endif
            for(int t=0;t<256;t++)if(mlen[c][s][t]!=(start+t+1)/2)
                throw std::runtime_error("168 final lengths");
        }
        if(save || compare) {
#ifdef OWN_LAB_CAP183
            if(pos!=grid171().end())throw std::runtime_error("168 proof length");
#else
            if(pos!=32768)throw std::runtime_error("168 proof length");
#endif
            const size_t rows=size_t(pos)/2;
            std::vector<uint16_t> data(3*rows*640);
            for(int s=0;s<3;s++) {
                auto *base=data.data()+s*rows*640;
                qs[c].memcpy(base,ckv_mirror[c][s],rows*512*2);
                qs[c].memcpy(base+rows*512,ik_mirror[c][s],rows*128*2);
            }
            qs[c].wait_and_throw();
            if(save)data.swap(v.lower);
            else {
                if(data!=v.lower)throw std::runtime_error("168 lower mirror mismatch");
                std::vector<uint16_t>().swap(v.lower);
            }
        }
#ifdef OWN_LAB_CAP183
        const unsigned expected=(save || compare)?blocks171():0u;
#else
        const unsigned expected=(save || compare)?128:0;
#endif
        for(auto &k:v.visit) {
            if(k!=expected)throw std::runtime_error("168 lower extent");
            k=0;
        }
        if(v.samples!=6*expected)throw std::runtime_error("168 list coverage");
        if(compare)std::vector<int32_t>().swap(v.list);
        std::fprintf(stderr,"view168 rid=%ld card=%d lengths=%u lists=%u\n",
                     rid,c,expected*18*256,v.samples);
        v.samples=0;
        std::fprintf(stderr,"retained168 rid=%ld card=%d start=%d packs=%u reads=%u pages=%u gates=%u refs=%zu source=%zu\n",
            rid,c,first36(),v.t.sent,v.t.used,v.t.guards,v.gates,v.words,
#ifdef OWN_LAB_CAP183
            size_t(compare)*3*(pos/2)*640);
#else
            size_t(compare)*3*16384*640);
#endif
        std::vector<uint32_t>().swap(v.host);
        v.t=retained168::Track{};
        v.gates=0;v.words=0;
    }
    if(compare)std::vector<uint32_t>().swap(reference168);
}
