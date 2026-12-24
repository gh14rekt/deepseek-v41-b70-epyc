// Disjoint from cidxm: swap36 swaps its slot pointers between visits.
// Each writer publishes just its own 32 lists to a fixed arena. The next
// attention exchange on the same in-order queues precedes plane reuse.
static constexpr unsigned words147=256*512, slice147=32*512;
// Do not change index exchange offsets, payload or proof lengths.
static constexpr unsigned plane159=words147+(cap183::long_enabled?8192:0);
static constexpr unsigned extra147=words147+plane159+32;
unsigned base147=0;
struct alignas(64) Index147 {
    unsigned used[8]{}, fills=0, checks=0, sent=0, query=0;
} index147[TILES]{};
bool proof147() const { return request115==720 || request115==730; }
bool share147() const {
#ifdef OWN_LAB_CARRY148
    return true;
#else
    return proof147() || request115==750 || request115==760;
#endif
}
bool localq147() const {
#ifdef OWN_LAB_CARRY148
    return true;
#else
    return request115==730 || request115==760;
#endif
}
void setup147() {
    if(!base147 || base147%16 || size_t(base147)+2*words147>direct.words ||
       base147<base146+n146+plane146 || !o.idx_bc || o.idx_r || o.prompt_idx67!=2 ||
       o.idx_split || o.idx_dsplit || o.idx_filt || !o.idx_cand || o.idx_cand==2 ||
       ixr_on || o.xchgp8!=3 || o.dev_index_check || o.tp!=8 || !o.start70)
        throw std::runtime_error("index147 config");
    for(int c=0;c<8;c++) {
        index147[c]=Index147{};
        if(!qs[c].is_in_order())throw std::runtime_error("index147 queue");
        if(proof147())qs[c].memset(xarena[c]+base147+words147,0,words147*4).wait_and_throw();
    }
}
void lists147(int c, int32_t *dst) {
    auto &a=xp8[c];
    unsigned lo=slice147*c;
    if(!a.end || (base147<a.end && a.begin<base147+words147) ||
       xseq[c]==UINT32_MAX || pipe48[c].armed || ow146[c].armed ||
       direct.p[c][c]!=xarena[c])
        throw std::runtime_error("index147 sequence");
    uint32_t seq=++xseq[c];
    const tp8::XchgP8 x{unsigned(c),base147,words147,1,lo,lo+slice147,seq,unsigned(XSPIN),false};
#ifdef OWN_LAB_FLOW172
    flow172::note("@list",tp8::rotate147(qs[c],x,direct.p[c],xerr[c]));
#else
    tp8::rotate147(qs[c],x,direct.p[c],xerr[c]);
#endif
    ++a.rotations; a.begin=base147; a.end=base147+words147;
    a.last=seq; ++a.n; a.bytes+=7*slice147*4;
    ++stats[c].exchanges;
    ++index147[c].sent;
    const auto *src=reinterpret_cast<const int32_t*>(xarena[c]+base147);
    if(proof147()){
        auto *bad=reinterpret_cast<unsigned*>(xarena[c]+base147+words147);
        qs[c].parallel_for(sycl::range<1>(words147),[=](sycl::id<1> id){
            size_t i=id[0];
            bad[i]+=unsigned(src[i]!=dst[i]);
        });
        ++index147[c].checks;
    }
#ifdef OWN_LAB_FLOW172
    flow172::note("@restore",qs[c].memcpy(dst,src,words147*4));
#else
    qs[c].memcpy(dst,src,words147*4);
#endif
}
#ifdef OWN_LAB_SHARE261
// A native tile outside every prompt and verifier epoch. All ranks reach the
// same index layers in the same order, so the rendezvous numbers agree. The
// arena plane has no other user while lane195 is held.
void lists261(int c,unsigned rows,int32_t *dst) {
    auto &a=xp8[c];
    const unsigned n=rows/8*512;
    if(!partial170 || !lane195.limit || request115 || borrowed95.limit || span98.limit || !dst ||
       rows%8 || rows<96 || rows>256 || !base147 || base147%16 || o.xchgp8!=3 ||
       size_t(base147)+words147>direct.words || direct.p[c][c]!=xarena[c] || !qs[c].is_in_order() ||
       !a.end || (base147<a.end && a.begin<base147+words147) || xseq[c]==UINT32_MAX ||
       pipe48[c].armed || ow146[c].armed)
        throw std::runtime_error("261 list fence");
    const uint32_t seq=++xseq[c];
    tp8::lists261(qs[c],tp8::XchgP8{unsigned(c),base147,8*n,1,n*unsigned(c),n*unsigned(c)+n,seq,unsigned(XSPIN),false},
                  direct.p[c],xerr[c]);
    ++a.rotations; a.begin=base147; a.end=base147+words147;
    a.last=seq; ++a.n; a.bytes+=size_t(7)*n*4;
    ++stats[c].exchanges;
    qs[c].memcpy(dst,xarena[c]+base147,size_t(8)*n*sizeof(int32_t));
}
#endif
void end147(long rid) {
    if(rid==710){qs[0].wait_and_throw();save147();}
#ifdef OWN_LAB_SPAN171
    const unsigned blocks=blocks171();
#else
    const unsigned blocks=spans120()*16;
#endif
#ifdef OWN_LAB_CONE164
    const bool cut=Plan164::enabled(rid);
#else
    constexpr bool cut=false;
#endif
    for(int c=0;c<8;c++) {
        const auto &v=index147[c];
        unsigned count=0;
        for(int i=0;i<8;i++) {
            // cr=2 at L2/8/14, cr=1 at L20 and its four reuses.
#ifdef OWN_LAB_PUBLISH167
            if(deep167() && i==3) {
#ifdef OWN_LAB_CAP183
                if(v.used[i]!=16u-serve184::fills186(blocks))throw std::runtime_error("167 final L20 queries");
#else
                if(v.used[i]!=16)throw std::runtime_error("167 final L20 queries");
#endif
                count+=v.used[i];
                continue;
            }
#endif
            if(v.used[i]!=(cut && i>=4?16u
#ifdef OWN_LAB_BAND166
                -offset166(4*i+8)
#endif
                :blocks-(i<3?4:2)))throw std::runtime_error("index147 layer coverage");
            count+=v.used[i];
        }
        if(v.fills!=(cut?14u:22u)
#ifdef OWN_LAB_PUBLISH167
#ifdef OWN_LAB_CAP183
           -(deep167()?2u-serve184::fills186(blocks):0u)
#else
           -(deep167()?2u:0u)
#endif
#endif
            || v.sent!=(share147()?count:0) ||
           v.checks!=(proof147()?count:0) || v.query!=(localq147()?count:0))
            throw std::runtime_error("index147 incomplete");
        size_t delta=0;
        if(v.checks){
            std::vector<uint32_t> bad(words147);
            qs[c].memcpy(bad.data(),xarena[c]+base147+words147,words147*4).wait_and_throw();
            for(auto n:bad)delta+=n;
        }
        std::fprintf(stderr,"index147 rid=%ld card=%d long=%u fills=%u qsplit=%u gathers=%u bytes=%zu checks=%u mismatches=%zu\n",
            rid,c,count,v.fills,v.query,v.sent,size_t(v.sent)*7*slice147*4,v.checks,delta);
        if(delta)throw std::runtime_error("index147 list mismatch");
    }
}
// Only in the first, excluded 4K prime. Keep private binary fixtures in
// the local restricted output directory, never in the evidence report.
std::vector<uint8_t> sample147data[7];
void sample147(unsigned k,const void *p,size_t n) {
    auto &v=sample147data[k];
    if(!v.empty() || !p)throw std::runtime_error("invalid sample147");
    v.resize(n);
    qs[0].memcpy(v.data(),p,n);
}
void save147() {
#ifdef OWN_LAB_CARRY148
    std::ofstream out("/out/inputs148.bin",std::ios::binary);
#else
    std::ofstream out("/out/inputs147.bin",std::ios::binary);
#endif
    for(auto &v:sample147data) {
#ifdef OWN_LAB_CARRY148
        if(&v==sample147data+6)break;
#endif
        if(v.empty())throw std::runtime_error("incomplete sample147");
        out.write(reinterpret_cast<const char*>(v.data()),v.size());
        std::vector<uint8_t>().swap(v);
    }
    out.close();
    if(!out)throw std::runtime_error("saving sample147");
}
