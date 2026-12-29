#ifndef OWN_LAB_SLOTS157
#error token159 requires isolated slots157
#endif
#include "token159_plan.inc"
Token159 tokens159[TILES]{};
static constexpr size_t maskWords159=(cap183::long_enabled?cap183::logical:cap183::prefix)/4, badWords159=4096;
static_assert(maskWords159+block148+badWords159<=plane159);
static_assert(8*512<=words147);
// The prompt releases both 147 planes before borrow95. The first is for
// lists. The second isolates proof state from the reference path.
uint8_t *marks159(int c) {
    return reinterpret_cast<uint8_t*>(xarena[c]+base147+words147);
}
int32_t *blocks159(int c) {
    return reinterpret_cast<int32_t*>(xarena[c]+base147+words147+maskWords159);
}
unsigned *errors159(int c) {
    return reinterpret_cast<unsigned*>(xarena[c]+base147+words147+maskWords159+block148);
}
void begin159(long rid) {
    if(request115!=rid || !lab108() || !borrowed95.limit || span98.limit || active36 ||
       !base147 || base147%16 || size_t(base147)+words147+plane159>direct.words ||
       o.tp!=8 || !mt_small || o.xchgp8!=3 || !o.idx_bc || o.idx_r || o.idx_cand!=1 ||
       o.idx_split || o.idx_dsplit || o.idx_filt || o.idx_filt_bc || ixr_on || o.dev_index_check)
        throw std::runtime_error("159 verifier setup");
    for(int c=0;c<8;c++) {
        if(!qs[c].is_in_order() || direct.p[c][c]!=xarena[c])
            throw std::runtime_error("159 arena");
        tokens159[c]=Token159{};
    }
}
void lists159(int c, unsigned m, int L, int32_t *dst, const uint8_t *refMarks,
              const int32_t *refBlocks, unsigned rows) {
    auto &a=xp8[c];
    auto &v=tokens159[c];
    if(!a.end || (base147<a.end && a.begin<base147+words147) ||
       xseq[c]==UINT32_MAX || pipe48[c].armed || ow146[c].armed || !dst ||
       !m || m>8 || !rows || rows>(cap183::large(borrowed95.limit)?cap183::whole:cap183::lease))
        throw std::runtime_error("159 list fence");
    const bool owner=unsigned(c)<m;
    // Inactive ranks enter the very same rendezvous with zero rows,
    // a valid stride and a nonzero vector width. They never write a list.
    const unsigned lo=owner ? 512u*c : 0u;
    const uint32_t seq=++xseq[c];
    const tp8::XchgP8 x{unsigned(c),base147,512*m,unsigned(owner),lo,lo+512,seq,unsigned(XSPIN),false};
    tp8::submit(qs[c],x,direct.p[c],xerr[c]);
    a.begin=base147; a.end=base147+words147;
    a.last=seq; ++a.n; a.bytes+=owner ? 7*512*4 : 0;
    ++stats[c].exchanges;
    const auto *src=reinterpret_cast<const int32_t*>(xarena[c]+base147);
    if(Token159::proof(request115)) {
        auto *bad=errors159(c);
        auto *bl=blocks159(c);
        auto *mask=marks159(c);
        const bool compare=owner && L==20;
        qs[c].parallel_for(sycl::range<1>(badWords159),[=](sycl::id<1> id) {
            unsigned i=id[0], e=0;
            if(i<m*512)e+=src[i]!=dst[i];
            if(compare) {
                int n=refBlocks[0];
                if(i==0)e+=n<1 || n>2048 || n!=bl[0];
                if(i>=1 && i<=2048 && int(i)<=n)e+=refBlocks[i]!=bl[i];
                for(unsigned j=i;j<rows;j+=badWords159)e+=refMarks[j]!=mask[j];
            }
            bad[i]+=e;
        });
        v.checked+=m;
    }
    qs[c].memcpy(dst,src,512*m*sizeof(int32_t));
}
void end159(long rid) {
    for(int c=0;c<8;c++) {
        const auto &v=tokens159[c];
        unsigned count=0,local=0,measured=0;
        for(unsigned j=0;j<4;j++) {
            count+=v.rounds[j];
            measured+=v.rounds[j]*(2*j+2);
            if(unsigned(c)<2*j+2)local+=v.rounds[j];
        }
#ifdef OWN_LAB_CAP183
        if((count && !Token159::selected(rid)) || v.lists!=8*count || v.next || v.step ||
           v.owned!=8*local || v.writes!=local || v.reads!=4*local ||
           v.limited>v.reads || (serve184::current.tokens>=16384 && v.limited!=v.reads) ||
#else
        if((count!=0)!=Token159::selected(rid) || v.lists!=8*count || v.next ||
           v.owned!=8*local || v.writes!=local || v.reads!=4*local ||
           v.limited!=(rid==1010 ? 0u : v.reads) ||
#endif
           v.checked!=(Token159::proof(rid) ? 8*measured : 0))
            throw std::runtime_error("159 coverage");
        if(Token159::proof(rid)) {
            unsigned errors[badWords159];
            qs[c].memcpy(errors,errors159(c),sizeof errors).wait_and_throw();
            for(auto e:errors)if(e)throw std::runtime_error("159 reference mismatch");
        }
        std::fprintf(stderr,"token159 rid=%ld card=%d rounds=%u,%u,%u,%u lists=%u owned=%u writes=%u reads=%u limited=%u checks=%u bytes=%zu\n",
            rid,c,v.rounds[0],v.rounds[1],v.rounds[2],v.rounds[3],
            v.lists,v.owned,v.writes,v.reads,v.limited,v.checked,size_t(v.owned)*512*4*7);
    }
}
