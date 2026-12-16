// Prompt-only ownership on TP8. Receiver layout matches HcPostPrePMG.
// Attention is consumed within a producer visit. FFN must survive all 16
// producer visits until the corresponding X3 and post in the consumer.
struct alignas(64) Owner146 {
    uint32_t armed=0, normal=0, reused=0, dot[2]{}, finished[2]{}, sent[2]{}, post[2]{};
    uint32_t checks=0, copy=0;
} ow146[TILES]{};
static constexpr unsigned plane146=256*24, n146=17*plane146;
static constexpr unsigned extra146=n146+plane146+32;
unsigned base146=0;
bool active146() const { return active36 && !mt_heads && !dr_step && mt_n==256; }
bool full146() const {
#ifdef OWN_LAB_INDEX147
    return true; // all indexer comparisons use the same full mHC ownership
#else
    return request115==620 || request115==670;
#endif
}
bool owned146(bool ff) const {
    return active146() && (full146() || (request115==660 && (!ff || !range36.pass)));
}
bool reuse146() const { return active146() && (request115==630 || request115==650 || request115==660); }
unsigned off146(bool ff) const {
    if(!base146 || range36.slot<0 || range36.slot>=16)throw std::runtime_error("owner slot");
#ifdef OWN_LAB_X1173
    if(!ff && phase173.half)return mix173(range36.slot);
#endif
    return base146+(ff?1u+unsigned(range36.slot):0u)*plane146;
}
void arm146(int c,bool ff) {
    if(!owned146(ff))return;
    if(ow146[c].armed)throw std::runtime_error("146 duplicate carrier");
    ow146[c].armed=off146(ff);
}
void setup146(long rid) {
    if(!base146 || base146%16 || o.tp!=8 || o.wire85 || o.mt_dsplit || o.prt || o.idx_split ||
        !o.start70 || o.start110 || !o.pipe48 || !o.pipe49 ||
        mt_skdots!=8 || mt_sknorm_max>=256 || mt_rfuse || !mt_small || !safe76 || !use115)
        throw std::runtime_error("146 config");
    for(int c=0;c<8;++c){
        ow146[c]=Owner146{};
        if(rid==620)qs[c].memset(xarena[c]+base146+n146,0,plane146*sizeof(float)).wait_and_throw();
    }
}
// In the excluded proof request b.d25 also receives a full ordinary-dot
// replay and the original finish writes the original per-slot planes. Each
// rank compares all 256 tokens AFTER the real carrier, before consumption.
void verify146(int c, const float *got, const float *pre, const float *post, const float *comb) {
    if(request115!=620)return;
    auto err=reinterpret_cast<unsigned*>(xarena[c]+base146+n146);
    qs[c].parallel_for(sycl::range<1>(plane146),[=](sycl::id<1> id){
        auto i=id[0];
        auto ref=i<1024?pre[i]:(i<2048?post[i-1024]:comb[i-2048]);
        err[i]|=sycl::bit_cast<unsigned>(ref)^sycl::bit_cast<unsigned>(got[i]);
    });
    ++ow146[c].checks;
}
void end146(long rid) {
    const unsigned layers=spans120()*16;
#ifdef OWN_LAB_SKIP161
    const unsigned a=full161(),f=a;
#ifdef OWN_LAB_SPAN171
    const unsigned extra=grid171().totalLinks(spans120(),first36(),deep167());
#else
    const unsigned extra=15*((40-first36())*spans120()-dropped161())
#ifdef OWN_LAB_BAND166
        -lost166(40)-15*layers167(spans120())
#endif
        ;
#endif
#else
    const unsigned a=(full146()||rid==660)?40*layers:0;
    const unsigned f=full146()?40*layers:rid==660?15*layers:0;
    const unsigned extra=full146()?25*15*spans120():0;
#endif
    const unsigned r=(rid==630||rid==650||rid==660)?80*layers-a-f:0;
    for(int c=0;c<8;++c) {
        auto &v=ow146[c];
        for(unsigned j=0;j<2;++j){
            unsigned n=j?f:a;
            if(v.dot[j]!=n || v.finished[j]!=n || v.sent[j]!=n || v.post[j]!=n)
                throw std::runtime_error("146 missing stage");
        }
#ifdef OWN_LAB_SKIP161
        if(v.armed || v.normal+r+a+f!=2*full161() || v.reused!=r || v.copy!=extra ||
#else
        if(v.armed || v.normal+r+a+f!=80*layers || v.reused!=r || v.copy!=extra ||
#endif
           v.checks!=(rid==620?a+f:0))throw std::runtime_error("146 coverage");
        if(v.checks){
            std::vector<uint32_t> err(plane146);
            qs[c].memcpy(err.data(),xarena[c]+base146+n146,plane146*sizeof(float)).wait_and_throw();
            if(std::any_of(err.begin(),err.end(),[](auto n){return n!=0;}))
                throw std::runtime_error("146 mismatch after gather");
        }
        std::fprintf(stderr,"owner146 rid=%ld card=%d normal=%u reused=%u attn=%u ffn=%u bcs=%u checks=%u transfer=%zu\n",
            rid,c,v.normal,v.reused,a,f,v.copy,v.checks,size_t(a+f)*7*32*96);
    }
}
