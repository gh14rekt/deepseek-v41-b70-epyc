// Exclusive offline requests only. No prefix reuse between arithmetic modes.
// Fourth key tail layout, relative to prefix95 (384 MiB available).
// span98 ends below 233 MiB, cache95 ends below 240 MiB. Keep two guard pages.
static bool lab108() {
    const char *m=std::getenv("OWN_MODES108");
    return m && std::string(m)=="1214";
}
#ifdef OWN_LAB_BCS115
#include "bcs115.inc"
#endif
int depth108=0;
bool balanced108=false,coop108=false;
struct alignas(64) Counts108 {
    uint64_t dp=0,shared=0,wire=0,decode=0;
} count108[TILES];
static constexpr size_t offset108=256ull<<20;
static constexpr size_t bytes108=size_t(dpas42::NG)*8*dpas42::K*sizeof(uint32_t);
void arm108(long rid) {
    auto l=arena83.get(0);
    if(!lab108() || !enabled98() || !pooled83 || !safe76 || !arena83.holds(l) ||
       max_seq!=526336 || g.hd!=512 || l.begin || l.limit!=131072+kv83::Pool::page ||
       l.limit+kv83::Pool::page>prefix95 || parked98() || span98.limit || borrowed95.limit ||
       size98+2*page95>=offset108 || rows95(3)*cold_bytes+2*page95>=offset108 ||
       offset108+bytes108+3*page95>(max_seq-prefix95)*1024ull)
        throw std::runtime_error("108 exclusive scratch geometry");
    const char *path=std::getenv("OWN_EXACT108");
    if(!path || std::string(path).size()!=1 || *path<'0' || *path>'2')
        throw std::runtime_error("108 missing control");
    pair101=route104=*path!='0';
    tile106=*path=='2';
    int mode=rid%10;
    depth108=(mode==7?5:mode==8?7:0);
#ifdef OWN_LAB_BCS115
    if(mode || *path!='2') throw std::runtime_error("invalid L15 transport control");
#ifdef OWN_LAB_BCS116
    // Wider transport study. All five requests use the
    // residual FP32 prompt profile of 114. Decode stays unmodified.
    constexpr bool fp32wire111=true;
#else
    constexpr bool fp32wire111=false;
#endif
#elif defined(OWN_LAB_COMBO114)
    // Identical prompt-only residual DPAS. Vary only the XP_ACT wire format.
    if(rid<10 || rid>=50 || (mode!=9 && mode!=4) || *path!='2')
        throw std::runtime_error("unknown 114 request or control");
    const bool fp32wire111=mode==9;
#elif defined(OWN_LAB_WIRE111)
    // Exclusive residual DPAS prefill with the original float exchange.
    if(rid!=19 && rid!=29 && rid!=39 && rid!=49)
        throw std::runtime_error("unknown 111 request");
    constexpr bool fp32wire111=true;
#else
    if(mode>8)throw std::runtime_error("unknown 108 mode");
    constexpr bool fp32wire111=false;
#endif
    balanced108=mode==5;
    coop108=mode==6;
    o.q4_dpas42=o.down85=(fp32wire111 || mode==1 || mode==4 || mode==5);
    o.wire85=(mode==2 || mode==4 || mode==5);
    o.shared_mode56=(fp32wire111 || mode==3 || mode==4 || mode==5 || mode==6)?2:0;
#ifdef OWN_LAB_BCS115
    arm115(rid);
#endif
    for(int c=0;c<8;++c){
        if(!keys83[c][3] || scratch42[c] || error42[c] || !qs[c].is_in_order() ||
           !packed_off85 || !input56[c] || !panel56[c])throw std::runtime_error("108 stale buffer");
        auto p=reinterpret_cast<uint8_t*>(keys83[c][3])+prefix95*1024ull+offset108+page95;
        if(reinterpret_cast<uintptr_t>(p)%page95)throw std::runtime_error("108 alignment");
        scratch42[c]=reinterpret_cast<sycl::half*>(p);
        error42[c]=reinterpret_cast<unsigned*>(p+bytes108+page95);
        qs[c].memset(p-page95,0xa7,page95);
        qs[c].memset(p+bytes108,0x39,page95);
        qs[c].memset(error42[c],0,sizeof(unsigned));
        auto &v=stats[c];
        count108[c]={v.dp42,v.shared56_calls,v.wire85,0};
    }
}
void snapshot108(long rid,const char *phase) {
    if(!std::strcmp(phase,"start"))return;
    bool end=!std::strcmp(phase,"end");
    if(!end){
#ifdef OWN_LAB_BCS115
        finish115(rid);
#endif
        auto v=logits76();
        auto name=std::string("/out/final-")+std::to_string(rid)+".f32";
        std::ofstream out(name,std::ios::binary);
        out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(float));
        out.close();
        if(!out)throw std::runtime_error("108 prompt logits write failed");
    }
    for(int c=0;c<8;++c){
        auto p=reinterpret_cast<uint8_t*>(scratch42[c]);
        if(!p || !error42[c])throw std::runtime_error("missing scratch108");
        unsigned bad=0;
        uint8_t left[page95],right[page95];
        qs[c].memcpy(left,p-page95,page95).wait_and_throw();
        qs[c].memcpy(right,p+bytes108,page95).wait_and_throw();
        qs[c].memcpy(&bad,error42[c],sizeof(bad)).wait_and_throw();
        if(bad)throw std::runtime_error("108 invalid activation or index");
        for(size_t j=0;j<page95;++j)if(left[j]!=0xa7 || right[j]!=0x39)
            throw std::runtime_error("108 guard damaged");
        auto &v=stats[c];
        auto &h=count108[c];
        std::fprintf(stderr,"modes108 rid=%ld phase=%s card=%d routed=%zu wire=%zu shared=%zu decode=%zu coop=%d guards=2 bad=0\n",
            rid,phase,c,size_t(v.dp42-h.dp),size_t(v.wire85-h.wire),size_t(v.shared56_calls-h.shared),size_t(h.decode),int(coop108));
        if(end){scratch42[c]=nullptr;error42[c]=nullptr;}
    }
}
