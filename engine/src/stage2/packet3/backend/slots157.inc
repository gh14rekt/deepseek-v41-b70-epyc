// Exclusive prompt scratch. Keep the 8-slot stripe at its original address in
// tail 3. Tails 1 and 2 can hold the remaining 3 and 4 slots respectively.
// Tail 0, index tails, native slot 0 and DPAS are never used as slot storage.
#if !defined(OWN_LAB_PROFILE141) || !defined(OWN_LAB_SCRATCH154) || !defined(OWN_LAB_KEEP150)
#error slots157 requires the 1214 private lab layout
#endif
static constexpr size_t reclaimed157=7ull*(264*(5120*5+4+30)+5*512*256)*4;
static constexpr int first157(int j) { return j==1?1:j==2?4:8; }
static constexpr int count157(int j) { return j==1?3:j==2?4:8; }
static constexpr int tail157(int s) { return s<4?1:s<8?2:3; }
static constexpr size_t width157(int j) { return j==3?1024:512; }
long long startNs157=0;
std::vector<const void*> before157[TILES];
uint8_t *base157(int c, int j) {
    if(j<1 || j>3 || c<0 || c>=8 || !pooled83 || max_seq!=526336 || g.hd!=512 ||
       !arena83.holds(span98) || span98.begin || span98.limit+kv83::Pool::page>prefix95 ||
       !keys83[c][j] || count157(j)*stride98+2*page95>(cap183::physical-prefix95)*width157(j) ||
       (j==3 && count157(j)*stride98+2*page95>=offset108))
        throw std::runtime_error("157 key tail extent");
    auto p=reinterpret_cast<uint8_t*>(keys83[c][j])+prefix95*width157(j)+page95;
    if(reinterpret_cast<uintptr_t>(p)%page95)throw std::runtime_error("157 alignment");
    return p;
}
uint8_t *slot157(int c,int s) {
    if(s<1 || s>=16) throw std::runtime_error("157 slot index");
    int j=tail157(s);
    return base157(c,j)+(s-first157(j))*stride98;
}
void boundary157(bool init) {
    if(!safe76 || active36 || packed78 || mt_n || mt_heads || pend_state || borrowed95.limit ||
       bound76 || parked98() || span98.owner || !arena83.holds(span98) || !lab108())
        throw std::runtime_error("157 overlapping phases");
    guard83(span98,false);
    for(int c=0;c<8;++c){
        auto &v=copy115[c];
        if(v.issued!=v.joined || (init && v.issued))throw std::runtime_error("157 active exchange");
        if(v.copy)check115(zeCommandListHostSynchronize(v.copy,5000000000ull),"157 exchange drain");
        for(int j=1;j<=3;++j) {
            auto p=base157(c,j);
            if(init)qs[c].memset(p,0,count157(j)*stride98);
            for(int i=0;i<=count157(j);++i){
                auto q=p+stride98*i-page95;
                const auto tag=uint8_t(31*span98.generation+c*23+j*7+i);
                if(init)qs[c].memset(q,tag,page95);
                else {
                    uint8_t bytes[page95];
                    qs[c].memcpy(bytes,q,page95).wait_and_throw();
                    for(auto x:bytes)if(x!=tag)throw std::runtime_error("157 guard");
                }
            }
        }
    }
    for(int c=0;c<8;++c)qs[c].wait_and_throw();
}
// Native pointers must be individually identical on release. Check the
// complete key tails, not just the payload used by the prompt slots.
std::vector<const void*> native157(int c){
    auto &u=un37[c];
    auto &b=u.slots[0];
    // The keep pointer is lazy on first entry. The first visit saves the
    // native stream, and every visit must restore it before release.
    if(!streams[c] || (streams_keep[c] && streams_keep[c]!=streams[c]))
        throw std::runtime_error("157 native stream");
    std::vector<const void*> out{strm[c],streams[c],blm[c],b.xn,b.prob,b.pre,b.post,b.comb,u.saved_ids};
    for(int k=0;k<8;++k)out.push_back(cidxm[c][k]);
    for(auto edge:scratch154[c].edge)out.push_back(edge);
    for(auto &t:scm[c])out.insert(out.end(),{t.cur_pre,t.xn,t.prob,t.post_f,t.pre_f,t.comb_f,t.ids,t.score,t.cand});
    for(int j=0;j<4;++j){
        auto start=reinterpret_cast<uintptr_t>(keys83[c][j])+prefix95*width157(j);
        for(auto p:out)if(reinterpret_cast<uintptr_t>(p)-start < (cap183::physical-prefix95)*width157(j))
            throw std::runtime_error("157 native tail alias");
    }
    return out;
}
void cleared157(int c) {
    for(auto &s:carry36[c]){
        if(s.stream || s.mix)throw std::runtime_error("157 stale carry");
        for(auto ix:s.index)if(ix)throw std::runtime_error("157 stale list");
    }
    for(int s=1;s<16;++s){
        auto &b=un37[c].slots[s];
        if(b.xn || b.prob || b.pre || b.post || b.comb)throw std::runtime_error("157 stale union");
    }
}
