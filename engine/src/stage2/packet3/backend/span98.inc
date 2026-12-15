// Extra prompt slots live only between book87 and the last drained prompt block.
// Reuse the fourth key tail, never any part of the current lease or its guard.
// Rebind C32 only after unmapping the prompt scratch.
private:
kv83::Lease span98{};
static constexpr size_t stride98=29ull*1024*1024;
static constexpr size_t size98=8*stride98;
std::vector<const void*> saved98[TILES];
std::vector<const void*> pointers98(int c) {
    std::vector<const void*> v;
    for(auto &slot:carry36[c]){
        v.push_back(slot.stream);v.push_back(slot.mix);
        for(auto ix:slot.index)v.push_back(ix);
    }
    for(auto &slot:un37[c].slots){
        v.push_back(slot.xn);v.push_back(slot.prob);v.push_back(slot.pre);
        v.push_back(slot.post);v.push_back(slot.comb);
    }
    return v;
}
bool enabled98() const {
    auto mode=std::getenv("OWN_CACHE93");
    return mode && !std::strcmp(mode,"lab") && std::getenv("OWN_SPAN98");
}
uint8_t *base98(int c) {
    if(!pooled83 || max_seq!=526336 || g.hd!=512 || c<0 || c>=8 || !keys83[c][3] ||
       !arena83.holds(span98) || span98.begin || span98.limit+kv83::Pool::page>prefix95 ||
       size98+2*page95>(max_seq-prefix95)*1024ull)
        throw std::runtime_error("span98 extent");
    auto p=reinterpret_cast<uint8_t*>(keys83[c][3])+prefix95*1024+page95;
    if(reinterpret_cast<uintptr_t>(p)%page95)throw std::runtime_error("span98 alignment");
    return p;
}
void fence98(bool init) {
    if(!safe76 || active36 || packed78 || mt_n || mt_heads || pend_state || borrowed95.limit)
        throw std::runtime_error("span98 unsafe boundary");
    guard83(span98,false);
    for(int c=0;c<8;++c){
        auto p=base98(c);
        auto tag=uint8_t(31*span98.generation+c);
        if(init)qs[c].memset(p,0,size98);
        for(int i=0;i<=8;++i){
            auto q=p+stride98*i-page95;
            if(init)qs[c].memset(q,tag,page95);
            else {
                uint8_t bytes[page95];
                qs[c].memcpy(bytes,q,page95).wait_and_throw();
                for(auto v:bytes)if(v!=tag)throw std::runtime_error("span98 guard");
            }
        }
    }
    for(int c=0;c<8;++c)qs[c].wait_and_throw();
}
public:
bool parked98() const {
    for(unsigned u=1;u<4;++u)if(arena83.get(u).limit)return true;
    return false;
}
void begin98(long rid) {
    auto l=arena83.get(0);
    if(!o.pipe48 || !o.pipe49 || !o.start70 || !o.mixed72 || !enabled98() || !safe76 || !cache93 || !fast_engram() || !o.cache63_on || !partial86 ||
       bound76 || l.begin || l.limit!=131072+kv83::Pool::page || l.owner || span98.limit ||
       mtba_n()!=264 || mtb_n()!=256 || g.h!=5120 || sizeof(act_t)!=4)
        throw std::runtime_error("span98 reservation");
    for(unsigned u=1;u<4;++u)if(arena83.get(u).limit)throw std::runtime_error("span98 parked lease");
    span98=l;
    fence98(true);
    for(int c=0;c<8;++c)for(int s=8;s<16;++s){
        auto &v=carry36[c][s-1];
        auto &b=un37[c].slots[s];
        if(v.stream || b.xn)throw std::runtime_error("span98 stale slot");
        auto p=base98(c)+(s-8)*stride98;
        auto end=p+stride98-page95;
        auto take=[&](auto &dst,size_t n){
            p+=(page95-reinterpret_cast<uintptr_t>(p)%page95)%page95;
            if(p>end || n>(size_t(end-p)/sizeof(*dst)))throw std::runtime_error("span98 overflow");
            dst=reinterpret_cast<std::remove_reference_t<decltype(dst)>>(p);
            p+=n*sizeof(*dst);
        };
        take(v.stream,264*4*5120);
        take(v.mix,264*4);
        for(auto &ix:v.index)take(ix,512*256);
        take(b.xn,264*5120);
        take(b.prob,264*6);
        take(b.pre,264*4);
        take(b.post,264*4);
        take(b.comb,264*16);
    }
    for(int c=0;c<8;++c)saved98[c]=pointers98(c);
    std::fprintf(stderr,"begin98 rid=%ld gen=%llu bytes=%zu\n",rid,(unsigned long long)l.generation,size98);
}
void end98(long rid) {
    if(!span98.limit)return;
    for(auto *queues:{&qs,&upqs,&xqs,&cqs,&pfq})
        for(auto &q:*queues)q.wait_and_throw();
    fence98(false);
    for(int c=0;c<8;++c){
        auto &u=un37[c];
        if(saved98[c]!=pointers98(c))throw std::runtime_error("span98 unpaired swap");
        saved98[c].clear();
        auto check=[&](const void *ptr){
            auto off=reinterpret_cast<uintptr_t>(ptr)-reinterpret_cast<uintptr_t>(base98(c));
            if(off<size98)throw std::runtime_error("span98 scratch alias");
        };
        check(strm[c]);check(streams[c]);check(streams_keep[c]);
        for(int j=0;j<8;++j)check(cidxm[c][j]);
        for(auto &b:scm[c]){
            check(b.cur_pre);check(b.xn);check(b.prob);check(b.post_f);
            check(b.pre_f);check(b.comb_f);
        }
        if(u.bound || u.live || u.next)throw std::runtime_error("span98 live union");
        for(int s=8;s<16;++s){
            auto &v=carry36[c][s-1];
            if(reinterpret_cast<uint8_t*>(v.stream)!=base98(c)+(s-8)*stride98)
                throw std::runtime_error("span98 stream still bound");
            v={};
            u.slots[s]={};
        }
    }
    std::fprintf(stderr,"end98 rid=%ld gen=%llu guards=72\n",rid,(unsigned long long)span98.generation);
    o.q4_span46=8;
    span98={};
}
private:
