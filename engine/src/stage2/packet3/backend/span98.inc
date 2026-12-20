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
#ifdef OWN_LAB_SLOTS157
#include "slots157.inc"
static constexpr int firstSlot98=1;
#else
static constexpr int firstSlot98=8;
uint8_t *base98(int c) {
    if(!pooled83 || max_seq!=526336 || g.hd!=512 || c<0 || c>=8 || !keys83[c][3] ||
       !arena83.holds(span98) || span98.begin || span98.limit+kv83::Pool::page>prefix95 ||
       size98+2*page95>(cap183::physical-prefix95)*1024ull)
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
#endif
public:
bool parked98() const {
    for(unsigned u=1;u<4;++u)if(arena83.get(u).limit)return true;
    return false;
}
void begin98(long rid) {
#ifdef OWN_LAB_SLOTS157
    auto start157=std::chrono::steady_clock::now();
#endif
    auto l=arena83.get(0);
    if(!o.pipe48 || !o.pipe49 || !o.start70 || !o.mixed72 || !enabled98() || !safe76 || !cache93 || !fast_engram() || !o.cache63_on || !partial86 ||
#ifdef OWN_LAB_PROFILE141
#ifdef OWN_LAB_CAP183
       bound76 || l.begin || l.limit!=serve184::active(serve184::fast).capacity+kv83::Pool::page || l.owner || span98.limit ||
#else
       bound76 || l.begin || l.limit!=132096+kv83::Pool::page || l.owner || span98.limit ||
#endif
#else
       bound76 || l.begin || l.limit!=131072+kv83::Pool::page || l.owner || span98.limit ||
#endif
       mtba_n()!=264 || mtb_n()!=256 || g.h!=5120 || sizeof(act_t)!=4)
        throw std::runtime_error("span98 reservation");
    for(unsigned u=1;u<4;++u)if(arena83.get(u).limit)throw std::runtime_error("span98 parked lease");
#ifdef OWN_LAB_SLOTS157
    if(borrowed95.limit || !lab108() || !pooled83 || !arena83.holds(l))
        throw std::runtime_error("157 invalid ownership");
#endif
    span98=l;
#ifdef OWN_LAB_SLOTS157
    for(int c=0;c<8;++c){
        cleared157(c);
        if(!saved98[c].empty() || !before157[c].empty())throw std::runtime_error("157 outstanding prompt");
        before157[c]=native157(c);
    }
    boundary157(true);
#else
    fence98(true);
#endif
    for(int c=0;c<8;++c)for(int s=firstSlot98;s<16;++s){
        auto &v=carry36[c][s-1];
        auto &b=un37[c].slots[s];
        if(v.stream || b.xn)throw std::runtime_error("span98 stale slot");
#ifdef OWN_LAB_SLOTS157
        auto p=slot157(c,s);
#else
        auto p=base98(c)+(s-8)*stride98;
#endif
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
#ifdef OWN_LAB_SLOTS157
    std::fprintf(stderr,"begin98 rid=%ld gen=%llu bytes=%zu\n",rid,(unsigned long long)l.generation,15*stride98);
    startNs157=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start157).count();
    std::fprintf(stderr,"slots157 rid=%ld removed=%zu slots=15 stripes=%s ranks=8\n",rid,reclaimed157,extended157()?"2/2/2/8/1":"3/4/8");
#else
    std::fprintf(stderr,"begin98 rid=%ld gen=%llu bytes=%zu\n",rid,(unsigned long long)l.generation,size98);
#endif
}
void end98(long rid) {
#ifdef OWN_LAB_SLOTS157
    auto start157=std::chrono::steady_clock::now();
#endif
    if(!span98.limit)return;
    for(auto *queues:{&qs,&upqs,&xqs,&cqs,&pfq})
        for(auto &q:*queues)q.wait_and_throw();
#ifdef OWN_LAB_SLOTS157
    boundary157(false);
#else
    fence98(false);
#endif
    for(int c=0;c<8;++c){
        auto &u=un37[c];
        if(saved98[c]!=pointers98(c))throw std::runtime_error("span98 unpaired swap");
        saved98[c].clear();
#ifdef OWN_LAB_SLOTS157
        if(before157[c]!=native157(c))throw std::runtime_error("157 native pointer not restored");
        before157[c].clear();
#else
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
#endif
        if(u.bound || u.live || u.next)throw std::runtime_error("span98 live union");
        for(int s=firstSlot98;s<16;++s){
            auto &v=carry36[c][s-1];
#ifdef OWN_LAB_SLOTS157
            if(reinterpret_cast<uint8_t*>(v.stream)!=slot157(c,s))
#else
            if(reinterpret_cast<uint8_t*>(v.stream)!=base98(c)+(s-8)*stride98)
#endif
                throw std::runtime_error("span98 stream still bound");
            v={};
            u.slots[s]={};
        }
#ifdef OWN_LAB_SLOTS157
        cleared157(c);
#endif
    }
#ifdef OWN_LAB_SLOTS157
    auto ns157=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start157).count();
    std::fprintf(stderr,"timing157 rid=%ld acquire_ns=%lld release_ns=%lld\n",rid,startNs157,(long long)ns157);
    std::fprintf(stderr,"end98 rid=%ld gen=%llu guards=144 restored=8 cleared=120\n",rid,(unsigned long long)span98.generation);
#else
    std::fprintf(stderr,"end98 rid=%ld gen=%llu guards=72\n",rid,(unsigned long long)span98.generation);
#endif
    o.q4_span46=8;
    span98={};
}
private:
