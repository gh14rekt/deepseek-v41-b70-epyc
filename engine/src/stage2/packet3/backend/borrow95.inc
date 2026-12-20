// Exclusive lab only. No holes, indexes or parked leases are borrowed.
#ifdef OWN_LAB_CAP183
// The reserved prefix positions include all four 512-position allowances.
private:
static constexpr size_t prefix95=cap183::prefix, page95=4096;
#ifdef OWN_LAB_BORROW217
// Nonzero only between the final verified suffix row and release of a
// transient solo verifier. Never advertise a synthetic prefill schedule.
unsigned cap217=0;
bool width217=false;
#endif
#ifdef OWN_LAB_PROFILE141
unsigned cache_lease95() const {
#ifdef OWN_LAB_BORROW217
    if(cap217)return cap217;
#endif
    return serve184::active(serve184::fast).capacity;
}
#endif
#else
// The first 133120 positions include all four 512-position allowances.
private:
static constexpr size_t prefix95=133120, page95=4096;
#endif
#ifdef OWN_LAB_CACHE163
#include "memory163.inc"
#endif
#ifdef OWN_LAB_PROFILE141
static_assert(132096+2*kv83::Pool::page<=prefix95);
#endif
static constexpr unsigned rows95(unsigned j) { return j==3?320:256; }
uint8_t *base95(int c,unsigned j) {
    static_assert(cold_bytes==783360 && (32*cold_bytes)%page95==0);
    static_assert(q4fixed::Plan::keep+cache62::max_slots+32<=q4fixed::Plan::total);
    if(c<0 || c>=8 || j>=4 || g.hd!=512 || max_seq!=526336 || !pooled83 ||
       !arena83.holds(borrowed95) || borrowed95.begin ||
       borrowed95.limit+kv83::Pool::page>prefix95 || !keys83[c][j])
        throw std::runtime_error("cache95 stale lease");
    const size_t width=j==3?1024:512;
    auto *p=reinterpret_cast<uint8_t *>(keys83[c][j])+prefix95*width+page95;
    if(reinterpret_cast<uintptr_t>(p)%16 || rows95(j)*cold_bytes+2*page95>(cap183::physical-prefix95)*width)
        throw std::runtime_error("cache95 extent");
    return p;
}
uint8_t *tail95(int c,unsigned j,unsigned row) {
    if(j>=4 || row%32 || row>rows95(j)-32 || !decode62[c].ready)
        throw std::runtime_error("cache95 row");
    return base95(c,j)+row*cold_bytes;
}
void guard95(bool fill) {
    if(!safe76 || active36 || packed78 || mt_n || mt_heads || pend_state)
        throw std::runtime_error("cache95 undrained");
    guard83(borrowed95,false);
#ifdef OWN_LAB_CACHE163
    if(cache163_active()){guard163(fill);return;}
#endif
    for(int c=0;c<8;++c)for(unsigned j=0;j<4;++j) {
        auto p=base95(c,j);
        const uint8_t pattern=uint8_t(17*borrowed95.generation+4*c+j);
        for(auto *q:{p-page95,p+rows95(j)*cold_bytes}) {
            if(fill)qs[c].memset(q,pattern,page95).wait_and_throw();
            else {
                uint8_t bytes[page95];
                qs[c].memcpy(bytes,q,page95).wait_and_throw();
                for(auto x:bytes)if(x!=pattern)throw std::runtime_error("cache95 guard mismatch");
            }
        }
    }
}
public:
void borrow95(long rid) {
    const auto l=arena83.get(0);
#ifdef OWN_LAB_C16_236
    if(!idle236())throw std::runtime_error("236 block held at borrow");
#endif
    if(span98.limit || !safe76 || !cache93 || !fast_engram() || !o.cache63_on || !partial86 || borrowed95.limit ||
#ifdef OWN_LAB_PROFILE141
#ifdef OWN_LAB_CAP183
       bound76 || l.begin || l.limit!=cache_lease95()+kv83::Pool::page || l.owner)
#else
       bound76 || l.begin || l.limit!=132096+kv83::Pool::page || l.owner)
#endif
#else
       bound76 || l.begin || l.limit!=131072+kv83::Pool::page || l.owner)
#endif
        throw std::runtime_error("cache95 bad reservation");
    for(unsigned u=1;u<4;++u)if(arena83.get(u).limit)throw std::runtime_error("cache95 parked lease");
    for(int c=0;c<8;++c)if(decode62[c].ready)throw std::runtime_error("cache95 stale layout");
#ifdef OWN_LAB_SLOTS157
    for(int c=0;c<8;++c)cleared157(c);
#endif
    borrowed95=l;
#ifdef OWN_LAB_LONG215
    if(long215() && !cache163_active())throw std::runtime_error("215 verifier needs the long layout");
#endif
#ifdef OWN_LAB_CACHE163
    for(auto &s:count163)s=Stats163{};
#endif
    guard95(true);
#ifdef OWN_LAB_TOKEN159
    begin159(rid);
#ifdef OWN_LAB_MHC162
    begin162(rid);
#endif
#endif
#ifdef OWN_LAB_CACHE163
    std::fprintf(stderr,"borrow95 rid=%ld gen=%llu cap=%u\n",rid,(unsigned long long)l.generation,cache_mode());
#else
    std::fprintf(stderr,"borrow95 rid=%ld gen=%llu cap=32\n",rid,(unsigned long long)l.generation);
#endif
}
void retire95(long rid) {
    if(!borrowed95.limit)return; // cancellation before prompt completion
    // drain76 already joined the submitters and flushed deferred commits.
    // No DownRoute survives a joined step. Recheck all queues before reuse.
    if(!safe76)throw std::runtime_error("cache95 busy");
    for(auto *queues:{&qs,&upqs,&xqs,&cqs,&pfq})
        for(auto &q:*queues)q.wait_and_throw();
    guard95(false);
#ifdef OWN_LAB_RESIDENT153
    counters153(rid);
#ifdef OWN_LAB_TOKEN159
    end159(rid);
#ifdef OWN_LAB_MHC162
    end162(rid);
#endif
#endif
#endif
    for(int c=0;c<8;++c)switch62(c,false);
#ifdef OWN_LAB_CACHE163
    audit163(rid);
    std::fprintf(stderr,"retire95 rid=%ld gen=%llu guards=%d reset=8\n",rid,(unsigned long long)borrowed95.generation,cache163_active()?144:64);
#else
    std::fprintf(stderr,"retire95 rid=%ld gen=%llu guards=64 reset=8\n",rid,(unsigned long long)borrowed95.generation);
#endif
    borrowed95={};
}
private:
