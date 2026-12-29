// Only one exclusive, fixed-length 1214 lease with the original 95
// reservation. The mixed arm never writes the 108 DPAS interval.
bool cache163_active() const {
#ifdef OWN_LAB_MATRIX165
    return borrowed95.limit && matrix165::accelerated(request115);
#else
    return borrowed95.limit && (request115==1070 || request115==1040 || request115==1050);
#endif
}
#ifdef OWN_LAB_RETENTION174
bool replace174() const {
#ifdef OWN_LAB_JOINT182
#ifdef OWN_LAB_CAP183
    #ifdef OWN_LAB_CAP183
    if(request115==1090)return true; // match the verifier, vary only prefill
#endif
#endif
    return request115!=1080 && matrix165::candidate177(request115);
#elif defined(OWN_LAB_X2178)
    if(request115==1030)return true;
#endif
    return request115==1040 || request115==1050 || request115==1100 || request115==1110;
}
#endif
struct alignas(64) Stats163 {
#ifdef OWN_LAB_CAP183
    unsigned bypass184[18]{};
#endif
#ifdef OWN_LAB_RETENTION174
    retention174::History history[18];
#endif
#ifdef OWN_LAB_FLOW172
    retention174::Shadow shadow;
#endif
    size_t steps[2]{},lookup[2]{},miss[2]{},high[2]{};
} count163[TILES]{};
bool long215() const { return cap183::large(borrowed95.limit); }
unsigned rows215(unsigned pool) const {
    return long215()?cache215::rows(pool):cache163::rows(pool);
}
uint8_t *base163(int c,unsigned pool) {
    const auto start_pos=cap183::scratch_start(borrowed95.limit);
    const auto dpas=offset215(borrowed95.limit);
    static_assert(cache62::max_capacity==40 && (cold_bytes*4)%page95==0);
    static_assert(150+cache62::max_slots+cache62::max_capacity<=q4fixed::Plan::total);
    static_assert(cold_bytes==783360);
    if(!cache163_active() || c<0 || c>=8 || pool<3 || pool>=(long215()?7:12) || g.hd!=512 || max_seq!=526336 ||
       !pooled83 || !arena83.holds(borrowed95) || borrowed95.owner || borrowed95.begin ||
       borrowed95.limit+kv83::Pool::page>start_pos || span98.limit || active36 || packed78)
        throw std::runtime_error("163 stale lease");
    const bool index=pool>=8;
    const unsigned j=index?pool-8:pool==7?3:pool-3;
    auto *src=index?indexes83[c][j]:keys83[c][j];
    const size_t width=(j==3?2u:1u)*(index?128u:512u);
    const size_t start=pool==7?offset108+bytes108+3*page95:0;
    const size_t stop=pool==6?dpas:(size_t(cap183::mirror_end(j,index))-start_pos)*width;
    if(!src || (index && src!=ik_mirror[c][j]) || (!index && src!=ckv_mirror[c][j]) ||
       start+rows215(pool)*cold_bytes+2*page95>stop)
        throw std::runtime_error("163 tail bounds");
    auto *origin=reinterpret_cast<uint8_t*>(src)+start_pos*width;
    if(pool==7 && (origin+offset108+page95!=reinterpret_cast<uint8_t*>(scratch42[c]) ||
                    origin+start-page95!=reinterpret_cast<uint8_t*>(error42[c])))
        throw std::runtime_error("163 DPAS boundary");
    auto *p=origin+start+page95;
    if(reinterpret_cast<uintptr_t>(p)%page95)throw std::runtime_error("163 alignment");
    return p;
}
void guard163(bool fill) {
    if(!cache163_active() || parked98() || bound76 || !safe76 || active36 || packed78 ||
#ifdef OWN_LAB_CAP183
       mt_n || mt_heads || pend_state || span98.limit || borrowed95.limit!=cache_lease95()+kv83::Pool::page)
#else
       mt_n || mt_heads || pend_state || span98.limit || borrowed95.limit!=132096+kv83::Pool::page)
#endif
        throw std::runtime_error("163 dirty boundary");
    for(int c=0;c<8;c++) {

        for(unsigned pool=3;pool<(long215()?7:12);pool++){
            auto *p=base163(c,pool);
            const uint8_t tag=uint8_t(107*borrowed95.generation+9*c+pool);
            for(auto *q:{p-page95,p+rows215(pool)*cold_bytes}){
                if(fill)qs[c].memset(q,tag,page95).wait_and_throw();
                else {
                    uint8_t bytes[page95];
                    qs[c].memcpy(bytes,q,page95).wait_and_throw();
                    for(auto v:bytes)if(v!=tag)throw std::runtime_error("163 guard mismatch");
                }
            }
        }
    }
}
void audit163(long rid) {
    const bool arm=cache163_active();
    for(int c=0;c<8;c++) {
        const auto &v=count163[c];
#ifdef OWN_LAB_FLOW172
        if(profile141()){
            if(!arm)throw std::runtime_error("174 wrong shadow arm");
            const auto &s=v.shadow;
            s.verify(v.steps[0]/9,v.lookup[0]+v.lookup[1],v.miss[0]+v.miss[1]);
            std::fprintf(stderr,"shadow174 rid=%ld card=%d visits=%llu actual=%llu proposed=%llu less=%u more=%u\n",
                         rid,c,(unsigned long long)s.visits,(unsigned long long)s.actual,
                         (unsigned long long)s.misses,s.fewer,s.more);
        } else if(v.shadow.visits)throw std::runtime_error("174 unsolicited shadow");
#endif
        const auto &t=tokens159[c];
        unsigned count=0;
        for(unsigned j=0;j<4;j++)count+=t.total(j);
#ifdef OWN_LAB_RETENTION174
        if(replace174() && !arm)throw std::runtime_error("174 mixed cache required");
        unsigned visits=0;
#ifdef OWN_LAB_CAP183
        for(unsigned l=0;l<18;l++){
            const auto &h=v.history[l];
            if(h.rounds+v.bypass184[l]!=(replace174()?count:0))throw std::runtime_error("174 layer coverage");
#else
        for(const auto &h:v.history){
            if(h.rounds!=(replace174()?count:0))throw std::runtime_error("174 layer coverage");
#endif
            visits+=h.rounds;
        }
        std::fprintf(stderr,"retention174 rid=%ld card=%d enabled=%u visits=%u\n",
                     rid,c,unsigned(replace174()),visits);
#endif
#ifdef OWN_LAB_CAP183
        if(v.steps[0]!=(arm?9:18)*size_t(count) ||
#else
        if(!count || !v.steps[0] || v.steps[0]!=(arm?9:18)*size_t(count) ||
#endif
           v.steps[1]!=(arm?9:0)*size_t(count) ||
           v.lookup[0]<v.miss[0] || v.lookup[1]<v.miss[1] ||
           (!arm && (v.lookup[1] || v.high[0] || v.high[1])) ||
#ifdef OWN_LAB_CAP183
           (v.high[0]>v.miss[0] || v.high[1]>v.miss[1]))
#else
           (arm && (!v.high[0] || !v.high[1])))
#endif
            throw std::runtime_error("163 cache coverage");
        std::fprintf(stderr,long215()?
            "cache215 rid=%ld card=%d layers20=%d layers24=%d pools=%d guards=%d calls=%zu,%zu unique=%zu,%zu misses=%zu,%zu high=%zu,%zu\n":
            "cache163 rid=%ld card=%d layers36=%d layers40=%d pools=%d guards=%d calls=%zu,%zu unique=%zu,%zu misses=%zu,%zu high=%zu,%zu\n",
            rid,c,arm?9:0,arm?9:0,arm && !long215()?12:7,arm && !long215()?18:8,v.steps[0],v.steps[1],
            v.lookup[0],v.lookup[1],v.miss[0],v.miss[1],v.high[0],v.high[1]);
    }
}
