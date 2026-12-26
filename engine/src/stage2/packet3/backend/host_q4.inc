// Wall-clock phases on each card's submitter. Readbacks include queued work.
// The driver consumes these counters only after all card workers finish a step.
struct alignas(64) HostStats {
    unsigned shared56_calls=0, wire85=0;
    unsigned idx67_calls=0, bm67_calls=0;
    unsigned issued48=0,consumed48=0,issued49=0,consumed49=0;
    unsigned capture47=0, inject47=0;
    uint64_t exchanges=0, projections=0, route_reads=0, pairs=0, down_reuse=0, early_down=0, expert_bytes=0, exchange_bytes=0;
    uint64_t produce=0, barrier=0, assemble=0, publish=0, route=0, stage=0;
    uint64_t eligible63=0, rows63=0, pre63_up=0, pre63_down=0;   // cache63: cached batches whose up / down misses were pre-issued on upqs
    // Lightweight attribution counters (#4493): separate staging page faults / preemptions from barrier skew.
    uint64_t stage_majflt=0, stage_minflt=0, stage_nivcsw=0;
    uint64_t stage_fault_ns=0, stage_nofault_ns=0;
    uint64_t barrier_wait_ns=0, last_arrivals=0, late_majflt=0, late_nivcsw=0;
    uint64_t grouped_layers=0, grouped_calls=0, tiled_calls=0, dp42=0;
    uint64_t upq_pairs=0, upq_fallback=0, upq_serial_bytes=0, upq_bytes=0, upq_max=0;
    uint64_t chunks[3]={}, chunk_bytes[3]={};
    uint64_t since_majflt=0, since_nivcsw=0;
} stats[TILES];
static uint64_t stamp() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
// Pool ownership changes only at host phase boundaries with all workers joined.
struct alignas(64) Decode62 {
    cache62::Layer layers[18];
    bool ready=false;
    uint64_t batches=0, unique=0, hits=0, bypass=0;
} decode62[TILES];

#ifdef OWN_LAB_C16_236
// C16: the plain decode cache with 15 of its regions in the k3 key rows. on236 is set on the scheduler thread after admission.
// Existing entries change owner only after switch62 drains the queues. live236[c] is true exactly while card c's decode cache uses that block. Every mode that also uses the
// key tails (borrowed cache, long layout, DPAS scratch, spans) starts from a cache that is switched out, so the
// block is released in switch62 and those modes additionally refuse to start while any card still holds it.
bool on236=false;
bool live236[TILES]{};
uint64_t entered236[TILES]{};
bool idle236() const { for(int c=0;c<TILES;++c)if(live236[c])return false; return true; }
bool usable236() const {
    return on236 && cache93 && pooled83 && max_seq==cap183::logical && g.hd==512 && !borrowed95.limit &&
           !span98.limit && !active36 && !request115 && !lane195.limit;
}
uint8_t *base236(int c) {
    // Source-3 keys only. Never a position of any lease: the pool ends at cap183::logical today, and with the
    // extension used as positions it would end at cap183::physical, two padding rows and a guard page below.
    static_assert(cold_bytes==cache62::cache236::cold);
    if(c<0 || c>=TILES || !keys83[c][3] || !pooled83 || max_seq!=cap183::logical || borrowed95.limit ||
       span98.limit || active36 || request115 || scratch42[c] || error42[c])
        throw std::runtime_error("236 tail ownership");
    auto *p=reinterpret_cast<uint8_t*>(keys83[c][3])+cache62::cache236::first;
    if(reinterpret_cast<uintptr_t>(p)%cache62::cache236::page)throw std::runtime_error("236 alignment");
    return p;
}
void guard236(int c,bool fill) {
    auto *p=base236(c);
    const uint8_t tag=uint8_t(0xc1+13*c+7*(entered236[c]%17));
    for(auto *q:{p-cache62::cache236::page,p+cache62::cache236::bytes}) {
        if(fill)qs[c].memset(q,tag,cache62::cache236::page).wait_and_throw();
        else {
            uint8_t bytes[cache62::cache236::page];
            qs[c].memcpy(bytes,q,sizeof bytes).wait_and_throw();
            for(auto v:bytes)if(v!=tag)throw std::runtime_error("236 guard mismatch");
        }
    }
}
#endif
void switch62(int c,bool decode) {
    auto &u=un37[c];
    if (u.live || u.bound || u.next || !qs[c].is_in_order() || !u.pool[1] || !u.pool[2])
        throw std::runtime_error("cache62 pool ownership");
    qs[c].wait_and_throw();
    upqs[c].wait_and_throw();
#ifdef OWN_LAB_C16_236
    // Leave: both guard pages of the tail block must be as written on entry. Then the block is nobody's.
    if(live236[c]) { guard236(c,false); live236[c]=false; }
#endif
    decode62[c]=Decode62{};
    for(auto &layer:decode62[c].layers)for(int tag:layer.tags)
        if(tag!=-1)throw std::runtime_error("cache95 stale tag");
    decode62[c].ready=decode;
#ifdef OWN_LAB_C16_236
    // Enter: only for the plain cache. With on236 clear this is one predictable branch and no device work.
    if(decode && usable236()) { ++entered236[c]; live236[c]=true; guard236(c,true); }
#endif
}

public:
#ifdef OWN_LAB_C16_236
// The three ordinary pools survive a switch between callers. The key slab is
// used only while the matching cache entries are live. Closing the last
// lease checks the guards before a new arm can reuse the same slab.
void policy240(bool allow, bool reset) {
    if(reset && !idle236()){
        if(!joined198() || plain62()!=cache62::cache236::tag)
            throw std::runtime_error("240 reset outside joined plain decode");
        for(int c=0;c<8;++c)switch62(c,false);
    }
    on236=allow;
}
unsigned capacity240() const { return cache_mode(); }
uint64_t cycles240() const {
    for(int c=1;c<8;++c)if(entered236[c]!=entered236[0] || live236[c]!=live236[0])
        throw std::runtime_error("240 incomplete transition");
    return entered236[0]-unsigned(live236[0]);
}
#endif
bool cache93=false;
#ifdef OWN_LAB_MODES108
#include "modes108.inc"
#else
static constexpr bool lab108(){return false;}
static constexpr bool balanced108=false,coop108=false;
struct {unsigned decode;} count108[TILES]{};
void snapshot108(long,const char*){}
void arm108(long){}
#endif
#ifdef OWN_LAB_PAIR101
bool pair101=false;
#ifdef OWN_LAB_FFN103
// Capture only the rank-local FFN producer. No peer doorbells, KV or cache addresses.
using Graph103=sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable>;
using Exec103=decltype(std::declval<Graph103 &>().finalize());
using Key103=std::array<const void *,17>;
struct Entry103 {
    Key103 key{};
    std::optional<Exec103> exec;
};
static constexpr int begin103=22, layers103=8;
Entry103 ffn103[TILES][2*layers103];
struct alignas(64) Counts103 { unsigned built=0,submitted=0,shared=0,route=0; } hits103[TILES]{};
bool route104=false,graph103=false, shared104=false;
#endif
static constexpr bool m2_138 =
#ifdef OWN_LAB_SHORT138
    true;
#else
    false;
#endif
static constexpr bool m4_128 =
#ifdef OWN_LAB_DRAFT128
    true;
#else
    false;
#endif
struct alignas(64) PairCount101 { unsigned six=0, eight=0, four=0, two=0; } hits101[TILES]{};
void arm101(long rid, bool wide) {
#ifdef OWN_LAB_FFN103
    pair101=wide;
    route104=wide && (rid==7 || rid==8) && std::getenv("OWN_TEST104");
    graph103=wide && (rid==2 || rid==4) && std::getenv("OWN_TEST103");
    shared104=wide && (rid==5 || rid==6) && std::getenv("OWN_TEST104");
    for(auto &a:hits103)a={};
#else
    pair101=wide && (rid==2 || rid==4);
#endif
    for(auto &a:hits101) a={};
}
void report101(long rid) const {
#ifdef OWN_LAB_FFN103
    for(int c=0;c<o.tp;++c)std::fprintf(stderr,"route104 rid=%ld card=%d hits=%u\n",rid,c,hits103[c].route);
    for(int c=0;c<o.tp;++c)std::fprintf(stderr,"ffn103 rid=%ld card=%d built=%u replay=%u shared=%u\n",
       rid,c,hits103[c].built,hits103[c].submitted,hits103[c].shared);
#endif
    for(int c=0;c<o.tp;++c)
        std::fprintf(stderr,"pair101 rid=%ld card=%d enabled=%d six=%u eight=%u\n",
                     rid,c,int(pair101),hits101[c].six,hits101[c].eight);
#ifdef OWN_LAB_DRAFT128
    for(int c=0;c<8;++c)
        std::fprintf(stderr,"pair128 rid=%ld card=%d four=%u\n",rid,c,hits101[c].four);
#ifdef OWN_LAB_SHORT138
    for(int c=0;c<8;++c)
        std::fprintf(stderr,"pair138 rid=%ld card=%d two=%u\n",rid,c,hits101[c].two);
#endif
#endif
}
#endif
#ifdef OWN_LAB_TILE106
// Lab-only: decode/verify routed MXFP4 at widths 6 and 8 through the existing
// prompt R2 tile (RoutedMXFP4G2<8,true,2>). Same per-(slot,row) block order,
// row decode and sub-group reduction as bucket<K>; one sub-group takes two
// adjacent rows of one expert group. Selection is its own request-id list
// (OWN_TILE106_RIDS, empty = off), independent of pair101 and route104.
// Under FFN103, OWN_ROUTE104_RIDS (with OWN_TEST104) replaces route104's
// fixed rids 7/8 so route104 can be on in both A/B arms.
static bool rid_in106(const char *env, long rid) {
    const char *e=std::getenv(env);
    const std::string list=e?e:"";
    if(list.empty()) return false;
    bool hit=false;
    size_t a=0;
    while(a<=list.size()){
        size_t b=list.find(',',a); if(b==std::string::npos) b=list.size();
        const std::string t=list.substr(a,b-a);
        if(t.empty() || t.find_first_not_of("0123456789")!=std::string::npos)
            throw std::invalid_argument(std::string(env)+": comma-separated request ids");
        if(std::stol(t)==rid) hit=true;
        a=b+1;
    }
    return hit;
}
bool tile106=false;
struct alignas(64) TileCount106 { unsigned six=0, eight=0, four=0, two=0; } hits106[TILES]{};
void arm106(long rid, bool wide) {
    if (!wide || !std::getenv("OWN_LAB_1214") || !std::getenv("OWN_TEST104") ||
        std::getenv("OWN_TEST103") || !std::getenv("OWN_PAIR107_RIDS"))
        throw std::runtime_error("107 requires an isolated 1214 span16 run");
    pair101=rid_in106("OWN_PAIR107_RIDS",rid);
    shared104=false;
    tile106=wide && rid_in106("OWN_TILE106_RIDS",rid);
#if defined(OWN_LAB_FFN103) && defined(OWN_LAB_PAIR101)
    if(std::getenv("OWN_ROUTE104_RIDS"))
        route104=wide && std::getenv("OWN_TEST104") && rid_in106("OWN_ROUTE104_RIDS",rid);
#endif
    for(auto &h:hits106) h={};
    if(lab108()) arm108(rid);
}
void report106(long rid) const {
    for(int c=0;c<o.tp;++c)
        std::fprintf(stderr,"tile106 rid=%ld card=%d enabled=%d six=%u eight=%u\n",
                     rid,c,int(tile106),hits106[c].six,hits106[c].eight);
#ifdef OWN_LAB_DRAFT128
    for(int c=0;c<8;++c)
        std::fprintf(stderr,"tile128 rid=%ld card=%d four=%u\n",rid,c,hits106[c].four);
#ifdef OWN_LAB_SHORT138
    for(int c=0;c<8;++c)
        std::fprintf(stderr,"tile138 rid=%ld card=%d two=%u\n",rid,c,hits106[c].two);
#endif
#endif
}
#endif
private:
kv83::Lease borrowed95{};
public:
const eng94::Table *lut94=nullptr;
uint64_t lut_rows94[TILES]={};
uint64_t q8_rows1214[TILES]={};
bool fast_q8_1214=false;
bool fast_engram() const {
    return eng_fmt.t==iq3::Type::Q8_0 ? fast_q8_1214 && !lut94 : lut94!=nullptr;
}
void select94(bool active) {
    if(active && (!std::is_same_v<act_t,float> || o.eng_dev || o.tp!=8 || g.engram_dim!=256))
        throw std::runtime_error("Fast Engram requires TP8 host and FP32");
    fast_q8_1214=active && eng_fmt.t==iq3::Type::Q8_0;
    lut94=active && eng_fmt.t==iq3::Type::MXFP8 ? &eng94::table() : nullptr;
    if(active && !fast_engram())throw std::runtime_error("Unsupported Engram format");
}
void snapshot93(long rid,const char *phase) {
    if(lab108()) snapshot108(rid,phase);
    for(int c=0;c<8;++c)
        std::fprintf(stderr,"eng93 rid=%ld phase=%s card=%d cap=%u calls=%ld seconds=%.9f share=%.9f submit=%.9f major=%ld minor=%ld late=%d early=%d dev=%d lut=%d rows=%llu\n",
            rid,phase,c,cache_mode(),eng_n[c],eng_t[c],eng_tsh[c],eng_tq[c],eng_ru[c][0],eng_ru[c][1],
            int(o.eng_late),int(o.eng_early),int(o.eng_dev),int(lut94!=nullptr),(unsigned long long)lut_rows94[c]);
    if(eng_fmt.t==iq3::Type::Q8_0)
        for(int c=0;c<8;++c)
            std::fprintf(stderr,"eng1214 rid=%ld phase=%s card=%d fast=%d rows=%llu\n",
                rid,phase,c,int(fast_q8_1214),(unsigned long long)q8_rows1214[c]);
}
private:
// The plain cache size is a property of the whole engine at a joined boundary: all cards enter and leave together.
#ifdef OWN_LAB_C16_236
unsigned plain62() const {
    for(int c=1;c<TILES;++c)if(live236[c]!=live236[0])throw std::runtime_error("236 cards disagree");
    return live236[0] ? cache62::cache236::tag : 12u;
}
#else
static constexpr unsigned plain62() { return 12u; }
#endif
#ifdef OWN_LAB_CACHE163
unsigned cache_mode() const { return cache163_active() ? (long215()?cache215::tag:cache163::tag) : borrowed95.limit ? 32u : cache93 ? plain62() : o.mixed72 ? 10u : o.cache71 ? 9u : 7u; }
#else
unsigned cache_mode() const { return borrowed95.limit ? 32u : cache93 ? 12u : o.mixed72 ? 10u : o.cache71 ? 9u : 7u; }
#endif
#ifdef OWN_LAB_CACHE163
unsigned cache_capacity(unsigned layer) const { return cache163_active() ? (long215()?cache215::capacity(layer):cache163::capacity(layer)) : borrowed95.limit ? 32u : cache93 ? plain62() : o.mixed72 ? cache62::mixed_capacity(layer) : cache_mode(); }
#else
unsigned cache_capacity(unsigned layer) const { return borrowed95.limit ? 32u : cache93 ? 12u : o.mixed72 ? cache62::mixed_capacity(layer) : cache_mode(); }
#endif

uint8_t *region62(int c,const cache62::Batch &b,unsigned part) {
    const unsigned i=cache62::region(b.layer,part);
    static_assert(union36::cold>=192 && cold_bytes%16==0);
    const auto [pool,row]=cache62::location(i,cache_mode());
#ifdef OWN_LAB_CACHE163
    if(cache163_active() && pool>=3) {
        if(!decode62[c].ready || row+cache_capacity(b.layer)>rows215(pool))
            throw std::runtime_error("163 tail row");
        return base163(c,pool)+size_t(row)*cold_bytes;
    }
#endif
#ifdef OWN_LAB_C16_236
    if(cache_mode()==cache62::cache236::tag) {
        if(!live236[c] || !decode62[c].ready)throw std::runtime_error("236 region without the block");
        if(pool==3) {
            if(row+cache62::cache236::capacity>cache62::cache236::rows(3))throw std::runtime_error("236 tail row");
            return base236(c)+size_t(row)*cold_bytes;
        }
    }
#endif
    if(pool>=3)return tail95(c,pool-3,row);
    if(!un37[c].pool[pool] || row+cache_capacity(b.layer)>union36::cold ||
       (!pool && row<cache62::max_slots) || reinterpret_cast<uintptr_t>(un37[c].pool[pool])%16)
        throw std::runtime_error("cache62 region bounds");
    return un37[c].pool[pool] + size_t(row)*cold_bytes;
}

void report_host_q4(const char *phase) {
    for (int c=0;c<o.tp;++c) {
        auto &v=stats[c];
        if (o.cache62_on) {
            const auto &d=decode62[c];
            const bool prompt=!std::strcmp(phase,"prompt");
            if (prompt ? (d.ready || d.batches) :
                (!d.ready || d.batches%18 || d.batches!=v.route_reads || d.hits>d.unique ||
                 (d.unique-d.hits)*3*cold_bytes!=v.expert_bytes))
                throw std::runtime_error("cache62 accounting");
            std::fprintf(stderr,"cache62 %s card=%d batches=%zu unique=%zu hits=%zu bypass=%zu\n",
                         phase,c,size_t(d.batches),size_t(d.unique),size_t(d.hits),size_t(d.bypass));
            const auto issued=o.cache63_on ? v.eligible63 : 0;
            if (v.pre63_up!=issued || v.pre63_down!=issued ||
                v.eligible63+d.bypass>d.batches || v.rows63>d.unique-d.hits ||
                v.rows63<v.eligible63 || v.rows63>cache_mode()*v.eligible63)
                throw std::runtime_error("cache63 event coverage");
            std::fprintf(stderr,"cache63 %s card=%d eligible=%zu rows=%zu up=%zu down=%zu\n",
                         phase,c,size_t(v.eligible63),size_t(v.rows63),size_t(v.pre63_up),size_t(v.pre63_down));
            if (o.prompt_idx67 || o.cache63_on) {
                if (!prompt && v.idx67_calls) throw std::runtime_error("idx67 decode dispatch");
                std::fprintf(stderr,"idx67 %s card=%d BMS=%u calls=%u bm=%u\n",phase,c,o.prompt_idx67,v.idx67_calls,v.bm67_calls);
            }
            std::fprintf(stderr,"cache71 %s card=%d capacity=%u\n",phase,c,cache_mode());
            switch62(c,prompt);
        }
        if (o.shared_mode56)
            std::fprintf(stderr,"shared56 %s card=%d mode=%d pairs=%u\n",phase,c,o.shared_mode56,v.shared56_calls);
        if (o.pipe48) {
            auto &z=pipe48[c];
            xqs[c].wait_and_throw();
            if (z.x4 || z.shared_x || v.issued49!=v.consumed49)
                throw std::runtime_error("X4 overlap phase mismatch");
            if (o.pipe49)
                std::fprintf(stderr,"pipe49 %s card=%d issued=%u used=%u\n",phase,c,v.issued49,v.consumed49);
            if (z.armed || z.launched || z.sample || z.next.raw || z.layer!=-1 ||
                v.issued48!=v.consumed48 || z.samples.size()!=(o.trace48?3*v.issued48:0))
                throw std::runtime_error("X3 overlap phase mismatch");
            // Only compare timestamps within one device, never sum cards as wall time.
            uint64_t tx=0,gu=0,both=0;
            unsigned hits=0;
            for (size_t j=0;j<z.samples.size();j+=3) {
                uint64_t a[3],b[3],common=0;
                for (int i=0;i<3;i++) {
                    const auto &ev=z.samples[j+i];
                    a[i]=ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                    b[i]=ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                    if (b[i]<a[i]) throw std::runtime_error("X3 timestamps");
                    if (!i) { tx+=b[i]-a[i]; continue; }
                    gu+=b[i]-a[i];
                    auto left=std::max(a[0],a[i]), right=std::min(b[0],b[i]);
                    if (right>left) common+=right-left;
                }
                if (b[1]>a[2] || common>b[0]-a[0]) throw std::runtime_error("X3 event order");
                hits+=(common>0);
                both+=common;
            }
            z.samples.clear();
            std::fprintf(stderr,"pipe48 %s card=%d issued=%u used=%u hits=%u x3_ns=%zu gu_ns=%zu both_ns=%zu\n",
                         phase,c,v.issued48,v.consumed48,hits,size_t(tx),size_t(gu),size_t(both));
        }
        if (o.dr_last && o.q4_split36==4) {
            const bool prompt=!std::strcmp(phase,"prompt");
            std::fprintf(stderr,"draft47 %s card=%d capture=%u inject=%u\n",
                         phase,c,v.capture47,v.inject47);
            if(v.capture47!=(prompt?3u:0u) || v.inject47!=unsigned(prompt))
                throw std::runtime_error("draft47 final visit count");
        }
        if (o.wire85)
            std::fprintf(stderr,"wire85 %s card=%d count=%u\n",phase,c,v.wire85);
        if (o.q4_dpas42) {
            unsigned bad=0;
            qs[c].memcpy(&bad,error42[c],sizeof(bad)).wait_and_throw();
            std::fprintf(stderr,"dpas42 %s card=%d projections=%zu invalid=%u\n",phase,c,size_t(v.dp42),bad);
            if(bad || (std::strcmp(phase,"prompt") && v.dp42))throw std::runtime_error("invalid DPAS input or phase");
        }
        if (o.q4_split36>=3 && !std::strcmp(phase,"prompt")) {
            const auto &u=un37[c];
            if (o.resident60) {
#ifdef OWN_LAB_SKIP161
                if ((u.resident_groups
#ifdef OWN_LAB_PUBLISH167
                     +layers167(spans120())
#endif
                     )*18!=(u.groups+dropped161())*size_t(22-first36())) throw std::runtime_error("resident60 count");
#else
                if (u.resident_groups*18!=u.groups*size_t(22-first36())) throw std::runtime_error("resident60 count");
#endif
                std::fprintf(stderr,"resident60 prompt card=%d groups=%zu\n",c,u.resident_groups);
            }
            std::fprintf(stderr,"early44 card=%d batch=%u batches=%zu early=%zu\n",
                         c,o.q4_batch44,u.batches,u.early_rows);
            if (u.bound || u.live || u.next || !u.previous)throw std::runtime_error("unfinished E2b");
            std::fprintf(stderr,"union37 prompt card=%d groups=%zu rows=%zu copies=%zu bytes=%zu\n",
                         c,u.groups,u.logical_rows,u.copies,3*u.logical_rows*cold_bytes);
        }
        if (o.q4_uq)
            std::fprintf(stderr,"upq32 %s card=%d pairs=%zu fallback=%zu serial=%zu bytes=%zu max=%zu\n",
                phase,c,size_t(v.upq_pairs),size_t(v.upq_fallback),size_t(v.upq_serial_bytes),size_t(v.upq_bytes),size_t(v.upq_max));
        if (o.q4_chunk || o.q4_host_bank)
            std::fprintf(stderr,"chunk29 %s card=%d width=%u parts=%u calls=%zu,%zu,%zu bytes=%zu,%zu,%zu\n",
                phase,c,o.q4_chunk,o.q4_parts,size_t(v.chunks[0]),size_t(v.chunks[1]),size_t(v.chunks[2]),
                size_t(v.chunk_bytes[0]),size_t(v.chunk_bytes[1]),size_t(v.chunk_bytes[2]));
        if (o.q4_tile2)
            std::fprintf(stderr,"rows25 %s card=%d tiled=%zu\n",phase,c,size_t(v.tiled_calls));
        if (o.q4_groups)
            std::fprintf(stderr,"mx22 %s card=%d mode=%u groups=%zu projections=%zu\n",
                         phase,c,o.q4_groups,size_t(v.grouped_layers),size_t(v.grouped_calls));
        std::fprintf(stderr,"host_q4 %s card=%d exchanges=%zu projections=%zu expert_bytes=%zu gather_bytes=%zu "
            "producer_ms=%.3f barrier_ms=%.3f assemble_ms=%.3f publish_ms=%.3f route_ms=%.3f stage_ms=%.3f route_reads=%zu pairs=%zu down_reuse=%zu early_down=%zu\n",
            phase,c,size_t(v.exchanges),size_t(v.projections),size_t(v.expert_bytes),size_t(v.exchange_bytes),
            v.produce/1e6,v.barrier/1e6,v.assemble/1e6,v.publish/1e6,v.route/1e6,v.stage/1e6,size_t(v.route_reads),size_t(v.pairs),size_t(v.down_reuse),size_t(v.early_down));
        std::fprintf(stderr,"host_q4_diag %s card=%d majflt=%zu minflt=%zu nivcsw=%zu "
            "stage_fault_ms=%.3f stage_nofault_ms=%.3f barrier_wait_ms=%.3f "
            "last_arrivals=%zu late_majflt=%zu late_nivcsw=%zu\n",
            phase,c,size_t(v.stage_majflt),size_t(v.stage_minflt),size_t(v.stage_nivcsw),
            v.stage_fault_ns/1e6,v.stage_nofault_ns/1e6,v.barrier_wait_ns/1e6,
            size_t(v.last_arrivals),size_t(v.late_majflt),size_t(v.late_nivcsw));
        v={};
    }
}
// Q4_XL bring-up. Only the local in-order queue can access this card's USM.
// Mode 0 uses two barriers. Modes 1 and 2 alternate two sets of published
// slices. No thread can write bank n again until it passes barrier n+1,
// which every peer reaches only after it has finished reading bank n.
// Each local joined buffer is private and its H2D remains blocking.
struct alignas(64) Slice {
    uint64_t generation=0;
    unsigned off, stride, count, lo, hi;
    int part;
    float *buf=nullptr, *joined=nullptr;
} slices[2][TILES];
struct alignas(64) GatherState {
    uint64_t generation=0;
    unsigned mode=0;
} gather_state[TILES];
alignas(64) std::atomic<unsigned> published_epoch{0};
std::mutex rendezvous;
std::condition_variable changed;
unsigned arrived = 0, epoch = 0;
uint64_t release_ns = 0;
bool failed = false;
// A failed worker invalidates this backend. The lab executable exits
// after joining all workers. Never resume from a partially consumed bank.
void fail_gather() {
    std::lock_guard<std::mutex> lock(rendezvous);
    failed = true;
    changed.notify_all();
}
void sync_host(int c) {
    if (tp_th.empty()) throw std::runtime_error("host gather needs one worker thread per card (tp_threads)");
    const uint64_t arrive_ns = stamp();
    std::unique_lock<std::mutex> lock(rendezvous);
    if (failed) throw std::runtime_error("host gather aborted");
    const unsigned id = epoch;
    const bool poll = gather_state[c].mode == 2;
    if (++arrived == unsigned(o.tp)) {
        release_ns = stamp();
        arrived = 0;
        ++epoch;
        if (poll) published_epoch.store(epoch, std::memory_order_release);
        auto &v = stats[c];
        ++v.last_arrivals;
        v.late_majflt += v.since_majflt;
        v.late_nivcsw += v.since_nivcsw;
        v.since_majflt = 0;
        v.since_nivcsw = 0;
        changed.notify_all();
    } else {
        if (poll) {
            lock.unlock();
            // The closer publishes release_ns and all slice writes via the
            // mutex arrival chain. No subsequent closer can change release_ns
            // until this worker reaches the next barrier under the mutex.
            const auto deadline = stamp()+32000;
            do {
                if (published_epoch.load(std::memory_order_acquire) != id) {
                    auto &v = stats[c];
                    if (release_ns > arrive_ns) v.barrier_wait_ns += release_ns - arrive_ns;
                    v.since_majflt = v.since_nivcsw = 0;
                    return;
                }
#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
                for (int i=0; i<8; ++i) __builtin_ia32_pause();
#endif
            } while (stamp()<deadline);
            lock.lock();
        }
        if (!changed.wait_for(lock, std::chrono::seconds(120), [&]{return epoch != id || failed;})) {
            failed = true;
            changed.notify_all();
        }
        if (!failed) {
            auto &v = stats[c];
            if (release_ns > arrive_ns) v.barrier_wait_ns += release_ns - arrive_ns;
            v.since_majflt = 0;
            v.since_nivcsw = 0;
        }
    }
    if (failed) throw std::runtime_error("host gather timeout at epoch " + std::to_string(id));
}
uint32_t gather_host(int c, unsigned off, unsigned stride, unsigned count,
                     unsigned lo, unsigned hi, int mode, uint32_t seq, int part) {
    if (mode == 2) return seq; // split exchanges complete synchronously at mode 1
    if (hi < lo || hi > stride) throw std::runtime_error("bad local span");
    auto &gs = gather_state[c];
    const uint64_t generation = gs.generation++;
    auto &bank = slices[gs.mode ? (generation & 1) : 0];
    auto &s = bank[c];
    s.generation = generation;
    s.off=off; s.stride=stride; s.count=count; s.lo=lo; s.hi=hi; s.part=part;
    const size_t words=size_t(count)*stride;
    if (!words || words>gather_limit) throw std::runtime_error("host gather capacity");
    float *a = xarena[c]+off;
    // At most one DMA in each direction per card. Keep unpublished gaps local.
    const auto t0=stamp();
    qs[c].memcpy(s.buf,a,words*sizeof(float)).wait_and_throw();
    const auto t1=stamp();
    sync_host(c);
    const auto t2=stamp();
    std::memcpy(s.joined,s.buf,words*sizeof(float));
    for (int d=0; d<o.tp; ++d) if (d!=c) {
        const auto &p = bank[d];
        if (p.generation!=generation || p.off!=off || p.stride!=stride || p.count!=count || p.part!=part ||
            std::max(lo,p.lo)<std::min(hi,p.hi)) throw std::runtime_error("inconsistent TP gather");
        for (unsigned j=0; j<count; ++j) {
            const size_t begin=size_t(j)*stride+p.lo;
            std::memcpy(s.joined+begin,p.buf+begin,(p.hi-p.lo)*sizeof(float));
        }
    }
    const auto t3=stamp();
    qs[c].memcpy(a,s.joined,words*sizeof(float)).wait_and_throw();
    const auto t4=stamp();
    if (!gs.mode) sync_host(c);
    auto &v=stats[c];
    v.exchanges++; v.exchange_bytes+=words*sizeof(float)*2;
    v.produce+=t1-t0; v.barrier+=t2-t1+(gs.mode ? 0 : stamp()-t4);
    v.assemble+=t3-t2; v.publish+=t4-t3;
    return ++xseq[c];
}


static constexpr size_t expert_bytes = size_t(5120)*2304/32*17;
uint8_t *mx_stage[TILES] = {};
uint32_t *mx_ids[TILES] = {};
static constexpr size_t gather_limit=2*8*5*5120;
uint8_t *mx_send[TILES]={}, *mx_up[TILES]={};
uint32_t *mx_routes[TILES]={};
// OWN_Q4_DEDUPE=1 (opt-in): a spilled projection stages each distinct expert of one call once; mx_map holds the
// slot -> staged-expert index the kernel reads in place of the identity mx_ids (host copy pinned, device copy own)
bool mx_dedupe=false;
bool mx_fixed_pair=false;
// A route can only cross the activation exchange in the same full tpm_layer call.
// Its map stays on the in-order queue. The next spilled route read fences host reuse.
static_assert(prompt_q4::cold+q4fixed::Plan::keep==384);
struct ColdRows;
struct DownRoute {
    const q4fixed::Plan::Bank *bank=nullptr;
    const uint32_t *ids=nullptr;
    const void *gate=nullptr, *up=nullptr, *source=nullptr, *source_up=nullptr;
    const void *down=nullptr, *source_down=nullptr;
    uint64_t generation=0;
    int card=-1;
    unsigned slots=0, misses=0;
    cache62::Batch batch62{};
    std::optional<sycl::event> down63;     // cache63: down misses already queued on upqs (set iff pre-issued)
    const ColdRows *down_table63=nullptr; // cache63: the host-bank table those rows came from
    uint32_t order[prompt_q4::cold];
    bool staged=false, uploaded=false;
};
unsigned mx_down_mode=0;
uint8_t *mx_down[TILES]={};
struct alignas(64) MapGeneration { uint64_t value=0; } map_generation[TILES];
bool mx_stream[TILES]={};
uint32_t *mx_map_host[TILES]={}, *mx_map[TILES]={};
size_t mx_staged_bytes[TILES]={}; // bytes of expert rows uploaded by spilled calls (diagnostic, per card)
template <class T> T *transfer_buffer(int c,size_t n) {
    auto p=sycl::malloc_host<T>(n,ctxs[c]);
    if (!p) throw std::bad_alloc();
    owned[c].push_back(p);
    return p;
}
#ifdef OWN_LAB_SHELF260
// Ordinary memory, never mapped by a card: pinning the whole pool grew the
// memory use of a card past its limit. Touch it here, not under a request.
uint8_t *grab260(size_t n) {
    // No huge page advice: with a full page cache it stalls in compaction.
    void *p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if(p==MAP_FAILED)throw std::bad_alloc();
    std::memset(p,0,n);
    return static_cast<uint8_t*>(p);
}
uint8_t *stage260(int c,size_t n) { return transfer_buffer<uint8_t>(c,n); }
#endif
// Immutable complement of the fixed device bank. One allocation per
// projection per layer, released by the regular owned[c] teardown.
struct ColdRows {
    const uint8_t *row[384]={};
};
std::unordered_map<const void *,ColdRows> mx_cold[TILES];
static constexpr size_t cold_bytes=expert_bytes/8;
struct ColdFill {
    size_t bytes=0;
    uint64_t elapsed=0, alloc=0, copy=0;
    long major=0, minor=0;
};
void init_cold(int c, ColdFill &stats) {
    if (o.tp!=8 || !fixed.enabled || mx_down_mode!=2 || !mx_fixed_pair ||
        !mx_dedupe || o.q4_chunk || !mx_cold[c].empty())
        throw std::runtime_error("invalid host bank settings");
    const auto t=stamp();
    size_t total=0;
    rusage before{}, after{};
    if (getrusage(RUSAGE_THREAD,&before)) throw std::runtime_error("cold fill rusage");
    for (const auto &entry:wgt[c]) {
        const auto &dp=entry.second;
        if (!dp.bank) continue;
        const auto &e=we(entry.first);
        const size_t rb=size_t(e.cols)/32*17;
        if (!e.ptr || dp.packed || e.experts!=384 || dp.nrows*rb!=cold_bytes ||
            dp.r0+dp.nrows>e.rows || e.type!=iq3::Type::MXFP4)
            throw std::runtime_error("invalid cold bank geometry");
        auto &table=mx_cold[c][e.ptr];
        const auto start=stamp();
        auto *buf=transfer_buffer<uint8_t>(c,prompt_q4::cold*cold_bytes);
        stats.alloc+=stamp()-start;
        if (sycl::get_pointer_type(buf,ctxs[c])!=sycl::usm::alloc::host)
            throw std::runtime_error("cold bank requires host USM");
        const auto copy_start=stamp();
        unsigned count=0;
        for (unsigned j=0;j<384;++j) {
            const unsigned x=dp.bank->visit(j);
            if(dp.bank->local[x]>=0)continue;
            if (count>=prompt_q4::cold || table.row[x])
                throw std::runtime_error("invalid cold bank membership");
            auto *dst=buf+size_t(count++)*cold_bytes;
            std::memcpy(dst,e.ptr+(size_t(x)*e.rows+dp.r0)*rb,cold_bytes);
            table.row[x]=dst;
            total+=cold_bytes;
        }
        stats.copy+=stamp()-copy_start;
        if (count!=prompt_q4::cold) throw std::runtime_error("incomplete cold bank");
    }
    if (mx_cold[c].size()!=54 || total!=54*prompt_q4::cold*cold_bytes)
        throw std::runtime_error("cold bank count");
    if (getrusage(RUSAGE_THREAD,&after)) throw std::runtime_error("cold fill rusage");
    stats.major=after.ru_majflt-before.ru_majflt;
    stats.minor=after.ru_minflt-before.ru_minflt;
    stats.elapsed=stamp()-t;
    stats.bytes=total;
}

// All upload workers have joined. Each fill owns its mx_cold[c] and owned[c].
// Publish ordered counters only after all fills have finished successfully.
void init_cold_banks() {
    ColdFill stats[TILES]{};
    const auto start=stamp();
    if (o.q4_parallel_fill) {
        std::exception_ptr errors[TILES]{};
        std::vector<std::thread> threads;
        threads.reserve(o.tp);
        try {
            for (int c=0;c<o.tp;++c) threads.emplace_back([&,c] {
                try {
                    const int cpu=o.tp_pin[c];
                    if (cpu<0) throw std::runtime_error("parallel fill requires card pins");
                    const auto err=tpaff::apply(pthread_self(),cpu);
                    if (!err.empty()) throw std::runtime_error(err);
                    init_cold(c,stats[c]);
                } catch (...) { errors[c]=std::current_exception(); }
            });
        } catch (...) {
            for (auto &worker:threads) worker.join();
            throw;
        }
        for (auto &worker:threads) worker.join();
        for (int c=0;c<o.tp;++c) if (errors[c]) std::rethrow_exception(errors[c]);
    } else {
        for (int c=0;c<o.tp;++c) init_cold(c,stats[c]);
    }
    if (o.cache63_on) for(int c=0;c<o.tp;++c) init63(c);
    const auto wall=stamp()-start;
    for (int c=0;c<o.tp;++c) {
        const auto &v=stats[c];
        std::fprintf(stderr,"cold29 card=%d bytes=%zu ms=%.3f\n",c,v.bytes,v.elapsed/1e6);
        std::fprintf(stderr,"fill34 card=%d cpu=%d alloc_ms=%.3f copy_ms=%.3f major=%ld minor=%ld\n",
                     c,o.q4_parallel_fill ? o.tp_pin[c] : -1,v.alloc/1e6,v.copy/1e6,v.major,v.minor);
    }
    std::fprintf(stderr,"fill34 parallel=%d wall_ms=%.3f\n",int(o.q4_parallel_fill),wall/1e6);
}
// Source and destination slices stay valid through the next route readback.
// Use an event from the last copy on the in-order queue for the whole range.
struct UpTransfer {
    sycl::queue &queue;
    uint8_t *dst;
    size_t limit, written=0;
    sycl::event last;
    void append(size_t offset,const uint8_t *src,size_t len) {
        if (offset!=written || !len || len>limit-written) throw std::runtime_error("up upload order");
        last=queue.memcpy(dst+offset,src,len);
        written+=len;
    }
};
// cache63: a cached batch's up/down misses go to their own regions on upqs right after the plan, so they overlap the
// gate DMA, the map upload and the gate/up kernels on qs. Regions are per (layer, part) and the plan pins every slot
// of this round, so no kernel of this round reads a slot these copies write; the previous readers of the slots
// retired at this layer's synchronous route readback. Consumers wait on the returned event (one barrier per part).
// cold63[c][layer - 22][part]: the host-bank table of blk.L.ffn_{gate,up,down}_exps (resolved once by init63).
const ColdRows *cold63[TILES][18][3]={};
void init63(int c) {
    static const char *parts[]={"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
    for (unsigned L=q4fixed::Plan::first;L<q4fixed::Plan::layers;++L)
        for (unsigned k=0;k<3;++k) {
            const auto &e=we("blk."+std::to_string(L)+"."+parts[k]);
            cold63[c][L-q4fixed::Plan::first][k]=&mx_cold[c].at(e.ptr);
        }
}
sycl::event cold_dma63(int c,unsigned part,const ColdRows &table,const cache62::Batch &b,uint8_t *base) {
    if (!o.q4_uq || upqs.size()<=size_t(c) || !upqs[c].is_in_order() || !b.cached || !b.uploads ||
        b.uploads>cache_capacity(b.layer))
        throw std::runtime_error("cache63 queue or batch");
    std::optional<sycl::event> last;
    for (unsigned j=0;j<b.uploads;++j) {
        const unsigned x=b.experts[j];
        if (x>=384 || !table.row[x] || b.offsets[j]>=cache_capacity(b.layer)) throw std::runtime_error("cache63 row");
        last=upqs[c].memcpy(base+size_t(b.offsets[j])*cold_bytes,table.row[x],cold_bytes);
        ++stats[c].chunks[part];
        stats[c].chunk_bytes[part]+=cold_bytes;
    }
    return *last;   // uploads > 0, so set (in-order: the last copy covers the earlier ones)
}
void cold_dma(int c,unsigned part,const ColdRows &table,unsigned x,size_t slot,UpTransfer *u=nullptr,uint8_t *dst=nullptr) {
    if (x>=384 || !table.row[x] || slot>=prompt_q4::cold)
        throw std::runtime_error("missing host expert");
    if (u) u->append(slot*cold_bytes,table.row[x],cold_bytes);
    else qs[c].memcpy((dst ? dst : mx_stage[c])+slot*cold_bytes,table.row[x],cold_bytes);
    ++stats[c].chunks[part];
    stats[c].chunk_bytes[part]+=cold_bytes;
}
void init_mx(int c) {
    const char *opt = std::getenv("OWN_Q4_GATHER");
    if (opt && (opt[0]<'0' || opt[0]>'2' || opt[1]))
        throw std::runtime_error("OWN_Q4_GATHER expects 0, 1 or 2");
    const unsigned mode = opt ? unsigned(opt[0]-'0') : 0;
    gather_state[c] = {0, mode};
    slices[0][c].buf=transfer_buffer<float>(c,gather_limit);
    slices[0][c].joined=transfer_buffer<float>(c,gather_limit);
    if (mode) {
        slices[1][c].buf=transfer_buffer<float>(c,gather_limit);
        slices[1][c].joined=slices[0][c].joined;
    }
    std::fprintf(stderr,"host_q4 gather card=%d mode=%u\n",c,mode);
    const unsigned max_slots=prompt_q4::slots(o.q4_block);
    const unsigned stage_rows=prompt_q4::rows(o.q4_block);
    mx_send[c]=transfer_buffer<uint8_t>(c,stage_rows*expert_bytes/o.tp);
    const char *pair=std::getenv("OWN_Q4_PAIR");
    if (pair && std::strcmp(pair,"1")==0)
        mx_up[c]=transfer_buffer<uint8_t>(c,stage_rows*expert_bytes/o.tp);
    const char *nt=std::getenv("OWN_Q4_STAGE_NT");
    mx_stream[c]=nt && std::strcmp(nt,"1")==0 && q4stage::available() &&
                 !(reinterpret_cast<uintptr_t>(mx_send[c])%64) && !((expert_bytes/o.tp)%64) &&
                 !(reinterpret_cast<uintptr_t>(mx_up[c])%64);
    std::fprintf(stderr,"host_q4 staging card=%d nt=%d\n",c,int(mx_stream[c]));
    mx_routes[c]=transfer_buffer<uint32_t>(c,max_slots);
    mx_stage[c] = dalloc<uint8_t>(c,stage_rows*expert_bytes/o.tp);
    mx_ids[c] = dalloc<uint32_t>(c,max_slots);
    // OWN_Q4_FIXED_PAIR=1 (opt-in, needs OWN_Q4_PAIR=1): a fixed (banked) layer's gate + up also share one route
    // readback and one hit/miss map; without it, fixed placement keeps refusing the pair
    if (const char *fp=std::getenv("OWN_Q4_FIXED_PAIR")) mx_fixed_pair=std::strcmp(fp,"1")==0;
    if (mx_fixed_pair && !mx_up[c]) throw std::runtime_error("OWN_Q4_FIXED_PAIR=1 needs OWN_Q4_PAIR=1");
    mx_map_host[c]=transfer_buffer<uint32_t>(c,max_slots);
    mx_map[c]=dalloc<uint32_t>(c,max_slots);
    if (const char *v=std::getenv("OWN_Q4_DEDUPE")) mx_dedupe=std::atoi(v)!=0;
    if (const char *v=std::getenv("OWN_Q4_DOWN_REUSE")) {
        if (v[0]<'0' || v[0]>'2' || v[1]) throw std::invalid_argument("OWN_Q4_DOWN_REUSE expects 0, 1 or 2");
        mx_down_mode=unsigned(v[0]-'0');
    }
    if (mx_down_mode) {
        const char *plan=std::getenv("OWN_Q4_FIXED");
        if (!plan || !*plan || o.tp!=8 || !mx_fixed_pair || !mx_dedupe)
            throw std::invalid_argument("down reuse requires a fixed TP8 pair and dedupe");
        mx_down[c]=transfer_buffer<uint8_t>(c,stage_rows*expert_bytes/o.tp);
    }
    uint32_t slots[prompt_q4::max_slots];
    for (unsigned i=0; i<max_slots; ++i) slots[i]=i;
    qs[c].memcpy(mx_ids[c],slots,max_slots*sizeof(*slots)).wait_and_throw();
}
void record_mx_stage(int c,uint64_t dt_ns,const rusage &before) {
    auto &v=stats[c];
    rusage after{};
    getrusage(RUSAGE_THREAD,&after);
    const uint64_t dmaj=after.ru_majflt>before.ru_majflt?uint64_t(after.ru_majflt-before.ru_majflt):0;
    const uint64_t dmin=after.ru_minflt>before.ru_minflt?uint64_t(after.ru_minflt-before.ru_minflt):0;
    const uint64_t dniv=after.ru_nivcsw>before.ru_nivcsw?uint64_t(after.ru_nivcsw-before.ru_nivcsw):0;
    v.stage+=dt_ns;
    v.stage_majflt+=dmaj; v.stage_minflt+=dmin; v.stage_nivcsw+=dniv;
    v.since_majflt+=dmaj; v.since_nivcsw+=dniv;
    if (dmaj) v.stage_fault_ns+=dt_ns;
    else v.stage_nofault_ns+=dt_ns;
}
// Group the raw router indices once. The existing map is injective for
// deduplicated fixed experts. All three projections consume the same groups
// in queue order, with the original split-bank upload and readback fences.
struct alignas(64) GroupRun {
    const uint32_t *raw=nullptr;
    unsigned slots=0, calls=0;
    const float *input42=nullptr;
    const uint32_t *map42=nullptr;
} group_run[TILES];
// The FP32 projections take groups of 8 rows, the prompt tiles on XMX 16.
// Every projection of a tile reads the same groups, so all must use one kind.
unsigned group_cap() const {
    if(o.q4_dpas42!=o.down85) throw std::logic_error("expert groups need one kernel for all projections");
    return active36 && o.q4_dpas42 ? dpas42::CAP : 8u;
}
sycl::half *scratch42[TILES]={};
unsigned *error42[TILES]={};
void project42(int c,GroupRun &run,const uint32_t *grp,bool per_slot,const uint8_t *w,const float *x,const uint32_t *map,float *out,
               const uint8_t *cold,unsigned hot,unsigned nexp) {
    if(per_slot!=(run.calls==2) || !active36 || mt_heads || run.slots!=1536 || run.calls>unsigned(o.down85?2:1) || !x || !w || !out ||
       !scratch42[c] || !qs[c].is_in_order() || !nexp || nexp>384 ||
       (map ? (hot!=fixed.active() || nexp<hot || !cold) : (nexp!=384 || cold)))
        throw std::runtime_error("invalid DPAS42 projection");
    if(!run.calls){run.input42=x; run.map42=map;}
    else if((run.calls==1 && run.input42!=x) || run.map42!=map)throw std::runtime_error("DPAS42 activation reuse");
    if(run.calls==2)
        dpas42::enqueue<2304,640>(qs[c],w,x,grp,map,out,cold,hot,nexp,scratch42[c],error42[c],true);
    else
        dpas42::enqueue<5120,288>(qs[c],w,x,grp,map,out,cold,hot,nexp,scratch42[c],error42[c],!run.calls);
    ++stats[c].dp42;
}

void mx_rows(int c, const ops41draft::RoutedMXFP4 &k, const uint8_t *w, const float *x,
             const uint32_t *ids, const uint32_t *original, float *y) {
    auto &run=group_run[c];
    if (!run.raw) {
        launch_rows<0>(c,size_t(k.nsl)*k.rows,1024,k,w,x,ids,y);
        return;
    }
    const bool down=run.calls==2;
    if (run.calls>=3 || original!=run.raw || k.nsl!=run.slots || k.spt!=6 || k.w2 ||
        (ids!=original && (ids!=mx_map[c] || !k.cold || !mx_dedupe)) ||
        k.per_slot_x!=down || k.cols!=(down?2304u:5120u) || k.rows!=(down?640u:288u) ||
        k.xtok!=(down?7u*2304u:5120u))
        throw std::runtime_error("MX22 route or projection mismatch");
    if (o.q4_uq && k.nsl==256*6 && ids!=original) {
        if (k.hot!=fixed.active() || k.nexp<k.hot || k.nexp-k.hot>prompt_q4::cold)
            throw std::runtime_error("invalid split bank dimensions");
        const size_t misses=k.nexp-k.hot;
        const bool shifted=run.calls==1 && 2*misses<=prompt_q4::cold;
        if (k.cold!=mx_stage[c]+(shifted ? misses*cold_bytes : 0))
            throw std::runtime_error("incorrect split projection base");
    }
    auto submit_grouped = [&](auto gk, unsigned tile) {
        gk.nexp=k.nexp; gk.hot=k.hot; gk.cold=k.cold; gk.retained86=k.retained86;
        gk.map=ids==original ? nullptr : ids;
        launch_routed(c,gk,tile,k.nsl,w,x,static_cast<const uint32_t *>(egrp[c]),y);
    };
    if (o.q4_dpas42 && active36 && (!down || o.down85)) {
        project42(c,run,egrp[c],down,w,x,ids==original?nullptr:ids,y,k.cold,k.hot,k.nexp);
#ifdef OWN_LAB_TILE106
    } else if (balanced108 && borrowed95.limit && !active36 && (k.nsl==36 || k.nsl==48)) {
        const auto map=ids==original?nullptr:ids;
        if(!mt_heads || !scratch42[c] || !qs[c].is_in_order() || !k.nexp || k.nexp>384 ||
           (k.retained86 && (!map || !k.cold || k.nexp<=k.hot+48u)))
            throw std::runtime_error("invalid balanced verifier");
        if(!run.calls){run.input42=x;run.map42=map;}
        else if((run.calls==1 && run.input42!=x) || run.map42!=map)
            throw std::runtime_error("balanced activation reuse");
        auto compute=[&]<unsigned S>(){
            if(down) dpas42::enqueue<2304,640,S>(qs[c],w,x,egrp[c],map,y,k.cold,k.hot,k.nexp,scratch42[c],error42[c],true,k.retained86);
            else dpas42::enqueue<5120,288,S>(qs[c],w,x,egrp[c],map,y,k.cold,k.hot,k.nexp,scratch42[c],error42[c],!run.calls,k.retained86);
        };
        if(k.nsl==36) compute.template operator()<36>();
        else compute.template operator()<48>();
        ++count108[c].decode;
    } else if (tile106 && borrowed95.limit && ((m2_138 && k.nsl==12) || (m4_128 && k.nsl==24) || k.nsl==6u*6u || k.nsl==6u*8u)) {
#ifdef OWN_LAB_PROFILE141
        if(k.nsl==12) {
            if(!r4_141 || k.rows%4 || active36) throw std::runtime_error("M2 R4 shape");
            submit_grouped(q4group::RoutedMXFP4G2S140<8>{k.rows,k.cols,k.spt,k.xtok,k.per_slot_x},4);
        } else
#endif
        {
            // mx_rows already fixed rows (288 | 640), cols, spt and xtok above.
            if (k.rows%2) throw std::runtime_error("tile106 shape");
            submit_grouped(q4group::RoutedMXFP4G2<8,true,2>{k.rows,k.cols,k.spt,k.xtok,k.per_slot_x},2);
        }
        ++(k.nsl==12 ? hits106[c].two : k.nsl==24 ? hits106[c].four : k.nsl==36 ? hits106[c].six : hits106[c].eight);
#endif
    } else if (o.q4_tile2 && (k.nsl==256*6
#ifdef OWN_LAB_TILE220
        || (k.nsl==128*6 && lane195.limit && partial170 && !active36 && !mt_heads)
#ifdef OWN_LAB_RAGGED245
        || (k.nsl%6==0 && grouped245(k.nsl/6))
#endif
        || (k.nsl%6==0 && grouped272(k.nsl/6))
#endif
    )) {
        submit_grouped(q4group::RoutedMXFP4G2<8,true,2>{k.rows,k.cols,k.spt,k.xtok,k.per_slot_x},2);
        ++stats[c].tiled_calls;
    } else {
        submit_grouped(q4group::RoutedMXFP4G2<8,true>{k.rows,k.cols,k.spt,k.xtok,k.per_slot_x},1);
    }
    ++run.calls;
    ++stats[c].grouped_calls;
}

// Source slices are disjoint and stay immutable until the next in-order
// route readback. The queue consumes the previous projection before any
// chunk overwrites its device buffer. Publish NT stores before each DMA.
void push_chunk(int c,unsigned part,uint8_t *src,size_t bytes,unsigned &sent,
                unsigned ready,bool last,bool &streamed,UpTransfer *u=nullptr) {
    if (ready<sent || ready>prompt_q4::cold || ready-sent>o.q4_chunk)
        throw std::runtime_error("invalid expert chunk");
    if (sent==ready || (!last && ready-sent<o.q4_chunk)) return;
    q4stage::publish(streamed);
    streamed=false;
    const size_t start=size_t(sent)*bytes, len=size_t(ready-sent)*bytes;
    if (u) u->append(start,src+start,len);
    else qs[c].memcpy(mx_stage[c]+start,src+start,len);
    ++stats[c].chunks[part];
    stats[c].chunk_bytes[part]+=len;
    sent=ready;
}
void use_down(int c,DownRoute &r,const std::string &name,const uint32_t *ids,unsigned nsl,
              const float *x,size_t xtok,float *y,bool early) {
    const auto &e=we(name);
    const auto &dp=wgt[c].at(name);
    if (!mx_down_mode || !mx_down[c] || !r.bank || r.bank!=dp.bank || r.card!=c ||
        r.generation!=map_generation[c].value || ids!=r.ids || nsl!=r.slots || r.misses>nsl ||
        r.misses>prompt_q4::rows(o.q4_block) || nsl>prompt_q4::slots(o.q4_block) ||
        dp.packed || !dp.p || dp.p==r.gate || dp.p==r.up ||
        !e.ptr || e.ptr==r.source || e.ptr==r.source_up ||
        e.experts!=384 || e.cols!=2304 || e.rows!=5120 ||
        dp.nrows!=640 || dp.r0!=unsigned(c)*640 ||
        (early ? (mx_down_mode!=2 || r.staged) : (r.staged!=(mx_down_mode==2))) ||
        (r.staged && (r.down!=dp.p || r.source_down!=e.ptr)))
        throw std::runtime_error("invalid down handoff: "+name);
    const size_t rb=size_t(e.cols)/32*17, bytes=dp.nrows*rb;
    auto &v=stats[c];
    const auto t=stamp();
    rusage before{};
    getrusage(RUSAGE_THREAD,&before);
    if (!r.staged) {
        bool streamed=false;
        const bool chunks=early && o.q4_parts==3 && nsl==256*6;
        unsigned sent=0;
        if (!o.q4_host_bank) for (unsigned j=0;j<r.misses;++j) {
            streamed |= q4stage::copy(mx_down[c]+size_t(j)*bytes,
                e.ptr+(size_t(r.order[j])*e.rows+dp.r0)*rb,bytes,mx_stream[c]);
            if (chunks) push_chunk(c,2,mx_down[c],bytes,sent,j+1,j+1==r.misses,streamed);
        }
        r.uploaded=chunks;
        if (chunks && sent!=r.misses) throw std::runtime_error("incomplete down upload");
        q4stage::publish(streamed);
        r.staged=true;
        r.down=dp.p;
        r.source_down=e.ptr;
    }
    if (early) {
        // In the all-projection variant, up is already queued. Its reader
        // precedes every down DMA and the activation gather does not use mx_stage.
        ++v.early_down;
        record_mx_stage(c,stamp()-t,before);
        return;
    }
    const size_t total=size_t(r.misses)*bytes;
    if (o.q4_host_bank) {
        const auto &pool=mx_cold[c].at(e.ptr);
        auto &b=r.batch62;
        if (b.cached && (!decode62[c].ready || b.uploads!=r.misses || dp.bank!=&fixed.banks[b.layer]))
            throw std::runtime_error("cache62 stale down");
        if (r.down63) {
            if (!b.cached || !b.uploads || r.down_table63!=&pool) throw std::runtime_error("cache63 stale down");
            (void)qs[c].ext_oneapi_submit_barrier({*r.down63});
            r.down63.reset();
            ++stats[c].pre63_down;
        } else {
            for (unsigned j=0;j<r.misses;++j)
                cold_dma(c,2,pool,r.order[j],b.cached?b.offsets[j]:j,nullptr,b.cached?region62(c,b,2):nullptr);
        }
    } else if (total && !r.uploaded) qs[c].memcpy(mx_stage[c],mx_down[c],total);
    mx_staged_bytes[c]+=total;
    ++v.down_reuse;
    ++v.projections;
    v.expert_bytes+=total;
    record_mx_stage(c,stamp()-t,before);
    ops41draft::RoutedMXFP4 k{dp.nrows,unsigned(e.cols),nsl,6u,unsigned(xtok),true};
    k.hot=fixed.active();
    k.nexp=k.hot+(r.batch62.cached ? cache_capacity(r.batch62.layer) : r.misses);
    k.cold=r.batch62.cached ? region62(c,r.batch62,2) : mx_stage[c];
    if(r.batch62.partial) {
        k.retained86=region62(c,r.batch62,2);
        k.nexp=k.hot+cache62::max_slots+cache_capacity(r.batch62.layer);
    }
    r.bank=nullptr;
    mx_rows(c,k,static_cast<const uint8_t *>(dp.p),x,mx_map[c],r.ids,y);
}
void target_mx(int c,const std::string &name,const float *x,size_t xtok,
               const uint32_t *ids,float *y,unsigned nsl,bool per_slot,
               const std::string *up_name=nullptr,float *up_y=nullptr,DownRoute *route=nullptr) {
    const auto &e=we(name);
    const auto &dp=wgt[c].at(name);
    if (!nsl || nsl>prompt_q4::slots(o.q4_block) || e.experts!=384 || dp.packed)
        throw std::runtime_error("unexpected target MXFP4 shape: "+name);
    ops41draft::RoutedMXFP4 k{dp.nrows,unsigned(e.cols),nsl,6u,unsigned(xtok),per_slot};
    const auto *raw_ids=ids;
    k.nexp=384;
    auto w=static_cast<const uint8_t *>(dp.p);
    const uint8_t *up=nullptr, *up_bank=nullptr;
    if (up_name) {
        const auto &u=we(*up_name);
        const auto &split=wgt[c].at(*up_name);
        // a fixed pair: both projections banked on the SAME plan bank (one hit/miss map), both resident hot rows
        const bool fixed_pair=dp.bank!=nullptr;
        if (!mx_up[c] || split.packed || per_slot || !up_y ||
            !e.ptr || !u.ptr || u.ptr==e.ptr ||
            u.type!=e.type || u.rows!=e.rows || u.cols!=e.cols || u.experts!=e.experts ||
            split.r0!=dp.r0 || split.nrows!=dp.nrows || split.r0+split.nrows>u.rows ||
            (fixed_pair ? (!mx_fixed_pair || !mx_dedupe || split.bank!=dp.bank || !w || !split.p || split.p==w)
                        : (w || split.p || split.bank)))
            throw std::runtime_error("incompatible spilled gate/up pair: "+name);
        up=u.ptr;
        if (fixed_pair) up_bank=static_cast<const uint8_t *>(split.p);
    }
    if (dp.bank && (!w || !mx_dedupe || (mx_up[c] && !mx_fixed_pair)))
        throw std::runtime_error("incompatible fixed routing: "+name);
    if (route && (!mx_down_mode || !mx_down[c] || !up_bank || route->bank ||
                  !ids || !nsl || nsl%6 || e.cols!=5120 || e.rows!=2304 || dp.r0!=unsigned(c)*288))
        throw std::runtime_error("invalid gate handoff: "+name);
    if (!w || dp.bank) {
        if (o.q4_block>8 && (!dp.bank || !mx_dedupe || !fixed.enabled || o.xchgp8!=3))
            throw std::runtime_error("wide Q4 requires fixed cold staging");
        ++map_generation[c].value;
        const auto *original_ids=ids;
        const size_t rb=size_t(e.cols)/32*17, bytes=dp.nrows*rb;
        if (bytes!=expert_bytes/o.tp || dp.r0+dp.nrows>e.rows)
            throw std::runtime_error("unexpected expert split: "+name);
        // This in-order readback also fences reuse of the previous upload.
        const auto t0=stamp();
        auto host=mx_routes[c];
        qs[c].memcpy(host,ids,nsl*sizeof(uint32_t)).wait_and_throw();
        const auto t1=stamp();
        rusage ru0{};
        getrusage(RUSAGE_THREAD,&ru0);
        for (unsigned s=0; s<nsl; ++s)
            if (host[s]>=384) throw std::runtime_error("invalid expert index");
        uint32_t order[prompt_q4::cold];
        bool streamed=false;
        const bool chunks=o.q4_chunk && nsl==256*6 && dp.bank && up && route && mx_dedupe;
        unsigned gate_sent=0;
        const auto *pool=o.q4_host_bank ? &mx_cold[c].at(e.ptr) : nullptr;
        auto stage_one=[&](size_t slot,uint32_t expert) {
            if (slot>=prompt_q4::rows(o.q4_block)) throw std::runtime_error("Q4 staging overflow");
            if (up) order[slot]=expert;
            if (pool) return cold_dma(c,0,*pool,expert,slot);
            streamed |= q4stage::copy(mx_send[c]+slot*bytes,
                e.ptr+(size_t(expert)*e.rows+dp.r0)*rb,bytes,mx_stream[c]);
            if (chunks) push_chunk(c,0,mx_send[c],bytes,gate_sent,unsigned(slot+1),false,streamed);
        };
        cache62::Batch batch;
        std::optional<sycl::event> up63, down63;   // cache63: set iff this batch's up/down misses were pre-issued
        const ColdRows *down_table63=nullptr;
        if (o.cache62_on && mt_heads) {
            auto &state=decode62[c];
            if (!state.ready || active36 || !pool || !mx_dedupe || !dp.bank || !up ||
                !route || !up_bank || chunks || nsl>cache62::max_slots || mx_down_mode!=2)
                throw std::runtime_error("cache62 unsupported route");
            const unsigned layer=q4fixed::Plan::first+state.batches%18;
            if (dp.bank!=&fixed.banks[layer])throw std::runtime_error("cache62 layer order");
            batch=state.layers[layer-22].plan(*dp.bank,layer,host,nsl,mx_map_host[c],cache_capacity(layer));
#ifdef OWN_LAB_CACHE163
            if(borrowed95.limit) {
#ifdef OWN_LAB_CAP183
                if(batch.cached!=(batch.unique<=cache_capacity(layer)) ||
                   batch.uploads>cache_capacity(layer) || batch.uploads>batch.unique || (!batch.cached && batch.uploads))
#else
                if(!batch.cached || batch.uploads>cache_capacity(layer) || batch.unique>cache_capacity(layer))
#endif
                    throw std::runtime_error("163 fixture bypass");
                auto &v=count163[c];
#ifdef OWN_LAB_RETENTION174
                if(replace174()){
                    if(!cache163_active())throw std::runtime_error("174 stale layout");
                    // Only touch replacement priorities after the real plan has
                    // pinned every requested row. DMA, cache offsets and consumers retain
                    // this plan. No row in the active set can be evicted until a later call.
#ifdef OWN_LAB_CAP183
                    if(!batch.cached)++v.bypass184[layer-22];
                    else v.history[layer-22].update(state.layers[layer-22],batch,cache_capacity(layer),
#else
                    v.history[layer-22].update(state.layers[layer-22],batch,cache_capacity(layer),
#endif
                                               dp.bank->active(),nsl,mx_map_host[c]);
                }
#endif
#ifdef OWN_LAB_FLOW172
                if(profile141()) v.shadow.observe(*dp.bank,layer,host,nsl,batch);
#endif
                unsigned k=unsigned(cache163_active() && layer>=31);
                ++v.steps[k];v.lookup[k]+=batch.unique;v.miss[k]+=batch.uploads;
                for(unsigned j=0;j<batch.uploads;j++){
                    if(batch.offsets[j]>=cache_capacity(layer))throw std::runtime_error("163 upload bound");
                    v.high[k]+=batch.offsets[j]>=32;
                }
            }
#endif
            if(!batch.cached && batch.unique>cache62::max_slots) throw std::runtime_error("cache bypass bounds");
            ++state.batches;
            state.unique+=batch.unique;
            if (batch.cached && batch.uploads) {
                ++stats[c].eligible63;
                stats[c].rows63+=batch.uploads;
            }
            if (batch.cached) state.hits+=batch.unique-batch.uploads;
            else {
                ++state.bypass;
                batch.partial=partial86;
            }
        }
        if (batch.cached) {
            auto *base=region62(c,batch,0);
            for(unsigned j=0;j<batch.uploads;++j) {
                order[j]=batch.experts[j];
                cold_dma(c,0,*pool,order[j],batch.offsets[j],nullptr,base);
            }
            qs[c].memcpy(mx_map[c],mx_map_host[c],nsl*sizeof(uint32_t));
            if (o.cache63_on && batch.uploads) {
                // Issue up and down misses now, before the gate kernel, on the second in-order queue. The host-bank
                // tables come from cold63 (resolved once after init_cold, keyed by layer and part); the gate and up
                // entries are checked against this route's own sources, the down entry again in use_down.
                const auto &t=cold63[c][batch.layer-q4fixed::Plan::first];
                if (!up || t[0]!=pool || t[1]!=&mx_cold[c].at(up) || !t[2] || t[2]==t[0] || t[2]==t[1])
                    throw std::runtime_error("cache63 sources");
                up63=cold_dma63(c,1,*t[1],batch,region62(c,batch,1));
                down63=cold_dma63(c,2,*t[2],batch,region62(c,batch,2));
                down_table63=t[2];
            }
            mx_staged_bytes[c]+=size_t(batch.uploads)*bytes;
            ids=mx_map[c];
            k.hot=fixed.active();
            k.nexp=k.hot+cache_capacity(batch.layer);
            k.cold=base;
        } else if (mx_dedupe) {
            // first-seen order: slot s reads staged expert map[s]; an expert repeated across the block's tokens
            // (or slots) is copied and uploaded once. The map's host copy is fenced like mx_send (readback above).
            int16_t pos[384];
            std::fill_n(pos,384,int16_t(-1));
            unsigned nu=0;
            auto map=mx_map_host[c];
            for (unsigned s=0; s<nsl; ++s) {
                const uint32_t x=host[s];
                if (dp.bank && dp.bank->local[x]>=0) {
                    map[s]=uint32_t(dp.bank->local[x]);
                    continue;
                }
                if (batch.partial && pos[x]<0) {
                    // Freeze the tags, as with the original bypass. On hits
                    // address each projection's retained bank directly.
                    const auto &tags=decode62[c].layers[batch.layer-22].tags;
                    for(unsigned j=0;j<cache_capacity(batch.layer);++j) {
                        if(tags[j]==int(x)) {
                            pos[x]=int16_t(cache62::max_slots+j);
                            ++decode62[c].hits;
                            break;
                        }
                    }
                }
                if (pos[x]<0) {
                    pos[x]=int16_t(nu);
                    stage_one(nu,x);
                    ++nu;
                }
                map[s]=uint32_t(pos[x])+(dp.bank?fixed.active():0);
            }
            if (chunks) push_chunk(c,0,mx_send[c],bytes,gate_sent,nu,true,streamed);
            q4stage::publish(streamed);
            if (nu && !chunks && !pool) qs[c].memcpy(mx_stage[c],mx_send[c],size_t(nu)*bytes);
            qs[c].memcpy(mx_map[c],map,nsl*sizeof(uint32_t));
            mx_staged_bytes[c]+=size_t(nu)*bytes;
            ids=mx_map[c]; k.nexp=nu;
            if (dp.bank) {
                if (k.w2) throw std::runtime_error("fixed bank incompatible with w2 pair: "+name);
                k.hot=fixed.active();
                k.cold=mx_stage[c];
                k.nexp+=k.hot;
                if(batch.partial) {
                    static_assert(cache62::max_slots==48);
                    if(nu>cache62::max_slots || !mt_heads || active36 || nsl>cache62::max_slots || !dp.bank)
                        throw std::runtime_error("partial86 route");
                    batch.uploads=nu;
                    k.retained86=region62(c,batch,0);
                    k.nexp=k.hot+cache62::max_slots+cache_capacity(batch.layer);
                }
            } else w=mx_stage[c];
        } else {
            for (unsigned s=0; s<nsl; ++s)
                stage_one(s,host[s]);
            q4stage::publish(streamed);
            qs[c].memcpy(mx_stage[c],mx_send[c],nsl*bytes);
            mx_staged_bytes[c]+=size_t(nsl)*bytes;
            ids=mx_ids[c]; w=mx_stage[c]; k.nexp=nsl;
        }
        auto &v=stats[c];
        const unsigned uploaded=(batch.cached || batch.partial) ? batch.uploads : k.nexp-k.hot;
        v.projections++; v.expert_bytes+=size_t(uploaded)*bytes;
        ++v.route_reads;
        v.route+=t1-t0;
        record_mx_stage(c,stamp()-t1,ru0);
        if (up) {
            // Gate and up share ids only inside this explicit pair. The map is
            // read-only until the next route readback drains this in-order queue.
            mx_rows(c,k,w,x,ids,raw_ids,y);
            const auto t2=stamp();
            rusage ru1{};
            getrusage(RUSAGE_THREAD,&ru1);
            // staged (cold) experts only: with a fixed bank nexp also counts the 192 hot slots, which stay
            // resident in up's own bank and are never copied
            const unsigned nu=uploaded;
            // Prior qs work is complete at the synchronous route readback.
            // Gate only addresses [0,nu). U can use the next nu slots if
            // the complete pair fits. D is ordered after U on qs as before.
            std::optional<UpTransfer> pending;
            if (o.q4_uq && nsl==256*6 && dp.bank && route && mx_dedupe) {
                if (nu && nu<=prompt_q4::rows(o.q4_block)/2) {
                    pending.emplace(UpTransfer{upqs[c],mx_stage[c]+size_t(nu)*bytes,size_t(nu)*bytes});
                    ++v.upq_pairs;
                    v.upq_max=std::max(v.upq_max,uint64_t(nu));
                } else {
                    ++v.upq_fallback;
                    v.upq_serial_bytes+=size_t(nu)*bytes;
                }
            }
            auto *u=pending ? &*pending : nullptr;
            bool up_streamed=false;
            const bool chunk_up=chunks && o.q4_parts>=2;
            unsigned up_sent=0;
            const auto *second=o.q4_host_bank ? &mx_cold[c].at(up) : nullptr;
            auto *up_base=batch.cached ? region62(c,batch,1) : nullptr;
            if (up_base) k.cold=up_base;
            if (batch.partial) k.retained86=region62(c,batch,1);
            if (up63) {                         // cache63: already queued on upqs; fence the up kernel only
                if (!batch.cached || !second || nu!=batch.uploads || u) throw std::runtime_error("cache63 up");
                (void)qs[c].ext_oneapi_submit_barrier({*up63});
                ++v.pre63_up;
            } else for (unsigned j=0;j<nu;++j) {
                if (second) {
                    cold_dma(c,1,*second,order[j],batch.cached?batch.offsets[j]:j,u,up_base);
                    continue;
                }
                up_streamed |= q4stage::copy(mx_up[c]+size_t(j)*bytes,
                    up+(size_t(order[j])*e.rows+dp.r0)*rb,bytes,mx_stream[c]);
                if (chunk_up) push_chunk(c,1,mx_up[c],bytes,up_sent,j+1,j+1==nu,up_streamed,u);
            }
            // Separate pinned source lets the CPU fill up while gate runs.
            // The serial path overwrites G after its kernel. The second queue uses disjoint slots.
            q4stage::publish(up_streamed);
            if (nu && !chunk_up && !second) {
                if (u) u->append(0,mx_up[c],size_t(nu)*bytes);
                else qs[c].memcpy(mx_stage[c],mx_up[c],size_t(nu)*bytes);
            }
            if (u) {
                if (u->written!=size_t(nu)*bytes) throw std::runtime_error("incomplete up upload");
                (void)qs[c].ext_oneapi_submit_barrier({u->last});
                k.cold=u->dst;
                v.upq_bytes+=u->written;
            }
            mx_staged_bytes[c]+=size_t(nu)*bytes;
            ++v.pairs;
            ++v.projections;
            v.expert_bytes+=size_t(nu)*bytes;
            record_mx_stage(c,stamp()-t2,ru1);
            if (route) {
                route->card=c;
                route->generation=map_generation[c].value;
                route->bank=dp.bank;
                route->gate=w;
                route->up=up_bank;
                route->source=e.ptr;
                route->source_up=up;
                route->ids=original_ids;
                route->slots=nsl;
                route->misses=nu;
                route->batch62=batch;
                route->down63=down63;
                route->down_table63=down_table63;
                route->staged=route->uploaded=false;
                std::copy_n(order,nu,route->order);
            }
            y=up_y;
            if (up_bank) w=up_bank; // hot rows from up's bank, k.cold addresses U misses
        }
    }
    mx_rows(c,k,w,x,ids,raw_ids,y);
}
