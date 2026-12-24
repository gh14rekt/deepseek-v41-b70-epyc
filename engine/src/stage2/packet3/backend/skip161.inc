#ifndef OWN_LAB_TOKEN159
#error 161 requires token159
#endif
#ifdef OWN_LAB_CONE164
#include "cone164_plan.inc"
#endif
#include "skip161_plan.inc"
struct alignas(64) Tail161 {
    size_t oldRows=0,oldBatches=0,oldPeer=0,oldCalls=0;
    unsigned shortKV=0,empty=0,dual=0,compared=0,fullA=0,fullB=0;
} tail161[TILES]{};
#ifdef OWN_LAB_CONE164
unsigned prior161(unsigned now) const { return Plan164::prior(request115,spans120(),now); }
unsigned dropped161() const { return prior161(spans120()); }
#include "cone164.inc"
#ifdef OWN_LAB_BAND166
#include "band166.inc"
#endif
#else
unsigned dropped161() const { return Shape161::dropped(request115,spans120()); }
unsigned prior161(unsigned now) const { return Shape161::prior(request115,spans120(),now); }
#endif
#ifdef OWN_LAB_BAND166
#ifdef OWN_LAB_SPAN171
unsigned full161() const { return 40*blocks171()-20*old171()-lost166(40); }
#else
unsigned full161() const { return 16*(40*spans120()-dropped161())-lost166(40)-16*layers167(spans120()); }
#endif
#else
unsigned full161() const { return 16*(40*spans120()-dropped161()); }
#endif
void setup161(long rid) {
    constexpr unsigned pad=136, H=5120, D=512;
    const unsigned off=((xhoM+15u)&~15u)+(2u<<20);
    const size_t span=pad*(H+2*D)+128*D/2+16;
    static_assert(sizeof(act_t)==4 && S39_WIN==128);
    if(!lab108() || request115!=rid || !use115 || o.skip39 || o.skip39_check ||
       o.tp!=8 || !o.head || o.layer_begin || o.layer_end!=40 || g.layers!=40 ||
       is_kv_source(39) || index_slot(39)>=0 || !o.dr_last || !o.dspark ||
       !o.start70 || o.start110 || !o.q4_tail47 || !o.resident60 || !o.pipe49 ||
       g.h!=H || g.hd!=D || g.ototal!=8192 || g.mid!=2304 || o.prt || o.idx_split || any_split() || !xhoM ||
       off<xhoM || off+span>xhoM+mtba_n()*obs() || off+span>base146)
        throw std::runtime_error("161 model, draft or arena");
    for(int c=0;c<8;c++) {
        auto &v=tail161[c];
        v=Tail161{};
        v.oldRows=un37[c].logical_rows;
        v.oldBatches=un37[c].batches;
        v.oldPeer=xp8[c].bytes;
        v.oldCalls=xp8[c].n;
        if(s39_xn[c] || s39_kv[c] || s39_kvn[c] || s39_ring[c] || s39_bad[c] ||
           !qs[c].is_in_order() || !xarena[c] || size_t(off)+span>direct.words)
            throw std::runtime_error("161 live shadow");
#ifdef OWN_LAB_CAP183
        if(!Shape161::shadow(rid,spans120()))continue;
#else
        if(!Shape161::prove(rid))continue;
#endif
        float *a=xarena[c]+off;
        s39_xn[c]=a;
        s39_kv[c]=a+pad*H;
        s39_kvn[c]=a+pad*(H+D);
        s39_ring[c]=reinterpret_cast<uint16_t*>(a+pad*(H+2*D));
        s39_bad[c]=reinterpret_cast<uint32_t*>(a+span-16);
        qs[c].memset(a,0xff,(span-16)*4);
        qs[c].memset(s39_bad[c],0,16*4).wait_and_throw();
    }
}
// Return true when the regular grouped visit has no work remaining.
bool short161(int c) {
    const auto &r=range36;
    const auto &u=un37[c];
    auto &v=tail161[c];
    if(!active146() || !span98.limit || borrowed95.limit || !o.dr_last || mt_heads ||
       r.begin!=39 || r.end!=40 || !u.bound || px_run[c] || packed78 || virtual81>=0 ||
       mx_ready[c] || s39_blk || !ring[c][39] || o.q4_span46!=16)
        throw std::runtime_error("161 invalid tail");
#ifdef OWN_LAB_SPAN171
    const unsigned shift262=span120+1==spans120()?16u-last262():0u;
#else
    constexpr unsigned shift262=0;
#endif
    const unsigned kind=Shape161::early(request115,spans120(),span120,r.slot+shift262,r.pass,
#ifdef OWN_LAB_SPAN171
                                       grid171().shifted(span120,pos)+256L*shift262,long(spans120())*4096-128,dr_skip,skip_head);
#else
                                       pos,dr_keep_from,dr_skip,skip_head);
#endif
#ifdef OWN_LAB_CONE164
    if(kind==1 || kind==2)throw std::runtime_error("164 unexpected short visit");
#endif
    if(kind==1 || kind==2) {
        const auto &z=pipe48[c];
        if(u.live || u.next || !u.previous || u.layer!=38 || u.base!=long(span120)*4096 ||
           u.groups!=17u*(span120+1) || z.armed || z.launched || z.next.raw || z.shared_x ||
           z.layer!=-1 || ow146[c].armed || group_run[c].raw ||
           copy115[c].issued!=copy115[c].joined)
            throw std::runtime_error("161 unresolved producer");
        auto &counter=kind==1?v.shortKV:v.empty;
        if(counter!=16*span120+unsigned(r.slot) || (kind==2 && v.shortKV!=16*(span120+1)))
            throw std::runtime_error("161 skipped visit order");
        if(kind==1)s39_layer(39,c);
        ++counter;
        return true;
    }
    if(kind==3) {
#ifdef OWN_LAB_SPAN171
        if(v.dual!=pre171(span120)+unsigned(r.slot) || v.dual!=v.compared || !s39_bad[c])
#else
        if(v.dual!=16*span120+unsigned(r.slot) || v.dual!=v.compared || !s39_bad[c])
#endif
            throw std::runtime_error("161 shadow order");
        s39_rows(c,39,true);
        ++v.dual;
    }
    ++(r.pass==1?v.fullA:v.fullB);
    return false;
}
void compare161(int c) {
    auto &v=tail161[c];
    if(v.dual!=v.compared) {
        if(!Shape161::prove(request115) || range36.pass!=1 || v.dual!=v.compared+1)
            throw std::runtime_error("161 shadow pairing");
        s39_compare(c);
        ++v.compared;
    }
}
void end161(long rid) {
#ifdef OWN_LAB_CONE164
#ifdef OWN_LAB_BAND166
    finish166(rid);
#endif
    end164(rid);
#ifdef OWN_LAB_SPAN171
    const auto skipped=old171(),
#else
    const auto skipped=16*Plan164::old(rid,spans120()),
#endif
#else
    const auto skipped=16*dropped161(),
#endif
#ifdef OWN_LAB_SPAN171
               proof=Shape161::prove(rid)?blocks171()-last262():0u;
#else
               proof=Shape161::prove(rid)?16*(spans120()-1):0u;
#endif
    for(int c=0;c<8;c++) {
        const auto &v=tail161[c];
        const auto &u=un37[c];
#ifdef OWN_LAB_CONE164
        if(v.shortKV || v.empty || v.dual!=proof || v.compared!=proof ||
#else
        if(v.shortKV!=skipped || v.empty!=skipped || v.dual!=proof || v.compared!=proof ||
#endif
           v.fullA+skipped
#ifdef OWN_LAB_BAND166
               +offset166(39)
#endif
#ifdef OWN_LAB_SPAN171
               !=blocks171() || v.fullB!=v.fullA ||
#else
               !=16*spans120() || v.fullB!=v.fullA ||
#endif
           u.groups!=18*spans120()-dropped161() || u.resident_groups!=(22-first36())*spans120()
#ifdef OWN_LAB_PUBLISH167
               -layers167(spans120())
#endif
               ||
           u.bound || u.live || u.next || !u.previous || u.logical_rows<=v.oldRows ||
#ifdef OWN_LAB_SPAN171
           xp8[c].bytes<=v.oldPeer || xp8[c].n<=v.oldCalls || !o.q4_batch44 || (u.batches-v.oldBatches)*o.q4_batch44!=18*(blocks171()-old171())
#else
           xp8[c].bytes<=v.oldPeer || xp8[c].n<=v.oldCalls || !o.q4_batch44 || (u.batches-v.oldBatches)*o.q4_batch44!=16*u.groups
#endif
#ifdef OWN_LAB_BAND166
               -lost166(40)
#endif
               )
            throw std::runtime_error("161 coverage");
#ifdef OWN_LAB_CAP183
        const bool armed=proof!=0;
        if(armed!=Shape161::shadow(rid,spans120()) || armed!=bool(s39_xn[c]) ||
           armed!=bool(s39_kv[c]) || armed!=bool(s39_kvn[c]) ||
           armed!=bool(s39_ring[c]) || armed!=bool(s39_bad[c]))
            throw std::runtime_error("161 shadow lifetime");
#endif
        if(proof) {
            uint32_t bad[16];
            qs[c].memcpy(bad,s39_bad[c],sizeof bad).wait_and_throw();
            for(auto n:bad)if(n)throw std::runtime_error("161 window or key mismatch");
            s39_xn[c]=s39_kv[c]=s39_kvn[c]=nullptr;
            s39_ring[c]=nullptr;
            s39_bad[c]=nullptr;
        }
        std::fprintf(stderr,"skip161 rid=%ld card=%d full=%u kept=%u empty=%u dual=%u keys=%zu ring=%zu groups=%zu rows=%zu batches=%zu batch=%u peer=%zu gathers=%zu\n",
            rid,c,v.fullA,v.shortKV,v.empty,v.dual,size_t(proof)*128*512,size_t(proof)*128*512,
            size_t(u.groups),size_t(u.logical_rows-v.oldRows),size_t(u.batches-v.oldBatches),o.q4_batch44,
            size_t(xp8[c].bytes-v.oldPeer),size_t(xp8[c].n-v.oldCalls));
    }
}
