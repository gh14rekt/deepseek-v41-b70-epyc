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
#ifdef OWN_LAB_WIDE262
bool coarse262=false;   // boot measurement only: the arithmetic of fresh prompts
bool remask262=true;    // boot measurement only: false repeats the old reads
#endif
bool balanced108=false,coop108=false;
struct alignas(64) Counts108 {
    uint64_t dp=0,shared=0,wire=0,decode=0;
} count108[TILES];
static constexpr size_t offset108=256ull<<20;
#ifdef OWN_LAB_CAP183
// On a full lease use a new key tail beyond all logical rows. Before
// the DPAS guard sit either 8 prompt slots or 300 cached projections.
static constexpr size_t offset215(unsigned limit) {
    return cap183::large(limit)?(234ull<<20):offset108;
}
static constexpr size_t bytes108=size_t(dpas42::NG)*8*dpas42::K*sizeof(uint32_t);
void geometry108(unsigned expected) {
    auto l=arena83.get(0);
    const size_t start_pos=cap183::scratch_start(l.limit), dpas=offset215(l.limit);
    const size_t before=cap183::large(l.limit)?300:rows95(3);
    if(!lab108() || !enabled98() || !pooled83 || !safe76 || !arena83.holds(l) ||
       max_seq!=526336 || g.hd!=512 || l.begin || l.limit!=expected+kv83::Pool::page ||
       l.limit+kv83::Pool::page>start_pos || parked98() || span98.limit || borrowed95.limit ||
       size98+2*page95>=dpas || before*cold_bytes+2*page95>=dpas ||
       dpas+bytes108+3*page95>(cap183::mirror_end(3,false)-start_pos)*1024ull)
        throw std::runtime_error("108 exclusive scratch geometry");
}
void scratch108() {
#ifdef OWN_LAB_C16_236
    if(!idle236())throw std::runtime_error("236 block held at DPAS scratch");
#endif
    const auto limit=arena83.get(0).limit;
    const size_t start_pos=cap183::scratch_start(limit), dpas=offset215(limit);
    for(int c=0;c<8;++c){
        if(!keys83[c][3] || scratch42[c] || error42[c] || !qs[c].is_in_order() ||
           !packed_off85 || !input56[c] || !panel56[c])throw std::runtime_error("108 stale buffer");
        auto p=reinterpret_cast<uint8_t*>(keys83[c][3])+start_pos*1024ull+dpas+page95;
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
void arm108(long rid) {
#ifdef OWN_LAB_PROFILE141
    geometry108(serve184::active(serve184::fast).capacity);
#else
    geometry108(131072);
#endif
#else
static constexpr size_t offset215(unsigned) { return offset108; }
static constexpr size_t bytes108=size_t(dpas42::NG)*8*dpas42::K*sizeof(uint32_t);
void arm108(long rid) {
    auto l=arena83.get(0);
    if(!lab108() || !enabled98() || !pooled83 || !safe76 || !arena83.holds(l) ||
#ifdef OWN_LAB_PROFILE141
       max_seq!=526336 || g.hd!=512 || l.begin || l.limit!=132096+kv83::Pool::page ||
#else
       max_seq!=526336 || g.hd!=512 || l.begin || l.limit!=131072+kv83::Pool::page ||
#endif
       l.limit+kv83::Pool::page>prefix95 || parked98() || span98.limit || borrowed95.limit ||
       size98+2*page95>=offset108 || rows95(3)*cold_bytes+2*page95>=offset108 ||
       offset108+bytes108+3*page95>(max_seq-prefix95)*1024ull)
        throw std::runtime_error("108 exclusive scratch geometry");
#endif
    const char *path=std::getenv("OWN_EXACT108");
    if(!path || std::string(path).size()!=1 || *path<'0' || *path>'2')
        throw std::runtime_error("108 missing control");
    pair101=route104=*path!='0';
    tile106=*path=='2';
#ifdef OWN_LAB_EARLY143
    // Two mandatory diagnostic requests, then ABBA on the same input.
    if(!o.start70 || !o.resident60 || !o.eng_split || rid<510 || rid>560 || rid%10)
        throw std::runtime_error("143 requires exclusive 1214 control and split Engram");
    if(rid>520 && !ready110)throw std::runtime_error("143 diagnostic parity required");
    o.start110=rid==520 || rid==540 || rid==550;
    check110=rid<=520;
    if(check110) {
        ready110=false;
        // Only the two fresh 4K diagnostics. Source 3 is first published at L20.
        // reset_sequence clears native mlen, end98 drops slots 8..15. Check
        // every dormant retained row against the previous prime BEFORE reset.
        unsigned prior=0;
        for(int c=0;c<8;++c) for(int slot=1;slot<8;++slot) {
            auto &v=carry36[c][slot-1];
            for(int t=0;t<split36::width;++t) {
                const long expected=rid==510 ? 0L : long(slot)*split36::width+t+1;
                if(v.length[t]!=expected) throw std::runtime_error("110 unexpected incoming L20 length");
                prior+=v.length[t]!=0;
                v.length[t]=0;
            }
        }
        std::fprintf(stderr,"scratch110 rid=%ld prior_l20=%u\n",rid,prior);
    }
    for(int c=0;c<8;++c)checked110[c]=post143[c]=eng110[c]=0;
#endif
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
#ifdef OWN_LAB_WIDE262
    // An append must equal the native tiles bit for bit. Those use the exact
    // expert and shared kernels, so its spans do too. Fresh prompts keep theirs.
    const bool exact262=serve184::active(rid).joined && !coarse262;
#else
    constexpr bool exact262=false;
#endif
    balanced108=mode==5;
    coop108=mode==6;
    o.q4_dpas42=o.down85=!exact262 && (fp32wire111 || mode==1 || mode==4 || mode==5);
    o.wire85=(mode==2 || mode==4 || mode==5);
    o.shared_mode56=!exact262 && (fp32wire111 || mode==3 || mode==4 || mode==5 || mode==6)?2:0;
#ifdef OWN_LAB_BCS115
    arm115(rid);
#ifdef OWN_LAB_OWNER146
    setup146(rid);
#ifdef OWN_LAB_SKIP161
    setup161(rid);
#ifdef OWN_LAB_RETAINED168
    start168(rid);
#ifdef OWN_LAB_OWNERS176
    start176(rid);
#endif
#endif
#endif
#ifdef OWN_LAB_INDEX147
    setup147();
#ifdef OWN_LAB_CARRY148
    setup148();
#ifdef OWN_LAB_AHEAD152
    setup152();
#endif
#ifdef OWN_LAB_RESIDENT153
    arm153(rid);
#ifdef OWN_LAB_GUARD156
    reset156();
#endif
#endif
#endif
#endif
#endif
#endif
#ifdef OWN_LAB_CAP183
    scratch108();
#else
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
#endif
}
void finishCore170(long rid) {
#ifdef OWN_LAB_BCS115
        finish115(rid);
#ifdef OWN_LAB_OWNER146
        end146(rid);
#ifdef OWN_LAB_SKIP161
        end161(rid);
#ifdef OWN_LAB_RETAINED168
#ifdef OWN_LAB_OWNERS176
        end176(rid);
#endif
        end168(rid);
#endif
#endif
#ifdef OWN_LAB_INDEX147
        end147(rid);
#ifdef OWN_LAB_CARRY148
        end148(rid);
#ifdef OWN_LAB_AHEAD152
        end152(rid);
#endif
#endif
#endif
#endif
#endif
}
#ifdef OWN_LAB_TAIL170
#include "native170.inc"
#endif
#ifdef OWN_LAB_CAP183
// Only at a drained span boundary, before the final span. No prefix
// can be reused after this path. Retire the same device handles as
// normal completion, with checks on the actual prefix of submissions.
void cancel184(){
    if(!serve184::booted || request115!=serve184::fast || !safe76 || !use115 ||
       borrowed95.limit || packed78 || mt_heads || mt_n || bound76 || active36 ||
       phase173.half || span120>=spans120() || cone164.spans!=span120 ||
       bool(span98.limit)!=bool(span120) || cone164.started!=bool(span120) ||
       pos!=start171(span120) || dead167!=3*pre171(span120) || removed166 ||
       cone164.absent!=omit171(span120))
        throw std::runtime_error("184 unsafe abort");
    const unsigned blocks=pre171(span120);
    const unsigned expected=2*grid171().totalLinks(span120,first36(),deep167());
    const unsigned allocated=events173();
    for(auto &t:look152)t.drain();
    for(auto *queues:{&qs,&upqs,&xqs,&cqs,&pfq})
        for(auto &q:*queues)q.wait_and_throw();
    for(int c=0;c<8;c++) {
        auto &v=copy115[c];
        if(!v.copy || !v.pool || v.issued!=v.joined ||
           v.issued+out179[c].skipped!=expected || ow146[c].armed || pub167[c].blocks!=blocks ||
           hold168[c].gates!=blocks || hold168[c].words || !pub167[c].gold.empty())
            throw std::runtime_error("184 outstanding copy or publisher");
        check115(zeCommandListHostSynchronize(v.copy,5000000000ull),"184 abort drain");
        hold168[c].t.check171(blocks);
        owners176[c].n.end(blocks,0,blocks);
    }
    finish178();finish173();finish179();finish181();
#ifdef OWN_LAB_GUARD156
    end156(request115,false);
#endif
    guard_scratch154(request115,false);
    end98(request115);
    for(int c=0;c<8;c++){
        auto &v=copy115[c];
        check115(zeCommandListDestroy(v.copy),"184 abort list");
        for(unsigned j=0;j<allocated;j++)
            check115(zeEventDestroy(v.produced[j]),"184 abort event");
        if(v.second)check115(zeEventPoolDestroy(v.second),"215 release second pool");
        check115(zeEventPoolDestroy(v.pool),"184 abort pool");
        v=Copy115{};
        hold168[c]=Hold168{};
        owners176[c]=OwnerState176{};
        pub167[c]=Publish167{};
        edges166[c]=Edges166{};
    }
    dead167=removed166=0;
    cone164.absent=cone164.spans=0;
    cone164.started=false;
    use115=false;
    snapshot108(request115,"end");
    discard184();
    std::fprintf(stderr,"184 early cancellation checked and drained at span %u\n",span120);
    clean184();
}
#ifdef OWN_LAB_WIDE262
bool poison262=false;   // boot proof only: old upper windows become garbage
// The only owner, wherever the last step of another one was bound.
bool alone276() const {
    const auto l=arena83.get(0);
    return safe76 && !l.begin && l.limit && !l.owner && !arena83.get(1).limit &&
           !arena83.get(2).limit && !arena83.get(3).limit;
}
bool sole262() const {
    const auto l=arena83.get(0);
    return safe76 && !bound76 && !l.begin && l.limit && !l.owner && !arena83.get(1).limit &&
           !arena83.get(2).limit && !arena83.get(3).limit;
}
// The last span of an append is complete. Run every coverage check of a full
// prompt, give the scratch back and leave a joined owner without a borrowed
// cache. The remaining rows continue on the ordinary tiles and verifier.
void close262(){
    const long rid=request115;
    if(!serve184::booted || rid!=serve184::fast || !serve184::active(rid).joined || !safe76 || !use115 || !span98.limit ||
       borrowed95.limit || packed78 || active36 || mt_heads || mt_n || bound76 || skip_head ||
       span120!=spans120() || pos!=grid171().end() || comp_ids.size()!=size_t(pos) || !eng_ahead.empty())
        throw std::runtime_error("262 unfinished append");
    const long end=pos;
    finishCore170(rid);
    for(int c=0;c<8;++c) {
        if(decode62[c].ready || un37[c].bound || un37[c].live || un37[c].next || !qs[c].is_in_order() ||
           (stats[c].dp42==count108[c].dp)==coarse262 || (stats[c].shared56_calls==count108[c].shared)==coarse262)
            throw std::runtime_error("262 layout or arithmetic");
        for(int s=0;s<4;++s)if(tlen[c][s]!=tail170::published(s,unsigned(end)))
            throw std::runtime_error("262 publication");
    }
    end98(rid);
    snapshot93(rid,"end");
    clean184();
}
#endif
void clean184(){
    if(!safe76 || span98.limit || borrowed95.limit || use115 || active36 || packed78 ||
       !cone164.passed || cone164.started || cone164.ready)
        throw std::runtime_error("184 incomplete core release");
    for(int c=0;c<8;c++)if(scratch42[c] || error42[c] || copy115[c].pool || copy115[c].copy ||
            decode62[c].ready || !hold168[c].lower.empty() || !hold168[c].list.empty() ||
            !owners176[c].check.empty() || out179[c].stream || ex178[c].t.pending!=-1 ||
            !check170[c].rings.empty() || !cone164.kv[c].empty() || !cone164.features[c].empty())
        throw std::runtime_error("184 unretired state");
    if(!reference168.empty())throw std::runtime_error("184 stale proof data");
    for(auto &v:ref178)if(!v.empty())throw std::runtime_error("184 stale attention proof");
    for(auto &v:ref179)if(!v.empty())throw std::runtime_error("184 stale FFN proof");
    if(!serve184::booted){
        if(request115!=1080 || complete170!=1080 || !serve184::proof186(serve184::current.tokens))
            throw std::runtime_error("186 unfinished boot proof");
        // clean184 has checked every ownership boundary. Re-arm only
        // inside boot, retaining the final long proof for live requests.
        if(serve184::current.tokens!=serve184::last186){
            cone164.passed=false;
            complete170=0;
        }
    }
    request115=0;
    serve184::current={1,1,65536,false,false};
}
void check184(){
    if(request115!=serve184::fast || !borrowed95.limit || !safe76 || span98.limit ||
       !use173() || !matrix165::candidate177(request115) || !joined178() || !dual178() ||
       !use179() || !early179() || !replace174() || !cache163_active() ||
       keep181()!=(OWN_LAB_COLLAPSE182==2) || omit181()!=(OWN_LAB_COLLAPSE182==1))
        throw std::runtime_error("184 schedule mismatch");
    std::fprintf(stderr,"184 x1=1 owners=1 joined=1 dual=1 ff=1 early=1 post=%d weighted=1 cache=1\n",OWN_LAB_COLLAPSE182);
}
#ifdef OWN_LAB_BORROW217
#include "resume217.inc"
#endif
#endif
void snapshot108(long rid,const char *phase) {
    if(!std::strcmp(phase,"start"))return;
    bool end=!std::strcmp(phase,"end");
    if(!end){
#ifdef OWN_LAB_TAIL170
        if(complete170!=rid || !safe76 || pos!=long(tail170::core(rid)+tail170::rows(rid)) ||
           !borrowed95.limit || span98.limit)
            throw std::runtime_error("170 snapshot before native tail");
#else
        finishCore170(rid);
#endif
#ifndef OWN_LAB_CAP183
        auto v=logits76();
#ifdef OWN_LAB_EARLY143
        for(int c=0;c<8;++c){
            if(eng110[c]!=(o.start110?16u*spans120():0u) || checked110[c]!=(check110?16u:0u) ||
               post143[c]!=checked110[c] || un37[c].resident_groups!=(22-first36())*spans120())
                throw std::runtime_error("110 visit count");
            if(rid==520)for(unsigned j=0;j<16;++j)
                if(!(reference110[c][j]==observed110[c][j])){
                    const auto &a=reference110[c][j], &b=observed110[c][j];
                    std::fprintf(stderr,"110 mismatch card=%d slot=%u len=%d len2=%d len3=%d index=%d eng=%d post=%d\n",
                        c,j,a.len!=b.len,a.len2!=b.len2,a.len3!=b.len3,a.idx!=b.idx,a.eng!=b.eng,a.post!=b.post);
                    throw std::runtime_error("110 diagnostic mismatch");
                }
            std::fprintf(stderr,"start110 rid=%ld card=%d first=%d visits=%u checks=%u post=%u resident=%zu\n",
                rid,c,first36(),eng110[c],checked110[c],post143[c],un37[c].resident_groups);
        }
        if(rid==510)logits110=v;
        if(rid==520){
            if(v.size()!=129280 || logits110.size()!=v.size() ||
               std::memcmp(logits110.data(),v.data(),v.size()*sizeof(float)))
                throw std::runtime_error("110 diagnostic logits");
            ready110=true;
        }
#endif
        auto name=std::string("/out/final-")+std::to_string(rid)+".f32";
        std::ofstream out(name,std::ios::binary);
        out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(float));
        out.close();
        if(!out)throw std::runtime_error("108 prompt logits write failed");
#endif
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
