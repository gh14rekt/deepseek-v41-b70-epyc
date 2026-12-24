#ifndef OWN_LAB_SKIP161
#error 164 requires 161 coverage counters
#endif
struct Cone164 {
    unsigned spans=0, absent=0;
    bool started=false;
    // Private proof data remain on host in this one isolated worker.
    std::array<std::vector<uint16_t>,8> kv;
    std::array<std::vector<float>,8> features;
    bool ready=false, passed=false;
} cone164;
void fresh164(bool fresh) {
    auto &v=cone164;
    if(!span98.limit || borrowed95.limit || fresh!=(span120==0) ||
       (fresh && (v.started || v.spans || v.absent)) || (!fresh && !v.started))
        throw std::runtime_error("164 fresh exclusive prompt required");
    if(!fresh)return;
    for(int L=21;L<40;L++)
        if(is_kv_source(L) || src_index(L)!=3 || isrc_for(L)!=3+(L-20)/4 ||
           index_slot(L)!=(L%4==0 ? 3+(L-20)/4:-1))
            throw std::runtime_error("164 unknown source");
    v.started=true;
    for(int c=0;c<8;c++)for(int l=20;l<40;l++) {
        if(!ring[c][l])throw std::runtime_error("164 missing ring");
        // reset_sequence cleared all rows, or an append left its own history
        // here. No later span may read it. In the alternate proof fill
        // omitted historical windows with a distinct finite bit pattern.
        if(request115==1080
#ifdef OWN_LAB_WIDE262
           || (poison262 && last262()==16)
#endif
           )qs[c].memset(ring[c][l],0x34,128*512*2);
    }
}
void start164(long base,long n) {
    auto &v=cone164;
    if(!v.started || v.spans!=span120 || !span98.limit || borrowed95.limit ||
       bound76 || packed78 || virtual81>=0 || mt_heads || !o.dr_last ||
#ifdef OWN_LAB_SPAN171
       v.absent!=omit171(span120))
#else
       v.absent!=32*prior161(span120))
#endif
        throw std::runtime_error("164 prompt state");
#ifdef OWN_LAB_SPAN171
    if(base!=start171(span120) || n!=grid171().end() || dr_keep_from!=n-128 ||
       (span120+1==spans120() && width171()!=int(last262())))
        throw std::runtime_error("171 span geometry");
    Plan164::block(span120,spans120(),long(span120)*4096,long(spans120())*4096,
                   long(spans120())*4096-128,v.spans==0);
#else
    Plan164::block(span120,spans120(),base,n,dr_keep_from,v.spans==0);
#endif
    ++v.spans;
}
bool omit164() {
    const auto &r=range36;
    if(r.begin<22 || span120>=Plan164::old(request115,spans120()))return false;
    auto &v=cone164;
#ifdef OWN_LAB_SPAN171
    if(r.begin>=40 || r.end!=r.begin+1 || r.pass<1 || r.pass>2 ||
       pos!=grid171().at(span120,r.slot) || !skip_head || pos+256>grid171().end()-Source167::need ||
       v.absent!=omit171(span120)+unsigned(((r.begin-22)*2+r.pass-1)*width171()+r.slot))
        throw std::runtime_error("171 cone visit");
    if(v.absent==omit171(span120))for(int c=0;c<8;c++) {
#else
    Plan164::gap(v.absent-32*prior161(span120),r.begin,r.end,r.pass,r.slot,pos,dr_keep_from,skip_head);
    if((v.absent%(18*32))==0)for(int c=0;c<8;c++) {
#endif
        const auto &u=un37[c];
        const auto &z=pipe48[c];
        if(u.bound || u.live || u.next || u.layer!=
#ifdef OWN_LAB_PUBLISH167
           (deep167()?19:21)
#else
           21
#endif
#ifdef OWN_LAB_SPAN171
           || u.base!=start171(span120) ||
#else
           || u.base!=long(span120)*4096 ||
#endif
           u.groups || u.resident_groups!=(22-first36())*(span120+1)
#ifdef OWN_LAB_PUBLISH167
           -layers167(span120+1)
#endif
            || z.armed || z.launched || z.next.raw ||
           z.shared_x || z.x4 || z.layer!=-1 || ow146[c].armed || group_run[c].raw ||
           copy115[c].issued!=copy115[c].joined || carry148[c].reads)
            throw std::runtime_error("164 unresolved L21 or early read");
    }
    ++v.absent;
    return true;
}
void end164(long rid) {
    static_assert(DR_WIN==128 && DR_STAGES==3);
    auto &v=cone164;
#ifdef OWN_LAB_SPAN171
    if(!v.started || v.spans!=spans120() || v.absent!=36*old171() ||
#else
    if(!v.started || v.spans!=spans120() || v.absent!=32*dropped161() ||
#endif
#ifdef OWN_LAB_SPAN171
       !safe76 || pos!=grid171().end())
#else
       !safe76 || pos!=long(v.spans)*4096)
#endif
        throw std::runtime_error("164 missing span");
    const bool save=rid==1070, compare=rid==1080;
    if((save && (v.ready || v.passed)) || (compare && (!v.ready || v.passed)) ||
       (!save && !compare && rid!=1010 && (!v.passed || v.ready)))
        throw std::runtime_error("164 proof order");
    constexpr unsigned kv=128*512, features=128*3*5120;
    for(int c=0;c<8;c++) {
        auto &gold=v.kv[c];
        auto &target=v.features[c];
        if(save || compare){
            std::vector<uint16_t> window((20+DR_STAGES)*kv);
            std::vector<float> feat(features);
            for(unsigned l=20;l<40;l++)
                qs[c].memcpy(window.data()+(l-20)*kv,ring[c][l],kv*2);
            for(unsigned s=0;s<DR_STAGES;s++)
                qs[c].memcpy(window.data()+(20+s)*kv,dring[c][s],kv*2);
            qs[c].memcpy(feat.data(),dfeat[c]+features,features*4).wait_and_throw();
            if(!std::all_of(feat.begin(),feat.end(),[](float f){return std::isfinite(f);}))
                throw std::runtime_error("164 nonfinite draft features");
            if(save) {gold.swap(window);target.swap(feat);}
            else {
                if(gold!=window || target.size()!=features || std::memcmp(target.data(),feat.data(),4*features))
                    throw std::runtime_error("164 retained window or draft mismatch");
                std::vector<uint16_t>().swap(gold);
                std::vector<float>().swap(target);
            }
        }
        std::fprintf(stderr,"cone164 rid=%ld card=%d spans=%u skipped=%u poisoned=%u compared=%u draft=%u features=%u\n",
            rid,c,v.spans,v.absent,compare?20*kv:0u,compare?20*kv:0u,
            compare?DR_STAGES*kv:0u,compare?features:0u);
    }
    if(save)v.ready=true;
    if(compare){v.ready=false;v.passed=true;}
    v.started=false;v.absent=v.spans=0;
}
