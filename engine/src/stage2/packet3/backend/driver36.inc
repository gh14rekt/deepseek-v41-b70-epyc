// Included in Backend41. Native Q4 lab prompt only. A failed visit aborts the
// isolated process. Never resume from partly advanced window or KV state.
int32_t chunk36(const std::vector<int> &tokens, const std::vector<int32_t> &map, long ahead, bool live_tail=false) {
    using namespace split36;
#ifdef OWN_LAB_SPAN171
    const int span=width171();
    if(o.q4_span46!=16 || o.q4_split36!=4 || !o.start70 || span<1 || span>16)
        throw std::runtime_error("171 prompt span");
#else
    const int span=o.q4_span46;
    if(!(span==1 && o.start70) && span!=4 && ((span!=8 && !(span==16 && o.start70)) || o.q4_split36!=4))throw std::runtime_error("invalid prompt span");
#endif
    const int span_tokens=span*width;
    // A live request can consume a full span now and finish on 256-row
    // boundaries later. Never schedule an incomplete span in this visit.
    const long base=pos, n=static_cast<long>(tokens.size());
    if ((o.q4_split36<1 || o.q4_split36>4) || !o.q4_parallel_fill || !o.q4_host_bank || o.q4_block!=width ||
        o.tp!=8 || o.xchgp8!=3 || !o.dspark || (o.dr_last && (dr_keep_from!=n-128 || o.q4_split36!=4)) ||
        (o.q4_tail47 && !o.dr_last) || o.skip39 || o.skip39_check ||
        o.layer_begin!=0 || o.layer_end!=layers || !o.head || o.px || o.idx_split ||
        o.kv_shard || o.mt_dsplit || rwin || tl_path || !mt_small || mt_heads ||
        dr_step || ck1_run || active36 || mt_n || vpos0>=0 || pend_n || pend_state ||
#ifdef OWN_LAB_SPAN171
        n>max_seq || base<0 || base%width || n%width || n-base<span_tokens ||
#else
        n>max_seq || base<0 || base%span_tokens || n%(live_tail ? width : span_tokens) || n-base<span_tokens ||
#endif
        static_cast<long>(comp_ids.size())!=base)
        throw std::runtime_error("E1 requires a complete native Q4 TP8 prompt chunk");
    int32_t result=-1;
    int count=0, prefixes=0, tails=0;
    const bool identity=o.q4_split36==1;
    const bool grouped=o.q4_split36==4 || (o.q4_split36==3 && !base);
    if (grouped && (!o.q4_uq || o.prt || mt_rfuse || mt_eu || !o.q4_tile2 || o.q4_groups!=2))
        throw std::runtime_error("E2 requires direct routes, tile2 and independent queue");
#ifdef OWN_LAB_BCS115
#ifdef OWN_LAB_SPAN171
    require115(live_tail && span120<spans120() && base==start171(span120) &&
               n==grid171().end(),"171 span");
#else
    require115(live_tail && span==16 && span120<spans120() &&
               base==long(span120)*4096 && n==long(spans120())*4096,"120 span");
#endif
#endif
#ifdef OWN_LAB_PROFILE141
    // 0 prefix, 1 produce, 2 consume, 3 last consume without overlap.
    uint64_t wall141[40][4]{};
    unsigned hits141[40][4]{};
#endif
#ifdef OWN_LAB_CONE164
    start164(base,n);
    const bool cut164=span120<Plan164::old(request115,spans120());
#endif
    active36=true;
    try {
        schedule(base,[&](Range r) {
            // decode_block_tp returns only after tp_join and the per-card checks.
            range36=r;
            pos=r.position(base);
            const long end=pos+width;
            if (r.prefix()) {
                if (static_cast<long>(comp_ids.size())!=pos) throw std::runtime_error("E1 prompt history");
                for (long t=pos;t<end;++t) comp_ids.push_back(map.at(tokens[t]));
                eng_ahead.clear();
                for (long t=end;t<n && t-end<ahead;++t) eng_ahead.push_back(map.at(tokens[t]));
                ++prefixes;
            } else if (static_cast<long>(comp_ids.size())!=(identity ? end : base+span_tokens)) {
                throw std::runtime_error("E1 incomplete prefix");
            }
            skip_head=!(r.last() && end==n);
#ifdef OWN_LAB_CONE164
#ifdef OWN_LAB_PUBLISH167
            if(drop167())return;
#endif
            if(omit164())return;
#ifdef OWN_LAB_BAND166
            if(omit166())return;
#endif
#endif
#ifdef OWN_LAB_X1173
#ifdef OWN_LAB_CAP183
            if(span==16 && use173() && r.pass==1 && x1_173::selected(r.begin)) {
#else
            if(use173() && r.pass==1 && x1_173::selected(r.begin)) {
#endif
                if(r.end!=r.begin+1 || !skip_head || span!=16 || phase173.half ||
                   !grouped || width!=256 || first36()!=2)
                    throw std::runtime_error("173 half plan");
                x1_173::visit(r.slot,[&](x1_173::Step step){
#ifdef OWN_LAB_X2178
                    // The preceding A has already performed this B on each rank.
                    if(joined178() && step.half==x1_173::phaseB && !step.direct())return;
#endif
                    phase173=step;
                    range36={step.slot,r.begin,r.end,1};
                    pos=range36.position(base);
                    swap36(step.slot);
                    const auto output=decode_block_tp(tokens.data()+pos,width);
                    swap36(step.slot);
                    if(output!=-1)throw std::runtime_error("173 unexpected head");
                    for(int t=0;t<8;++t)if(un37[t].bound)throw std::runtime_error("173 slot still bound");
                    phase173={-1,0};
                });
                range36=r;
                pos=r.position(base);
                ++count;
                return;
            }
#endif
            swap36(r.slot);
#ifdef OWN_LAB_PROFILE141
#ifdef OWN_LAB_FLOW172
            arm172();
#endif
            const auto t141=profile141() ? stamp() : 0;
#endif
            const auto next=decode_block_tp(tokens.data()+pos,width);
#ifdef OWN_LAB_FF179
            retire179();
#endif
#ifdef OWN_LAB_PROFILE141
            if(t141){
                const int ph=r.pass==2 && r.slot==15 ? 3 : r.pass;
#ifdef OWN_LAB_FLOW172
                const uint64_t dt172=stamp()-t141;
                wall141[r.begin][ph]+=dt172;
                read172(t141,dt172);
#else
                wall141[r.begin][ph]+=stamp()-t141;
#endif
                ++hits141[r.begin][ph];
            }
#endif
            swap36(r.slot);
            if (!skip_head) result=next;
            else if (next!=-1) throw std::runtime_error("E1 unexpected head");
            ++count;
            if (r.last()) ++tails;
#ifdef OWN_LAB_SPAN171
        },identity,grouped,16,o.q4_tail47,o.resident60,o.start70,o.start110
#else
        },identity,grouped,span,o.q4_tail47,o.resident60,o.start70,o.start110
#endif
#ifdef OWN_LAB_RETAINED168
#ifdef OWN_LAB_SPAN171
          ,first36(),span
#else
          ,first36()
#endif
#endif
        );
#ifdef OWN_LAB_CONE164
        if(cut164) {
#ifdef OWN_LAB_PUBLISH167
#ifdef OWN_LAB_SPAN171
            if(deep167() && dead167!=3*pre171(span120+1))throw std::runtime_error("167 omitted count");
#else
            if(deep167() && dead167!=48*(span120+1))throw std::runtime_error("167 omitted count");
#endif
            const int per167=(deep167()?12:15)+2*(15-first36());
#else
            constexpr int per167=15;
#endif
            if(count!=per167*span || prefixes!=span || tails || result!=-1 || base+span_tokens>=n ||
#ifdef OWN_LAB_SPAN171
               cone164.absent!=omit171(span120+1))throw std::runtime_error("164 incomplete early chunk");
#else
               cone164.absent!=32*prior161(span120+1))throw std::runtime_error("164 incomplete early chunk");
#endif
        } else
#endif
#ifdef OWN_LAB_BAND166
        if(band166()) {
#ifdef OWN_LAB_EDGE175
            if(!grouped || span!=16 || !o.start70 || count!=472+32*(15-first36()) || prefixes!=16 || tails!=2 ||
               removed166!=344 || result<0 || base+span_tokens!=n)
#else
            const int lost262=int(lost166(40));
            if(!grouped || span!=int(last262()) || !o.start70 || count!=(51+2*(15-first36()))*span-2*lost262 ||
               prefixes!=span || tails!=span-int(first166(39)) || removed166!=unsigned(2*lost262) || result<0 || base+span_tokens!=n)
#endif
                throw std::runtime_error("166 missing final chunk");
        } else
#endif
        if (count!=(grouped ? (o.start110?53:o.start70?51:o.resident60?41:o.q4_tail47?37:32)*span : visits) || prefixes!=span || tails!=span ||
            (base+span_tokens==n)!=(result>=0)) throw std::runtime_error("E1 incomplete chunk");
    } catch (const std::exception &error) {
        std::fprintf(stderr,"E1 error %.320s\n",error.what());
        std::fprintf(stderr,"E1 aborted base=%ld visit=%d slot=%d layers=[%d,%d)\n",
                     base,count,range36.slot,range36.begin,range36.end);
#ifdef OWN_LAB_CAP183
        // Fail closed without writing a core with private prompts or weights.
        std::fflush(stderr);
        std::_Exit(183);
#else
        std::abort();
#endif
    }
#ifdef OWN_LAB_BCS115
#ifdef OWN_LAB_PROFILE141
    if(profile141()){
        for(int l=0;l<40;++l)for(int ph=0;ph<4;++ph)
            if(hits141[l][ph])std::fprintf(stderr,"visit141 span=%u layer=%d phase=%d count=%u ns=%llu\n",
                span120,l,ph,hits141[l][ph],(unsigned long long)wall141[l][ph]);
    }
#endif
    ++span120;
#endif
    active36=false;
    range36={0,0,40};
    mt_toks=nullptr;
    eng_ahead.clear();
    pos=base+span_tokens;
    skip_head=false;
    std::fprintf(stderr,"split36 base=%ld visits=%d prefixes=%d tails=%d head=%d end=%ld order=%d\n",
                 base,count,prefixes,tails,int(result>=0),pos,o.q4_split36);
    return result;
}
