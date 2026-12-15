// Included in Backend41. Native Q4 lab prompt only. A failed visit aborts the
// isolated process. Never resume from partly advanced window or KV state.
int32_t chunk36(const std::vector<int> &tokens, const std::vector<int32_t> &map, long ahead, bool live_tail=false) {
    using namespace split36;
    const int span=o.q4_span46;
    if(!(span==1 && o.start70) && span!=4 && ((span!=8 && !(span==16 && o.start70)) || o.q4_split36!=4))throw std::runtime_error("invalid prompt span");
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
        n>max_seq || base<0 || base%span_tokens || n%(live_tail ? width : span_tokens) || n-base<span_tokens ||
        static_cast<long>(comp_ids.size())!=base)
        throw std::runtime_error("E1 requires a complete native Q4 TP8 prompt chunk");
    int32_t result=-1;
    int count=0, prefixes=0, tails=0;
    const bool identity=o.q4_split36==1;
    const bool grouped=o.q4_split36==4 || (o.q4_split36==3 && !base);
    if (grouped && (!o.q4_uq || o.prt || mt_rfuse || mt_eu || !o.q4_tile2 || o.q4_groups!=2))
        throw std::runtime_error("E2 requires direct routes, tile2 and independent queue");
#ifdef OWN_LAB_BCS115
    require115(live_tail && span==16 && span120<spans120() &&
               base==long(span120)*4096 && n==long(spans120())*4096,"120 span");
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
            swap36(r.slot);
            const auto next=decode_block_tp(tokens.data()+pos,width);
            swap36(r.slot);
            if (!skip_head) result=next;
            else if (next!=-1) throw std::runtime_error("E1 unexpected head");
            ++count;
            if (r.last()) ++tails;
        },identity,grouped,span,o.q4_tail47,o.resident60,o.start70);
        if (count!=(grouped ? (o.start70?51:o.resident60?41:o.q4_tail47?37:32)*span : visits) || prefixes!=span || tails!=span ||
            (base+span_tokens==n)!=(result>=0)) throw std::runtime_error("E1 incomplete chunk");
    } catch (const std::exception &error) {
        std::fprintf(stderr,"E1 error %.320s\n",error.what());
        std::fprintf(stderr,"E1 aborted base=%ld visit=%d slot=%d layers=[%d,%d)\n",
                     base,count,range36.slot,range36.begin,range36.end);
        std::abort();
    }
#ifdef OWN_LAB_BCS115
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
