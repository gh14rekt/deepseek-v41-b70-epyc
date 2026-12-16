int32_t retire175(long rid,const std::vector<int> &input,
                  const std::vector<int32_t> &map,int32_t prior) {
    const auto tile=edge175::fixture(rid);
    const int n=tile.size();
    if(!matrix165::next(complete170,rid) || rid!=request115 || !safe76 || bound76 ||
       active36 || mt_heads || dr_step || skip_head || mt_n || vpos0>=0 || packed78 ||
       !span98.limit || !arena83.holds(span98) || borrowed95.limit || o.q4_span46!=16 ||
       pos!=tile.physical || comp_ids.size()!=size_t(pos) || input.size()!=size_t(n) ||
       prior<0 || !eng_ahead.empty() || !o.dr_last || !o.dspark || o.px || !o.q4_host_bank ||
       o.q4_block!=256 || o.tp!=8 || g.h!=5120 || g.hd!=512 || o.kv_shard || o.idx_split)
        throw std::runtime_error("175 live contract");
#ifdef OWN_LAB_TRACE180
    end180(rid);
#endif
    finishCore170(rid);
    for(int t=0;t<n;++t)if(comp_ids[t]!=map.at(input[t]))
        throw std::runtime_error("175 input accounting");
    for(int c=0;c<8;++c){
        auto &v=count175[c];
        if(decode62[c].ready || un37[c].bound || un37[c].live || un37[c].next ||
           !qs[c].is_in_order() || v.head!=1 || v.inject!=1)
            throw std::runtime_error("175 handoff");
        for(unsigned hits:v.window)if(hits!=1)throw std::runtime_error("175 ring coverage");
        for(int s=0;s<3;++s)
            if(v.pending[s]!=1 || v.previous[s]!=unsigned(tile.inactive()!=0) || v.captured[s]!=1)
                throw std::runtime_error("175 final state coverage");
        for(int s=0;s<4;++s){
            const auto used=tile.published(s), extra=tile.retired(s);
            if(tlen[c][s]!=used+extra || !ckv_mirror[c][s] || !ik_mirror[c][s] ||
               src_len[s] || synced[c][s] || !h_ik[s].empty() || !h_ckv[s].empty())
                throw std::runtime_error("175 source cursor");
            // Nothing beyond the real terminal row survives the exclusive
            // prompt lease, even in the slots immediately reused by decode.
            if(extra){
                qs[c].memset(ckv_mirror[c][s]+size_t(used)*512,0,size_t(extra)*512*2);
                qs[c].memset(ik_mirror[c][s]+size_t(used)*128,0,size_t(extra)*128*2);
            }
            tlen[c][s]=used;
            for(int t=0;t<256;++t)mlen[c][s][t]=used;
        }
        qs[c].wait_and_throw();
        v=Counts175{};
    }
    comp_ids.resize(n);
    pos=n;
    dr_keep_from=n-128;
    for(int c=0;c<8;++c)verifyTail170(rid,c,n,tile.valid);
    complete170=rid;
    std::fprintf(stderr,"edge175 rid=%ld real=%d physical=%d active=%u inactive=%u draft=%u+%u windows=320 sources=32 pending=%u heads=8 alternate=%u\n",
                 rid,n,tile.physical,tile.valid,tile.inactive(),tile.inactive(),tile.valid,
                 24u*(tile.valid%2),unsigned(edge175::alternate(rid)));
    return prior;
}
