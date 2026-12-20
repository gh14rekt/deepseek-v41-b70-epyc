// Greedy packed decode. One row per request, positions may differ. The
// target runs dense projections, MoE, peer exchanges and heads together.
// Only position-sensitive phases visit the private state of each request.
// Every rank has one worker and one ordered queue. No host state is shared
// between workers during a swap. On any failure discard the entire trial.
private:
template<class Fn>
void attention_rows78(int c,Fn fn) {
    if (!packed78) {
        fn(int(mt_n),bpos(),scm[c][px_tok],size_t(px_tok));
        return;
    }
    if (px_tok || MtN::half || mt_n!=packed78) throw std::runtime_error("nested packed attention");
#if defined(OWN_LAB_SERVE184) && defined(OWN_LAB_SCRATCH154)
    // Reject malformed shapes before touching parked state or a row pointer.
    if (!Packed187::end(packed78,mt_n.v,stride79,stride79,0,stride79) ||
        scm[c].size()<size_t(packed78))
        throw std::runtime_error("187 packed attention shape");
#endif
    auto exchange=[&](unsigned i) {
        if(i==bound76)return;
        auto &s=parked76[i];
        using std::swap;
        swap(tlen[c],s.lengths[c]);
        swap(ckv_mirror[c],s.kv[c]);
        swap(ik_mirror[c],s.ik[c]);
        swap(ring[c],s.win[c]);
        swap(sc[c].kv_state,s.key[c]);
        swap(sc[c].score_state,s.score[c]);
    };
    MtN::half=stride79;
    for(int t=0,u=0;t<packed78;t+=stride79,++u) {
        px_tok=t;
        exchange(stride79>1 ? owner79[u] : unsigned(u));
        // Keep all provisional ratio-2 carry rows until per-owner acceptance.
        size_t delta=stride79>1 ? size_t(t+u)*g.hd : 0;
        offset79(c,delta);
        fn(stride79,position78[t],scm[c][t],size_t(t));
        offset79(c,-ptrdiff_t(delta));
        exchange(stride79>1 ? owner79[u] : unsigned(u));
    }
    px_tok=MtN::half=0;
}

public:
struct Result78 {
    int ids[4]{};
    uint64_t bytes=0, reads=0, bypass=0;
    std::vector<float> logits;
};
// The lab initializes owners [0,n). A width-one call uses the bound
// request as a serial reference. The draft stays idle throughout decode.
Result78 greedy78(int n,const int32_t *tokens,const std::vector<int32_t>& map,bool check) {
    if (!safe76 || n<1 || n>4 || n>int(parked76.size()) || (n>1 && bound76>=unsigned(n)) ||
        mt_n || mt_heads || dr_step || active36 || packed78 || vpos0>=0 || !mt_small ||
        !o.head || o.dev_index_check || o.idx_split || o.kv_shard || ixr_on || rwin ||
        o.mt_dsplit || o.px || !o.cache62_on || !eng_ahead.empty() || eng_anchor_asked)
        throw std::runtime_error("greedy78 profile");
    uint64_t before[8]{}, prev[8]{}, bypass[8]{};
    for (int c=0;c<8;++c) {
        if(!decode62[c].ready) switch62(c,true);
        before[c]=stats[c].expert_bytes;
        prev[c]=stats[c].route_reads;
        bypass[c]=decode62[c].bypass;
    }
    safe76=false;
    for(int t=0;t<n;++t) {
        bool bound=n==1 || unsigned(t)==bound76;
        auto &ids=bound ? comp_ids : parked76[t].ids;
        long p=bound ? pos : parked76[t].position;
        if(p<=0 || p>=long(capacity83(bound ? bound76 : unsigned(t))) || p!=long(ids.size()))throw std::runtime_error("greedy78 position");
        ids.push_back(map.at(tokens[t]));
        history78[t]=&ids;
        position78[t]=p;
    }
    // A standalone reference uses the unmodified single-sequence block
    // path, followed by its normal commit. Neither path invokes DSpark.
    Result78 result;
    const auto draft=o.dspark;
    o.dspark=false;
    if(n==1) {
        const bool fast=ck1;
        ck1=false;
        decode_verify_tp(tokens,1,result.ids);
        commit_block(1);
        ck1=fast;
    } else {
#ifdef OWN_LAB_HEAD236
        rows236(n);
#endif
        packed78=n;
        mt_heads=true;
        skip_head=true;
        decode_block_tp(tokens,n);
        mt_heads=skip_head=false;
        packed78=0;
        for(int t=0;t<n;++t) {
            float best=-INFINITY;
            int id=INT32_MAX;
            for(int c=0;c<8;++c) {
                int groups=(tv1[c]-tv0[c]+AM_CH-1)/AM_CH;
                for(int k=t*groups;k<(t+1)*groups;++k) {
                    float v=h_amvm[c][k];
                    int x=h_amim[c][k];
                    if(v>best || (v==best && x<id)) best=v,id=x;
                }
            }
            if(unsigned(id)>=map.size()) throw std::runtime_error("greedy78 invalid token");
            result.ids[t]=id;
            if(unsigned(t)==bound76)++pos;
            else ++parked76[t].position;
        }
    }
    drain76();
    o.dspark=draft;
    for(int t=0;t<n;++t) {
        if(n>1 && unsigned(t)!=bound76)
            for(int c=1;c<8;++c)for(int j=0;j<4;++j)
                if(parked76[t].lengths[c][j]!=parked76[t].lengths[0][j])
                    throw std::runtime_error("greedy78 KV mismatch");
        history78[t]=nullptr;
    }
    if(check)result.logits.resize(n*map.size());
    for(int c=0;c<8;++c) {
        auto bytes=stats[c].expert_bytes-before[c];
        auto reads=stats[c].route_reads-prev[c];
        auto bypassed=decode62[c].bypass-bypass[c];
        if(reads!=18 || (c && (bytes!=result.bytes || bypassed!=result.bypass)))
            throw std::runtime_error("greedy78 traffic");
        result.bytes=bytes;result.reads=reads;result.bypass=bypassed;
        int cols=tv1[c]-tv0[c];
        if(check)for(int t=0;t<n;++t)
            qs[c].memcpy(result.logits.data()+t*map.size()+tv0[c],tlogm[c]+t*cols,cols*4).wait_and_throw();
    }
    return result;
}
private:
