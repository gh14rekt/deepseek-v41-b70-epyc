// Named, short-lived lease for native rows after a strict prefix hit. Nothing
// from this scratch epoch survives a return to the owner thread. The live KV
// pool remains intact, including every parked user's lease and canaries.
kv83::Lease lane195{};
unsigned begin195=0;
bool valid195(unsigned rows,bool closing=false) const {
    return lane195.limit && rows==suffix195::block && !span98.limit &&
        !request115 && !borrowed95.limit && !active36 && pooled83 &&
        begin195>=suffix195::floor && begin195%suffix195::block==0 &&
        begin195<=cap183::prompt-rows && begin195+rows<lane195.limit &&
        bound76==lane195.owner && arena83.holds(lane195) &&
        pos==long(begin195+(closing?rows:0u));
}
void extend195(unsigned owner,unsigned cap,unsigned at,const std::vector<int> &input,
               const std::vector<int32_t> &map) {
    constexpr unsigned rows=suffix195::block;
    if(!serve184::booted || !safe76 || !pooled83 || max_seq!=cap183::logical ||
       owner>=4 || request115 || lane195.limit || begin195 || span98.limit ||
       borrowed95.limit || active36 || packed78 || mt_heads || dr_step || skip_head ||
       mt_n || vpos0>=0 || partial170 || pend_state || !eng_ahead.empty() ||
       !o.dr_last || !o.dspark || o.px || !o.q4_host_bank || o.q4_block!=256 ||
       o.tp!=8 || g.h!=5120 || g.hd!=512 || !o.cache62_on || !o.head ||
       at<suffix195::floor || at%rows || at>cap183::prompt-rows ||
       at+rows>=input.size() || input.size()>cap183::prompt || input.size()>=cap ||
       arena83.get(owner).limit!=cap+kv83::Pool::page)
        throw std::runtime_error("195 suffix contract");
    const auto lease=arena83.get(owner);
    // A native tile stages in pool 0. Switch the decode cache out before
    // lending pool 1 to the guarded index scores. bind76 also revalidates
    // physical pointers on every card after any intervening relocation.
    bind76(owner,false,true,2048);
    drain76();
    lane195=lease;
    begin195=at;
    if(!valid195(rows) || comp_ids.size()!=at)
        throw std::runtime_error("195 invalid cursor");
    for(int c=0;c<8;++c){
        for(int s=0;s<4;++s)if(tlen[c][s]!=tail170::published(s,at))
            throw std::runtime_error("195 source before");
        bind170(c,rows,true);
    }
    partial170=true;
    safe76=false;
    for(unsigned i=at;i<at+rows;++i)comp_ids.push_back(map.at(input[i]));
    dr_keep_from=long(input.size())-128;
    const auto next=decode_block_tp(input.data()+at,int(rows));
    drain76();
    partial170=false;
    if(!safe76 || next<0 || !valid195(rows,true) || comp_ids.size()!=at+rows)
        throw std::runtime_error("195 incomplete tile");
    for(int c=0;c<8;++c){
        bind170(c,rows,false);
        for(int s=0;s<4;++s)if(tlen[c][s]!=tail170::published(s,at+rows))
            throw std::runtime_error("195 source after");
    }
    lane195={};
    begin195=0;
}

// Called exclusively by the boot-time synthetic control. Only held data is
// compared. The temporary per-row activation buffer is overwritten each step.
struct Proof195 {
    std::vector<uint16_t> rings,draft,mirrors;
    std::vector<float> state,logits;
    std::vector<int32_t> history;
    std::array<kv83::Lease,4> leases{};
};
std::array<kv83::Lease,4> layout195() const {
    return {arena83.get(0),arena83.get(1),arena83.get(2),arena83.get(3)};
}
Proof195 witness195(unsigned n,unsigned k) {
    if(!safe76 || partial170 || mt_n || mt_heads || active36 || packed78 ||
       request115 || span98.limit || borrowed95.limit || lane195.limit || begin195 ||
       !k || k>8 || ck1 || pos!=long(n) || comp_ids.size()!=n || !arena83.get(bound76).limit ||
       g.vocab!=129280 || n<4096 || n>cap183::prompt)
        throw std::runtime_error("195 proof boundary");
    constexpr unsigned words=128*512;
    Proof195 w;
    w.history.assign(comp_ids.begin(),comp_ids.end());
    w.leases=layout195();
    for(auto l:w.leases)if(l.limit)guard83(l,false);
    w.rings.resize(8*40*words);
    w.draft.resize(8*DR_STAGES*words);
    w.mirrors.resize(8*(size_t(n)+3*(n/2))*640);
    if(n%2)w.state.resize(8*3*1024);
    w.logits.resize(g.vocab);
    size_t off=0;
    int first=0;
    for(int c=0;c<8;++c) {
        if(!decode62[c].ready || space170[c].seen || space170[c].scores ||
           space170[c].marks || !tlogm[c] || tv0[c]!=first || tv1[c]<=first || tv1[c]>g.vocab)
            throw std::runtime_error("195 proof rank");
        for(unsigned l=0;l<40;++l)
            qs[c].memcpy(w.rings.data()+(40*c+l)*words,ring[c][l],words*2);
        for(unsigned l=0;l<DR_STAGES;++l)
            qs[c].memcpy(w.draft.data()+(DR_STAGES*c+l)*words,dring[c][l],words*2);
        for(int si=0;si<4;++si) {
            if(tlen[c][si]!=tail170::published(si,n))throw std::runtime_error("195 proof cursor");
            const size_t count=tlen[c][si];
            qs[c].memcpy(w.mirrors.data()+off,ckv_mirror[c][si],count*512*2);
            off+=count*512;
            qs[c].memcpy(w.mirrors.data()+off,ik_mirror[c][si],count*128*2);
            off+=count*128;
            if(si<3 && n%2){
                auto *base=w.state.data()+(3*c+si)*1024;
                qs[c].memcpy(base,sc[c].kv_state+si*1024,512*4);
                qs[c].memcpy(base+512,sc[c].score_state+si*1024,512*4);
            }
        }
        // The last group is always the verifier. Its final logits are in
        // the last row of tlogm, never in the prompt's one-head tlog.
        const size_t cols=tv1[c]-tv0[c];
        qs[c].memcpy(w.logits.data()+first,tlogm[c]+(k-1)*cols,cols*4);
        first=tv1[c];
        qs[c].wait_and_throw();
    }
    if(off!=w.mirrors.size() || first!=g.vocab)
        throw std::runtime_error("195 proof extent");
    for(float x:w.logits)if(!std::isfinite(x))throw std::runtime_error("195 non-finite target");
    return w;
}
