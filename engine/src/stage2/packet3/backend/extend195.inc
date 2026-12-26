// Named, short-lived lease for native rows after a strict prefix hit. Nothing
// from this scratch epoch survives a return to the owner thread. The live KV
// pool remains intact, including every parked user's lease and canaries.
kv83::Lease lane195{};
unsigned begin195=0;
#ifdef OWN_LAB_RAGGED245
unsigned target245=0;
#endif
#ifdef OWN_LAB_HEAD267
unsigned lead267=0;      // rows of a head that starts off the 128-row grid
#endif
#ifdef OWN_LAB_CONE235
// Only the guarded path can change the layer bound. All unvalidated requests use 40.
bool rule235=false,probe235=false,log235=false;
int end235=0;
struct Tile235 {
    unsigned at=0,rows=0,blocks=0;
    std::vector<uint16_t> rings,mirrors;
    unsigned nonfinite=0,max_abs=0;
};
std::vector<Tile235> trace235;
// Read back in the closed proof only. No IDs, rows or activations are logged.
void record235(unsigned at,unsigned rows,int blocks) {
    constexpr size_t words=128*512;
    const unsigned end=at+rows;
    if((at|rows)%128 || !safe76 || pos!=long(end) || !probe235)
        throw std::runtime_error("235 proof cursor");
    trace235.emplace_back();
    auto &t=trace235.back();t.at=at;t.rows=rows;t.blocks=unsigned(blocks);
    t.rings.resize(8*40*words);
    t.mirrors.resize(8*(size_t(rows)+3*(rows/2))*640);
    size_t off=0;
    std::vector<uint16_t> draft(8*DR_STAGES*words);
    for(int c=0;c<8;++c){
        for(int l=0;l<40;++l)
            qs[c].memcpy(t.rings.data()+(40*c+l)*words,ring[c][l],words*2);
        for(int l=0;l<DR_STAGES;++l)
            qs[c].memcpy(draft.data()+(DR_STAGES*c+l)*words,dring[c][l],words*2);
        for(int si=0;si<4;++si) {
            const size_t first=tail170::published(si,at),last=tail170::published(si,end);
            if(size_t(tlen[c][si])!=last || last<=first || off+(last-first)*640>t.mirrors.size())
                throw std::runtime_error("235 source cursor");
            qs[c].memcpy(t.mirrors.data()+off,ckv_mirror[c][si]+first*512,(last-first)*512*2);
            off+=(last-first)*512;
            qs[c].memcpy(t.mirrors.data()+off,ik_mirror[c][si]+first*128,(last-first)*128*2);
            off+=(last-first)*128;
        }
    }
    for(int c=0;c<8;++c)qs[c].wait_and_throw();
    if(off!=t.mirrors.size())throw std::runtime_error("235 mirror shape");
    auto finite=[&](const std::vector<uint16_t> &data){
        for(auto w:data){
            const unsigned v=unsigned(w)&0x7fffu;
            t.nonfinite+=v>=0x7f80u;
            t.max_abs=std::max(t.max_abs,v);
        }
    };
    // Both WindowAppendM and DraftKvRows explicitly round to BF16.
    finite(t.rings);finite(draft);
    if(t.nonfinite)throw std::runtime_error("235 nonfinite BF16 ring value");
}
#endif
bool valid195(unsigned rows,bool closing=false) const {
    return lane195.limit && (
#ifdef OWN_LAB_HEAD267
        lead267 ? (rows==lead267 && !target245 && begin195>=suffix195::floor && rows>=suffix195::least267 &&
                   !(begin195%suffix195::keep245) && begin195%suffix195::block+rows==suffix195::block) :
#endif
#ifdef OWN_LAB_RAGGED245
        target245 ? (rows && lane195.limit>kv83::Pool::page &&
                     rows==suffix195::ragged245(begin195,target245,lane195.limit-kv83::Pool::page)) :
#endif
        (rows==suffix195::block || (rows==suffix195::align && suffix195::large218(begin195)))) && !span98.limit &&
        !request115 && !borrowed95.limit && !active36 && pooled83 &&
        suffix195::native_at(begin195) &&
#ifdef OWN_LAB_HEAD267
        (lead267 || begin195%suffix195::block==0) &&
#else
        begin195%suffix195::block==0 &&
#endif
        begin195<=cap183::prompt-rows && begin195+rows<lane195.limit &&
        bound76==lane195.owner && arena83.holds(lane195) &&
        pos==long(begin195+(closing?rows:0u));
}
#ifdef OWN_LAB_RAGGED245
// Grouping and two-row dispatch must agree on all three expert projections.
// Validate the admitted range in the same live lease at both call sites.
bool grouped245(unsigned rows) const {
#ifdef OWN_LAB_HEAD267
    if(lead267)return rows==lead267 && !(rows%8) && partial170 && !mt_heads && valid195(rows);
#endif
    return target245 && rows>=96 && rows<=120 && !(rows%8) && partial170 &&
           !mt_heads && valid195(rows);
}
#endif
// The rest of a fresh prompt after its last whole block of 256: at most two launches of up to 128 rows. Its experts are
// grouped like those of a tile. Every slot keeps its own sum in the same order, so any number of rows will do.
bool grouped272(unsigned rows) const {
    return span98.limit && !lane195.limit && !borrowed95.limit && partial170 && !active36 && !mt_heads &&
           rows>=3 && rows<=128;
}
void extend195(unsigned owner,unsigned cap,unsigned at,const std::vector<int> &input,
               const std::vector<int32_t> &map
#ifdef OWN_LAB_CONE235
               ,bool small235=false
#ifdef OWN_LAB_RAGGED245
               ,unsigned tail245=0
#endif
#ifdef OWN_LAB_HEAD267
               ,unsigned head267=0
#endif
#endif
               ) {
#ifdef OWN_LAB_RAGGED245
    if(target245 || (tail245 && (small235 || probe235 ||
         tail245!=suffix195::ragged245(at,input.size(),cap))))
        throw std::runtime_error("245 geometry");
#endif
#ifdef OWN_LAB_HEAD267
    if(lead267 || (head267 && (small235 || tail245 || probe235 ||
         head267!=suffix195::head267(at,input.size(),cap))))
        throw std::runtime_error("267 geometry");
    const unsigned grid=head267?suffix195::keep245:0;
#else
    constexpr unsigned grid=0;
#endif
    const unsigned rows=
#ifdef OWN_LAB_HEAD267
        head267?head267:
#endif
#ifdef OWN_LAB_RAGGED245
        tail245?tail245:
#endif
#ifdef OWN_LAB_CONE235
        small235?suffix195::block:
#endif
        suffix195::width(at,input.size());
    if(!serve184::booted || !safe76 || !pooled83 || max_seq!=cap183::logical ||
       owner>=4 || request115 || lane195.limit || begin195 || span98.limit ||
       borrowed95.limit || active36 || packed78 || mt_heads || dr_step || skip_head ||
       mt_n || vpos0>=0 || partial170 || pend_state || !eng_ahead.empty() ||
       !o.dr_last || !o.dspark || o.px || !o.q4_host_bank || o.q4_block!=256 ||
       o.tp!=8 || g.h!=5120 || g.hd!=512 || !o.cache62_on || !o.head ||
       !suffix195::native_at(at) ||
#ifdef OWN_LAB_RAGGED245
       at%(grid?grid:tail245?suffix195::block:rows) ||
#else
       at%(grid?grid:rows) ||
#endif
       at>cap183::prompt-rows ||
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
#ifdef OWN_LAB_RAGGED245
    target245=tail245?unsigned(input.size()):0u;
#endif
#ifdef OWN_LAB_HEAD267
    lead267=head267;
#endif
    if(!valid195(rows) || comp_ids.size()!=at)
        throw std::runtime_error("195 invalid cursor");
    for(int c=0;c<8;++c){
        for(int s=0;s<4;++s)if(tlen[c][s]!=(at?tail170::published(s,at):0))
            throw std::runtime_error("195 source before");
        bind170(c,rows,true);
    }
    partial170=true;
    safe76=false;
    for(unsigned i=at;i<at+rows;++i)comp_ids.push_back(map.at(input[i]));
    dr_keep_from=long(input.size())-128;
#ifdef OWN_LAB_TILE220
    static_assert(ops41sycl::RUGrp::MAXU>=6*256 && ops41sycl::RUGrp::CAP>=8);
    static_assert(ops41sycl::ExpertGroupPM::SMAX>=6*256 && ops41sycl::ExpertGroupPM::EMAX>=384);
    uint64_t before220[8][3]{};
    for(int c=0;c<8;++c){
        before220[c][0]=stats[c].grouped_layers;
        before220[c][1]=stats[c].grouped_calls;
        before220[c][2]=stats[c].tiled_calls;
    }
#endif
#ifdef OWN_LAB_CONE235
    // A head always runs every layer, whatever follows it.
    const int blocks235=
#ifdef OWN_LAB_HEAD267
        lead267 ? 40 :
#endif
        rule235 ? cone235::blocks(long(input.size())-long(at+rows)) : 40;
    if(end235 || blocks235<cone235::full || blocks235>40)throw std::runtime_error("235 tile bound");
    end235=blocks235==40 ? 0 : blocks235;
    int32_t next=-1;
#ifdef OWN_LAB_RAGGED245
    if(target245 && blocks235!=40)throw std::runtime_error("245 incomplete layers");
#endif
    try { next=decode_block_tp(input.data()+at,int(rows)); }
    catch(...) { end235=0; throw; }
    end235=0;
#else
    const auto next=decode_block_tp(input.data()+at,int(rows));
#endif
    drain76();
    partial170=false;
    if(!safe76 || next<0 || !valid195(rows,true) || comp_ids.size()!=at+rows)
        throw std::runtime_error("195 incomplete tile");
    for(int c=0;c<8;++c){
#ifdef OWN_LAB_TILE220
#ifdef OWN_LAB_CONE235
        const uint64_t ran220=uint64_t(blocks235);
#else
        const uint64_t ran220=40;
#endif
        if(stats[c].grouped_layers-before220[c][0]!=ran220 ||
           stats[c].grouped_calls-before220[c][1]!=3*ran220 ||
           stats[c].tiled_calls-before220[c][2]!=3*ran220) {
            std::fprintf(stderr,"coverage220 rank=%d rows=%u expected=%zu layers=%zu calls=%zu tiled=%zu\n",
                  c,unsigned(rows),size_t(ran220),size_t(stats[c].grouped_layers-before220[c][0]),
                  size_t(stats[c].grouped_calls-before220[c][1]),size_t(stats[c].tiled_calls-before220[c][2]));
            throw std::runtime_error("220 incomplete grouped suffix");
        }
#endif
#ifdef OWN_LAB_CONE235
        bind170(c,rows,false,blocks235);
#else
        bind170(c,rows,false);
#endif
        for(int s=0;s<4;++s)if(tlen[c][s]!=tail170::published(s,at+rows))
            throw std::runtime_error("195 source after");
    }
    lane195={};
    begin195=0;
#ifdef OWN_LAB_RAGGED245
    target245=0;
#endif
#ifdef OWN_LAB_HEAD267
    lead267=0;
#endif
#ifdef OWN_LAB_CONE235
    if(probe235)record235(at,rows,blocks235);
    if(log235)std::fprintf(stderr,"tile235 rows=%u blocks=%d\n",rows,blocks235);
#endif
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
       g.vocab!=129280 || n<suffix195::proof_min || n>cap183::prompt)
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
