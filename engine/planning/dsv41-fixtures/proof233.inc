// Preflight for true interleaving. The second owner is actively decoding,
// not just a parked lease. Compare both owners after an identical number of
// speculative steps. Never publish test tokens, logits or intermediate KV.
void proof233(unsigned at=4096, unsigned n=4737,
              std::array<unsigned,3> ends={4352,4608,4736}, unsigned grid=0
#ifdef OWN_LAB_RAGGED245
              ,bool tail245=false
#endif
              ) {
    check(!checking195 && enabled195 && !on233 && solo57 && !lab93 &&
          deferred184.empty() && !wait203 && serve184::booted,"233 preflight start");
    unsigned visits233=3, rows233=640;
#ifdef OWN_LAB_CONE235
    if(narrow235)visits233=5;
#ifdef OWN_LAB_RAGGED245
    if(tail245){
        check(proofing245 && !on245 && !narrow235 && !grid && at==4096 && n==4729 &&
              ends[0]==4352 && ends[1]==4608 && ends[2]==4728,"245 mixed shape");
        visits233=2;
        rows233=632;
    }
#endif
#ifdef OWN_LAB_BLEND242
    if(blend242) {
        check(!grid && !narrow235 && at==4096 && n==8193,"242 preflight shape");
        // First nine tiles span 256 rows each and the last fourteen span 128.
        visits233=23;rows233=4096;
    }
#endif
#endif
#ifdef OWN_LAB_SHORT241
    const auto saved_first=first228;
    if(grid){
        check(n%8==1 && n>at && at%8==0 && !on241 && grid>=first228 &&
              (grid==128 || grid==1152
#ifdef OWN_LAB_SHARE261
               || grid==suffix195::zero261
#endif
              ),"241 preflight shape");
        first228=grid;
        const auto plan=suffix195::plan228(at,n,131072,true,grid);
        check(bool(plan),"241 empty proof plan");
        visits233=rows233=0;
        for(unsigned x=plan.begin;x<plan.end;) {
            if(x==1024){x+=128;continue;}
            unsigned w=!narrow235 && x%256==0 && x+256<=plan.end ? 256:128;
            check(x+w<=plan.end && (x>=1152 || x+w<=1024),"241 mixed index");
            ++visits233;rows233+=w;x+=w;
        }
    }
#else
    check(!grid,"233 unexpected grid");
#endif
    checking195=true;
    const auto old_policy=policy;
    auto clear=[&]{
        be.discard184();
        for(int i=0;i<4;i++){slots[i]=Slot{};lane184[i]=i;}
        share233=Share233{};
        tile233=on233=false;
#ifdef OWN_LAB_RAGGED245
        on245=false;
#endif
        pcur=dcur=0;
        policy=old_policy;
    };
    auto req=[&](int owner,int budget,int n,int prior){
        std::string line="D "+std::to_string(owner+1)+" 131072 "+std::to_string(owner)
            +" "+std::to_string(budget)+" 0 "+std::to_string(n);
        unsigned seed=owner?287:195;
        for(int i=0;i<n;++i){
            seed=seed*1664525u+1013904223u;
            line+=' '+std::to_string(256+int((seed>>8)%32000));
        }
        request(line);
        auto &s=slots[owner];
        check(s.rid==owner+1 && s.used==unsigned(prior) && !s.host198 &&
           lane184[owner]==owner && s.input.size()==size_t(n),"233 preflight admission");
    };
    auto advance=[&](int u,unsigned endpos,bool solo){
        auto &s=slots[u];
        while(s.used<endpos){
            const auto used=s.used;
            prefill(u,solo);
            check(s.used>used && s.used<=endpos,"233 preflight progress");
        }
    };
    auto eq=[](const auto &a,const auto &b){
        return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(a.front())));
    };
    auto same=[&](const auto &a,const auto &b){
        return a.logits.size()==129280 && eq(a.logits,b.logits) && a.history==b.history &&
            eq(a.rings,b.rings) && eq(a.draft,b.draft) && eq(a.mirrors,b.mirrors) &&
            eq(a.state,b.state);
    };
    check(ends.back()==n-1 && ends[0]>at,"233 proof positions");
    typename Model::Proof195 parent,other;
    std::vector<int> predictions;
    std::array<kv83::Lease,4> old_layout{};
    for(int arm=0;arm<2;++arm){
        clear();
#ifdef OWN_LAB_SHORT241
        on241=false;
#endif
        if(at){req(0,1,at,0);advance(0,at,true);}
        req(1,100,385,0);advance(1,385,true);
        auto &dec=slots[1];
        check(dec.rid && dec.anchor>=0 && !slots[0].rid,"233 needs live decoder");
        auto other_before=be.layout195()[1];
        on233=arm;
#ifdef OWN_LAB_RAGGED245
        on245=tail245 && arm;
#endif
#ifdef OWN_LAB_SHORT241
        on241=grid && arm;
#endif
        req(0,1,n,at);
        auto layout=be.layout195();
        check(layout[1]==other_before && layout[0].limit && layout[1].limit,"233 lost neighbour");
        auto &s=slots[0];
        check(bool(s.window195)==bool(arm) && s.shared233==bool(arm),"233 wrong tile path");
        std::vector<int> verdict;
        for(unsigned endpos:ends){
            advance(0,endpos,false);
            check(dec.rid && dec.anchor>=0 && !s.wide98 && layout==be.layout195(),"233 moved state");
            const unsigned owner=1;
#ifdef OWN_LAB_SAMPLE231
            sample231::Stream *streams[1]={};
            const auto r=be.spec79(1,8,&dec.anchor,map,eos,&owner,&dec.left,true,streams);
#else
            const auto r=be.spec79(1,8,&dec.anchor,map,eos,&owner,&dec.left,true);
#endif
            int w=r.verified_width;
            check(w>0 && w<=8 && r.keep[0]>0 && r.keep[0]<=w,"233 draft preflight");
            verdict.push_back(w);verdict.push_back(r.keep[0]);
            verdict.insert(verdict.end(),r.predictions,r.predictions+w);
            verdict.insert(verdict.end(),r.tokens,r.tokens+w);
            emit(dec,r.predictions,r.keep[0]);
            check(dec.rid && dec.anchor>=0,"233 decoder ended early");
        }
        advance(0,n,false);
        check(!s.rid && s.anchor>=0 && s.last195==1 && s.visits195==(arm?visits233:0u) &&
           s.steps195==(n-at+7-(arm?rows233:0))/8 && layout==be.layout195(),"233 missed path");
#ifdef OWN_LAB_RAGGED245
        check(s.tails245==unsigned(tail245 && arm),"245 coverage");
#endif
        verdict.push_back(s.anchor);
        auto a=be.witness195(n,1);
        // Verify the decoder's own position and logits after consuming the
        // pending anchor as one teacher-forced row on its original lease.
        auto saved=dec.held;
        saved.push_back(dec.anchor);
        end(dec,"cancel");
        std::string ext="D 2 131072 1 1 0 "+std::to_string(saved.size());
        for(int v:saved)ext+=' '+std::to_string(v);
        request(ext);
        check(dec.rid==2 && dec.used+1==saved.size() && !dec.window195,"233 decoder reuse");
        advance(1,unsigned(saved.size()),true);
        auto b=be.witness195(unsigned(saved.size()),1);
        verdict.push_back(dec.anchor);
        if(!arm){
            old_layout=layout;parent=std::move(a);other=std::move(b);predictions=std::move(verdict);
        }else{
            // The allocator generation changes across a clean restart. Test
            // stability within each arm and compare the logical layout only.
            for(int i=0;i<4;++i){
                auto lhs=layout[i];lhs.generation=old_layout[i].generation;
                check(lhs==old_layout[i],"233 mixed owner layout");
            }
            check(same(parent,a) && same(other,b) && predictions==verdict &&
                  layout==be.layout195(),"233 mixed owner parity");
        }
    }
    clear();
    checking195=false;
#ifdef OWN_LAB_RAGGED245
    if(tail245)std::fprintf(stderr,"proof245 owners=2 rows=120 logits=129280 rings=1 draft=1 kv=1 parity=1\n");
#endif
#ifdef OWN_LAB_SHORT241
    first228=saved_first;
    on241=false;
    if(grid){
        std::fprintf(stderr,"proof241 held=%u rows=%u grid=%u narrow=%d cone=%d tiles=%u native=%u owners=2 logits=129280 rings=1 draft=1 kv=1 state=1 parity=1\n",
            at,n-at,grid,int(narrow235),int(be.rule235),visits233,rows233);
        return;
    }
#endif
#ifdef OWN_LAB_BLEND242
    if(blend242){
        std::fprintf(stderr,"proof242 wide=9 narrow=14 owners=2 logits=129280 rings=1 draft=1 kv=1 state=1 parity=1\n");
        return;
    }
#endif
    std::fprintf(stderr,"share233 proof owners=2 active=1 tiles=%u decode=3 logits=129280 rings=1 draft=1 kv=1 state=1 parity=1\n",visits233);
}
