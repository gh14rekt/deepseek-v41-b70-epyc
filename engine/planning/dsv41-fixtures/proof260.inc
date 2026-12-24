// Last preflight before READY. Synthetic tokens only. A conversation that left
// its lane for the shelf, moved to lane zero, or used the split index layout
// must continue bit for bit as one that never moved. Brief: return from the shelf
// after a wide prompt of another workspace, then the move to lane zero.
void proof260(bool brief=false){
    check(serve184::booted && enabled195 && !checking195 && !proofing260 && !lab93 && solo57 &&
          deferred184.empty() && shelf260.empty(),"260 preflight state");
    const auto old_policy=policy;
    checking195=proofing260=true;
    auto clear=[&]{
        be.discard184();
        for(int i=0;i<4;i++){slots[i]=Slot{};lane184[i]=i;spaces260[i]=0;}
        shelf260.clear();
        pcur=dcur=0;policy=old_policy;
#ifdef OWN_LAB_SHARE233
        share233=Share233{};tile233=false;
#endif
    };
    auto same=[](const auto &a,const auto &b){
        return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(a.front())));
    };
    auto parity=[&](const auto &a,const auto &b){
        return same(a.history,b.history) && same(a.rings,b.rings) && same(a.draft,b.draft) &&
               same(a.mirrors,b.mirrors) && same(a.state,b.state) && same(a.logits,b.logits) &&
               a.logits.size()==129280;
    };
    // Runs to the first token. Returns the lane.
    auto ask=[&](unsigned owner,uint64_t space,unsigned seed,unsigned n,size_t used,int budget=1,int cap=131072){
        request("W 1 "+std::to_string(owner)+" "+std::to_string(space));
        std::string line="D 1 "+std::to_string(cap)+" "+std::to_string(owner)+" "+std::to_string(budget)+
                         " 0 "+std::to_string(n);
        for(unsigned i=0;i<n;++i){
            seed=seed*1664525u+1013904223u;
            line+=' '+std::to_string(256+int((seed>>8)%32000));
        }
        request(line);
        const unsigned u=unsigned(lane184[owner]);
        auto &s=slots[u];
        check(s.rid==1 && s.used==used && s.input.size()==n && !s.host198 && s.space260==space,"260 admission");
        while(s.rid && s.anchor<0){
            const auto before=s.used;
            prefill(int(u),true);
            check(s.used>before,"260 stalled");
        }
        check(s.used==n && s.anchor>=0 && s.held.size()==n && bool(s.rid)==(budget>1),"260 completion");
        return u;
    };
    typename Model::Proof195 ref;
    int first=-1;
    for(unsigned arm=0;arm<3;++arm){
        if(brief && arm==1)continue;
        clear();
        ask(0,7,260,4352,0);
        if(arm==1){
            ask(0,7,261,600,0);                     // ordinary admission over a live lane
            check(shelf260.size()==1 && shelf260[0].held.size()==4352,"260 short displacement");
        }
        if(arm==2){
            ask(0,8,261,4400,0);                    // exclusive wide prompt of another workspace
            check(shelf260.size()==1,"260 wide displacement");
            ask(0,8,260,4481,0);                    // same tokens, other workspace: nothing to find
            check(shelf260.size()==2,"260 workspace isolation");
        }
        const unsigned u=ask(0,7,260,4481,4352);
        check(shelf260.size()==(arm==2?2u:0u),"260 shelf account");
        auto w=be.witness195(4481,slots[u].last195);
        if(!arm){ref=std::move(w);first=slots[u].anchor;}
        else check(parity(ref,w) && first==slots[u].anchor,"260 shelf parity");
    }
#ifdef OWN_LAB_SHARE261
    // Eight ranks with an eighth of the rows each, against every rank with all.
    // Short and scored sources, candidate-only layers, wide, narrow and ragged.
    if(!brief)for(auto shape:std::array<std::array<unsigned,2>,3>{{{4352,5641},{1151,3009},{20480,21617}}})for(unsigned arm=0;arm<2;++arm){
        clear();
        ask(0,7,262,shape[0],0);
        be.share261=arm!=0;
        const unsigned u=ask(0,7,262,shape[1],shape[0]);
        be.share261=true;
        check(slots[u].visits195>=4,"261 tile coverage");
        auto w=be.witness195(shape[1],slots[u].last195);
        if(!arm)ref=std::move(w);
        else check(parity(ref,w),"261 shared index parity");
    }
#else
    // Split index layout against the ordinary wide tile.
    for(unsigned arm=0;arm<2;++arm){
        clear();
        ask(0,7,262,4352,0);
        be.force260=arm!=0;
        const unsigned u=ask(0,7,262,5641,4352);
        be.force260=false;
        check(slots[u].visits195>=4,"260 split coverage");
        auto w=be.witness195(5641,slots[u].last195);
        if(!arm)ref=std::move(w);
        else check(parity(ref,w),"260 split parity");
    }
#endif
    // Lane zero in place, then the same conversation restored into another lane.
    std::vector<int> gold;
    for(unsigned arm=0;arm<2;++arm){
        clear();
        constexpr int whole=524288,budget=300000;
        ask(0,7,263,4352,0,budget,whole);
        request("C 1");
        if(arm){
            ask(1,9,264,4352,0);
            check(lane184[0]!=0 && slots[lane184[0]].host198,"260 parked lane");
        }
        const unsigned u=ask(0,7,263,4481,4352,budget,whole);
        auto &s=slots[u];
        check(!u && !lane184[0] && s.verifier217==2 && s.tail95,"260 lane move");
        for(unsigned turns=0;s.rid && s.held.size()<4481+96;++turns){
            check(turns<200,"260 decode stalled");
            decode_turn86("solo57");
        }
        const auto out=s.held;
        if(s.rid)request("C 1");
        check(!s.tail95 && !s.verifier217,"260 release");
        if(!arm)gold=out;
        else {
            check(out==gold && out.size()>4481,"260 lane parity");
            check(ask(1,9,264,4353,4352)<4,"260 neighbour");
        }
    }
#ifdef OWN_LAB_SHARE261
    // A small resident neighbour above, then a wide one below: parked in both
    // cases, the second time with the running lease moved down to zero.
    std::vector<int> plain;
    if(!brief)for(unsigned arm=0;arm<3;++arm){
        clear();
        ask(0,7,265,4352,0);
        if(arm)ask(1,9,266,arm==1?600:4352,0);
        const auto before=be.layout195();
        check(arm!=1 || (before[0].limit && before[1].limit),"261 resident neighbour");
        const unsigned u=ask(0,7,265,4481,4352,2000);
        auto &s=slots[u];
        const auto after=be.layout195();
        check(!u && !lane184[0] && s.verifier217==2 && s.tail95 && !after[0].begin &&
              !after[1].limit && !after[2].limit && !after[3].limit,"261 sole lease");
        for(unsigned turns=0;s.rid && s.held.size()<4481+96;++turns){
            check(turns<200,"261 decode stalled");
            decode_turn86("solo57");
        }
        const auto out=s.held;
        if(s.rid)request("C 1");
        check(!s.tail95 && !s.verifier217,"261 release");
        if(!arm)plain=out;
        else {
            check(out==plain && out.size()>4481,"261 decode parity");
            const unsigned n=arm==1?600:4352;
            check(ask(1,9,266,n+129,n)<4,"261 parked neighbour");
        }
    }
#endif
    clear();
    checking195=proofing260=false;
#ifdef OWN_LAB_SHARE261
    if(!brief)std::fprintf(stderr,"proof261 shared=1 alone=1 decode=%zu parity=1\n",plain.size()-4481);
#endif
    std::fprintf(stderr,"proof260 shelf=1 spaces=1 split=%d lane=1 logits=129280 decode=%zu brief=%d parity=1\n",int(!brief),gold.size()-4481,int(brief));
}
