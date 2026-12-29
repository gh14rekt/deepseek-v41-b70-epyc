// Locked synthetic preflight before READY. No API selects the probes.
// Each arm starts from a fresh owner with byte-identical input tokens.
void proof245(){
    check(enabled195 && !checking195 && !on233 && !be.rule235 && !be.end235 &&
          !lab93 && serve184::booted && deferred184.empty(),"245 boot state");
    check(!on245 && !proofing245,"245 preflight");
    checking195=proofing245=true;
    const auto old_policy=policy;
    auto clear=[&]{
        be.discard184();
        for(int i=0;i<4;i++){slots[i]=Slot{};lane184[i]=i;}
        be.rule235=be.probe235=false;
        be.trace235.clear();
        pcur=dcur=0;
        policy=old_policy;
        share233=Share233{};
        tile233=on233=on245=false;
    };
    // Start an independent transient stream once and replay the in-memory
    // state across two arms. No test seed, persistence or caller override.
    sample231::Stream initial245;
    initial245.start(0.90f,0.93f);
    auto ask=[&](unsigned n,unsigned from,bool sampled=false){
        unsigned seed=195;
        std::string line="D 1 131072 0 1 0 "+std::to_string(n);
        for(unsigned i=0;i<n;++i){
            seed=seed*1664525u+1013904223u;
            line+=' '+std::to_string(256+int((seed>>8)%32000));
        }
        request(line);
        auto &q=slots[0];
        check(q.rid==1 && q.used==from && q.input.size()==n && !lane184[0] &&
              (!from || (!q.wide98 && !q.tail95)),"245 admission");
        if(sampled)q.sampling231=initial245;
        while(q.rid){
            const auto used=q.used;
            prefill(0,true);
            check(q.used>used,"245 stalled");
        }
        check(q.used==n && q.held.size()==n && q.anchor>=0 && !q.wide98 &&
              !q.tail95 && (!from || (q.visits195==q.window195.visits() &&
              q.last195 && !be.end235 && !be.target245)),"245 missed path");
    };
    auto same=[](const auto &a,const auto &b){
        return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(a.front())));
    };
    auto parity=[&](const auto &a,const auto &b){
        return same(a.rings,b.rings) && same(a.draft,b.draft) &&
               same(a.mirrors,b.mirrors) && same(a.state,b.state) &&
               same(a.history,b.history) && same(a.logits,b.logits) && a.logits.size()==129280;
    };
    auto decode=[&](){
        std::vector<int> result;
        auto &q=slots[0];
        int left=64;
        int anchor=q.anchor;
        result.push_back(anchor);
        while(--left>0 && anchor!=eos){
            const unsigned owner=0;
            sample231::Stream *streams[]{&q.sampling231};
            const auto r=q.sampling231.enabled()
                ? be.spec79(1,8,&anchor,map,eos,&owner,&left,true,streams)
                : be.spec79(1,8,&anchor,map,eos,&owner,&left,true);
            const int w=r.verified_width;
            check(w>0 && w<=8 && r.keep[0]>0 && r.keep[0]<=w && r.keep[0]<=left,"245 continuation");
            result.push_back(w);result.push_back(r.keep[0]);
            result.insert(result.end(),r.predictions,r.predictions+w);
            result.insert(result.end(),r.tokens,r.tokens+w);
            anchor=r.predictions[r.keep[0]-1];
            left-=r.keep[0]-1;
        }
        check(left==0 || anchor==eos,"245 unverified continuation");
        return result;
    };

#ifdef OWN_LAB_SHORT276
    constexpr size_t tails245=8;
#else
    constexpr size_t tails245=5;
#endif
    // Tail, window followed by tail and a fresh odd prefix followed by
    // short verifier groups. Resume on the same lease without rebuilding.
    for(auto shape:std::array<std::array<unsigned,4>,tails245>{{
           {4096,103,96,1},{4096,111,104,129},{4096,120,112,0},{4097,382,120,700},{4096,384,120,0}
#ifdef OWN_LAB_SHORT276
           ,{128,104,96,1},{640,376,112,0},{1408,112,104,1}      // direct lists, both kinds, selections only
#endif
           }}){
#ifdef OWN_LAB_SHORT276
        if(shape[0]<suffix195::floor && first228!=suffix195::zero261)continue;
#endif
        const unsigned held=shape[0],n=held+shape[1],rows=shape[2],extra=shape[3];
        typename Model::Proof195 one,two;
        std::vector<int> continuation;
        const bool sampled=shape[1]==384;
        sample231::Stream advanced245;
        for(int arm=0;arm<2;++arm){
            clear();
            ask(held,0);
            auto layout=be.layout195();
            be.rule235=true;
            on245=arm;
            ask(n,held,sampled);
            auto &q=slots[0];
            const unsigned last=(n-1)%8+1;
            check(q.tails245==unsigned(arm) && q.last195==last && layout==be.layout195() &&
                  suffix195::ragged245(n-rows-last,n,131072)==rows,"245 shape");
            auto first=be.witness195(n,q.last195);
            typename Model::Proof195 second;
            if(extra){ask(n+extra,n);second=be.witness195(n+extra,q.last195);}
            check(q.sampling231.enabled()==sampled,"245 sampled mode");
            auto tail=decode();
            if(sampled){
                if(!arm)advanced245=q.sampling231;
                else check(advanced245.rng==q.sampling231.rng && advanced245.rng!=initial245.rng,
                           "245 stream mismatch");
            }
            if(!arm){one=std::move(first);two=std::move(second);continuation=std::move(tail);continue;}
            check(parity(one,first) && (!extra || parity(two,second)) && continuation==tail &&
                 layout==be.layout195(),"245 final witness");
            std::fprintf(stderr,"proof245 owners=1 held=%u added=%u extra=%u rows=%u last=%u sampled=%d logits=129280 rings=1 draft=1 kv=1 continuation=1 parity=1\n",
                         held,n-held,extra,rows,last,int(sampled));
        }
    }
    clear();
    checking195=proofing245=false;
}
