// Locked synthetic preflight before READY. The same append runs twice from a
// fresh owner: lead-in rows on the verifier, then as one head tile. Rings,
// draft rings, compressed rows and indexes, carried state, logits and the
// continuation must match.
void proof267(bool quick=false){
    check(enabled195 && !checking195 && !on233 && !on245 && !be.rule235 && !be.end235 && !be.probe235 &&
          !lab93 && serve184::booted && deferred184.empty() && !on267 && !proofing267,"267 boot state");
    checking195=proofing267=proofing245=true;
    const auto old_policy=policy;
    auto clear=[&]{
        be.discard184();
        for(int i=0;i<4;i++){slots[i]=Slot{};lane184[i]=i;}
        be.rule235=false;
        pcur=dcur=0;
        policy=old_policy;
        share233=Share233{};
        tile233=on233=on245=on267=false;
    };
    sample231::Stream initial267;
    initial267.start(0.90f,0.93f);
    long long lead=0;
    auto ask=[&](unsigned n,unsigned from,bool sampled=false){
        unsigned seed=267;
        std::string line="D 1 131072 0 1 0 "+std::to_string(n);
        for(unsigned i=0;i<n;++i){
            seed=seed*1664525u+1013904223u;
            line+=' '+std::to_string(256+int((seed>>8)%32000));
        }
        request(line);
        auto &q=slots[0];
        check(q.rid==1 && q.used==from && q.input.size()==n && !lane184[0] &&
              (!from || (!q.wide98 && !q.tail95 && q.window195)),"267 admission");
        if(sampled)q.sampling231=initial267;
        const auto began=std::chrono::steady_clock::now();
        lead=0;
        while(q.rid){
            const auto used=q.used;
            prefill(0,true);
            check(q.used>used,"267 stalled");
            if(from && !lead && q.used>=q.window195.begin)
                lead=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-began).count();
        }
        check(q.used==n && q.held.size()==n && q.anchor>=0 && (!from || (q.visits195==q.window195.visits() &&
              q.last195 && !be.end235 && !be.target245 && !be.lead267)),"267 missed path");
    };
    auto same=[](const auto &a,const auto &b){
        return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(a.front())));
    };
    auto parity=[&](const auto &a,const auto &b){
        return same(a.rings,b.rings) && same(a.draft,b.draft) && same(a.mirrors,b.mirrors) &&
               same(a.state,b.state) && same(a.history,b.history) && same(a.logits,b.logits) && a.logits.size()==129280;
    };
    auto decode=[&](){
        std::vector<int> result;
        auto &q=slots[0];
        int left=48,anchor=q.anchor;
        result.push_back(anchor);
        while(--left>0 && anchor!=eos){
            const unsigned owner=0;
            sample231::Stream *streams[]{&q.sampling231};
            const auto r=q.sampling231.enabled()
                ? be.spec79(1,8,&anchor,map,eos,&owner,&left,true,streams)
                : be.spec79(1,8,&anchor,map,eos,&owner,&left,true);
            const int w=r.verified_width;
            check(w>0 && w<=8 && r.keep[0]>0 && r.keep[0]<=w && r.keep[0]<=left,"267 continuation");
            result.push_back(w);result.push_back(r.keep[0]);
            result.insert(result.end(),r.predictions,r.predictions+w);
            result.insert(result.end(),r.tokens,r.tokens+w);
            anchor=r.predictions[r.keep[0]-1];
            left-=r.keep[0]-1;
        }
        return result;
    };
    // Rows of the head, rows on the verifier before it, rows after it.
    struct Shape {unsigned rows,before,after;};
    std::vector<Shape> shapes;
    if(quick)shapes={{(suffix195::least267+120)/16*8,3,257+5}};
    else {
        for(unsigned r=120;r>=suffix195::least267;r-=8)
            shapes.push_back({r,r%5,r%3 ? 129+r%8 : 256+129+r%7});
        shapes.push_back({120,0,129});
        shapes.push_back({suffix195::least267,7,128+121});       // ends with a ragged tail
        shapes.push_back({104,5,2305});
    }
    for(const auto v:shapes){
        // The second block after the floor, so that rows of the first remain.
        const unsigned grid=4096+(v.rows%16 ? 256 : 128),held=grid-v.rows-v.before,n=grid+v.after;
        const bool sampled=v.rows%3==0;
        typename Model::Proof195 one;
        std::vector<int> continuation;
        decltype(initial267.rng) rng;
        long long spent[2]{};
        for(int arm=0;arm<2;++arm){
            clear();
            ask(held,0);
            const auto layout=be.layout195();
            be.rule235=on245=true;
            on267=arm;
            ask(n,held,sampled);
            auto &q=slots[0];
            spent[arm]=lead;
            check(q.heads267==unsigned(arm) && layout==be.layout195() && q.window195.begin==grid,"267 shape");
            auto first=be.witness195(n,q.last195);
            auto tail=decode();
            if(!arm){one=std::move(first);continuation=std::move(tail);rng=q.sampling231.rng;continue;}
            check(parity(one,first) && continuation==tail && layout==be.layout195() &&
                  q.sampling231.rng==rng,"267 final witness");
        }
        std::fprintf(stderr,"proof267 rows=%u before=%u after=%u sampled=%d verifier_us=%lld head_us=%lld logits=129280 rings=1 draft=1 kv=1 continuation=1 parity=1\n",
                     v.rows,v.before,v.after,int(sampled),spent[0],spent[1]);
    }
    clear();
    checking195=proofing267=proofing245=false;
}
