#ifdef OWN_LAB_PROMOTE234
// Force reservation changes with a synthetic output promise. Stop the
// request just after the first token. Never expose a large HTTP budget.
void proof239() {
    check(!checking195 && enabled195 && !lab93 && solo57 && !on233 && !promoted234 &&
          !proofing239 && !be.rule235 && deferred184.empty(), "239 initial");
    const auto old_policy=policy;
    checking195=proofing239=true;
    auto clear=[&]{
        be.discard184();
        for(unsigned i=0;i<4;i++){slots[i]=Slot{};lane184[i]=int(i);}
        pcur=dcur=0;
        policy=old_policy;
        share233=Share233{};
        tile233=false;
    };
    constexpr unsigned whole=cap183::whole,large=cap183::lease,narrow=serve184::shared234;
    auto issue=[&](unsigned u,unsigned n,unsigned used,unsigned cap,unsigned budget){
        unsigned seed=239+u;
        std::string line="D "+std::to_string(u+1)+" "+std::to_string(u?whole:131072)+" "+
                         std::to_string(u)+" "+std::to_string(budget)+" 0 "+std::to_string(n);
        for(unsigned i=0;i<n;i++){
            seed=seed*1664525u+1013904223u;
            line+=' '+std::to_string(256+int((seed>>8)%32000));
        }
        request(line);
        auto &q=slots[u];
        check(unsigned(lane184[u])==u && q.rid==long(u+1) && q.used==used &&
              q.cap==int(cap) && !q.host198 && !q.tail95 && !q.wide98 &&
              q.input.size()==n && !wait203 && deferred184.empty(),"239 admission");
    };
    auto complete=[&](unsigned u,bool solo,bool hold=false){
        auto &q=slots[u];
        const size_t n=q.input.size();
        while(q.rid && q.anchor<0){
            const auto used=q.used;
            prefill(int(u),solo);
            check(q.used>used,"239 stalled");
        }
        check(q.held.size()==n && q.used==n && q.anchor>=0 && q.last195 && !q.wide98 && !q.tail95,
              "239 boundary");
        if(hold)check(q.rid==long(u+1),"239 live neighbour");
        else if(q.rid)request("C "+std::to_string(u+1));
        check(hold || (!q.rid && q.held.size()==n),"239 retained");
    };
    auto same=[](const auto &a,const auto &b){
        return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(a.front())));
    };
    auto parity=[&](const auto &a,const auto &b,bool logits=true){
        return same(a.history,b.history) && same(a.rings,b.rings) && same(a.draft,b.draft) &&
               same(a.mirrors,b.mirrors) && same(a.state,b.state) &&
               (!logits || (same(a.logits,b.logits) && a.logits.size()==129280));
    };
    auto read=[&](unsigned u,unsigned n,unsigned last){
        be.bind76(u,false,false,2048);
        be.drain76();
        return be.witness195(n,last);
    };
    auto decode=[&](bool sampled){
        std::vector<int> result;
        int left=64,anchor=slots[1].anchor;
        result.push_back(anchor);
        while(--left>0 && anchor!=eos){
            const unsigned owner=1;
#ifdef OWN_LAB_RAGGED245
            sample231::Stream *streams[]{&slots[1].sampling231};
            const auto r=sampled ? be.spec79(1,8,&anchor,map,eos,&owner,&left,true,streams)
                                 : be.spec79(1,8,&anchor,map,eos,&owner,&left,true);
#else
            const auto r=be.spec79(1,8,&anchor,map,eos,&owner,&left,true);
#endif
            const int w=r.verified_width;
            check(w>0 && w<=8 && r.keep[0]>0 && r.keep[0]<=w && r.keep[0]<=left,"239 continuation");
            result.push_back(w);result.push_back(r.keep[0]);
            result.insert(result.end(),r.predictions,r.predictions+w);
            result.insert(result.end(),r.tokens,r.tokens+w);
            anchor=r.predictions[r.keep[0]-1];
            left-=r.keep[0]-1;
        }
        check((left==0 && result.size()>64) || (sampled && anchor==eos),"239 short decode");
        return result;
    };
    struct Scenario { unsigned held,append,arms; };
    for(const Scenario scenario: {Scenario{1025,17,2},Scenario{4352,17,6},Scenario{20001,17,2}
#ifdef OWN_LAB_RAGGED245
         ,Scenario{4352,120,3}
#endif
        }){
        const unsigned n=scenario.held,end=n+scenario.append;
        const bool sampled=scenario.append==120;
#ifdef OWN_LAB_RAGGED245
        sample231::Stream initial,advanced;
        if(sampled)initial.start(0.90f,0.93f);
#endif
        typename Model::Proof195 baseline,boundary;
        std::vector<int> tail;
        // One control plus resident narrow, then resident standard and
        // previously parked narrow at the aligned boundary.
        for(unsigned arm=0;arm<scenario.arms;arm++){
            // The final two arms grow a sole resident at offset zero in place.
            const bool direct=arm>=4 || (sampled && arm==2);
            const bool neighbour239=arm && !direct;
            const bool shared=arm==1 || arm==3;
            const unsigned cap=(shared || arm==4 || (direct && sampled))?narrow:(arm?large:whole);
            clear();
            typename Model::Proof195 neighbour;
            unsigned nlast=0;
            if(neighbour239){
                issue(0,515,0,131072,32);
                complete(0,true,shared);
                nlast=slots[0].last195;
                neighbour=be.witness195(515,nlast);
            }
            // The first short verifier input fits beside owner zero. A
            // control starts directly on the full lease at offset zero.
            issue(1,128,0,cap,cap==large?large-128:(arm?1:large));
            complete(1,!shared);
            if(shared)request("C 1");
            issue(1,n,128,cap,1);
            complete(1,true);
            const unsigned last=slots[1].last195;
            auto before=be.witness195(n,last);
            check((before.leases[1].begin>0)==neighbour239 && slots[1].visits195,"239 nonzero offset");
            if(arm)check(parity(before,baseline),"239 source mismatch");
            else baseline=std::move(before);
            const auto count=promoted234;
            if(arm==3) {
                issue(2,129,0,whole,large);
                complete(2,true);
                check(slots[0].host198 && slots[1].host198 && !be.layout195()[1].limit,
                      "239 failed to stage both parked histories");
            }
#ifdef OWN_LAB_RAGGED245
            if(sampled && arm){
                check(!on233 && !proofing233 && !proofing245 && !on245 && !be.rule235,
                      "244 unexpected proof switches");
                on233=proofing233=proofing245=on245=be.rule235=true;
            }
#endif
            issue(1,end,n,whole,large);
#ifdef OWN_LAB_RAGGED245
            if(sampled){
                slots[1].sampling231=initial;
                check(slots[1].rshared245==bool(arm) && ready245(slots[1])==(arm?112u:0u),
                      "244 promotion tail admission");
            }
#endif
            const auto elapsed=promoted_us239;
            check(promoted234==count+unsigned(neighbour239) && !be.layout195()[1].begin &&
                  be.layout195()[1].limit==whole+kv83::Pool::page,"239 promotion");
            if(arm) {
                check(bool(slots[0].host198)==neighbour239 && !slots[1].host198,"239 neighbour parking");
                if(direct)check(be.layout195()[1].generation>before.leases[1].generation,
                                "251 missing generation change");
                auto after=read(1,n,last);
                check(parity(before,after,false),"239 restore state mismatch");
            }
            complete(1,true);
            auto after=be.witness195(end,slots[1].last195);
            auto continuation=decode(sampled);
#ifdef OWN_LAB_RAGGED245
            if(sampled) {
                auto &q=slots[1];
                check(q.last195==8 && q.tails245==unsigned(arm>0) && q.sampling231.enabled() &&
                      q.sampling231.rng!=initial.rng,"244 promotion tail coverage");
                if(!arm)advanced=q.sampling231;
                else {
                    check(advanced.rng==q.sampling231.rng,"244 sampled promotion state");
                    on233=proofing233=proofing245=on245=be.rule235=false;
                }
            }
#endif
            if(!arm) {boundary=std::move(after);tail=std::move(continuation);}
            else {
                check(parity(boundary,after) && tail==continuation,"239 next target mismatch");
                if(direct){
                    std::fprintf(stderr,"proof251 held=%u cap=%u offset=0 direct=1 guards=1 logits=129280 draft=1 decode=64 sampled=%d added=%u parity=1\n",n,cap,int(sampled),scenario.append);
                    continue;
                }
                // Direct proof decoding deliberately advanced past the saved
                // input. Discard that proof state before recalling owner zero.
                slots[1]=Slot{};
                issue(0,516,515,131072,1);
                auto back=read(0,515,nlast);
                check(parity(neighbour,back,false),"239 neighbour mismatch");
                complete(0,true);
                if(sampled)std::fprintf(stderr,"proof244 held=4352 added=120 rows=112 last=8 promoted=1 neighbour=1 logits=129280 draft=1 sampled=1 parity=1\n");
                else std::fprintf(stderr,"proof239 held=%u cap=%u parked=%d nonzero=1 guards=1 neighbour=1 logits=129280 draft=1 decode=64 promotion_us=%lld parity=1\n",
                             n,cap,int(arm==3),(long long)elapsed);
            }
        }
    }
    clear();
#ifdef OWN_LAB_RAGGED245
    check(promoted234==6,"244 promotions");
#else
    check(promoted234==5,"239 promotions");
#endif
    promoted234=0;
    proofing239=checking195=false;
}
#endif
