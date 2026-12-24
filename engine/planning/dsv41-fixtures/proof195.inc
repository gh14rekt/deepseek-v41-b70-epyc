// Only entered once, after the 184/186 startup checks and before READY.
// All cases use the normal scheduler and a real second parked lease.
// No payload, token, score, KV state or trace is ever written to disk.
template<class Clock=std::chrono::steady_clock> void proof195(){
    check(serve184::booted && !enabled195 && !checking195 && solo57 &&
          !lab93 && map.size()==129280 && deferred184.empty(),"195 proof start");
    for(const auto &s:slots)check(!s.rid && s.held.empty(),"195 occupied at boot");
    checking195=true;
    auto clear=[&]{
        be.discard184();
        for(int i=0;i<4;i++){slots[i]=Slot{};lane184[i]=i;}
        enabled195=false;
#ifdef OWN_LAB_SMALL228
        first228=0;
#endif
    };
    auto ask=[&](unsigned user,unsigned n,unsigned seed){
        std::string line="D 1 131072 "+std::to_string(user)+" 1 0 "+std::to_string(n);
        for(unsigned i=0;i<n;++i){
            seed=seed*1664525u+1013904223u;
            line+=' '+std::to_string(256+int((seed>>8)%32000));
        }
        request(line);
        auto &q=slots[user];
        check(q.rid==1 && q.input.size()==n && user==unsigned(lane184[user]),
              "195 proof admission");
    };
    auto finish=[&](unsigned u,unsigned n){
        auto &s=slots[u];
        const auto start=Clock::now();
        while(s.rid){
            const auto used=s.used;
            prefill(int(u),true);
            check(s.used>used,"195 stalled proof");
        }
        const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        check(s.used==n && s.held.size()==n && s.anchor>=0 && !s.wide98 && !s.tail95,
              "195 proof completion");
        return elapsed;
    };
    auto same=[](const auto &a,const auto &b){
        return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(a.front())));
    };
    bool pass=true;
    struct Case195 { unsigned held,n; bool reverse; unsigned start; };
    const Case195 cases[]={
        {4097,5637,false,0},{16384,19456,true,0},
#ifdef OWN_LAB_SMALL228
        // Exercise a one-row final verifier and an extension that
        // crosses from short geometry into the existing long range.
        {0,1281,false,suffix195::late228},{1151,4353,true,suffix195::late228},
        // First possible direct tile, then both sides of the mixed tile.
        {0,257,true,suffix195::block},{0,1629,false,suffix195::block},
        {127,2048,true,suffix195::block},
#ifdef OWN_LAB_SHARE261
        // A fresh prompt that starts with a tile, up to and across the mixed one.
        {0,130,false,suffix195::zero261},{0,897,true,suffix195::zero261},{0,2305,false,suffix195::zero261},
#endif
#endif
    };
#ifdef OWN_LAB_SMALL228
    bool early228=true,late228=true;
#ifdef OWN_LAB_SHARE261
    bool zero261=true;
#endif
#endif
    for(auto sample:cases){
        const unsigned held=sample.held,n=sample.n;
        const bool reverse=sample.reverse;
        unsigned verifier[2]{},tiles[2]{},last[2]{};
        long long ns[2]{};
        int first[2]{},width[2]{},accepted[2]{};
        std::vector<int32_t> targets[2],proposals[2];
        typename Model::Proof195 ref[2];
        for(unsigned i=0;i<2;++i){
            const unsigned arm=reverse?1-i:i;
            clear();
            if(held){
                ask(0,held,195);
                finish(0,held);
            }
            ask(1,17,287);
            finish(1,17);
            const auto prior=be.layout195();
            check((!held || prior[0].limit) && prior[1].limit,"195 missing parked lease");
            enabled195=arm!=0;
#ifdef OWN_LAB_SMALL228
            first228=arm?sample.start:0;
#endif
            ask(0,n,195);
            const auto layout=be.layout195();
            check(layout[0].limit && layout[1]==prior[1] && (!held || prior==layout),
                  "195 changed admission layout");
            auto &s=slots[0];
            check(s.used==held && !s.wide98 && !s.tail95 && (bool(s.window195)==enabled195),
                  "195 missing extension");
            ns[arm]=finish(0,n);
            const auto expected=s.window195.visits();
            verifier[arm]=s.steps195;tiles[arm]=s.visits195;last[arm]=s.last195;
            check(s.visits195==expected && (!arm || expected>=(sample.start?1u:2u)) && s.last195 &&
                  layout==be.layout195(),"195 missed proof coverage");
            ref[arm]=be.witness195(n,s.last195);
            first[arm]=s.anchor;
            if(s.anchor!=eos){
                const unsigned owner=0;
                const int limit=16;
                const auto r=be.spec79(1,8,&s.anchor,map,eos,&owner,&limit,true);
                const int w=width[arm]=r.verified_width;
                accepted[arm]=r.keep[0];
                check(w>0 && w<=8 && accepted[arm]>0 && accepted[arm]<=w,"195 draft width");
                targets[arm].assign(r.predictions,r.predictions+w);
                proposals[arm].assign(r.tokens,r.tokens+w);
            }
            ask(1,18,287);
            check(slots[1].used==17,"195 parked prefix lost");
            finish(1,18);
            check(layout==be.layout195(),"195 parked lease changed");
        }
        const auto &a=ref[0],&b=ref[1];
        const bool rings=same(a.rings,b.rings),draft=same(a.draft,b.draft);
        const bool kv=same(a.mirrors,b.mirrors),pending=same(a.state,b.state);
        const bool logits=same(a.logits,b.logits);
        const bool continuation=width[0]>0 && width[0]==width[1] && accepted[0]==accepted[1] &&
            targets[0]==targets[1] && proposals[0]==proposals[1] && first[0]==first[1];
        const bool parity=rings && draft && kv && pending && logits && continuation &&
            a.history==b.history && last[0]==last[1] && (a.logits.size()==129280);
        const bool faster=ns[0]>0 && ns[1]>0 && ns[1]*10<ns[0]*9;
        const char *label=sample.start?"small228":"suffix195";
        std::fprintf(stderr,"%s proof held=%u rows=%u order=%s tiles=%u verify=%u/%u last=%u ns=%lld/%lld rings=%d draft=%d kv=%d state=%d logits=%d next=%d parity=%d gain=%d\n",
            label,held,n-held,reverse?"BA":"AB",tiles[1],verifier[0],verifier[1],last[1],ns[0],ns[1],
            int(rings),int(draft),int(kv),int(pending),int(logits),int(continuation),int(parity),int(faster));
#ifdef OWN_LAB_SMALL228
        if(sample.start){
            // The one-tile boundary checks establish parity. The longer
            // checks must also beat the control by at least ten percent.
            auto &ok=
#ifdef OWN_LAB_SHARE261
                sample.start==suffix195::zero261?zero261:
#endif
                sample.start==suffix195::block?early228:late228;
            ok=ok && parity && (tiles[1]==1?ns[1]<ns[0]:faster);
            continue;
        }
#endif
        pass=pass && parity && faster;
    }
    clear();
    checking195=false;
    enabled195=pass;
#ifdef OWN_LAB_SMALL228
    if(pass && late228)first228=early228?suffix195::block:suffix195::late228;
#ifdef OWN_LAB_SHARE261
    if(first228==suffix195::block && zero261)first228=suffix195::zero261;
#endif
    std::fprintf(stderr,"small228 proof done early=%d late=%d first=%u\n",
                 int(early228),int(late228),first228);
#endif
    std::fprintf(stderr,"suffix195 proof done enabled=%d\n",int(enabled195));
}
