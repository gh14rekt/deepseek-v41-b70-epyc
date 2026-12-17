// Preflight before READY. A control and a displaced owner each get the
// identical continuation. A longer unrelated prompt overwrites the original
// lease at zero and the borrowed region. A second owner is restored first.
void proof198(){
    check(serve184::booted && !checking195 && solo57 && !lab93 && deferred184.empty(),
          "198 preflight state");
    checking195=true;
    auto clear=[&]{
        be.discard184();
        for(int i=0;i<4;i++){slots[i]=Slot{};lane184[i]=i;}
    };
    auto ask=[&](unsigned owner,unsigned n,unsigned reused,bool hold=false,bool queued=false){
        unsigned seed=198+owner;
        std::string line=hold ? "D 2 131072 " : "D 1 131072 ";
        line+=std::to_string(owner)+(hold ? " 2 0 " : " 1 0 ")+std::to_string(n);
        for(unsigned i=0;i<n;++i){
            seed=seed*1664525u+1013904223u;
            line+=' '+std::to_string(256+int((seed>>8)%32000));
        }
        request(line);
        if(queued){
            check(wait203 && deferred184.size()==1 && !admit_queued() &&
                  !slots[lane184[owner]].rid && slots[lane184[2]].rid==2,
                  "203 cold prompt escaped barrier");
            request("C 2");
            check(admit_queued() && !wait203 && deferred184.empty() &&
                  lane184[owner]==0 && slots[0].aligned.size()==n,
                  "203 cold prompt lost fast path");
        }
        const int u=lane184[owner];
        auto &s=slots[u];
        check(s.rid==(hold ? 2 : 1) && !s.host198 && s.used==reused && s.input.size()==n,
              "198 lost preflight prefix");
        while(s.rid && s.anchor<0){
            const auto used=s.used;
            prefill(u,true);
            check(s.used>used,"198 preflight stalled");
        }
        check(s.rid==(hold ? 2 : 0) && s.used==n && s.held.size()==n && s.anchor>=0 && !s.tail95 && !s.wide98,
              "198 preflight completion");
        return s.anchor;
    };
    auto same=[](const auto &a,const auto &b){
        return a.size()==b.size() && (a.empty() || !std::memcmp(a.data(),b.data(),a.size()*sizeof(a.front())));
    };
    typename Model::Proof195 ref[2];
    std::vector<int> predictions[2],draft[2];
    int short_owner[2]{},first[2]{},keep[2]{};
    for(unsigned arm=0;arm<2;++arm){
        clear();
        ask(0,4097,0);
        ask(2,17,0,arm!=0);
        if(arm){
            ask(1,4352,0,false,true);
            check(lane184[0]!=0 && slots[lane184[0]].host198 && slots[lane184[2]].host198,
                  "198 missing snapshots");
        }
        short_owner[arm]=ask(2,18,17);
        first[arm]=ask(0,4129,4097);
        const unsigned u=lane184[0];
        auto &s=slots[u];
        ref[arm]=be.witness195(4129,s.last195);
        check(s.anchor!=eos,"198 preflight terminal");
        const int budget=16;
        const auto r=be.spec79(1,8,&s.anchor,map,eos,&u,&budget,true);
        const auto w=r.verified_width;
        check(w>0 && w<=8 && r.keep[0]>0 && r.keep[0]<=w,"198 preflight draft");
        keep[arm]=r.keep[0];
        predictions[arm].assign(r.predictions,r.predictions+w);
        draft[arm].assign(r.tokens,r.tokens+w);
    }
    const auto &a=ref[0],&b=ref[1];
    check(short_owner[0]==short_owner[1] && first[0]==first[1] &&
          same(a.rings,b.rings) && same(a.draft,b.draft) && same(a.state,b.state) &&
          same(a.mirrors,b.mirrors) && same(a.history,b.history) &&
          a.logits.size()==129280 && same(a.logits,b.logits) && keep[0]==keep[1] &&
          predictions[0]==predictions[1] && draft[0]==draft[1],"198 restore parity");
    clear();
    check(deferred184.empty() && !wait203,"203 queue leak");
    checking195=false;
    std::fprintf(stderr,"admit203 proof contention=1 cancel=1 fast=4352 parity=1\n");
    std::fprintf(stderr,"park198 proof owners=3 restored=2 logits=129280 parity=1\n");
}
