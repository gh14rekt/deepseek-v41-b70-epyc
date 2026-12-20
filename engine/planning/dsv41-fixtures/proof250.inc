#ifdef OWN_LAB_ROWS250
// Independent of the tile verification proofs. Replay the same low-temperature
// stream and compare the entire target distribution across four verifier widths.
void proof250(){
    check(enabled195 && !checking195 && !on233 && !be.rule235 && !be.end235 &&
          !lab93 && serve184::booted && deferred184.empty(),"250 bootstrap state");
    const auto saved_policy=policy;
    auto clear=[&]{
        be.discard184();
        for(int i=0;i<4;i++){slots[i]=Slot{};lane184[i]=i;}
        pcur=dcur=0;
        policy=saved_policy;
        share233=Share233{};
        tile233=false;
    };
    checking195=true;
    sample231::Stream initial,advanced;
    initial.start(0.9f,0.93f);
    std::vector<int32_t> result;
    std::vector<float> logits;
    for(int arm=0;arm<2;++arm){
        clear();
        be.begin250(arm);
        unsigned seed=195;
        const unsigned n=129;
        std::string line="D 1 131072 0 1 0 "+std::to_string(n);
        for(unsigned i=0;i<n;++i){
            seed=seed*1664525u+1013904223u;
            line+=' '+std::to_string(256+int((seed>>8)%32000));
        }
        request(line);
        auto &q=slots[0];
        check(q.rid==1 && q.used==0 && q.input.size()==n && !lane184[0],"250 admission");
        while(q.rid){
            const auto used=q.used;
            prefill(0,true);
            check(q.used>used,"250 stalled");
        }
        check(q.used==n && q.held.size()==n && q.anchor>=0 && !q.wide98 && !q.tail95,"250 warm prefix");
        int anchor=q.anchor;
        const unsigned owner=0;
        auto stream=initial;
        sample231::Stream *streams[]{&stream};
        std::vector<float> current;
        std::vector<int32_t> tokens{q.anchor};
        for(int width:{2,4,6,8}){
            const int limit=16;
            if(anchor==eos)anchor=256+width;
            const auto v=be.spec79(1,width,&anchor,map,eos,&owner,&limit,false,streams);
            check(v.verified_width==width && v.keep[0]>0 && v.keep[0]<=width,"250 width");
            tokens.push_back(v.keep[0]);
            tokens.insert(tokens.end(),v.tokens,v.tokens+width);
            tokens.insert(tokens.end(),v.predictions,v.predictions+width);
            anchor=v.predictions[v.keep[0]-1];
            be.collect250(width,current);
        }
        check(current.size()==20u*129280,"250 incomplete targets");
        if(!arm){
            result=std::move(tokens);logits=std::move(current);advanced=stream;
        }else{
            check(result==tokens && stream.rng==advanced.rng && advanced.rng!=initial.rng &&
                  logits.size()==current.size() && !std::memcmp(logits.data(),current.data(),logits.size()*sizeof(float)),
                  "250 changed prediction, RNG or distribution");
        }
    }
    clear();
    be.confirm250();
    checking195=false;
}
#endif
