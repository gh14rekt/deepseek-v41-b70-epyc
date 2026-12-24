// Runs right after the proof of native tiles. Synthetic tokens only. A long append in spans
// must leave every bit that native tiles leave: windows, draft, keys, indexes,
// pending state, logits and the next token. The upper windows of the parent are
// overwritten first, which proves that no span reads them. Appends below one
// span continue those windows instead, so there they stay as they are.
void proof262(){
    check(serve184::booted && enabled195 && !checking195 && !proofing262 && !on262 && !be.rule235 && !lab93 && solo57 &&
          deferred184.empty() && shelf260.empty(),"262 preflight state");
    const auto old_policy=policy;
    checking195=proofing262=true;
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
    auto ask=[&](unsigned seed,unsigned n,size_t used){
        std::string line="D 1 131072 0 1 0 "+std::to_string(n);
        for(unsigned i=0;i<n;++i){
            seed=seed*1664525u+1013904223u;
            line+=' '+std::to_string(256+int((seed>>8)%32000));
        }
        request(line);
        auto &s=slots[0];
        check(!lane184[0] && s.rid==1 && s.used==used && s.input.size()==n,"262 admission");
        const auto t=std::chrono::steady_clock::now();
        while(s.rid){
            const auto before=s.used;
            prefill(0,true);
            check(s.used>before,"262 stalled");
        }
        check(s.used==n && s.anchor>=0 && s.held.size()==n,"262 completion");
        return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-t).count();
    };
    // One full span and one row, a leading span of one block, and a longer
    // lead across the candidate limit at 16384 with an odd parent.
    for(auto shape:std::array<std::array<unsigned,3>,8>{{{4300,8449,1},{8192,12673,2},{15001,23000,2},
        {4400,5633,1},{8200,10370,1},{15001,18000,1},{12000,17200,2},{20480,24449,1}}}){
        typename Model::Proof195 ref;
        int first=-1;
        long long us[2]{};
        for(unsigned arm=0;arm<2;++arm){
            clear();
            ask(262,shape[0],0);
            on262=be.poison262=be.rule235=arm!=0;      // tiles before the span may stop early
            us[arm]=ask(262,shape[1],shape[0]);
            on262=be.poison262=be.rule235=false;
            check(slots[0].spans262==(arm?shape[2]:0u) &&
                  (!arm || shape[0]%256>128 || !(shape[0]%256) || slots[0].visits195),"262 span coverage");
            auto w=be.witness195(shape[1],slots[0].last195);
            if(!arm){ref=std::move(w);first=slots[0].anchor;continue;}
            const bool rings=same(ref.rings,w.rings),draft=same(ref.draft,w.draft),kv=same(ref.mirrors,w.mirrors),
                       state=same(ref.state,w.state),logits=same(ref.logits,w.logits) && w.logits.size()==129280;
            std::fprintf(stderr,"proof262 held=%u rows=%u spans=%u us=%lld/%lld rings=%d draft=%d kv=%d state=%d logits=%d next=%d\n",
                shape[0],shape[1]-shape[0],shape[2],us[0],us[1],int(rings),int(draft),int(kv),int(state),int(logits),
                int(first==slots[0].anchor));
            check(rings && draft && kv && state && logits && first==slots[0].anchor &&
                  same(ref.history,w.history),"262 append parity");
        }
    }
    // For information only: the same append with the arithmetic of a fresh
    // prompt. It is close but not equal, so requests never use it.
    // Then a fresh prompt whose last span crosses 16384, with the marks of its
    // short slots restored and with the overwritten ones of earlier releases.
    for(int note:{0,1}){
        typename Model::Proof195 ref;
        int first=-1;
        for(bool coarse:{false,true}){
            clear();
            long long us=0;
            if(note){
                be.remask262=!coarse;
                us=ask(262,17217,0);
                be.remask262=true;
                const int32_t anchor=slots[0].anchor;
                check(anchor>=0,"262 note");
                ask(262,17218,17217);
            }else {
                ask(262,15001,0);
                on262=true;be.coarse262=coarse;
                us=ask(262,23000,15001);
                on262=be.coarse262=false;
            }
            auto w=be.witness195(note?17218:23000,slots[0].last195);
            if(!coarse){ref=std::move(w);first=slots[0].anchor;continue;}
            double a=0,b=0,kl=0,worst=0;
            const double ma=*std::max_element(ref.logits.begin(),ref.logits.end()),mb=*std::max_element(w.logits.begin(),w.logits.end());
            for(float x:ref.logits)a+=std::exp(x-ma);
            for(float x:w.logits)b+=std::exp(x-mb);
            for(size_t i=0;i<w.logits.size();++i){
                const double p=ref.logits[i]-ma-std::log(a),q=w.logits[i]-mb-std::log(b);
                kl+=std::exp(p)*(p-q);worst=std::max(worst,std::fabs(double(ref.logits[i])-w.logits[i]));
            }
            std::fprintf(stderr,"note262 %s us=%lld kl=%.3e worst=%.4f same=%d next=%d\n",note?"overwritten marks, fresh 17217":"coarse append 7999",us,kl,worst,
                int(same(ref.logits,w.logits)),int(first==slots[0].anchor));
        }
    }
    clear();
    checking195=proofing262=false;
    on262=true;
    std::fprintf(stderr,"proof262 append=1 poisoned=1 parity=1\n");
}
