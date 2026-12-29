// Runs right after the proof of native tiles. Synthetic tokens only. A long append in spans
// must leave every bit that native tiles leave: windows, draft, keys, indexes,
// pending state, logits and the next token. The upper windows of the parent are
// overwritten first, which proves that no span reads them. Appends below one
// span continue those windows instead, so there they stay as they are.
// Brief: one complete span and one short span.
void proof262(bool brief=false){
    check(serve184::booted && enabled195 && !checking195 && !proofing262 && !on262 && !be.rule235 && !lab93 && solo57 &&
          deferred184.empty() && shelf260.empty(),"262 preflight state");
#if defined(OWN_LAB_SHORT276) && defined(OWN_LAB_RAGGED245)
    check(!on245 && !proofing245,"276 preflight state");
#endif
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
    // A fresh prompt below one span: no history, the shortest span, both sides
    // of the point where the upper layers stop reading short lists, the longest.
#ifdef OWN_LAB_SHORT276
    for(auto shape:std::array<std::array<unsigned,3>,15>{{{0,1281,1},{0,1537,1},{0,2048,1},{0,2305,1},{0,2700,1},{0,3329,1},{0,4095,1},
#else
    for(auto shape:std::array<std::array<unsigned,3>,8>{{
#endif
        {4300,8449,1},{8192,12673,2},{15001,23000,2},
        {4400,5633,1},{8200,10370,1},{15001,18000,1},{12000,17200,2},{20480,24449,1}}}){
        if(brief && shape[1]!=8449 && shape[1]!=5633 && shape[1]!=2048)continue;
        typename Model::Proof195 ref;
        int first=-1;
        long long us[2]{};
        for(unsigned arm=0;arm<2;++arm){
            clear();
            if(shape[0])ask(262,shape[0],0);
            on262=be.poison262=be.rule235=arm!=0;      // tiles before the span may stop early
#if defined(OWN_LAB_SHORT276) && defined(OWN_LAB_RAGGED245)
            // The rest of a fresh prompt also ends on one partial tile.
            if(!shape[0])on245=proofing245=arm!=0;
#endif
            us[arm]=ask(262,shape[1],shape[0]);
            on262=be.poison262=be.rule235=false;
#if defined(OWN_LAB_SHORT276) && defined(OWN_LAB_RAGGED245)
            if(!shape[0])on245=proofing245=false;
            check(shape[0] || !arm || slots[0].tails245==unsigned(first228==suffix195::zero261 && (shape[1]-1)%128>=96),"276 partial tile");
#endif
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
#if defined(OWN_LAB_FULLBOOT) && __has_include("notes262.inc")
#include "notes262.inc"      // measurements of the diag branch
#endif
    clear();
    checking195=proofing262=false;
    on262=true;
    std::fprintf(stderr,"proof262 append=1 poisoned=1 brief=%d parity=1\n",int(brief));
}
