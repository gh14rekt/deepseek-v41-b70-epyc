// Locked synthetic preflight before READY. No API selects the probes.
// Each arm starts from a fresh owner with byte-identical input tokens.
void proof235(){
    check(enabled195 && !checking195 && !on233 && !be.rule235 && !be.end235 &&
          !lab93 && serve184::booted && deferred184.empty(),"235 boot state");
    checking195=true;
    const auto old_policy=policy;
    auto clear=[&]{
        be.discard184();
        for(int i=0;i<4;i++){slots[i]=Slot{};lane184[i]=i;}
        be.rule235=be.probe235=false;
        be.trace235.clear();
        pcur=dcur=0;
        policy=old_policy;
        share233=Share233{};
        tile233=on233=false;
    };
    auto ask=[&](unsigned n,unsigned from){
        unsigned seed=195;
        std::string line="D 1 131072 0 1 0 "+std::to_string(n);
        for(unsigned i=0;i<n;++i){
            seed=seed*1664525u+1013904223u;
            line+=' '+std::to_string(256+int((seed>>8)%32000));
        }
        request(line);
        auto &q=slots[0];
        check(q.rid==1 && q.used==from && q.input.size()==n && !lane184[0] &&
              (!from || (q.window195 && !q.wide98 && !q.tail95)),"235 admission");
        while(q.rid){
            const auto used=q.used;
            prefill(0,true);
            check(q.used>used,"235 stalled");
        }
        check(q.used==n && q.held.size()==n && q.anchor>=0 && !q.wide98 &&
              !q.tail95 && (!from || (q.visits195==q.window195.visits() &&
              q.last195 && !be.end235)),"235 missed path");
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
            const auto r=be.spec79(1,8,&anchor,map,eos,&owner,&left,true);
            const int w=r.verified_width;
            check(w>0 && w<=8 && r.keep[0]>0 && r.keep[0]<=w && r.keep[0]<=left,"235 continuation");
            result.push_back(w);result.push_back(r.keep[0]);
            result.insert(result.end(),r.predictions,r.predictions+w);
            result.insert(result.end(),r.tokens,r.tokens+w);
            anchor=r.predictions[r.keep[0]-1];
            left-=r.keep[0]-1;
        }
        check(left==0 || anchor==eos,"235 unverified continuation");
        return result;
    };
    for(auto shape:std::array<std::array<unsigned,3>,4>{{{4096,384,0},{4097,2415,0},{4097,2669,0},{8000,5000,700}}}){
        const unsigned held=shape[0],n=held+shape[1],extra=shape[2];
        typename Model::Proof195 one,two;
        std::vector<typename Model::Tile235> ref;
        std::vector<int> continuation;
        for(int arm=0;arm<2;++arm){
            clear();
            ask(held,0);
            auto layout=be.layout195();
            be.rule235=arm;
            be.probe235=true;
            ask(n,held);
            auto &q=slots[0];
            auto first=be.witness195(n,q.last195);
            be.probe235=false;
            auto got=std::move(be.trace235);
            check(!got.empty() && got.size()==q.visits195 && layout==be.layout195(),"235 trace shape");
            auto second=typename Model::Proof195{};
            if(extra){ask(n+extra,n);second=be.witness195(n+extra,q.last195);}
            auto tail=decode();
            if(!arm){
                one=std::move(first);two=std::move(second);continuation=std::move(tail);ref=std::move(got);
                continue;
            }
            check(got.size()==ref.size(),"235 trace size");
            unsigned changed=0,min_layer=40,repeat=0,stale_max=0;
            uint64_t exact=0;
            auto valid=cone235::Rings::complete(got.front().at);
            unsigned last=got.front().at;
            for(size_t i=0;i<got.size();++i){
                const auto &a=ref[i],&b=got[i];
                unsigned end=b.at+b.rows;
                check(a.at==b.at && a.at==last && a.rows==b.rows && a.blocks==40 &&
                   b.blocks==unsigned(cone235::blocks(n-end)) && !a.nonfinite && !b.nonfinite &&
                   same(a.mirrors,b.mirrors) && a.rings.size()==b.rings.size() &&
                   a.rings.size()==8*40*128*512,"235 tile shape or mirror");
                valid.step(b.at,b.rows,b.blocks);
                for(unsigned c=0;c<8;++c)for(unsigned l=0;l<40;++l){
                    const size_t base=(c*40+l)*128*512;
                    unsigned begin=128;
                    if(l<b.blocks)begin=unsigned(std::clamp<long>(valid.kv[l]-(end-128),0,128));
                    if(l<22)check(!begin,"235 lower state gap");
                    // end is aligned, so row zero is the oldest ring row.
                    if(begin){
                        if(std::memcmp(a.rings.data()+base,b.rings.data()+base,begin*512*2))++changed;
                        for(unsigned j=0;j<begin*512;++j)
                            stale_max=std::max(stale_max,unsigned(b.rings[base+j])&0x7fffu);
                    }
                    const auto off=base+begin*512;
                    if(std::memcmp(a.rings.data()+off,b.rings.data()+off,(128-begin)*512*2)){
                        std::fprintf(stderr,"235 mismatch tile=%zu rank=%u layer=%u first=%u\n",i,c,l,begin);
                        throw std::runtime_error("235 exact ring mismatch");
                    }
                    exact+=128-begin;
                }
                min_layer=std::min(min_layer,b.blocks);
                repeat+=40-b.blocks;
                last=end;
            }
            if(last<n)valid.step(last,n-last,40);
            check(valid.ready(n) && repeat && changed && stale_max<0x7f80u,"235 stale coverage");
            check(parity(one,first) && (!extra || parity(two,second)) && continuation==tail &&
                 layout==be.layout195(),"235 final witness");
            std::fprintf(stderr,"proof235 held=%u added=%u extra=%u tiles=%zu min=%u omitted=%u exact=%llu changed=%u finite=1 exponent=%u continuation=1 parity=1\n",
               held,n-held,extra,got.size(),min_layer,repeat,(unsigned long long)exact,changed,stale_max>>7);
        }
    }
    clear();
    checking195=false;
}
