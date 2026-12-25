#ifdef OWN_LAB_CONE235
    unsigned target245=0,lead267=0,heads267=0;
    bool rule235=false,probe235=false,log235=false;
    int end235=0;
    struct Tile235 {
        unsigned at=0,rows=0,blocks=0;
        std::vector<uint16_t> rings,mirrors;
        unsigned nonfinite=0,max_abs=0;
    };
    std::vector<Tile235> trace235;
#endif
    struct Proof195{
        std::array<kv83::Lease,4> leases{};
        std::vector<int> rings,draft,mirrors,state,history;
        std::vector<float> logits;
    };
    bool damage195=false;
    // A logical clock makes fault-injection independent of host load.
    // Charge one tick per bind, optionally making a candidate too slow.
    struct MockClock195 {
        static long long &ticks(){static long long value=0;return value;}
        static auto now(){return std::chrono::nanoseconds(ticks());}
    };
    unsigned damageAt195=2,slowAt195=0;
    unsigned witnesses195=0,drops195=0,extended195=0;
    std::array<kv83::Lease,4> layout195()const{
        return {pool.get(0),pool.get(1),pool.get(2),pool.get(3)};
    }
    Proof195 witness195(unsigned n,unsigned k) {
        assert(safe && comp_ids.size()==n && k && k<=8);
        assert(n>=suffix195::proof_min && n<=cap183::prompt);
        ++witnesses195;
        Proof195 r;r.leases=layout195();r.history=comp_ids;r.logits.assign(129280,1.f);
        if(damage195 && witnesses195==damageAt195)r.logits.back()+=1.f;
        return r;
    }
    void extend195(unsigned user,unsigned cap,unsigned at,const std::vector<int>& input,
                   const std::vector<int32_t>& map
#ifdef OWN_LAB_CONE235
                   ,bool small235=false,unsigned tail245=0,unsigned head267=0
#endif
                   ) {
        assert(!borrowed && safe && !active && !core && suffix195::native_at(at));
#ifdef OWN_LAB_HEAD267
        assert(head267 ? (!small235 && !tail245 && head267==suffix195::head267(at,input.size(),cap) &&
                          at%8==0 && (at+head267)%128==0) : at%128==0);
        heads267+=head267!=0;
#else
        assert(at%128==0);
#endif
        const auto lease=pool.get(user);
        const auto rows=
#ifdef OWN_LAB_CONE235
            head267?head267:tail245?tail245:small235?suffix195::block:
#endif
            suffix195::width(at,input.size());
#ifdef OWN_LAB_RAGGED245
        assert(!tail245 || (!small235 && tail245==suffix195::ragged245(at,input.size(),cap)));
#endif
        assert(lease.limit==cap+256 && at+rows<input.size() && input.size()<cap);
        bind76(user,false,true,2048);
        assert(owner==user && comp_ids.size()==at && std::equal(comp_ids.begin(),comp_ids.end(),input.begin()));
        for(unsigned j=0;j<rows;j++)comp_ids.push_back(map.at(input[at+j]));
        drain76();
        if(slowAt195==witnesses195+1)MockClock195::ticks()+=1000;
        ++extended195;
#ifdef OWN_LAB_CONE235
        if(probe235){
            trace235.emplace_back();auto &t=trace235.back();
            t.at=at;t.rows=rows;
            t.blocks=rule235?cone235::blocks(long(input.size()-at-rows)):40;
            t.rings.resize(8*40*128*512);
            t.mirrors.resize(rows*8*640);
            if(t.blocks<40)t.rings[t.blocks*128*512]=128;
        }
#endif
        assert(pool.holds(lease));
    }
    struct Spec{int verified_width=8,keep[4]{1},predictions[8]{},bytes=0,bypass=0,tokens[8]{};};
    Spec spec79(int n,int width,const int*,const std::vector<int32_t>&,int,unsigned const *owner_,const int*,bool solo){
        assert(n==1 && width==8 && solo && *owner_==owner && safe);
        return {};
    }
