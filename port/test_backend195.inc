    struct Proof195{
        std::vector<int> rings,draft,mirrors,state,history;
        std::vector<float> logits;
    };
    bool damage195=false;
    unsigned witnesses195=0,drops195=0,extended195=0;
    std::array<kv83::Lease,4> layout195()const{
        return {pool.get(0),pool.get(1),pool.get(2),pool.get(3)};
    }
    Proof195 witness195(unsigned n,unsigned k) {
        assert(safe && comp_ids.size()==n && k && k<=8);
        ++witnesses195;
        Proof195 r;r.history=comp_ids;r.logits.assign(129280,1.f);
        if(damage195 && witnesses195==2)r.logits.back()+=1.f;
        return r;
    }
    void extend195(unsigned user,unsigned cap,unsigned at,const std::vector<int>& input,
                   const std::vector<int32_t>& map) {
        assert(!borrowed && safe && !active && !core && at>=4096 && at%128==0);
        const auto lease=pool.get(user);
        assert(lease.limit==cap+256 && at+128<input.size() && input.size()<cap);
        bind76(user,false,true,2048);
        assert(owner==user && comp_ids.size()==at && std::equal(comp_ids.begin(),comp_ids.end(),input.begin()));
        for(unsigned j=0;j<128;j++)comp_ids.push_back(map.at(input[at+j]));
        drain76();
        ++extended195;
        assert(pool.holds(lease));
    }
    struct Spec{int verified_width=8,keep[4]{1},predictions[8]{},bytes=0,bypass=0,tokens[8]{};};
    Spec spec79(int n,int width,const int*,const std::vector<int32_t>&,int,unsigned const *owner_,const int*,bool solo){
        assert(n==1 && width==8 && solo && *owner_==owner && safe);
        return {};
    }
