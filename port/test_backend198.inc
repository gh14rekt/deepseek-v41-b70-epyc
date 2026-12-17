    struct Store198{
        std::vector<int> copy;
        unsigned ext=9;
        uint64_t generation=0;
        size_t mocked=0;
        size_t size198() const {return mocked?mocked:copy.size()*4;}
        explicit operator bool() const { return generation!=0; }
    };
    unsigned saved198=0,loaded198=0;
    int preview198(unsigned u,unsigned cap,unsigned mask) const {
        assert(safe && !active && !borrowed && !core);
        auto next=pool;
        return next.admit(u,cap,mask);
    }
    size_t candidate198(unsigned u,unsigned cap,const std::vector<int>& held,
                        const std::vector<int32_t>&)const{
        const auto &data=u==owner?comp_ids:saved[u];
        return data==held && pool.get(u).limit==cap+256?held.size()*4:0;
    }
    bool transfer198(Store198 &s,unsigned ext,unsigned u,unsigned cap,
                     const std::vector<int>& held,const std::vector<int32_t>&,bool load){
        assert(safe && !active && !borrowed && !core);
        auto lease=pool.get(u);
        assert(bool(s)==load && lease.limit==cap+256 && !held.empty());
        auto &data=u==owner?comp_ids:saved[u];
        if(load){
            assert(ext==s.ext && s.copy==held && lease.generation>s.generation);
            data=std::move(s.copy);
            s=Store198{};
            ++loaded198;
        }else{
            assert(data==held);
            s.copy=data;s.ext=ext;s.generation=lease.generation;
            data.assign(data.size(),-1);
            ++saved198;
        }
        return true;
    }
