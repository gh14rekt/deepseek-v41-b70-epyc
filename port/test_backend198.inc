    struct Store198{
        std::vector<int> copy;
        unsigned owner=9,cap=0;
#ifdef OWN_LAB_SHELF260
        // Size only. A misreported record must be refused.
        struct Fake{
            size_t n=0;long d=0;
            void resize(size_t k){n=k;}
            size_t size()const{return size_t(long(n)+d);}
            bool empty()const{return !size();}
            void misreport(long k){d+=k;}
        } data;
#else
        std::vector<char> data;
#endif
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
            if(lease.generation<=s.generation)throw std::runtime_error("198 stale snapshot");
            assert(ext==s.owner && s.copy==held && s.cap==cap);
            data=std::move(s.copy);
            s=Store198{};
            ++loaded198;
        }else{
            assert(data==held);
            s.copy=data;s.generation=lease.generation;
            s.owner=ext;s.cap=cap;s.data.resize(data.size());
            data.assign(data.size(),-1);
            ++saved198;
        }
        return true;
    }
#ifdef OWN_LAB_BORROW217
    unsigned resumed217=0,starts217=0,ends217=0;
    bool can217(unsigned cap)const{
        assert(safe && !active && !core && !borrowed && !resumed217);
        for(unsigned j=1;j<4;++j)if(pool.get(j).limit)return false;
        return owner==0 && !pool.get(0).begin && pool.get(0).limit==cap+kv83::Pool::page;
    }
    void resume217(unsigned cap,unsigned mode){
        assert(can217(cap) && mode && mode<=2);
        resumed217=mode;
        starts217++;
        borrowed=(mode==2);
    }
    void release217(unsigned mode){
        assert(safe && owner==0 && resumed217 && mode==resumed217 && (mode==2)==borrowed);
        resumed217=0;
        ends217++;
        borrowed=false;
    }
#endif
#ifdef OWN_LAB_SHELF260
    size_t budget=size_t(1)<<50;
    unsigned renamed260=0;
    bool force260=false;
#ifdef OWN_LAB_SHARE261
    bool share261=true;
    unsigned alone=0,slid=0;
    // Same contract as the backend: the others leave, the last one moves to zero.
    bool alone261(unsigned u){
        assert(safe && !active && !borrowed && !core);
        const auto l=pool.get(u);
        assert(l.limit);
        for(unsigned i=0;i<4;++i)if(i!=u && pool.get(i).limit)assert(pool.release(pool.get(i)));
        ++alone;
        if(l.begin){++slid;const auto n=pool.reserve(u,l.limit-257,1);assert(!n.begin && n.limit==l.limit);}
        return true;
    }
#endif
    size_t init260(size_t n){budget=n;return n;}
    bool fits260(size_t n)const{return n>0;}
    size_t spare261=size_t(1)<<40;
    size_t free260()const{return spare261;}
    size_t charge261(size_t n)const{return n;}
    const std::vector<int> &view(unsigned u)const{return u==owner?comp_ids:saved[u];}
    bool relabel260(unsigned u){
        assert(safe && !active && !borrowed && !core);
        const auto l=pool.get(u);
        if(!u || !l.limit || l.begin)return false;
        for(unsigned i=0;i<4;i++)if(i!=u && pool.get(i).limit)return false;
        if(!pool.rename260(u,0))return false;
        assert(pool.get(0).generation==l.generation && pool.get(0).limit==l.limit && !pool.get(u).limit);
        saved[0].swap(saved[u]);
        if(owner==u)owner=0;else if(!owner)owner=u;
        ++renamed260;
        return true;
    }
#endif
#ifdef OWN_LAB_PROMOTE234
    bool retarget198(Store198 &s,unsigned cap){
        if(!s || s.data.size()!=s.copy.size() || cap!=cap183::whole || cap<=s.cap)return false;
        s.cap=cap;return true;
    }
    void spoil239(unsigned u,unsigned n){
        assert(u==1 && safe && comp_ids.size()==n && owner==u);
        std::fill(comp_ids.begin(),comp_ids.end(),-1);
    }
#endif
