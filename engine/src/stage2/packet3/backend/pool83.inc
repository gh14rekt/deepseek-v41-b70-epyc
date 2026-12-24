// GPU pool over the original per-card allocations. All subsequent views
// refer to these bases. The allocation owner stays the backend. Admission
// only after all ranks have drained. A failed reset aborts the lab run.
private:
bool pooled83=false;
kv83::Pool arena83;
uint16_t *keys83[TILES][4]{},*indexes83[TILES][4]{};
unsigned capacity83(unsigned owner) const {
    if(!pooled83)return max_seq;
    unsigned n=arena83.get(owner).limit;
    if(!n)throw std::runtime_error("unallocated owner");
    return n;
}
unsigned active83() const {
    if(!pooled83)return max_seq;
    unsigned owner=bound76;
    if(packed78)owner=stride79>1 ? owner79[px_tok/stride79] : unsigned(px_tok);
    return capacity83(owner);
}
void guard83(kv83::Lease l,bool fill) {
    if(!arena83.holds(l))throw std::runtime_error("expired KV lease");
    unsigned char pattern=static_cast<unsigned char>(0x81u+(l.generation%120));
    for(int c=0;c<8;++c)for(unsigned j=0;j<4;++j) {
        size_t row=kv83::Pool::row(l.begin+l.limit,j)+2;
        for(auto p:{keys83[c][j]+row*g.hd,indexes83[c][j]+row*128}) {
            if(fill) qs[c].memset(p,pattern,128).wait_and_throw();
            else {
                unsigned char bytes[128];
                qs[c].memcpy(bytes,p,128).wait_and_throw();
                for(auto x:bytes)if(x!=pattern)throw std::runtime_error("KV canary corrupted");
            }
        }
    }
}
void assign83(unsigned u,unsigned input,unsigned output) {
    auto l=arena83.get(u);
    if(max_seq==526336) {
        if(l.limit!=input+output+kv83::Pool::page)throw std::runtime_error("missing dynamic lease");
    } else {
        if(l.limit)guard83(l,false);
        l=arena83.reserve(u,input,output);
    }
    for(int c=0;c<8;++c)for(unsigned j=0;j<4;++j) {
        size_t row=kv83::Pool::row(l.begin,j);
        ckv_mirror[c][j]=keys83[c][j]+row*g.hd;
        ik_mirror[c][j]=indexes83[c][j]+row*128;
    }
    if(max_seq!=526336)guard83(l,true);
    std::fprintf(stderr,"lease83 owner=%u begin=%u limit=%u generation=%llu\n",u,l.begin,l.limit,
                 (unsigned long long)l.generation);
}
public:
// Single scheduler thread, always between drained GPU steps. Pointer
// rebinding happens on fresh bind, including after a cancelled prefill.
#ifdef OWN_LAB_CAP183
void discard184(){
    if(!safe76 || !pooled83 || max_seq!=526336 || span98.limit || borrowed95.limit ||
       active36 || packed78 || mt_n || mt_heads || pend_state)
        throw std::runtime_error("184 discard outside safe boundary");
    for(unsigned u=0;u<4;++u){
        const auto lease=arena83.get(u);
        if(lease.limit){
            guard83(lease,false);
            if(!arena83.release(lease))throw std::runtime_error("184 stale lease");
        }
    }
}
#endif
int book87(unsigned owner,unsigned cap,unsigned busy) {
    if(span98.limit || borrowed95.limit || !safe76 || !pooled83 || max_seq!=526336)throw std::runtime_error("bad admission state");
    auto next=arena83;
    int mask=next.admit(owner,cap,busy);
    if(mask<0)return mask;
    settle87(next,owner,busy);
    return mask;
}
#ifdef OWN_LAB_SHARE261
// Every other idle conversation has been copied out. Give up their leases and
// bring the one that is about to run to position zero. Same rows, same limit.
bool alone261(unsigned u) {
    if(!joined198() || u>=4 || bound76>=4)return false;
    const auto lease=arena83.get(u);
    if(!lease.limit || !arena83.holds(lease))return false;
    for(unsigned i=0;i<4;++i)if(i!=u && arena83.get(i).limit){
        const auto other=arena83.get(i);
        guard83(other,false);
        if(!arena83.release(other))throw std::runtime_error("261 stale lease");
    }
    if(!lease.begin)return true;
    auto next=arena83;
    const auto moved=next.reserve(u,lease.limit-kv83::Pool::page-1,1);
    if(moved.begin || moved.limit!=lease.limit)throw std::runtime_error("261 packed lease");
    settle87(next,u,1u<<u);
    return true;
}
#endif
private:
void settle87(const kv83::Pool &next,unsigned owner,unsigned busy) {
    for(unsigned i=0;i<4;++i) {
        auto old=arena83.get(i);
        if(old.limit && !next.holds(old))guard83(old,false);
    }
    // Every queue is drained. Copy in ascending source order, with
    // disjoint source/destination per memcpy, even when spans overlap.
    std::array<kv83::Lease,4> old{};
    for(unsigned i=0;i<4;++i)old[i]=arena83.get(i);
    std::sort(old.begin(),old.end(),[](auto a,auto b){return a.begin<b.begin;});
    for(auto src:old)if(src.limit && (busy & (1u<<src.owner))) {
        const auto dst=next.get(src.owner);
        if(dst.limit!=src.limit || dst.begin>src.begin)throw std::runtime_error("invalid KV compaction");
        if(dst.begin==src.begin)continue;
        for(unsigned j=0;j<4;++j) {
            const size_t a=kv83::Pool::row(src.begin,j),b=kv83::Pool::row(dst.begin,j);
            const size_t rows=kv83::Pool::row(src.limit,j)+2;
            for(size_t start=0;start<rows;start+=a-b) {
                size_t n=std::min(rows-start,a-b);
                for(int c=0;c<8;++c) {
                    auto k=keys83[c][j], ix=indexes83[c][j];
                    qs[c].memcpy(k+(b+start)*g.hd,k+(a+start)*g.hd,n*g.hd*sizeof(uint16_t));
                    qs[c].memcpy(ix+(b+start)*128,ix+(a+start)*128,n*128*sizeof(uint16_t));
                }
                for(int c=0;c<8;++c)qs[c].wait_and_throw();
            }
            for(int c=0;c<8;++c) {
                auto &slot=parked76[src.owner];
                (src.owner==bound76?ckv_mirror[c][j]:slot.kv[c][j])=keys83[c][j]+b*g.hd;
                (src.owner==bound76?ik_mirror[c][j]:slot.ik[c][j])=indexes83[c][j]+b*128;
            }
        }
        std::fprintf(stderr,"compact87 owner=%u begin=%u to=%u limit=%u\n",
                     src.owner,src.begin,dst.begin,dst.limit);
    }
    arena83=next;
    for(auto l:old) {
        auto updated=arena83.get(l.owner);
        if(l.limit && updated.limit && updated!=l && l.owner!=owner)guard83(updated,true);
    }
    guard83(arena83.get(owner),true);
}
public:
void finish83() {
    if(!safe76 || !pooled83 || active36 || packed78)throw std::runtime_error("pool83 still active");
    for(unsigned u=0;u<parked76.size();++u) {
        auto l=arena83.get(u);
        guard83(l,false);
        if(!arena83.release(l) || arena83.release(l))throw std::runtime_error("KV lease release");
    }
    safe76=false; // terminal for this load
    std::fprintf(stderr,"pool83 guards verified and leases released\n");
}
private:
