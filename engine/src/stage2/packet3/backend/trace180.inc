#ifdef OWN_LAB_TRACE180
// Fresh request diagnostics only. Retain the first and previous trial on
// the host for an orthogonal test. Never write tensors or identities to logs.
struct alignas(64) Endpoint180 {
    trace180::Track seen;
    using Data=std::vector<uint32_t>;
    struct Pair {Data first,last;};
    Pair rows[40][trace180::count];
    unsigned index=0,position=1;
    unsigned mask[2][40]{};
    uint64_t changed[2]{},maximum[2]{};
} ends180[TILES]{};
bool on180()const{
    return active36 && !mt_heads && !dr_step && trace180::trial(request115).enabled &&
           edge175::fixture(request115).at(pos);
}
void observe180(int c,int l,trace180::Site site,const void *ptr){
    auto &x=ends180[c];
    auto t=trace180::trial(request115);
    if(!on180() || !ptr || !t.enabled || t.index!=x.index || t.valid!=x.position ||
       pos!=16384 || !span98.limit || borrowed95.limit || packed78 || mt_n!=256 ||
       mt_heads || !qs[c].is_in_order() || !owned146(true) || o.wire85 ||
       width171()!=16 || range36.slot!=15 || sizeof(act_t)!=4 ||
       t.valid!=edge175::fixture(request115).valid || t.selected()!=edge175::candidate(request115))
        throw std::runtime_error("180 invalid capture");
    const auto n=x.seen.capture(l,site,t.valid);
    auto &r=x.rows[l][site];
    Endpoint180::Data current(n);
    qs[c].memcpy(current.data(),ptr,4*n).wait_and_throw();
    if(!t.index){
        if(!r.first.empty() || !r.last.empty())throw std::runtime_error("180 stale");
        r.first=current;
    }else{
        for(int i=0;i<2;++i){
            const auto &ref=i?r.last:r.first;
            if(ref.size()!=n)throw std::runtime_error("180 missing");
            if(current!=ref){
                x.mask[i][l]|=1u<<unsigned(site);
                uint64_t d=0;
                for(unsigned j=0;j<n;++j)d+=current[j]!=ref[j];
                x.changed[i]+=d;
                if(d>x.maximum[i])x.maximum[i]=d;
            }
        }
    }
    if(t.index==3){
        Endpoint180::Data{}.swap(r.first);
        Endpoint180::Data{}.swap(r.last);
    }else r.last.swap(current);
}
void end180(long key){
    auto t=trace180::trial(key);
    for(int c=0;c<8;++c){
        auto &x=ends180[c];
        x.seen.check(t.valid);
        if(!t.enabled)continue;
        if(t.index!=x.index || t.valid!=x.position)throw std::runtime_error("180 retirement");
        for(unsigned i=0;i<2;++i){
            unsigned count=0;
            int first=-1;
            for(unsigned l=0;l<40;++l)for(unsigned j=0;j<trace180::count;++j)
                if(x.mask[i][l]&(1u<<j)){
                    if(first<0)first=int(l*trace180::count+j);
                    ++count;
                }
            if(bool(count)!=bool(x.changed[i]) || bool(count)!=bool(x.maximum[i]) ||
               x.changed[i]>x.seen.words || (!t.index && count))
                throw std::runtime_error("180 count");
            std::fprintf(stderr,"trace180 arm=%ld card=%d ref=%u words=%u differs=%llu sites=%u first=%d peak=%llu\n",
                key,c,i,x.seen.words,(unsigned long long)x.changed[i],count,first,(unsigned long long)x.maximum[i]);
            for(unsigned j=0;j<40;++j)x.mask[i][j]=0;
            x.changed[i]=x.maximum[i]=0;
        }
        x.seen=trace180::Track{};
        if(++x.index==4){x.index=0;++x.position;}
    }
}
#endif
