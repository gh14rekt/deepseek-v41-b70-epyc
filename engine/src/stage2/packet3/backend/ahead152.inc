// Populate each full prompt block once on the existing coordinator while
// the rank threads execute the previous block. Two buffers keep the next
// writer disjoint from all current readers. Drain each H2D before reuse.
static constexpr size_t layer152=size_t(256)*24*256;
struct alignas(64) Stage152 {
    pinned274::Buffer<act_t> rows;
    long pos=-1;
    struct alignas(64) Reader {
        bool issued=false,early=false;
        sycl::event completion[2];
    } rank[8];
    void drain(){
        for(auto &r:rank)if(r.issued){
            for(auto &e:r.completion)e.wait_and_throw();
            r.issued=false;
        }
    }
} look152[2]{};
struct alignas(64) Reads152 {
    uint64_t blocks=0,checked=0;
} readers152[8]{};
struct Work152 {
    unsigned asked=0,filled=0;
    long major=0,minor=0;
    uint64_t hints=0,fill=0,drain=0;
} work152;
bool proof152() const { return request115==1070; }
#ifdef OWN_LAB_TOKEN159
#ifdef OWN_LAB_SKIP161
#ifdef OWN_LAB_CONE164
#ifdef OWN_LAB_MATRIX165
bool ahead152() const { return request115!=1010; }
#else
bool ahead152() const { return proof152() || request115==1080 || (request115>=1030 && request115<=1060); }
#endif
#else
bool ahead152() const { return proof152() || (request115>=1030 && request115<=1060); }
#endif
#else
bool ahead152() const { return proof152() || request115==1030 || request115==1040 || request115==1090 || request115==1100; }
#endif
#else
bool ahead152() const { return proof152() || request115==1040 || request115==1050 || request115==1100; }
#endif
static long long nanos152(){
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
void setup152(){
    if(!share147() || !localq147() || o.start110 || !o.eng_late || !o.eng_early ||
       o.eng_dev || !fast_q8_1214 || o.tp!=8 || eng_fmt.row_bytes!=272 ||
       eng_fmt.t!=iq3::Type::Q8_0 || sizeof(act_t)!=4 || g.engram_dim!=256 || !eng_base[0] || !eng_base[1])
        throw std::runtime_error("152 profile");
    work152={};
    for(auto &r:readers152)r={};
    for(auto &b:look152){
        b.drain();
        b.pos=-1;
        b.rows.open(2*layer152,ctxs);
    }
}
// The next block's rows are asked for and unpacked while the cards run this one.
// One thread needed longer than the cards, and all eight waited for it.
static constexpr unsigned crew_size152=8;
static constexpr size_t part152=8;           // tokens per piece
crew273::Crew crew152;
// Main thread only, after tp_go, never writes the current block. The
// previous readers of the other plane passed tp_join before tp_go.
void next152(){
    const long n=comp_ids.size();
    if(!active146() || !range36.prefix() || n!=pos+256 || n%256 || eng_ahead.size()!=256 ||
#ifdef OWN_LAB_SPAN171
       n>=grid171().end() || packed78)throw std::runtime_error("152 horizon");
#else
       n>=long(spans120())*4096 || packed78)throw std::runtime_error("152 horizon");
#endif
    rusage a{},b{};
    if(getrusage(RUSAGE_THREAD,&a))throw std::runtime_error("152 before");
    crew152.open(crew_size152,[this]{
#ifdef OWN_LAB_SHELF260
        unpin260();                          // else they inherit this thread's single CPU
#endif
    });
    crew273::Crew::Faults more{};
    auto t0=nanos152();
    engram_ask_ahead(&more);
    auto t1=nanos152();
    work152.hints+=t1-t0;
    ++work152.asked;
    if(ahead152()){
        auto &v=look152[(n/256)&1];
        if(v.pos>=0 && v.pos+512!=n)throw std::runtime_error("152 plane replay");
        v.drain();
        auto t2=nanos152();
        work152.drain+=t2-t1;
        // Every token owns its 24 rows of the plane, so the order does not matter.
        const auto faults=crew152.run(2*256/part152,[&](size_t part){
            for(size_t q=part*part152;q<(part+1)*part152;++q){
                const int li=int(q/256),t=int(q%256);
                int64_t ids[24];
                engram_hash(int(n+t),li,ids,-2,&eng_ahead);
                for(unsigned k=0;k<24;k++){
                    const auto *src=eng_base[li]+size_t(ids[k])*eng_fmt.row_bytes;
                    auto *dst=v.rows.data()+li*layer152+(24*t+k)*256;
                    eng1214::unpack_q8_0_row<Act>(src,dst);
                }
            }
        });
        more.major+=faults.major;more.minor+=faults.minor;
        v.pos=n;
        ++work152.filled;
        work152.fill+=nanos152()-t2;
    }
    if(getrusage(RUSAGE_THREAD,&b))throw std::runtime_error("152 after");
    work152.major+=b.ru_majflt-a.ru_majflt+more.major;
    work152.minor+=b.ru_minflt-a.ru_minflt+more.minor;
}
// Compare the full native unpack before any prepared value is consumed in
// the excluded proof. All measured paths preserve the same H2D byte count.
bool use152(int c,unsigned mask) {
    if(!ahead152() || !active146() || pos==base262())return false;
    auto &v=look152[(pos/256)&1];
    if(!range36.prefix() || pos%256 || pos!=v.pos || mask!=3 || packed78 || v.rank[c].issued ||
       readers152[c].blocks+1!=uint64_t((pos-base262())/256) || eng_t0!=0)
        throw std::runtime_error("152 stale");
    ++readers152[c].blocks;
    return true;
}
// The rows of this block were unpacked during the last one. Send them on the
// copy queue while the card runs layer 0. Layer 1 reads them first.
void send274(int c){
    if(proof152() || !ahead152() || !active146() || !range36.prefix() || pos==base262() ||
       packed78 || o.start110 || !o.eng_late || cqs.size()<=size_t(c))return;
    auto &v=look152[(pos/256)&1];
    auto &r=v.rank[c];
    if(v.pos!=pos || r.issued || r.early)throw std::runtime_error("274 stale rows");
    for(int li=0;li<2;++li)
        r.completion[li]=cqs[c].memcpy(tengm[c][li],v.rows.data()+li*layer152,layer152*sizeof(act_t));
    r.early=true;
}
void copy152(int c,unsigned li,const act_t *native){
    auto &v=look152[(pos/256)&1];
    auto *prepared=v.rows.data()+li*layer152;
    if(native){
        if(!proof152() || memcmp(native,prepared,layer152*sizeof(act_t)))
            throw std::runtime_error("152 unpack mismatch");
        readers152[c].checked+=layer152;
    }
    auto &r=v.rank[c];
    if(r.early){
        if(native)throw std::runtime_error("274 proof");
        if(li==1){
            // Everything the block's queue runs from here waits for both copies.
            qs[c].ext_oneapi_submit_barrier({r.completion[0],r.completion[1]});
            r.early=false;
            r.issued=true;
        }
        return;
    }
    r.completion[li]=qs[c].memcpy(tengm[c][li],prepared,layer152*sizeof(act_t));
    if(li==1)r.issued=true;
}
void end152(long rid){
    auto t=nanos152();
    for(auto &v:look152){
        for(const auto &r:v.rank)if(r.early)throw std::runtime_error("274 unread rows");
        v.drain();
    }
    work152.drain+=nanos152()-t;
#ifdef OWN_LAB_SPAN171
    const unsigned blocks=blocks171();
#else
    const unsigned blocks=spans120()*16;
#endif
    const unsigned expected=ahead152()?blocks-1:0;
    if(work152.asked!=blocks-1 || work152.filled!=expected || work152.major<0 || work152.minor<0)
        throw std::runtime_error("152 production");
    for(int c=0;c<8;c++) {
        const auto &r=readers152[c];
        if(r.blocks!=expected || r.checked!=(proof152()?expected*layer152*2:0))
            throw std::runtime_error("152 consumption");
    }
    std::fprintf(stderr,"ahead152 rid=%ld asked=%u filled=%u checked=%llu hints_ns=%llu unpack_ns=%llu drain_ns=%llu major=%ld minor=%ld\n",
                 rid,work152.asked,work152.filled,(unsigned long long)readers152[0].checked,
                 (unsigned long long)work152.hints,(unsigned long long)work152.fill,
                 (unsigned long long)work152.drain,work152.major,work152.minor);
}
