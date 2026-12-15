// Laboratory only. Keep the existing X3/X4 producers and consumers on qs.
// Use each card's separate copy engine for the seven strided peer writes.
// Per-request lists and single-use producer events, never shared across slots.
static constexpr unsigned max119=4*25*15*2;
struct alignas(64) Copy115 {
    ze_command_list_handle_t copy{}, compute{};
    ze_event_pool_handle_t pool{};
    ze_event_handle_t produced[max119]{};
    unsigned issued=0, joined=0;
    unsigned fused=0;
    uint64_t stage=0,bytes=0,maj=0;
    bool x4=false;
    tp8::XchgP8 op{};
} copy115[TILES]{};
// Reserved header cache lines. One incoming line per sender. The source
// line is rewritten on qs only after the previous host join and X4.
static constexpr unsigned tags115=704, tagsX4=832, source115=960;
static_assert(tp8::finish_word+16<=640 && 672+16<=tags115 &&
              tags115+8*16<=tagsX4 && tagsX4+8*16<=source115 && source115+16<=tp8::header);
long request115=0;
bool use115=false;
unsigned span120=0;
unsigned spans120() const { return request115==10?1u:4u; }
#ifdef OWN_LAB_DRAFT128
#ifdef OWN_LAB_KV129
struct alignas(64) KV129 { unsigned calls[2]{}; } kv129[TILES]{};
#endif
bool fused120() const { return true; }
bool both119() const { return true; }
#else
bool fused120() const { return request115==10 || request115==50; }
bool both119() const { return request115==10 || request115>=40; }
#endif
unsigned count119() const {
    return use115 ? spans120()*25*15*(both119()?2:1) : 0;
}
bool selected119(bool x4) const {
    return use115 && (!x4 || both119()) && active36 && range36.pass==2 &&
           range36.begin>=15 && range36.begin<40 &&
           range36.slot>=0 && range36.slot<15;
}
unsigned index119(bool x4) const {
    return ((span120*25+range36.begin-15)*15+range36.slot)*(both119()?2:1)+unsigned(x4);
}

static void require115(bool ok, const char *why) {
    // A failed copy may still reference an imported arena. Terminate this
    // isolated worker instead of unwinding and releasing a peer mapping.
    if (!ok) {
        std::fprintf(stderr,"fatal: bcs115 %s\n",why);
        std::fflush(stderr);
        std::_Exit(115);
    }
}
static void check115(ze_result_t rc, const char *why) {
    if(rc!=ZE_RESULT_SUCCESS) std::fprintf(stderr,"bcs115 rc=%#x\n",unsigned(rc));
    require115(rc==ZE_RESULT_SUCCESS,why);
}
// Exercise every directed imported peer through the actual copy-only list
// before trusting payloads. These scratch lines do not alias tp8 flags.
void preflight115() {
    constexpr unsigned src=640, dst=672;
    static_assert(tp8::finish_word+16<=src && dst+16<=tp8::header);
    const ze_copy_region_t region={0,0,0,64,1,1};
    for(int c=0;c<8;++c) for(int d=0;d<8;++d) if(c!=d){
        std::array<uint32_t,16> x{},got{};
        for(int i=0;i<16;++i) x[i]=1+i+16*(8*c+d);
        qs[c].memcpy(direct.p[c][c]+src,x.data(),64).wait_and_throw();
        check115(zeCommandListAppendMemoryCopyRegion(copy115[c].copy,
            direct.p[c][d]+dst,&region,64,64,direct.p[c][c]+src,&region,64,64,
            nullptr,0,nullptr),"preflight region");
        check115(zeCommandListHostSynchronize(copy115[c].copy,5000000000ull),"preflight drain");
        qs[d].memcpy(got.data(),direct.p[d][d]+dst,64).wait_and_throw();
        require115(got==x,"peer nonce");
    }
    std::fprintf(stderr,"bcs115 verified=56 ordinal=1 index=0\n");
}
void arm115(long rid) {
    require115((rid==10 || rid==20 || rid==30 || rid==40 || rid==50) && rid==request115+10 &&
               !o.px && !o.px_bcs && !o.trace48 && !tl_path && !o.wire85 &&
               o.pipe48 && o.pipe49 && o.start70 && o.xchgp8==3 && o.tp==8, "configuration");
    request115=rid;
#ifdef OWN_LAB_DRAFT128
#ifdef OWN_LAB_KV129
    for(auto &k:kv129) k=KV129{};
#endif
    require115(rid<=30 && mt_tg_of(4)==0,"128 shape");
    std::fprintf(stderr,"draft128 rid=%ld tg4=0\n",rid);
    use115=true;
#else
    use115=rid!=20; // prime the candidate, then compare rotate vs copy
#endif
    span120=0;
    for(int c=0;c<8;++c){
        auto &v=copy115[c];
        require115(!v.copy && !v.pool && !v.issued && !v.joined,"stale copy state");
        v.stage=stats[c].stage;
        v.maj=stats[c].stage_majflt;
        v.bytes=stats[c].expert_bytes;
        if(!use115) continue;
        auto ctx=direct.ctx[c];
        auto dev=direct.dev[c];
        auto q=sycl::get_native<sycl::backend::ext_oneapi_level_zero>(qs[c]);
        require115(ctx && dev && qs[c].is_in_order() &&
                   std::holds_alternative<ze_command_list_handle_t>(q),"need immediate compute");
        v.compute=std::get<ze_command_list_handle_t>(q);
        qs[c].memset(direct.p[c][c]+tags115,0,16*64).wait_and_throw();
        uint32_t n=0;
        check115(zeDeviceGetCommandQueueGroupProperties(dev,&n,nullptr),"group count");
        std::vector<ze_command_queue_group_properties_t> groups(n);
        for(auto &g:groups) g={ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES};
        check115(zeDeviceGetCommandQueueGroupProperties(dev,&n,groups.data()),"groups");
        require115(n>=2 && groups[1].numQueues &&
                   (groups[1].flags&ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
                   !(groups[1].flags&ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE),"copy-only group 1");
        ze_command_queue_desc_t qd={ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,nullptr,1,0,
            ZE_COMMAND_QUEUE_FLAG_IN_ORDER,ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
        check115(zeCommandListCreateImmediate(ctx,dev,&qd,&v.copy),"copy list");
        std::fprintf(stderr,"copy115 arm=%ld card=%d ordinal=1 index=0\n",rid,c);
        ze_event_pool_desc_t pd={ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,nullptr,0,max119};
        check115(zeEventPoolCreate(ctx,&pd,1,&dev,&v.pool),"producer pool");
        for(unsigned j=0;j<max119;++j){
            ze_event_desc_t ed={ZE_STRUCTURE_TYPE_EVENT_DESC,nullptr,j,ZE_EVENT_SCOPE_FLAG_DEVICE,ZE_EVENT_SCOPE_FLAG_DEVICE};
            check115(zeEventCreate(v.pool,&ed,&v.produced[j]),"producer event");
        }
    }
    if(use115) preflight115();
}
void push115(int c,tp8::XchgP8 op,bool x4) {
    auto &v=copy115[c];
    unsigned width=x4?640u:288u;
    require115(v.copy && v.issued==v.joined && v.issued<count119() && selected119(x4) &&
               v.issued==index119(x4) && op.me==unsigned(c) && op.rows==(x4?256u:1792u) &&
               op.stride==8*width && op.lo==width*c && op.hi==op.lo+width &&
               !(op.off%16) && !op.protect && op.seq && !o.wire85,"shape or reuse");
    v.x4=x4;
    auto event=v.produced[v.issued];
    auto local=reinterpret_cast<uint32_t*>(direct.p[c][c]);
    qs[c].fill(local+source115,op.seq,16);
    auto q=sycl::get_native<sycl::backend::ext_oneapi_level_zero>(qs[c]);
    require115(std::holds_alternative<ze_command_list_handle_t>(q) &&
               std::get<ze_command_list_handle_t>(q)==v.compute,"compute list changed");
    check115(zeCommandListAppendSignalEvent(v.compute,event),"producer signal");
    check115(zeCommandListAppendWaitOnEvents(v.copy,1,&event),"copy wait");
    const uint32_t pitch=op.stride*4;
    const ze_copy_region_t region={0,0,0,width*4,op.rows,1};
    for(unsigned k=1;k<8;++k){
        const unsigned dst=(c+k)%8;
        auto p=direct.p[c][dst]+op.off+op.lo;
        auto src=direct.p[c][c]+op.off+op.lo;
        check115(zeCommandListAppendMemoryCopyRegion(v.copy,p,&region,pitch,pitch*op.rows,
                 src,&region,pitch,pitch*op.rows,nullptr,0,nullptr),"peer push");
    }
    // Every sender's tags follow all seven data regions on the same list.
    for(unsigned k=1;k<8;++k){
        auto dst=direct.p[c][(c+k)%8]+(x4?tagsX4:tags115)+16*c;
        check115(zeCommandListAppendMemoryCopy(v.copy,dst,local+source115,64,nullptr,0,nullptr),"arrival tag");
    }
    v.op=op;
    ++v.issued;
}
void join115(int c,bool x4) {
    auto &v=copy115[c];
    require115(v.issued==v.joined+1 && v.op.seq==xseq[c] && v.x4==x4 && v.joined==index119(x4),"join order");
    // All next-slot gate/up work has already been submitted. Bound the host
    // wait before publishing the local sequence in the original TP8 protocol.
    check115(zeCommandListHostSynchronize(v.copy,5000000000ull),"copy timeout");
    auto fence=v.op;
    fence.rows=0; // no second payload, retain done rendezvous and its spin limit
    tp8::submit(qs[c],fence,direct.p[c],xerr[c]);
    // After the ordinary done rendezvous and before down, fail closed on
    // missing or stale tag lines. Do not spin through an ordering failure.
    auto words=reinterpret_cast<uint32_t*>(direct.p[c][c]);
    auto err=xerr[c];
    // A faster peer may start X4 before a slower peer checks X3.
    // Separate lines permit exact equality. Each reuse follows an intervening rendezvous.
    const unsigned tags=x4?tagsX4:tags115;
    unsigned seq=fence.seq, me=unsigned(c);
    qs[c].single_task([=]{
        for(unsigned d=0;d<8;++d) if(d!=me)
            for(unsigned k=0;k<16;++k) if(words[tags+16*d+k]!=seq){
                tp8::XchgP8::A bad(words[tp8::poison]);
                if(!bad.exchange(1)){
                    err[0]=d+1;
                    err[2]=tags+16*d+k+1;
                    err[3]=seq;
                }
                return;
            }
    });
    ++v.joined;
}
void finish115(long rid) {
    require115(rid==request115,"wrong phase");
    require115(span120==spans120(),"span coverage");
    for(int c=0;c<8;++c){
        auto &v=copy115[c];
#ifdef OWN_LAB_KV129
        const auto &k=kv129[c];
        require115(k.calls[0]==16*spans120() && k.calls[1]==16*spans120(), "129 coverage");
        std::fprintf(stderr,"kv129 card=%d arm=%ld ws=%d l1=%u l14=%u\n",
                     c,rid,int(rid!=20),k.calls[0],k.calls[1]);
#endif
        require115(v.issued==v.joined && v.joined==count119() &&
                   v.fused==(fused120()?640*spans120():0),"coverage");
        std::fprintf(stderr,"bcs120 arm=%ld card=%d copies=%u joined=%u fused=%u spans=%u\n",
            rid,c,7*v.issued,v.joined,v.fused,span120);
        std::fprintf(stderr,"stage119 arm=%ld card=%d ns=%llu bytes=%llu maj=%llu\n",rid,c,
            (unsigned long long)(stats[c].stage-v.stage),(unsigned long long)(stats[c].expert_bytes-v.bytes),
            (unsigned long long)(stats[c].stage_majflt-v.maj));
        if(!use115){v=Copy115{};continue;}
        check115(zeCommandListHostSynchronize(v.copy,5000000000ull),"drain");
        check115(zeCommandListDestroy(v.copy),"destroy");
        for(auto e:v.produced) check115(zeEventDestroy(e),"destroy event");
        check115(zeEventPoolDestroy(v.pool),"destroy pool");
        v=Copy115{};
    }
    use115=false;
}
