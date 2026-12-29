// Laboratory only. Keep the existing X3/X4 producers and consumers on qs.
// Use each card's separate copy engine for the seven strided peer writes.
// Per-request lists and single-use producer events, never shared across slots.
#ifdef OWN_LAB_SHORT138
#if defined(OWN_LAB_EARLY143)
static constexpr unsigned max119=4*26*15*2;
#elif defined(OWN_LAB_PROFILE141)
#ifdef OWN_LAB_X1173
static constexpr unsigned max119=cap183::spans*25*15*2+cap183::spans*15*15;
#else
static constexpr unsigned max119=32*25*15*2;
#endif
#else
static constexpr unsigned max119=8*25*15*2;
#endif
#else
static constexpr unsigned max119=4*25*15*2;
#endif
struct alignas(64) Copy115 {
    ze_command_list_handle_t copy{}, compute{};
    ze_event_pool_handle_t pool{};
    // Bound each driver allocation by the proven 64-span event pool.
    // No event handle is shared, reset or recycled while ranks are live.
    ze_event_pool_handle_t second{};
    std::vector<ze_event_handle_t> produced;
    unsigned issued=0, joined=0;
    unsigned fused=0;
#ifdef OWN_LAB_PROFILE141
    uint64_t submit141[2]{},wait141[2]{};
    unsigned samples141[2]{};
#endif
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
#ifdef OWN_LAB_PROFILE141
bool r4_141=false;
#ifdef OWN_LAB_FLOW172
bool profile141() const { return request115==1040 || request115==1110; }
#else
bool profile141() const { return request115==320; }
#endif
#endif
#ifdef OWN_LAB_SPAN171
span171::Geometry grid171() const {return span171::fixture(request115);}
int width171() const {return grid171().live(span120);}
unsigned blocks171() const {return unsigned(grid171().blocks);}
unsigned pre171(unsigned at) const {return unsigned(grid171().before(at));}
unsigned omit171(unsigned at) const {return 36u*pre171(early167(at));}
long start171(unsigned at) const {return grid171().start(int(at));}
// An append keeps the committed history below this position. No list of an
// index layer is short there, and ledgers count blocks from this point.
long base262() const {return grid171().base;}
unsigned fills262() const {
#ifdef OWN_LAB_CAP183
    return base262()?0u:serve184::fills186(blocks171());
#else
    return 0;
#endif
}
#ifdef OWN_LAB_CAP183
unsigned groups184() const {return serve184::active(request115).full();}
unsigned completed184() const {
    const unsigned off=serve184::active(request115).offset();
    if(span120>spans120())throw std::runtime_error("184 excessive spans");
    return span120>off?span120-off:0;
}
unsigned ordinal184() const {
    const auto offset=serve184::active(request115).offset();
    if(span120<offset || width171()!=16)throw std::runtime_error("184 partial span used as full");
    return span120-offset;
}
#endif
unsigned last262() const {return unsigned(grid171().last());}
// Short lists of the upper index layers, only in a fresh prompt below 4096.
unsigned upper276() const {return unsigned(grid171().fills());}
unsigned upper276(int L) const {
    const auto g=grid171();
    return !g.base && g.blocks<16 && g.band(L)<2 ? unsigned(2-g.band(L)) : 0u;
}
unsigned old171() const {return deep167()?blocks171()-last262():0u;}
#endif
unsigned span120=0;
#ifdef OWN_LAB_X1173
#include "x1173.inc"
#ifdef OWN_LAB_X2178
#include "visit178.inc"
#ifdef OWN_LAB_FF179
#include "ff179.inc"
#ifdef OWN_LAB_POST181
#include "post181.inc"
#include "wave275.inc"
#endif
#endif
#endif
#endif
#ifdef OWN_LAB_FLOW172
#include "flow172.inc"
#endif
#ifdef OWN_LAB_SHORT138
#ifdef OWN_LAB_PROFILE141
unsigned spans120() const {
#ifdef OWN_LAB_EARLY143
    return check110 ? 1u : 4u;
#else
#ifdef OWN_LAB_OWNER146
#ifdef OWN_LAB_INDEX147
#ifdef OWN_LAB_RESIDENT153
#ifdef OWN_LAB_MATRIX165
#ifdef OWN_LAB_SPAN171
    if(request115>=1010 && request115<=1120)return unsigned(grid171().spans);
#else
    if(request115>=1010 && request115<=1120)return unsigned(matrix165::get(request115).spans);
#endif
#else
    if(request115>=1010 && request115<=1100)
        return request115<=1020?1:request115<=1060?4:request115<=1080?8:32;
#endif
#endif
#ifdef OWN_LAB_CARRY148
    if(request115>=810 && request115<=860)
        return request115==810?1:request115==820?4:request115<=840?8:request115==850?16:32;
#endif
    if(request115>=710 && request115<=760)return request115<=730?1:4;
#endif
    if(request115>=610 && request115<=670)return request115<=630?1:4;
#endif
    if(request115==310 || request115==410)return 1;
    if(request115>=320 && request115<=340)return 4;
    return 4u << ((request115-420)/20);
#endif
}
#else
unsigned spans120() const {
    if(request115==10 || request115==110 || (request115>=140 && request115<=170))return 1;
    return request115>=180?8:4;
}
#endif
#else
unsigned spans120() const { return request115==10?1u:4u; }
#endif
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
#ifdef OWN_LAB_SPAN171
    if(use115)return 2*grid171().totalLinks(spans120(),first36(),deep167());
#endif
#ifdef OWN_LAB_SKIP161
    if(use115)return 30*((40-first36())*spans120()-dropped161())
#ifdef OWN_LAB_BAND166
        -2*lost166(40)-30*layers167(spans120())
#endif
        ;
#endif
    return use115 ? spans120()*(40-first36())*15*(both119()?2:1) : 0;
}
bool selected119(bool x4) const {
    return use115 && (!x4 || both119()) && active36 && range36.pass==2 &&
           range36.begin>=first36() && range36.begin<40 &&
#ifdef OWN_LAB_SPAN171
           range36.slot>=0 && range36.slot+1<width171();
#else
           range36.slot>=0 && range36.slot<15;
#endif
}
unsigned index119(bool x4) const {
#ifdef OWN_LAB_SPAN171
    if(use115){
        const unsigned prior=grid171().totalLinks(span120,first36(),deep167());
        const unsigned run=(range36.begin-first36())*(width171()-1)+range36.slot;
        const unsigned dropped=span120+1==spans120()?lost166(range36.begin+1):0u;
        if(run<dropped || (run-dropped+prior)*2>=count119())
            throw std::runtime_error("171 edge index");
        return 2*(prior+run-dropped)+unsigned(x4);
    }
#endif
#ifdef OWN_LAB_SKIP161
    if(use115)return (((40-first36())*span120-prior161(span120)+range36.begin-first36())*15+range36.slot
#ifdef OWN_LAB_BAND166
        -(span120+1==spans120()?lost166(range36.begin+1):0u)-15*layers167(span120)
#endif
        )*2+unsigned(x4);
#endif
    return ((span120*(40-first36())+range36.begin-first36())*15+range36.slot)*(both119()?2:1)+unsigned(x4);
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
#ifdef OWN_LAB_SHORT138
#if defined(OWN_LAB_RESIDENT153)
#ifdef OWN_LAB_MATRIX165
    require115(matrix165::next(request115,rid) &&
#elif defined(OWN_LAB_CONE164)
    require115(((!request115 && rid==1010) || (request115==1010 && rid==1070) ||
                (request115==1070 && rid==1080) || (request115==1080 && rid==1030) ||
                (request115==1030 && rid==1040)) &&
#elif defined(OWN_LAB_SKIP161)
    require115(((!request115 && rid==1010) || (request115==1010 && rid==1070) ||
                (request115==1070 && rid==1030) || (request115>=1030 && request115<=1050 && rid==request115+10)) &&
#elif defined(OWN_LAB_TOKEN159)
    require115(((!request115 && rid==1010) || (request115==1010 && rid==1070) ||
                (request115==1070 && rid==1030) || (request115==1030 && rid==1040) ||
                (request115==1040 && rid==1090) || (request115==1090 && rid==1100)) &&
#elif defined(OWN_LAB_SLOTS157)
    require115(((!request115 && rid==1010) || (request115==1010 && rid==1070) ||
                (request115==1070 && rid==1030) || (request115>=1030 && request115<=1050 && rid==request115+10) ||
                (request115==1060 && rid==1100)) &&
#elif defined(OWN_LAB_GUARD156)
    require115(((!request115 && rid==1010) || (request115==1010 && rid==1070) ||
                (request115==1070 && rid==1040) || (request115==1040 && rid==1050) ||
                (request115==1050 && rid==1100)) &&
#elif defined(OWN_LAB_SCRATCH154)
    require115(((!request115 && rid==1010) || (request115==1010 && rid==1040) ||
                (request115==1040 && rid==1070) || (request115==1070 && rid==1100)) &&
#else
    require115(((!request115 && rid==1010) || (request115>=1010 && rid==request115+10 && rid<=1100)) &&
#endif
               o.start70 && !o.start110 && floor138(rid)==(rid<=1020?-1:45) &&
#elif defined(OWN_LAB_CARRY148)
    require115(((!request115 && rid==810) || (request115>=810 && rid==request115+10 && rid<=860)) &&
               first36()==15 && floor138(rid)==(rid==810?-1:45) &&
#elif defined(OWN_LAB_INDEX147)
    require115(((!request115 && rid==710) || (request115>=710 && rid==request115+10 && rid<=760)) &&
               first36()==15 && floor138(rid)==(rid<=730?-1:45) &&
#elif defined(OWN_LAB_OWNER146)
    require115(((!request115 && rid==610) || (request115>=610 && rid==request115+10 && rid<=670)) &&
               first36()==15 && floor138(rid)==(rid<=630?-1:45) &&
#elif defined(OWN_LAB_EARLY143)
    require115(((!request115 && rid==510) || (request115>=510 && rid==request115+10 && rid<=560)) &&
               (first36()==14 || first36()==15) && floor138(rid)==(check110 ? -1 : 45) &&
#elif defined(OWN_LAB_PROFILE141)
    require115(((!request115 && (rid==310 || rid==410)) ||
                (request115>=310 && request115<340 && rid==request115+10) ||
                (request115>=410 && rid==request115+10 && rid<=490)) &&
#else
    require115(floor138(rid)>=-1 && (rid==request115+10 || (!request115 && rid==110)) &&
#endif
#else
    require115((rid==10 || rid==20 || rid==30 || rid==40 || rid==50) && rid==request115+10 &&
#endif
               !o.px && !o.px_bcs && !o.trace48 && !tl_path && !o.wire85 &&
               o.pipe48 && o.pipe49 && o.start70 && o.xchgp8==3 && o.tp==8, "configuration");
    request115=rid;
#ifdef OWN_LAB_PROFILE141
    const auto *selected=std::getenv("OWN_R4_142");
    require115(selected && (std::string(selected)=="0" || std::string(selected)=="1"),"R4 selection");
    r4_141=rid==320 || rid==340 || (rid>=410 && *selected=='1');
#ifdef OWN_LAB_EARLY143
    require115(!r4_141,"143 uses native M2");
#endif
    std::fprintf(stderr,"r4_141 rid=%ld enabled=%d\n",rid,int(r4_141));
#endif
#ifdef OWN_LAB_DRAFT128
#ifdef OWN_LAB_KV129
    for(auto &k:kv129) k=KV129{};
#endif
#ifdef OWN_LAB_SHORT138
    require115(!mt_tg_of(2) && !mt_tg_of(4) && o.eng_late && o.eng_early && !o.eng_dev && fast_q8_1214,"138 shape");
    std::fprintf(stderr,"short138 rid=%ld floor=%d tg2=0\n",rid,floor138(rid));
#else
    require115(rid<=30 && mt_tg_of(4)==0,"128 shape");
#endif
    std::fprintf(stderr,"draft128 rid=%ld tg4=0\n",rid);
    use115=true;
#else
    use115=rid!=20; // prime the candidate, then compare rotate vs copy
#endif
    span120=0;
    for(int c=0;c<8;++c){
        auto &v=copy115[c];
        require115(!v.copy && !v.pool && !v.second && v.produced.empty() && !v.issued && !v.joined,"stale copy state");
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
#ifdef OWN_LAB_PROFILE141
#ifdef OWN_LAB_X1173
        require115(events173() && events173()<=max119,"141 event capacity");
#else
        require115(count119() && count119()<=max119,"141 event capacity");
#endif
#ifdef OWN_LAB_X1173
        ze_event_pool_desc_t pd={ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,nullptr,0,events173()};
#else
        ze_event_pool_desc_t pd={ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,nullptr,0,count119()};
#endif
#else
        ze_event_pool_desc_t pd={ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,nullptr,0,max119};
#endif
        constexpr unsigned per_pool=64u*975;
        static_assert(max119<=2*per_pool);
        v.produced.resize(pd.count);
        const unsigned rest=pd.count>per_pool?pd.count-per_pool:0;
        pd.count-=rest;
        check115(zeEventPoolCreate(ctx,&pd,1,&dev,&v.pool),"producer pool");
        if(rest){
            pd.count=rest;
            check115(zeEventPoolCreate(ctx,&pd,1,&dev,&v.second),"producer second pool");
        }
#ifdef OWN_LAB_PROFILE141
#ifdef OWN_LAB_X1173
        for(unsigned j=0;j<events173();++j){
#else
        for(unsigned j=0;j<count119();++j){
#endif
#else
        for(unsigned j=0;j<max119;++j){
#endif
            ze_event_desc_t ed={ZE_STRUCTURE_TYPE_EVENT_DESC,nullptr,j%per_pool,ZE_EVENT_SCOPE_FLAG_DEVICE,ZE_EVENT_SCOPE_FLAG_DEVICE};
            check115(zeEventCreate(j<per_pool?v.pool:v.second,&ed,&v.produced[j]),"producer event");
        }
    }
    if(use115) preflight115();
}
void push115(int c,tp8::XchgP8 op,bool x4) {
    auto &v=copy115[c];
    unsigned width=x4?640u:288u;
    require115(v.copy && v.issued==v.joined && v.issued<count119() && selected119(x4) &&
#ifdef OWN_LAB_FF179
               v.issued+out179[c].skipped==index119(x4) && op.me==unsigned(c) && op.rows==(x4?256u:1792u) &&
#else
               v.issued==index119(x4) && op.me==unsigned(c) && op.rows==(x4?256u:1792u) &&
#endif
               op.stride==8*width && op.lo==width*c && op.hi==op.lo+width &&
               !(op.off%16) && !op.protect && op.seq && !o.wire85,"shape or reuse");
    v.x4=x4;
    auto event=v.produced[v.issued];
    auto local=reinterpret_cast<uint32_t*>(direct.p[c][c]);
    qs[c].fill(local+source115,op.seq,16);
    auto q=sycl::get_native<sycl::backend::ext_oneapi_level_zero>(qs[c]);
    require115(std::holds_alternative<ze_command_list_handle_t>(q) &&
               std::get<ze_command_list_handle_t>(q)==v.compute,"compute list changed");
#ifdef OWN_LAB_FF179
    // Also orders a protective ready kernel in the final carried visit.
    check115(zeCommandListAppendBarrier(v.compute,event,0,nullptr),"producer barrier");
#else
    check115(zeCommandListAppendSignalEvent(v.compute,event),"producer signal");
#endif
    check115(zeCommandListAppendWaitOnEvents(v.copy,1,&event),"copy wait");
    const uint32_t pitch=op.stride*4;
#ifdef OWN_LAB_OWNER146
    const auto mix=ow146[c].armed;
    if(mix) {
        require115(!x4 && mix==off146(true),"146 BCS order");
        ++ow146[c].copy;
    }
#endif
#ifdef OWN_LAB_PROFILE141
    const auto submitStart141=profile141() ? stamp() : 0;
#endif
    const ze_copy_region_t region={0,0,0,width*4,op.rows,1};
    for(unsigned k=1;k<8;++k){
        const unsigned dst=order265::peer(unsigned(c),k,order265::copies);
        auto p=direct.p[c][dst]+op.off+op.lo;
        auto src=direct.p[c][c]+op.off+op.lo;
        check115(zeCommandListAppendMemoryCopyRegion(v.copy,p,&region,pitch,pitch*op.rows,
                 src,&region,pitch,pitch*op.rows,nullptr,0,nullptr),"peer push");
#ifdef OWN_LAB_OWNER146
        if(mix) {
            // 32 pre rows + 32 post rows, followed by 32 combine matrices.
            const ze_copy_region_t planes={0,0,0,512,2,1};
            const unsigned pp=mix+128*c, co=mix+2048+512*c;
            check115(zeCommandListAppendMemoryCopyRegion(v.copy,direct.p[c][dst]+pp,&planes,4096,8192,
                     direct.p[c][c]+pp,&planes,4096,8192,nullptr,0,nullptr),"owner pre/post");
            check115(zeCommandListAppendMemoryCopy(v.copy,direct.p[c][dst]+co,direct.p[c][c]+co,
                     2048,nullptr,0,nullptr),"owner combine");
        }
#endif
#ifdef OWN_LAB_FF179
        if(!x4 && live179() && ff179::bring(range36.slot))region179(c,dst,op);
#endif
    }
#ifdef OWN_LAB_PROFILE141
    if(submitStart141)v.submit141[x4]+=stamp()-submitStart141;
#endif
    // Every sender's tags follow all seven data regions on the same list.
#ifdef OWN_LAB_FF179
    check115(zeCommandListAppendBarrier(v.copy,nullptr,0,nullptr),"payload barrier");
#endif
    for(unsigned k=1;k<8;++k){
        auto dst=direct.p[c][order265::peer(unsigned(c),k,order265::copies)]+(x4?tagsX4:tags115)+16*c;
        check115(zeCommandListAppendMemoryCopy(v.copy,dst,local+source115,64,nullptr,0,nullptr),"arrival tag");
    }
    v.op=op;
    ++v.issued;
}
void join115(int c,bool x4) {
    auto &v=copy115[c];
#ifdef OWN_LAB_FF179
    require115(v.issued==v.joined+1 && v.op.seq==xseq[c] && v.x4==x4 && v.joined+out179[c].skipped==index119(x4),"join order");
#else
    require115(v.issued==v.joined+1 && v.op.seq==xseq[c] && v.x4==x4 && v.joined==index119(x4),"join order");
#endif
    // All next-slot gate/up work has already been submitted. Bound the host
    // wait before publishing the local sequence in the original TP8 protocol.
#ifdef OWN_LAB_PROFILE141
    const auto waitStart141=profile141() ? stamp() : 0;
#endif
    check115(zeCommandListHostSynchronize(v.copy,5000000000ull),"copy timeout");
#ifdef OWN_LAB_PROFILE141
    if(waitStart141){
        v.wait141[x4]+=stamp()-waitStart141;
        ++v.samples141[x4];
    }
#endif
    auto fence=v.op;
    fence.rows=0; // no second payload, retain done rendezvous and its spin limit
#ifdef OWN_LAB_FLOW172
    flow172::note(x4?"@fence4":"@fence3",tp8::submit(qs[c],fence,direct.p[c],xerr[c]));
#else
    tp8::submit(qs[c],fence,direct.p[c],xerr[c]);
#endif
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
#ifdef OWN_LAB_FF179
    check115(zeCommandListAppendBarrier(v.compute,nullptr,0,nullptr),"receiver barrier");
#endif
    ++v.joined;
}
void finish115(long rid) {
#ifdef OWN_LAB_FLOW172
    flush172(rid);
#endif
    require115(rid==request115,"wrong phase");
    require115(span120==spans120(),"span coverage");
#ifdef OWN_LAB_X1173
#ifdef OWN_LAB_X2178
    finish178();
#endif
    finish173();
#endif
    for(int c=0;c<8;++c){
        auto &v=copy115[c];
#ifdef OWN_LAB_KV129
        const auto &k=kv129[c];
#ifdef OWN_LAB_SPAN171
        require115(k.calls[0]==blocks171() && k.calls[1]==blocks171(), "129 coverage");
#else
        require115(k.calls[0]==16*spans120() && k.calls[1]==16*spans120(), "129 coverage");
#endif
        std::fprintf(stderr,"kv129 card=%d arm=%ld ws=%d l1=%u l14=%u\n",
#ifdef OWN_LAB_SHORT138
                     c,rid,1,k.calls[0],k.calls[1]);
#else
                     c,rid,int(rid!=20),k.calls[0],k.calls[1]);
#endif
#endif
#ifdef OWN_LAB_FF179
        require115(v.issued==v.joined && v.joined+out179[c].skipped==count119() &&
#else
        require115(v.issued==v.joined && v.joined==count119() &&
#endif
#ifdef OWN_LAB_SKIP161
                   v.fused==(o.shared_mode56?full161():0u),"coverage");
#else
                   v.fused==(fused120()?640*spans120():0),"coverage");
#endif
        std::fprintf(stderr,"bcs120 arm=%ld card=%d copies=%u joined=%u fused=%u spans=%u\n",
#ifdef OWN_LAB_FF179
            rid,c,7*(v.issued+out179[c].t.copies),v.joined,v.fused,span120);
#else
            rid,c,7*v.issued,v.joined,v.fused,span120);
#endif
        std::fprintf(stderr,"stage119 arm=%ld card=%d ns=%llu bytes=%llu maj=%llu\n",rid,c,
            (unsigned long long)(stats[c].stage-v.stage),(unsigned long long)(stats[c].expert_bytes-v.bytes),
            (unsigned long long)(stats[c].stage_majflt-v.maj));
#ifdef OWN_LAB_PROFILE141
        if(profile141())for(int k=0;k<2;++k){
            require115(v.samples141[k]==count119()/2,"141 host sample count");
            std::fprintf(stderr,"wait141 card=%d x=%d samples=%u submit_ns=%llu join_ns=%llu\n",
                c,k+3,v.samples141[k],(unsigned long long)v.submit141[k],(unsigned long long)v.wait141[k]);
        }
#endif
        if(!use115){v=Copy115{};continue;}
        check115(zeCommandListHostSynchronize(v.copy,5000000000ull),"drain");
        check115(zeCommandListDestroy(v.copy),"destroy");
#ifdef OWN_LAB_PROFILE141
#ifdef OWN_LAB_X1173
        for(unsigned j=0;j<events173();++j)check115(zeEventDestroy(v.produced[j]),"destroy event");
#else
        for(unsigned j=0;j<count119();++j)check115(zeEventDestroy(v.produced[j]),"destroy event");
#endif
#else
        for(auto e:v.produced) check115(zeEventDestroy(e),"destroy event");
#endif
        if(v.second)check115(zeEventPoolDestroy(v.second),"215 release second pool");
        check115(zeEventPoolDestroy(v.pool),"destroy pool");
        v=Copy115{};
    }
    use115=false;
#ifdef OWN_LAB_FF179
    finish179();
#ifdef OWN_LAB_POST181
    finish181();
#endif
#endif
}
