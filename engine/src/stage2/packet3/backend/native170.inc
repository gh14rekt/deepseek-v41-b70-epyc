#ifndef OWN_LAB_CONFIRM169
#error 170 needs the verified aligned core
#endif
// This extra comparison uses the private reference only in the two
// excluded requests. In particular no per-token state leaves the worker.
struct alignas(64) Space170 {
    float *scores=nullptr;
    uint8_t *marks=nullptr;
    uint8_t *guard[3]{};
    unsigned seen=0,stride=0;
#ifdef OWN_LAB_SPLIT260
    bool halves=false;
#endif
#ifdef OWN_LAB_SHARE261
    bool shared=false;
#endif
} space170[TILES]{};
#ifdef OWN_LAB_SHARE261
// Off only for the reference arm of the boot proof.
bool share261=true;
#endif
#ifdef OWN_LAB_SPLIT260
// Set only by the boot proof: use the split layout at any wide position.
bool force260=false;
#endif
bool partial170=false;
#ifdef OWN_LAB_SUFFIX195
#include "extend195.inc"
#endif
#ifdef OWN_LAB_CONE235
void bind170(int c,unsigned r,bool begin,int layers170=40) {
    // Each index must be visited once, in order, within the dispatched
    // prefix. Layers that do not run cannot touch the guarded score area.
    if(layers170<cone235::full || layers170>40 || (layers170!=40 && (begin || !lane195.limit || !rule235)))
        throw std::runtime_error("235 index coverage shape");
    const unsigned expected170=unsigned(isrc_for(layers170-1)+1);
    if(expected170<4 || expected170>8)throw std::runtime_error("235 index coverage count");
#else
void bind170(int c,unsigned r,bool begin) {
    constexpr unsigned expected170=8;
#endif
    auto &u=un37[c];
    auto &s=space170[c];
#ifdef OWN_LAB_CAP183
    const bool own=
#ifdef OWN_LAB_SUFFIX195
        lane195.limit ? valid195(r,!begin) :
#endif
        span98.limit!=0;
    // Only the 195 path may hold a full, aligned suffix tile. Short cold
    // tails and the cold draft verification keep their original contract.
    unsigned stride=tail170::ss;
#ifdef OWN_LAB_SUFFIX218
    const bool wide=lane195.limit && r==suffix195::align && suffix195::large218(begin195);
    if(wide)stride=suffix195::stride218;
#ifdef OWN_LAB_SPLIT260
    const bool halves=wide && suffix195::split260(begin195,force260);
    if(halves)stride=suffix195::stride260;
#endif
#ifdef OWN_LAB_SHARE261
    const bool shared=share261 && lane195.limit;
    if(shared)stride=tail170::ss;
    else if(wide && begin195>suffix195::ceiling218-suffix195::align)
        throw std::runtime_error("261 unshared position");
#endif
#else
    constexpr bool wide=false;
#endif
    if(!safe76 || !own || borrowed95.limit || active36 || mt_heads ||
#else
    constexpr unsigned stride=tail170::ss;
    constexpr bool wide=false;
    if(!safe76 || !span98.limit || borrowed95.limit || active36 || mt_heads ||
#endif
       decode62[c].ready || u.bound || u.next || u.live ||
       !u.pool[1] || !u.pool[2] || u.pool[0]!=mx_stage[c] ||
       u.pool[1]==u.pool[0] || u.pool[1]==u.pool[2] || !qs[c].is_in_order() ||
       !r || (!wide && r>255) || !blm[c] || ixr_on || r>16*use148rows)
        throw std::runtime_error("170 native scratch lease");
    const auto plan=
#ifdef OWN_LAB_SUFFIX218
#ifdef OWN_LAB_SHARE261
        shared ? tail170::share261(r) :
#endif
#ifdef OWN_LAB_SPLIT260
        halves ? tail170::halves260(r,stride) :
#endif
        wide ? tail170::extra218(r,stride) :
#endif
        tail170::scratch(r);
    const auto page=tail170::page;
    if(plan.total>cap183::tail_pools*union36::cold*cold_bytes || row148!=tail170::ss ||
       (cap183::long_enabled && u.pool[2]!=u.pool[1]+union36::cold*cold_bytes))
        throw std::runtime_error("170 native score range");
    uint8_t *const a=u.pool[1];
    if(begin) {
        if(s.scores || s.marks || s.seen || s.stride)throw std::runtime_error("170 stale lease");
        s.stride=stride;
#ifdef OWN_LAB_SPLIT260
        s.halves=halves;
#endif
#ifdef OWN_LAB_SHARE261
        s.shared=shared;
#endif
        s.guard[0]=a;
        s.scores=reinterpret_cast<float*>(a+page);
        s.guard[1]=a+plan.mid;
        s.marks=a+plan.mid+page;
        s.guard[2]=a+plan.total-page;
        if(reinterpret_cast<uintptr_t>(a)%64)
            throw std::runtime_error("170 native score alignment");
        for(unsigned j=0;j<3;++j)qs[c].memset(s.guard[j],0x57+j,page);
    }else{
        if(!s.scores || !s.marks || s.stride!=stride ||
#ifdef OWN_LAB_SPLIT260
           s.halves!=halves ||
#endif
#ifdef OWN_LAB_SHARE261
           s.shared!=shared ||
#endif
           s.seen!=expected170 || s.guard[0]!=a ||
           s.guard[1]!=a+plan.mid || s.guard[2]!=a+plan.total-page)
            throw std::runtime_error("170 native coverage");
        std::array<uint8_t,tail170::page> edge{};
        for(unsigned j=0;j<3;++j){
            qs[c].memcpy(edge.data(),s.guard[j],page).wait_and_throw();
            for(auto x:edge)if(x!=0x57+j)throw std::runtime_error("170 score guard");
        }
        s=Space170{};
    }
}
long complete170=0;
#ifdef OWN_LAB_EDGE175
struct alignas(64) Counts175 {
    unsigned previous[3]{},captured[3]{},window[40]{},pending[3]{},head=0,inject=0;
} count175[TILES]{};
#endif
struct TailRef170 {
    std::vector<uint16_t> rings,mirrors;
    std::vector<float> state,features;
} check170[TILES]{};
void verifyTail170(long rid,int c,unsigned n,unsigned r) {
    for(int si=0;si<4;++si)
        if(tlen[c][si]!=tail170::published(si,n))
            throw std::runtime_error("170 source cursor");
    if(rid!=1070 && rid!=1080)return;
    const unsigned words=128*512, feat=3*5120;
#ifdef OWN_LAB_EDGE175
    const unsigned old=0;(void)r;
#else
#ifdef OWN_LAB_CAP183
    // The second tail launch overwrites [0,r-128) of the first launch.
    // The oldest retained features are still in [r-128,128) in that case.
    const auto slice=serve184::features186(r);
    const unsigned old=slice.count;
#else
    const unsigned old=tail170::keeps(n-r,n);
#endif
#endif
    TailRef170 v;
    v.rings.resize((40+DR_STAGES)*words);
    v.features.resize(128*feat);
    // Sources 0..2 compress pairs, source 3 publishes every token.
    v.mirrors.resize((size_t(n)+3*(n/2))*640);
    if(n%2)v.state.resize(3*2*512);
    for(unsigned l=0;l<40;l++)qs[c].memcpy(v.rings.data()+l*words,ring[c][l],words*2);
    for(unsigned s=0;s<DR_STAGES;s++)
        qs[c].memcpy(v.rings.data()+(40+s)*words,dring[c][s],words*2);
#ifndef OWN_LAB_CAP183
    if(old)qs[c].memcpy(v.features.data(),dfeat[c]+(256-old)*feat,old*feat*4);
#endif
#ifdef OWN_LAB_EDGE175
#ifdef OWN_LAB_CAP183
    (void)old;
#endif
    qs[c].memcpy(v.features.data(),dfeat[c]+128*feat,128*feat*4);
#else
#ifdef OWN_LAB_CAP183
    if(old)qs[c].memcpy(v.features.data(),dfeat[c]+slice.base*feat,old*feat*4);
    if(old<128)qs[c].memcpy(v.features.data()+old*feat,dfeat[c],(128-old)*feat*4);
#else
    qs[c].memcpy(v.features.data()+old*feat,dfeat[c]+(r+old-128)*feat,(128-old)*feat*4);
#endif
#endif
    size_t off=0;
    for(int si=0;si<4;si++) {
        const size_t count=tlen[c][si];
        qs[c].memcpy(v.mirrors.data()+off,ckv_mirror[c][si],count*512*2);
        off+=count*512;
        qs[c].memcpy(v.mirrors.data()+off,ik_mirror[c][si],count*128*2);
        off+=count*128;
        if(si<3 && n%2) {
            qs[c].memcpy(v.state.data()+si*1024,sc[c].kv_state+si*1024,512*4);
            qs[c].memcpy(v.state.data()+si*1024+512,sc[c].score_state+si*1024,512*4);
        }
    }
    qs[c].wait_and_throw();
    if(off!=v.mirrors.size())throw std::runtime_error("170 state scope");
    auto &ref=check170[c];
    if(rid==1070){
        if(!ref.rings.empty())throw std::runtime_error("170 stale reference");
        ref=std::move(v);
    }else{
        auto same=[](const auto &x,const auto &y) {
            return x.size()==y.size() && (x.empty() || !std::memcmp(x.data(),y.data(),x.size()*sizeof(x.front())));
        };
        if(!same(v.rings,ref.rings) || !same(v.features,ref.features) ||
           !same(v.state,ref.state) || !same(v.mirrors,ref.mirrors))
            throw std::runtime_error("170 retained tail state mismatch");
        ref=TailRef170{};
    }
}
int32_t native170(long rid,const std::vector<int> &input,
                  const std::vector<int32_t> &map,int32_t prior) {
    const unsigned b=tail170::core(rid), r=tail170::rows(rid), n=b+r;
    if(!matrix165::next(complete170,rid) || rid!=request115 || !safe76 || bound76 ||
       active36 || mt_heads || dr_step || skip_head || mt_n || vpos0>=0 || packed78 ||
       !span98.limit || !arena83.holds(span98) || borrowed95.limit || o.q4_span46!=16 ||
       pos!=b || comp_ids.size()!=b || input.size()!=n || prior<0 || !eng_ahead.empty() ||
       !o.dr_last || !o.dspark || o.px || !o.q4_host_bank || o.q4_block!=256 ||
       o.tp!=8 || g.h!=5120 || g.hd!=512 || prompt_q4::rows(o.q4_block)<234)
        throw std::runtime_error("170 aligned core contract");
    finishCore170(rid);
#ifndef OWN_LAB_CAP183
    auto v=logits76();
    if(v.size()!=129280)throw std::runtime_error("170 aligned core logits");
    auto name=std::string("/out/core-")+std::to_string(rid)+".f32";
    std::ofstream out(name,std::ios::binary);
    out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(float));
    out.close();
    if(!out)throw std::runtime_error("170 core logits write failed");
#endif
    for(int c=0;c<8;++c){
        if(decode62[c].ready || un37[c].bound || un37[c].live || un37[c].next ||
           !qs[c].is_in_order())throw std::runtime_error("170 layout handoff");
        for(int s=0;s<4;++s)if(tlen[c][s]!=tail170::published(s,b))
            throw std::runtime_error("170 core publication");
    }
    const auto t=std::chrono::steady_clock::now();
#ifdef OWN_LAB_CAP183
    for(unsigned at=b;at<n;) {
        const auto batch=serve184::active(rid).tail(at);
        for(int c=0;c<8;++c)bind170(c,batch.count,true);
        partial170=true;
        safe76=false;
        for(auto i=at;i<batch.end();++i)comp_ids.push_back(map.at(input[i]));
        dr_keep_from=n-128;
        prior=decode_block_tp(input.data()+at,int(batch.count));
        drain76();
        partial170=false;
        for(int c=0;c<8;++c)bind170(c,batch.count,false);
        at=batch.end();
#else
    if(r) {
        for(int c=0;c<8;++c)bind170(c,r,true);
        partial170=true;
        safe76=false;
        for(auto i=b;i<n;++i)comp_ids.push_back(map.at(input[i]));
        dr_keep_from=n-128;
        prior=decode_block_tp(input.data()+b,int(r));
        drain76();
        partial170=false;
        for(int c=0;c<8;++c)bind170(c,r,false);
#endif
    }
    const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-t).count();
    if(!safe76 || mt_heads || active36 || pos!=n || prior<0 ||
       comp_ids.size()!=n || !span98.limit || borrowed95.limit)
        throw std::runtime_error("170 native block");
    for(int c=0;c<8;++c) {
        if(decode62[c].ready)throw std::runtime_error("170 cache ownership");
        verifyTail170(rid,c,n,r);
    }
    std::fprintf(stderr,"tail170 rid=%ld core=%u rows=%u old=%u proof=%u ns=%lld\n",
                 rid,b,r,tail170::keeps(b,n),unsigned(rid==1080),static_cast<long long>(ns));
    complete170=rid;
    return prior;
}

#ifdef OWN_LAB_EDGE175
#include "retire175.inc"
#endif
