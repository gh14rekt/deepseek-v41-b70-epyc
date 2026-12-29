#ifdef OWN_LAB_WAVE275
// Resident expert layers with overlapped exchanges, see wave275.hpp for the
// order and port/test_wave275.cpp for the search for conflicting accesses.
// The second activation buffer lies in the Engram slab, which only the prefix
// visits use. The second output buffer lies in the attention's first region.
static_assert(OWN_LAB_COLLAPSE182==1,"275 leaves the collapse to the next layer");
struct alignas(64) Local275 {
    struct Saved { act_t *stream=nullptr; float *pre=nullptr,*mix=nullptr; int slot=-1; };
    wave275::Count t;
    Saved saved[2];
    unsigned sent=0,carried=0;
#ifdef OWN_LAB_APPROX276
    unsigned act276=0,ob276=0;               // exchanges whose activations, outputs went as FP16
    unsigned direct276=0,oa276=0,h276=0;     // the same for the compute queue's exchanges, the carried output-a and output-b
    uint32_t *seen276=nullptr;               // half276::Seen on the card, kept between requests
#endif
} out275[TILES]{};
static bool on275() {
    static const bool on=[]{
        const auto *v=std::getenv("OWN_WAVE275");
        if(v && std::string(v)!="0" && std::string(v)!="1")throw std::runtime_error("OWN_WAVE275 is 0 or 1");
        return !v || *v=='1';
    }();
    return on;
}
bool use275() const { return use179() && early179() && on275(); }
bool live275() const {
    return use275() && active36 && width171()>=2 && range36.pass==2 && ff179::resident(range36.begin);
}
#ifdef OWN_LAB_APPROX276
bool half276(int which) const { return (mode276&which)!=0; }              // see mode276
uint32_t *seen276(int c,half276::Kind kind,bool over) {
    auto *&p=out275[c].seen276;
    if(!p){
        if(half276_off%32 || half276_off<size_t(base146)+n146+plane146 || size_t(half276_off)+half276::total>direct.words)
            throw std::runtime_error("276 half planes");
        p=dalloc<uint32_t>(c,16);
        qs[c].memset(p,0,64);
    }
    return p+(over?3:0)+kind;
}
// An exchange of a span visit that runs on the compute queue: output-a and output-b outside the carried layers, the last
// outputs of a visit, and the expert layers that wave275 does not take.
bool direct276(int part,unsigned rows,unsigned stride,int mode,bool half,bool post) const {
    if(!half276(8) || !active36 || mt_n!=256 || mode || half || post)return false;
    return part==XP_ACT ? rows==half276::act_rows && stride==8*half276::act_strip :
           rows==half276::out_rows && (part==XP_H ? stride==8*half276::out_strip :
                                       part==xp_oa_m(256) && stride==8*half276::oa_strip);
}
void rotate276(int c,tp8::XchgP8 op,int part,unsigned mix) {
    const auto kind=part==XP_ACT?half276::ACT:part==XP_H?half276::OUT:half276::OA;
    const unsigned strip=op.hi-op.lo,rows=op.rows,plane=half276_off+half276::direct_at(out275[c].direct276++&1);
    float *x=xarena[c]+op.off,*y=xarena[c]+plane;
    half276::pack(qs[c],kind,rows,strip,op.me,x,y,seen276(c,kind,false),seen276(c,kind,true));
    op.off=plane;op.stride/=2;op.lo/=2;op.hi/=2;
    tp8::rotate276(qs[c],op,direct.p[c],xerr[c],mix);
    half276::unpack(qs[c],kind,rows,strip,y,x);
}
unsigned plane276(int which,unsigned i) const { return half276_off+(which==2?half276::act_at(i):half276::out_at(i)); }
#endif
unsigned act275(int s) const { return wave275::act(s)?xengM:xactM; }
unsigned ob275(int s) const { return wave275::out(s,width171())?xoaM:xobM; }
unsigned mix275(int s) const { return base146+(1u+unsigned(s))*plane146; }
unsigned groups275() const {
    unsigned n=0;
    for(unsigned i=0;i<span120;++i)n+=15u*unsigned(grid171().live(int(i))>=2);
    return use275()?n:0;
}
void enter275(int c,int l,const Scratch &b) {
    auto &v=out275[c];
    const auto &z=pipe48[c];
    const auto &q=copy115[c];
    const auto &a=xp8[c];
    const int s=range36.slot,n=width171();
    // Appends run the exact shared and expert kernels (mode 0, modes108.inc), fresh
    // prompts the paired ones (2). The calls below choose by the same settings.
    if(!on176() || !active146() || !owned146(true) || !skip_head || mt_heads || dr_step || packed78 || !mt_small ||
       !o.pipe48 || !o.pipe49 || o.trace48 || (o.shared_mode56 && o.shared_mode56!=2) || !span98.limit || borrowed95.limit || !o.resident60 ||
       o.mt_dsplit || o.prt || o.wire85 || mt_rfuse || px_tok || px_run[c] || xt[c].on || virtual81>=0 ||
       !un37[c].bound || !un37[c].live || un37[c].layer!=l || o.q4_span46!=16 || !use115 || !both119() || check110 ||
       o.q4_hash37 || !qs[c].is_in_order() || range36.begin!=l || range36.end!=l+1 || mt_n!=256 || g.h!=5120 ||
       g.mid!=2304 || sizeof(act_t)!=4 || tm0[c]!=288*c || tm1[c]!=288*(c+1) || td0[c]!=640*c || td1[c]!=640*(c+1) ||
       pos!=start171(span120)+256*s || direct.p[c][c]!=xarena[c] || first166(l)!=0)
        throw std::runtime_error("275 shape or layer");
    // Four disjoint buffers, clear of the mixes that travel with them.
    if(xoaM<tp8::header || xoaM+wave275::out_words>xobM || xobM+wave275::out_words>xactM ||
       xactM+wave275::act_words>xengM || size_t(xengM)+wave275::act_words>base146 || base146>direct.words ||
       (xengM|xoaM)%16 || b.ob!=xarena[c]+xobM || b.act!=xarena[c]+xactM)
        throw std::runtime_error("275 buffers");
#ifdef OWN_LAB_APPROX276
    if(mode276&6){
        if(half276_off<base146+n146+plane146 || size_t(half276_off)+half276::total>direct.words || half276_off%32 ||
           half276::act_words*2!=wave275::act_words || half276::out_words*2!=wave275::out_words)
            throw std::runtime_error("276 half planes");
    }
#endif
    if(z.armed || z.launched || z.x4 || z.shared_x || !z.odd || z.odd==egrp[c] || group_run[c].raw || ow146[c].armed ||
       (s?(!z.next.raw || z.next.raw!=un37[c].ids+1536*s || z.next.slots!=1536 || z.next.calls!=2 || z.layer!=l):
          (z.next.raw!=nullptr || z.layer!=-1)) ||
       q.issued!=q.joined+unsigned(s>0) || a.last!=xseq[c] || (s && (q.x4 || q.op.seq!=xseq[c] || q.op.off!=act275(s))) ||
       (!s && q.issued+out179[c].skipped!=index119(false)))
        throw std::runtime_error("275 stale exchange");
    v.t.enter(int(span120),l,s,n);
    // The coordinator rebinds the slots between visits. A saved slot's own
    // stream must be where its rebinding left it, and never the current one.
    for(const auto &x:v.saved) {
        if(x.slot<0){ if(x.stream || x.pre || x.mix)throw std::runtime_error("275 spurious slot"); continue; }
        const auto &old=carry36[c][(x.slot?x.slot:s)-1];
        if(x.slot>=s || x.slot<s-2 || x.stream!=old.stream || x.pre!=old.mix || x.mix!=xarena[c]+mix275(x.slot) ||
           x.stream==strm[c] || x.pre==b.cur_pre)
            throw std::runtime_error("275 lost slot");
    }
}
void push275(int c,int s,int carried) {
    auto &v=out275[c];
    auto &q=copy115[c];
    auto &a=xp8[c];
    const unsigned off=act275(s),mix=mix275(s),me=unsigned(c);
    v.t.push(s,carried);
    require115(q.copy && q.issued==q.joined && q.issued<count119() && !ow146[c].armed && !pipe48[c].armed &&
               a.end && a.last==xseq[c] && xseq[c]!=UINT32_MAX && (off>=a.end || off+wave275::act_words<=a.begin),
               "275 reuse");
    const uint32_t seq=++xseq[c];
    const tp8::XchgP8 op{me,off,2304,1792,288*me,288*me+288,seq,unsigned(XSPIN),false};
    auto event=q.produced[q.issued];
    auto *local=reinterpret_cast<uint32_t*>(direct.p[c][c]);
#ifdef OWN_LAB_APPROX276
    // Before the producer event, so the copies wait for the packed strips.
    const bool act16=half276(2),ob16=carried>=0 && half276(4);
    const unsigned act_plane=plane276(2,wave275::act(s)),ob_plane=ob16?plane276(4,wave275::out(carried,width171())):0;
    if(act16){
        half276::pack(qs[c],half276::ACT,half276::act_rows,half276::act_strip,me,xarena[c]+off,xarena[c]+act_plane,
                      seen276(c,half276::ACT,false),seen276(c,half276::ACT,true));
        ++v.act276;
    }
    if(ob16){
        half276::pack(qs[c],half276::OUT,half276::out_rows,half276::out_strip,me,xarena[c]+ob275(carried),xarena[c]+ob_plane,
                      seen276(c,half276::OUT,false),seen276(c,half276::OUT,true));
        ++v.ob276;
    }
#endif
    qs[c].fill(local+source115,seq,16);
    auto native=sycl::get_native<sycl::backend::ext_oneapi_level_zero>(qs[c]);
    require115(std::holds_alternative<ze_command_list_handle_t>(native) &&
               std::get<ze_command_list_handle_t>(native)==q.compute,"compute list changed");
    check115(zeCommandListAppendBarrier(q.compute,event,0,nullptr),"275 producer");
    check115(zeCommandListAppendWaitOnEvents(q.copy,1,&event),"275 copy wait");
    auto region=[&](unsigned dst,unsigned at,unsigned bytes,unsigned rows,unsigned pitch){
        const ze_copy_region_t r={0,0,0,bytes,rows,1};
        check115(zeCommandListAppendMemoryCopyRegion(q.copy,direct.p[c][dst]+at,&r,pitch,pitch*rows,
                 direct.p[c][c]+at,&r,pitch,pitch*rows,nullptr,0,nullptr),"275 peer copy");
    };
    for(unsigned k=1;k<8;++k){
        const unsigned dst=order265::peer(me,k,order265::copies);
#ifdef OWN_LAB_APPROX276
        if(act16)region(dst,act_plane+144*me,288*2,1792,2304*2);
        else
#endif
        region(dst,off+288*me,288*4,1792,2304*4);
        region(dst,mix+128*me,512,2,4096);
        check115(zeCommandListAppendMemoryCopy(q.copy,direct.p[c][dst]+mix+2048+512*me,
                 direct.p[c][c]+mix+2048+512*me,2048,nullptr,0,nullptr),"275 combine");
#ifdef OWN_LAB_APPROX276
        if(ob16)region(dst,ob_plane+320*me,640*2,256,5120*2);
        else
#endif
        if(carried>=0)region(dst,ob275(carried)+640*me,640*4,256,5120*4);
    }
    check115(zeCommandListAppendBarrier(q.copy,nullptr,0,nullptr),"275 payload barrier");
    for(unsigned k=1;k<8;++k)
        check115(zeCommandListAppendMemoryCopy(q.copy,
                 direct.p[c][order265::peer(me,k,order265::copies)]+(wave275::act(s)?tagsX4:tags115)+16*me,
                 local+source115,64,nullptr,0,nullptr),"275 arrival tag");
    q.x4=false;
    q.op=op;
    ++q.issued;
    ++v.sent;
    v.carried+=unsigned(carried>=0);
    a.begin=off;a.end=off+wave275::act_words;a.last=seq;
    ++a.n;++a.rotations;++a.families[XP_ACT];++stats[c].exchanges;
#ifdef OWN_LAB_APPROX276
    a.bytes+=7*(size_t(act16?2:4)*1792*288+32*96+(carried>=0?size_t(ob16?2:4)*256*640:0));
#else
    a.bytes+=7*(size_t(4)*1792*288+32*96+(carried>=0?size_t(4)*256*640:0));
#endif
    ++ow146[c].sent[1];
    if(s+1<width171())++ow146[c].copy;       // the last mix used to travel on the compute queue
}
void join275(int c,int s) {
    auto &q=copy115[c];
    out275[c].t.join(s);
    require115(q.issued==q.joined+1 && !q.x4 && q.op.off==act275(s) && q.op.seq==xseq[c],"275 join order");
    check115(zeCommandListHostSynchronize(q.copy,5000000000ull),"275 copy timeout");
    auto fence=q.op;
    fence.rows=0;
    tp8::submit(qs[c],fence,direct.p[c],xerr[c]);
    // As in join115. The next exchange may already be marking its own lines.
    auto *words=reinterpret_cast<uint32_t*>(direct.p[c][c]);
    auto *err=xerr[c];
    const unsigned tags=wave275::act(s)?tagsX4:tags115,seq=fence.seq,me=unsigned(c);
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
    check115(zeCommandListAppendBarrier(q.compute,nullptr,0,nullptr),"275 receiver barrier");
#ifdef OWN_LAB_APPROX276
    // Everything has arrived. The FP32 buffers are this card's own from here on: with FP16 on the wire no peer writes them.
    if(half276(2))
        half276::unpack(qs[c],half276::ACT,half276::act_rows,half276::act_strip,xarena[c]+plane276(2,wave275::act(s)),xarena[c]+act275(s));
    if(s>=2 && half276(4))
        half276::unpack(qs[c],half276::OUT,half276::out_rows,half276::out_strip,xarena[c]+plane276(4,wave275::out(s-2,width171())),xarena[c]+ob275(s-2));
#endif
    ++q.joined;
}
// One card's steps of a visit. The kernels are those of the ordinary path.
struct Visit275 {
    Backend41 &e;
    const int c,l,n;
    const std::string &p;
    const Scratch &b;
    void gate(int s) {
        auto &z=e.pipe48[c];
        auto &u=e.un37[c];
        const bool ahead=s!=e.range36.slot;
        const ops41sycl::ExpertGroupPM k{1536,e.group_cap()};
        e.launch_local<ops41sycl::ExpertGroupPM::LM>(c,ops41sycl::ExpertGroupPM::items(1536),k,
            static_cast<const uint32_t*>(u.ids+1536*s),(s&1)?z.odd:e.egrp[c]);
        if(ahead){
            z.layer=l;
            z.next={u.ids+1536*s,1536,0};
            z.launched=true;                 // the current slot's exchange is on its way
        }else e.group_run[c]={u.ids+1536*s,1536,0};
        e.projection37(c,l,s,0,u.slots[s].xn,b.expg,ahead);
        e.projection37(c,l,s,1,u.slots[s].xn,b.expu,ahead);
        e.shared_pair56(c,p,u.slots[s].xn,b.shg,b.shu);
        if(ahead){
            z.launched=false;
            ++e.stats[c].issued48;
            ++e.stats[c].issued49;
        }
        ++e.stats[c].grouped_layers;
    }
    void swiglu(int s) {
        const int nm=e.tm1[c]-e.tm0[c];
        const size_t mid=size_t(e.g.mid);
        auto *act=e.xarena[c]+e.act275(s);
        e.launch(c,size_t(256)*7*nm,64,
            ops41sycl::SwigluBothSM<Act>{6,nm,10.0f,e.g.mid,256,size_t(6)*nm,7*mid,6,mid,7*mid},
            (const act_t*)b.expg,(const act_t*)b.expu,act+e.tm0[c],(const float*)e.un37[c].slots[s].prob,
            (const act_t*)b.shg,(const act_t*)b.shu,act+6*mid+e.tm0[c]);
    }
    void push(int s,int carried){ e.push275(c,s,carried); }
    void join(int s){ e.join275(c,s); }
    void down(int s) {
        auto &v=e.out275[c];
        v.t.down(s);
        const int nd=e.td1[c]-e.td0[c];
        const size_t H=e.g.h,mid=size_t(e.g.mid);
        auto *act=e.xarena[c]+e.act275(s);
        e.projection37(c,l,s,2,act,b.expd);
        if(e.group_run[c].calls!=3)throw std::runtime_error("275 projection set");
        e.group_run[c]={};
        e.gemv_m(c,p+"ffn_down_shexp.weight",act+6*mid,7*mid,b.shd,H);
        e.launch(c,size_t(256)*nd,32,ops41sycl::MoeCombineAM<Act>{6,nd,256,size_t(6)*nd,H,H},
            (const act_t*)b.expd,(const act_t*)b.shd,e.xarena[c]+e.ob275(s)+e.td0[c]);
        auto &x=v.saved[s&1];
        if(x.slot>=0)throw std::runtime_error("275 slot still saved");
        x={e.strm[c],b.cur_pre,e.xarena[c]+e.mix275(s),s};
    }
    void direct(int s) {
        e.out275[c].t.direct(s);
        e.xchg_m(c,e.ob275(s),unsigned(e.g.h),256,e.td0[c],e.td1[c],0,XP_H);
    }
    void post(int s) {
        auto &v=e.out275[c];
        v.t.post(s);
        auto &x=v.saved[s&1];
        if(x.slot!=s)throw std::runtime_error("275 missing slot");
        const auto *ob=(const act_t*)(e.xarena[c]+e.ob275(s));
        e.proof179(c,l,s,ob);
        wave275::no_collapse(e,c,l,s,b.x);
        ++e.ow146[c].post[1];
        e.launch(c,size_t(256)*5120,64,ops41sycl::HcPostPM<Act>{e.g.h,256,20480,5120,4,16,4,4},x.stream,ob,
            (const float*)(x.mix+1024),(const float*)(x.mix+2048),(const float*)x.mix,x.pre);
        x={};
    }
};
void visit275(int c,int l) {
    const std::string p="blk."+std::to_string(l)+".";
    const Scratch &b=scm[c][0];
    const int s=range36.slot,n=width171();
    enter275(c,l,b);
    if(s){
        auto &z=pipe48[c];
        group_run[c]=z.next;
        z.next={};
        z.layer=-1;
        ++stats[c].consumed48;
        ++stats[c].consumed49;
    }
    wave275::visit(s,n,Visit275{*this,c,l,n,p,b});
    out275[c].t.leave(s);
    if(s==n-1){
        out179[c].skipped+=wave275::saved(n);
        if(out275[c].saved[0].slot>=0 || out275[c].saved[1].slot>=0)throw std::runtime_error("275 unposted slot");
    }
    mx_ready[c]=false;
}
void finish275(int c) {
    auto &v=out275[c];
    auto &old=out179[c];
    v.t.done(groups275());
    if(use275())old.t.done(0);
    unsigned sent=0,carried=0,skipped=0;
    if(use275())for(unsigned i=0;i<span120;++i){
        const int n=grid171().live(int(i));
        if(n>=2){ sent+=15u*unsigned(n);carried+=15u*unsigned(n-2);skipped+=15u*wave275::saved(n); }
    }
    if(v.sent!=sent || v.carried!=carried || (use275() && (old.skipped!=skipped || old.reused || old.early || old.payload ||
       old.retired || old.shared || old.stream || old.pre || old.mix || old.checked!=(request115==1080?240u:0u))))
        throw std::runtime_error("275 incomplete");
    if(use275())std::fprintf(stderr,"wave275 arm=%ld card=%d layers=%u sent=%u carried=%u checked=%u\n",
                             request115,c,v.t.groups,v.sent,v.carried,old.checked);
#ifdef OWN_LAB_APPROX276
    if(v.act276!=(half276(2)?v.sent:0u) || v.ob276!=(half276(4)?v.carried:0u))throw std::runtime_error("276 exchanges");
    const unsigned carried178=half276(16) && use173()?completed184()*15:0u;
    if(v.oa276!=15*carried178 || v.h276!=(dual178()?14*carried178:0u) || (v.direct276!=0)!=(half276(8) && span120))throw std::runtime_error("276 attention");
    uint32_t *seen=v.seen276;
    if(mode276&30){
        half276::Seen h;
        if(v.act276 || v.ob276 || v.direct276 || v.oa276 || v.h276){
            if(!seen)throw std::runtime_error("276 missing range counters");
            qs[c].memcpy(&h,seen,sizeof h).wait_and_throw();
            qs[c].memset(seen,0,64).wait_and_throw();        // the next request counts from zero
        }
        auto f=[&](int k){return double(sycl::bit_cast<float>(h.max[k]));};
        std::fprintf(stderr,"half276 arm=%ld card=%d mode=%d act=%u ob=%u direct=%u oa=%u h=%u act_max=%g ob_max=%g oa_max=%g act_over=%u ob_over=%u oa_over=%u\n",
                     request115,c,mode276,v.act276,v.ob276,v.direct276,v.oa276,v.h276,f(0),f(1),f(2),h.over[0],h.over[1],h.over[2]);
        if(h.over[0] || h.over[1] || h.over[2])over276=true;       // the scheduler reads the prompt again, see redo276 in live184.hpp
    }
    v=Local275{};
    v.seen276=seen;
#else
    v=Local275{};
#endif
}
#endif
